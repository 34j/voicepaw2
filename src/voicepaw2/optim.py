"""2026 optimization suite: NorMuon + AdEMAMix hybrid, Warmup-Cosine LR, and EDM2 phEMA.

References:
- NorMuon (Neuron-wise Normalized Muon, 2025/2026 — +11% over Muon, +21% over AdamW)
- AdEMAMix (Pagliardini et al., ICLR 2025 — dual fast+slow gradient EMA for ~2x data efficiency)
- Cautious sign masking (Liang et al. 2024)
- EDM2 Power-Function EMA (Karras et al. 2024 — smooth horizon scaling without brittle decay tuning)

"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from collections.abc import Iterable


@torch.no_grad()
def _newton_schulz_5(g: Tensor, eps: float = 1e-7) -> Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Muon standard coefficients)."""
    if g.ndim != 2:
        msg = f"Expected 2D tensor for Newton-Schulz, got shape {tuple(g.shape)}"
        raise ValueError(msg)
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(5):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class NorMuonAdEMAMix(torch.optim.Optimizer):
    """2026 Hybrid Optimizer: NorMuon (2D hidden matrices) + AdEMAMix (1D/embeddings/heads).

    - ``use_muon=True``: Newton-Schulz orthogonalized Nesterov momentum + optional cautious
      sign masking + **NorMuon** neuron-wise second-order normalization (balances per-row
      energy across output neurons while preserving overall spectral RMS norm).
    - ``use_muon=False``: **AdEMAMix** (fast + slow gradient EMAs) with decoupled weight decay.
    """

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        *,
        muon_lr: float = 0.012,
        adam_lr: float = 3e-4,
        momentum: float = 0.95,
        normuon_beta2: float = 0.95,
        betas: tuple[float, float, float] = (0.9, 0.999, 0.999),
        ademamix_alpha: float = 4.0,
        ademamix_warmup: int = 2000,
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        cautious: bool = True,
        neuron_norm: bool = True,
    ) -> None:
        """Initialize hybrid NorMuon + AdEMAMix parameter groups."""
        defaults: dict[str, Any] = {
            "lr": adam_lr,
            "muon_lr": muon_lr,
            "adam_lr": adam_lr,
            "momentum": momentum,
            "normuon_beta2": normuon_beta2,
            "betas": betas,
            "ademamix_alpha": ademamix_alpha,
            "ademamix_warmup": ademamix_warmup,
            "weight_decay": weight_decay,
            "eps": eps,
            "cautious": cautious,
            "neuron_norm": neuron_norm,
            "use_muon": False,
        }
        super().__init__(params, defaults)

    def _step_muon_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        cautious = bool(group.get("cautious", True))
        mom = float(group["momentum"])
        beta2_n = float(group.get("normuon_beta2", 0.95))
        neuron_norm = bool(group.get("neuron_norm", True))
        for p in group["params"]:
            if p.grad is None or p.grad.is_sparse:
                continue
            g = p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
                state["step"] = 0
            state["step"] += 1
            buf: Tensor = state["momentum_buffer"]
            buf.mul_(mom).add_(g)
            u = g.add(buf, alpha=mom)
            if cautious:
                mask = (u * g > 0).to(u.dtype)
                u = u * mask / mask.mean().clamp_min(1e-3)

            orig_shape = u.shape
            mat = u.reshape(orig_shape[0], -1)
            if mat.shape[0] >= 2 and mat.shape[1] >= 2:
                orth = _newton_schulz_5(mat)
                if neuron_norm:
                    row_sq = orth.float().pow(2).mean(dim=-1, keepdim=True)
                    if "row_v" not in state:
                        state["row_v"] = row_sq.clone()
                    else:
                        state["row_v"].mul_(beta2_n).add_(row_sq, alpha=1.0 - beta2_n)
                    bc = 1.0 - beta2_n ** int(state["step"])
                    row_rms = (state["row_v"] / bc).sqrt().clamp_min(1e-6)
                    pre_norm = orth.float().norm().clamp_min(1e-6)
                    balanced = orth.float() / row_rms
                    post_norm = balanced.norm().clamp_min(1e-6)
                    orth = (balanced * (pre_norm / post_norm)).to(orth.dtype)
                scale = math.sqrt(max(1.0, mat.shape[0] / mat.shape[1]))
                upd = orth.reshape(orig_shape) * scale
            else:
                upd = u

            if wd > 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(upd, alpha=-lr)

    def _step_ademamix_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        cautious = bool(group.get("cautious", True))
        eps = float(group["eps"])
        beta1, beta2, beta3 = group["betas"]
        alpha_max = float(group.get("ademamix_alpha", 4.0))
        t_alpha = max(1, int(group.get("ademamix_warmup", 2000)))

        # Group active params by (device, dtype, step) for batched _foreach CUDA launches!
        buckets: dict[
            tuple[torch.device, torch.dtype, int],
            tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor]],
        ] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_slow"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            step_n = int(state["step"])
            key = (p.device, p.dtype, step_n)
            if key not in buckets:
                buckets[key] = ([], [], [], [], [])
            ps, gs, m1s, m2s, vs = buckets[key]
            ps.append(p)
            gs.append(g)
            m1s.append(state["exp_avg"])
            m2s.append(state["exp_avg_slow"])
            vs.append(state["exp_avg_sq"])

        for (_, _, step_n), (ps, gs, m1s, m2s, vs) in buckets.items():
            alpha_t = alpha_max * min(1.0, step_n / float(t_alpha))
            torch._foreach_mul_(m1s, beta1)
            torch._foreach_add_(m1s, gs, alpha=1.0 - beta1)
            torch._foreach_mul_(m2s, beta3)
            torch._foreach_add_(m2s, gs, alpha=1.0 - beta3)
            torch._foreach_mul_(vs, beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)

            bc1 = 1.0 - beta1**step_n
            bc2 = 1.0 - beta2**step_n
            denoms = torch._foreach_sqrt(vs)
            torch._foreach_div_(denoms, math.sqrt(bc2))
            torch._foreach_add_(denoms, eps)

            combined = torch._foreach_div(m1s, bc1)
            if alpha_t > 0.0:
                torch._foreach_add_(combined, m2s, alpha=alpha_t)
            upds = torch._foreach_div(combined, denoms)

            if cautious:
                cautious_upds: list[Tensor] = []
                for upd, g in zip(upds, gs, strict=True):
                    mask = (upd * g > 0).to(upd.dtype)
                    cautious_upds.append(upd * mask / mask.mean().clamp_min(1e-3))
                upds = cautious_upds

            if wd > 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_add_(ps, upds, alpha=-lr)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Perform one hybrid NorMuon + AdEMAMix optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if bool(group.get("use_muon", False)):
                self._step_muon_group(group)
            else:
                self._step_ademamix_group(group)

        return loss


# Backwards-compatible alias
CautiousMuonAdamW = NorMuonAdEMAMix


def build_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "normuon",
    muon_lr: float = 0.012,
    adam_lr: float = 3e-4,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """Create NorMuon+AdEMAMix, Cautious Muon, or AdamW optimizer with smart parameter routing."""
    muon_params: list[nn.Parameter] = []
    adam_decay_params: list[nn.Parameter] = []
    adam_nodecay_params: list[nn.Parameter] = []

    use_matrix_opt = optimizer_name in {"normuon", "muon"}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lower = name.lower()
        is_no_decay = (
            p.ndim < 2
            or "bias" in lower
            or "norm" in lower
            or "dyt" in lower
            or "alpha" in lower
            or "beta" in lower
            or "emb" in lower
            or "null_" in lower
            or "mhc" in lower
            or "h_res" in lower
        )
        is_io_head = "out_proj" in lower or "base_head" in lower or "mel_in" in lower
        if (
            use_matrix_opt
            and p.ndim >= 2
            and not is_no_decay
            and not is_io_head
            and p.shape[0] >= 16
            and (p.numel() // p.shape[0]) >= 16
        ):
            muon_params.append(p)
        elif is_no_decay:
            adam_nodecay_params.append(p)
        else:
            adam_decay_params.append(p)

    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            [
                {
                    "params": adam_decay_params + muon_params,
                    "lr": adam_lr,
                    "weight_decay": weight_decay,
                },
                {"params": adam_nodecay_params, "lr": adam_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )

    groups: list[dict[str, Any]] = []
    if muon_params:
        groups.append({
            "params": muon_params,
            "lr": muon_lr,
            "base_lr": muon_lr,
            "weight_decay": weight_decay,
            "use_muon": True,
        })
    if adam_decay_params:
        groups.append({
            "params": adam_decay_params,
            "lr": adam_lr,
            "base_lr": adam_lr,
            "weight_decay": weight_decay,
            "use_muon": False,
        })
    if adam_nodecay_params:
        groups.append({
            "params": adam_nodecay_params,
            "lr": adam_lr,
            "base_lr": adam_lr,
            "weight_decay": 0.0,
            "use_muon": False,
        })
    return NorMuonAdEMAMix(
        groups,
        muon_lr=muon_lr,
        adam_lr=adam_lr,
        weight_decay=weight_decay,
        cautious=True,
        neuron_norm=(optimizer_name == "normuon"),
        ademamix_alpha=4.0 if optimizer_name == "normuon" else 0.0,
    )


def update_cosine_lr(
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    max_steps: int,
    warmup_steps: int = 1000,
    min_lr_ratio: float = 0.05,
) -> float:
    """Apply linear warmup + cosine LR schedule across all param groups."""
    if step < warmup_steps:
        mult = float(step + 1) / float(max(1, warmup_steps))
    else:
        progress = min(1.0, (step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    for group in optimizer.param_groups:
        base = float(group.setdefault("base_lr", group["lr"]))
        group["lr"] = base * mult
    return mult


class ModelEMA[M: nn.Module]:
    """Model weight EMA supporting standard warmup-EMA or EDM2 Power-Function EMA (phEMA)."""

    def __init__(
        self,
        model: M,
        decay: float = 0.999,
        *,
        use_phema: bool = True,
        phema_gamma: float = 16.97,
    ) -> None:
        """Create shadow copy of ``model`` in eval mode."""
        self.decay = decay
        self.use_phema = use_phema
        self.phema_gamma = phema_gamma
        self.shadow: M = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        """Blend ``model`` parameters into shadow copy using phEMA or warmed-up EMA."""
        if self.use_phema:
            # EDM2 power-function EMA: beta(t) = (1 - 1 / (t + 1))^(gamma + 1)
            t = max(1, step)
            eff_decay = min(self.decay, (1.0 - 1.0 / float(t + 1)) ** (self.phema_gamma + 1.0))
        else:
            eff_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for sp, mp in zip(self.shadow.parameters(), model.parameters(), strict=True):
            sp.lerp_(mp.detach().to(sp.dtype), 1.0 - eff_decay)
        for sb, mb in zip(self.shadow.buffers(), model.buffers(), strict=True):
            sb.copy_(mb)

    def state_dict(self) -> dict[str, Any]:
        """Return shadow model state dict for checkpointing."""
        return self.shadow.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore shadow model weights from checkpoint."""
        self.shadow.load_state_dict(state, strict=True)
