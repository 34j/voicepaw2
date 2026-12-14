"""2026 optimization suite: Cautious Muon + AdamW hybrid, Warmup-Cosine LR, and ModelEMA.

References:
- Muon (MomentUm Orthogonalized by Newton-Schulz, Keller Jordan 2024/2025)
- Cautious Optimizers (masks momentum updates whose sign disagrees with current gradient)
- Combined with AdamW for 1D biases, norms, embeddings, and I/O projections.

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


class CautiousMuonAdamW(torch.optim.Optimizer):
    """Hybrid optimizer: Cautious Muon for 2D hidden matrices + AdamW for 1D/embeddings/heads.

    Automatically splits parameters into two groups:
    - ``use_muon=True``: hidden 2D weight matrices (including Conv1d weights reshaped to 2D)
      updated with Newton-Schulz orthogonalized Nesterov momentum + cautious sign masking
      and dimension-matched RMS scaling ``sqrt(max(1, rows / cols))``.
    - ``use_muon=False``: embeddings, norms, biases, scalars, and I/O projections updated
      with decoupled AdamW.
    """

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        *,
        muon_lr: float = 0.015,
        adam_lr: float = 3e-4,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        cautious: bool = True,
    ) -> None:
        """Initialize hybrid parameter groups."""
        defaults: dict[str, Any] = {
            "lr": adam_lr,
            "muon_lr": muon_lr,
            "adam_lr": adam_lr,
            "momentum": momentum,
            "betas": betas,
            "weight_decay": weight_decay,
            "eps": eps,
            "cautious": cautious,
            "use_muon": False,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Perform one hybrid Cautious Muon + AdamW optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            cautious = bool(group.get("cautious", True))

            if use_muon:
                mom = float(group["momentum"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf: Tensor = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    # Nesterov lookahead update
                    u = g.add(buf, alpha=mom)
                    # Cautious masking: keep directions aligned with current gradient
                    if cautious:
                        mask = (u * g > 0).to(u.dtype)
                        mask_scale = mask.mean().clamp_min(1e-3)
                        u = u * mask / mask_scale

                    orig_shape = u.shape
                    mat = u.reshape(orig_shape[0], -1)
                    if mat.shape[0] >= 2 and mat.shape[1] >= 2:
                        orth = _newton_schulz_5(mat)
                        # Spectral RMS scaling matching Muon literature
                        scale = math.sqrt(max(1.0, mat.shape[0] / mat.shape[1]))
                        upd = orth.reshape(orig_shape) * scale
                    else:
                        upd = u

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step_n = int(state["step"])
                    exp_avg: Tensor = state["exp_avg"]
                    exp_avg_sq: Tensor = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_n
                    bc2 = 1.0 - beta2**step_n
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    upd = (exp_avg / bc1) / denom
                    if cautious:
                        mask = (upd * g > 0).to(upd.dtype)
                        mask_scale = mask.mean().clamp_min(1e-3)
                        upd = upd * mask / mask_scale

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr)

        return loss


def build_v2_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "muon",
    muon_lr: float = 0.012,
    adam_lr: float = 3e-4,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """Create Cautious Muon+AdamW hybrid or AdamW optimizer with smart parameter routing."""
    muon_params: list[nn.Parameter] = []
    adam_decay_params: list[nn.Parameter] = []
    adam_nodecay_params: list[nn.Parameter] = []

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
        )
        is_io_head = "out_proj" in lower or "base_head" in lower or "mel_in" in lower
        if (
            optimizer_name == "muon"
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
    return CautiousMuonAdamW(
        groups,
        muon_lr=muon_lr,
        adam_lr=adam_lr,
        weight_decay=weight_decay,
        cautious=True,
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
    """Exponential Moving Average of model weights with warmup ramp for Flow Matching."""

    def __init__(self, model: M, decay: float = 0.999) -> None:
        """Create shadow copy of ``model`` in eval mode."""
        self.decay = decay
        self.shadow: M = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        """Blend ``model`` parameters into shadow copy using warmed-up decay."""
        # Fast warmup early so EMA doesn't lag behind at step 1..2000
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
