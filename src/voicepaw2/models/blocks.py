"""2025-2026 neural building blocks for voicepaw2.

Includes:
- Norms & Residual Topology: ``RMSNorm``, ``DyT`` (CVPR 2025), ``ManifoldHyperConnection``
  (DeepSeek mHC 2025/2026 — Sinkhorn-Knopp doubly stochastic 4-stream residual routing)
- Activations: ``SwiGLU``, ``DoubleSwish`` (Zipformer), ``xIELU`` (2025), ``SnakeBeta1d``
- Quantization: ``FSQBottleneck`` (Finite Scalar Quantization, zero codebook collapse)
- Conditioning: ``AdaLNZeroMod``
- Sequence Mixers:
  1. ``LocalRoPEAttention`` with **Value Residual Learning (ResFormer, ACL 2025)** + QK-Norm
  2. ``ZipformerConvModule`` (k2-fsa speech ConvModule with GLU + DoubleSwish)
  3. ``DeltaProductLayer`` (2025 multi-step Householder Gated DeltaNet, O(N) chunked)
  4. ``RWKV7TimeMix`` (2025 RWKV-7 "Goose" generalized delta rule, O(1) streaming)
  5. ``ConvNeXtV2SnakeBlock`` (depthwise conv + Global Response Norm + SnakeBeta)
- Few-Shot Adaptation: ``LoRALinear``, ``inject_lora``, ``extract_lora_state_dict``
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (channels-last ``(B, T, D)``)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize learnable scale weight."""
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize last dimension by RMS."""
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class DyT(nn.Module):
    """Dynamic Tanh (CVPR 2025: *Transformers without Normalization*)."""

    def __init__(self, dim: int, alpha_init: float = 0.5) -> None:
        """Initialize learnable scalar ``alpha`` and per-channel affine weights."""
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Apply element-wise ``weight * tanh(alpha * x) + bias``."""
        return torch.tanh(self.alpha * x) * self.weight + self.bias


class DoubleSwish(nn.Module):
    """Zipformer non-monotonic activation ``x * sigmoid(x - 1)``."""

    def forward(self, x: Tensor) -> Tensor:
        """Compute DoubleSwish activation."""
        return x * torch.sigmoid(x - 1.0)


class XIELU(nn.Module):
    """xIELU (2025): Trainable piecewise activation combining quadratic positive & soft negative."""

    def __init__(
        self, alpha_p_init: float = 0.8, alpha_n_init: float = 0.8, beta: float = 0.5
    ) -> None:
        """Initialize constrained positive/negative curvature parameters."""
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(alpha_p_init))
        self.alpha_n = nn.Parameter(torch.tensor(alpha_n_init))
        self.beta = beta

    def forward(self, x: Tensor) -> Tensor:
        """Apply xIELU activation."""
        ap = F.softplus(self.alpha_p)
        an = self.beta + F.softplus(self.alpha_n)
        pos = ap * x.clamp_min(0.0).pow(2) + self.beta * x.clamp_min(0.0)
        x_neg = x.clamp_max(0.0)
        neg = an * (torch.expm1(x_neg.clamp_min(-10.0)) - x_neg) + self.beta * x_neg
        return torch.where(x > 0.0, pos, neg)


class SnakeBeta1d(nn.Module):
    """Periodic SnakeBeta activation ``x + exp(-log_b) * sin^2(exp(log_a) * x)``."""

    def __init__(self, channels: int) -> None:
        """Initialize log-parameterized frequency ``a`` and amplitude ``b``."""
        super().__init__()
        self.log_a = nn.Parameter(torch.zeros(1, channels, 1))
        self.log_b = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        """Apply SnakeBeta periodic activation to ``(B, C, T)`` tensor."""
        a = torch.exp(self.log_a.clamp(-4.0, 4.0))
        inv_b = torch.exp(-self.log_b.clamp(-4.0, 4.0))
        return x + inv_b * torch.sin(a * x).pow(2)


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network (``(B, T, D) -> (B, T, D)``)."""

    def __init__(self, dim: int, mult: float = 2.67) -> None:
        """Initialize fused gate/up projection and down projection."""
        super().__init__()
        hidden = max(64, (int(dim * mult) // 32) * 32)
        self.w_gate_up = nn.Linear(dim, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Compute ``W_down(SiLU(W_gate x) * (W_up x))``."""
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class DoubleSwishFFN(nn.Module):
    """Zipformer feed-forward module using DoubleSwish activation."""

    def __init__(self, dim: int, mult: float = 3.0) -> None:
        """Initialize up/down projections with DoubleSwish."""
        super().__init__()
        hidden = max(64, (int(dim * mult) // 32) * 32)
        self.w1 = nn.Linear(dim, hidden)
        self.act = DoubleSwish()
        self.w2 = nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        """Compute ``W2(DoubleSwish(W1 x))``."""
        return self.w2(self.act(self.w1(x)))


class XIELUFFN(nn.Module):
    """Channel-mixing FFN using trainable 2025 ``xIELU`` activation."""

    def __init__(self, dim: int, mult: float = 3.0) -> None:
        """Initialize up/down linear layers and xIELU nonlinearity."""
        super().__init__()
        hidden = max(64, (int(dim * mult) // 32) * 32)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.act = XIELU()
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Compute ``W2(xIELU(W1 x))``."""
        return self.w2(self.act(self.w1(x)))


class FSQBottleneck(nn.Module):
    """Finite Scalar Quantization (FSQ) discrete anti-manliness bottleneck (zero collapse)."""

    levels: Tensor

    def __init__(self, dim: int, levels: tuple[int, ...] = (8, 5, 5, 5)) -> None:
        """Initialize projection to/from FSQ integer grid."""
        super().__init__()
        self.code_dim = len(levels)
        self.in_proj = nn.Conv1d(dim, self.code_dim, kernel_size=1)
        self.out_proj = nn.Conv1d(self.code_dim, dim, kernel_size=1)
        self.register_buffer(
            "levels",
            torch.tensor(levels, dtype=torch.float32).view(1, -1, 1),
            persistent=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Quantize ``(B, D, T)`` via bounded scalar rounding with straight-through gradient."""
        z = self.in_proj(x).float()
        half_w = (self.levels - 1.0) * 0.5
        bounded = torch.tanh(z) * half_w
        quantized = bounded + (torch.round(bounded) - bounded).detach()
        norm_q = (quantized / half_w.clamp_min(1.0)).to(x.dtype)
        return self.out_proj(norm_q)


class AdaLNZeroMod(nn.Module):
    """AdaLN-Zero modulation producing ``(shift, scale, gate)`` per sub-layer (zero-initialized)."""

    def __init__(self, cond_dim: int, dim: int) -> None:
        """Initialize zero-valued projection so deep blocks start as identity."""
        super().__init__()
        self.proj = nn.Linear(cond_dim, dim * 6)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, c: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return ``(shift1, scale1, gate1, shift2, scale2, gate2)`` for ``(B, T, D)``."""
        return self.proj(F.silu(c)).chunk(6, dim=-1)


class ManifoldHyperConnection(nn.Module):
    """DeepSeek mHC (2025/2026): Manifold-Constrained Hyper-Connection residual router.

    Projects stream-mixing matrix ``H_res`` onto the Birkhoff polytope of doubly stochastic
    matrices via Sinkhorn-Knopp iterations, preserving exact identity mapping while enabling
    multi-stream residual routing across depth with minimal compute overhead.
    """

    def __init__(self, num_streams: int = 4, sinkhorn_iters: int = 5) -> None:
        """Initialize near-identity stream mixing logits and pre/post projections."""
        super().__init__()
        self.num_streams = num_streams
        self.sinkhorn_iters = sinkhorn_iters
        # Initialize H_res strongly diagonal so Sinkhorn starts near identity
        init_res = torch.full((num_streams, num_streams), -2.5)
        init_res.fill_diagonal_(2.5)
        self.h_res_logits = nn.Parameter(init_res)
        self.h_pre_logits = nn.Parameter(torch.zeros(num_streams))
        self.h_post_logits = nn.Parameter(torch.zeros(num_streams))

    def _doubly_stochastic(self) -> Tensor:
        """Project ``h_res_logits`` onto Birkhoff polytope via Sinkhorn-Knopp."""
        m = torch.exp(self.h_res_logits.float().clamp(-8.0, 8.0))
        for _ in range(self.sinkhorn_iters):
            m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            m = m / m.sum(dim=-2, keepdim=True).clamp_min(1e-6)
        return m

    def read_stream(self, streams: Tensor) -> Tensor:
        """Mix ``streams (B, T, S, D)`` into a single sublayer input ``(B, T, D)``."""
        w_pre = F.softmax(self.h_pre_logits.float(), dim=0).to(streams.dtype)
        return torch.einsum("s,btsd->btd", w_pre, streams)

    def write_stream(self, streams: Tensor, delta: Tensor) -> Tensor:
        """Mix existing streams via doubly stochastic ``H_res`` and add ``delta (B, T, D)``."""
        h_res = self._doubly_stochastic().to(streams.dtype)  # (S, S)
        mixed = torch.einsum("ij,btjd->btid", h_res, streams)
        w_post = (2.0 * torch.sigmoid(self.h_post_logits.float())).to(streams.dtype)  # ~1.0 init
        return mixed + delta.unsqueeze(2) * w_post.view(1, 1, self.num_streams, 1)


def _apply_rope(q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    """Apply 1D Rotary Positional Embeddings to ``(B, H, T, Dh)`` tensors."""
    t_len = q.shape[2]
    dh = q.shape[3]
    half = dh // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=q.device, dtype=torch.float32) / half
    )
    pos = torch.arange(t_len, device=q.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    cos = angles.cos().to(q.dtype)[None, None, :, :]
    sin = angles.sin().to(q.dtype)[None, None, :, :]

    def rot(x: Tensor) -> Tensor:
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return rot(q), rot(k)


class LocalRoPEAttention(nn.Module):
    """Multi-head RoPE Self-Attention with QK-Norm, sliding window & ResFormer Value Residual."""

    def __init__(self, dim: int, num_heads: int = 8, window: int = 64) -> None:
        """Initialize QKV projections, QK-RMSNorm, value-residual mix, and output projection."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window = window
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # Learnable Value Residual blend (ResFormer, ACL 2025)
        self.v_res_logit = nn.Parameter(torch.tensor(-1.5))
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor, v_first: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Compute local RoPE attention on ``(B, T, D)``, returning ``(out, v)``."""
        bsz, t_len, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        if v_first is not None and v_first.shape == v.shape:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v_first

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = _apply_rope(q, k)

        if self.window > 0 and t_len > self.window:
            idx = torch.arange(t_len, device=x.device)
            mask = (idx[:, None] - idx[None, :]).abs() <= self.window
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape(bsz, t_len, dim)), v


class ZipformerConvModule(nn.Module):
    """k2-fsa Zipformer speech convolution module (GLU + depthwise conv + DoubleSwish)."""

    def __init__(self, dim: int, kernel_size: int = 7) -> None:
        """Initialize pointwise GLU, depthwise conv, norm, and output projection."""
        super().__init__()
        self.pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = RMSNorm(dim)
        self.act = DoubleSwish()
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Process ``(B, T, D)`` through local speech convolution."""
        h = self.pw1(x.transpose(1, 2))
        a, b = h.chunk(2, dim=1)
        h = self.dw(a * torch.sigmoid(b)).transpose(1, 2)
        h = self.act(self.norm(h))
        return self.pw2(h.transpose(1, 2)).transpose(1, 2)


class DeltaProductLayer(nn.Module):
    """2025-2026 DeltaProduct (multi-step Householder Gated DeltaNet, O(N) chunked).

    Extends Gated DeltaNet by taking ``num_householder`` (default 2) generalized Householder
    state-transition steps per frame, dramatically boosting state-tracking and pitch/accent
    memory while preserving parallel chunked GPU training and O(1) streaming state.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        chunk_size: int = 32,
        num_householder: int = 2,
        bidirectional: bool = True,
    ) -> None:
        """Initialize short conv, multi-step Householder Q/K/V/decay/beta projections."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.chunk_size = chunk_size
        self.num_householder = num_householder
        self.bidirectional = bidirectional

        self.short_conv = nn.Conv1d(dim, dim, kernel_size=4, padding=0, groups=dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, dim * 2 * num_householder, bias=False)
        self.alpha_proj = nn.Linear(dim, num_heads)
        self.beta_proj = nn.Linear(dim, num_heads * num_householder)
        self.out_gate = nn.Linear(dim, dim, bias=False)
        self.out_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def _delta_product_scan(
        self,
        q: Tensor,
        ks: list[Tensor],
        vs: list[Tensor],
        alpha: Tensor,
        betas: list[Tensor],
    ) -> Tensor:
        """Chunk-parallel DeltaProduct scan with multi-step Householder composition."""
        bsz, n_heads, t_len, dh = q.shape
        orig_dtype = q.dtype
        qf = q.float()
        af = alpha.float()
        # Combine multi-step Householder keys/values into effective write/erase basis
        k_list = [F.normalize(k.float(), dim=-1) for k in ks]
        v_list = [v.float() for v in vs]
        b_list = [b.float() for b in betas]

        cs = self.chunk_size
        pad = (cs - (t_len % cs)) % cs
        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, pad))
            af = F.pad(af, (0, 0, 0, pad), value=1.0)
            k_list = [F.pad(k, (0, 0, 0, pad)) for k in k_list]
            v_list = [F.pad(v, (0, 0, 0, pad)) for v in v_list]
            b_list = [F.pad(b, (0, 0, 0, pad), value=0.0) for b in b_list]

        n_chunks = qf.shape[2] // cs
        qc = qf.view(bsz, n_heads, n_chunks, cs, dh)
        ac = af.view(bsz, n_heads, n_chunks, cs, 1)
        kc_list = [k.view(bsz, n_heads, n_chunks, cs, dh) for k in k_list]
        vc_list = [v.view(bsz, n_heads, n_chunks, cs, dh) for v in v_list]
        bc_list = [b.view(bsz, n_heads, n_chunks, cs, 1) for b in b_list]

        log_a = torch.log(ac.clamp_min(1e-4))
        cum_log_a = torch.cumsum(log_a, dim=3)
        causal_mask = torch.tril(torch.ones(cs, cs, device=q.device, dtype=torch.bool))
        strict_mask = torch.tril(torch.ones(cs, cs, device=q.device, dtype=torch.bool), diagonal=-1)
        diff = (cum_log_a - cum_log_a.transpose(3, 4)).clamp(-30.0, 0.0)
        decay_mat = torch.where(causal_mask, torch.exp(diff), torch.zeros_like(diff))
        strict_decay = torch.where(strict_mask, decay_mat, torch.zeros_like(decay_mat))

        # Intra-chunk DeltaProduct contribution summed across Householder sub-steps
        y_intra = qc.new_zeros(qc.shape)
        u_intra_list: list[Tensor] = []
        for kc, vc, bc in zip(kc_list, vc_list, bc_list, strict=True):
            bk = bc * kc
            bv = bc * vc
            kk = torch.matmul(kc, bk.transpose(-1, -2)) * strict_decay
            u_i = bv - torch.matmul(kk, bv)
            u_intra_list.append(u_i)
            qk = torch.matmul(qc, kc.transpose(-1, -2)) * decay_mat
            y_intra = y_intra + torch.matmul(qk, u_i)

        # Inter-chunk multi-step Householder recurrent state propagation
        state = qf.new_zeros((bsz, n_heads, dh, dh))
        y_chunks: list[Tensor] = []
        chunk_total_decay = torch.exp(cum_log_a[:, :, :, -1:, :].clamp(-30.0, 0.0))
        decay_to_end = torch.exp((cum_log_a[:, :, :, -1:, :] - cum_log_a).clamp(-30.0, 0.0))
        decay_from_start = torch.exp(cum_log_a.clamp(-30.0, 0.0))

        for ci in range(n_chunks):
            q_i = qc[:, :, ci]
            d_start = decay_from_start[:, :, ci]
            d_end = decay_to_end[:, :, ci]
            y_inter = torch.matmul(q_i * d_start, state.transpose(-1, -2))
            y_chunks.append(y_inter + y_intra[:, :, ci])

            # Sequential Householder composition: S <- prod_h (I - beta_h k_h k_h^T) S + writes
            s_next = chunk_total_decay[:, :, ci] * state
            for kc, bc, u_all in zip(kc_list, bc_list, u_intra_list, strict=True):
                k_i = kc[:, :, ci]
                b_i = bc[:, :, ci]
                u_i = u_all[:, :, ci]
                retrieved = torch.matmul(k_i * d_start, s_next.transpose(-1, -2))
                delta_u = u_i - b_i * retrieved
                write = torch.matmul((delta_u * d_end).transpose(-1, -2), k_i)
                s_next = s_next + write
            state = s_next

        y = torch.cat(y_chunks, dim=2)[:, :, :t_len, :]
        return y.to(orig_dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Run bidirectional or causal DeltaProduct mixer on ``(B, T, D)``."""
        bsz, t_len, dim = x.shape
        x_ct = x.transpose(1, 2)
        x_conv = (
            F.silu(self.short_conv(F.pad(x_ct, (1, 2))))
            if self.bidirectional
            else F.silu(self.short_conv(F.pad(x_ct, (3, 0))))
        ).transpose(1, 2)

        q = self.q_proj(x_conv).view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        kv_chunks = self.kv_proj(x_conv).chunk(2 * self.num_householder, dim=-1)
        ks = [
            kv_chunks[2 * i].view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
            for i in range(self.num_householder)
        ]
        vs = [
            kv_chunks[2 * i + 1].view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
            for i in range(self.num_householder)
        ]
        alpha = torch.sigmoid(self.alpha_proj(x_conv)).transpose(1, 2).unsqueeze(-1)
        betas_raw = torch.sigmoid(self.beta_proj(x_conv)).chunk(self.num_householder, dim=-1)
        betas = [b.transpose(1, 2).unsqueeze(-1) for b in betas_raw]

        if self.bidirectional:
            half_h = self.num_heads // 2
            y_fwd = self._delta_product_scan(
                q[:, :half_h],
                [k[:, :half_h] for k in ks],
                [v[:, :half_h] for v in vs],
                alpha[:, :half_h],
                [b[:, :half_h] for b in betas],
            )
            y_bwd = self._delta_product_scan(
                q[:, half_h:].flip(2),
                [k[:, half_h:].flip(2) for k in ks],
                [v[:, half_h:].flip(2) for v in vs],
                alpha[:, half_h:].flip(2),
                [b[:, half_h:].flip(2) for b in betas],
            ).flip(2)
            y = torch.cat([y_fwd, y_bwd], dim=1)
        else:
            y = self._delta_product_scan(q, ks, vs, alpha, betas)

        y = self.out_norm(y).transpose(1, 2).reshape(bsz, t_len, dim)
        return self.out_proj(y * F.silu(self.out_gate(x)))


class RWKV7TimeMix(nn.Module):
    """RWKV-7 ('Goose', 2025) Generalized Delta Rule time-mixing block (O(1) streaming)."""

    def __init__(self, dim: int, num_heads: int = 8, chunk_size: int = 32) -> None:
        """Initialize RWKV-7 token-shift ratios and generalized delta projections."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.chunk_size = chunk_size

        self.mu_r = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.mu_w = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.mu_k = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.mu_v = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.mu_a = nn.Parameter(torch.full((1, 1, dim), 0.5))

        self.receptance = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.decay = nn.Linear(dim, dim)
        self.iclr = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.k_bonus = nn.Parameter(torch.zeros(1, num_heads, 1, self.head_dim))
        self.norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.constant_(self.decay.bias, 1.8)
        nn.init.constant_(self.iclr.bias, -1.2)

    def forward(self, x: Tensor) -> Tensor:
        """Run RWKV-7 generalized delta time-mixing over ``(B, T, D)``."""
        bsz, t_len, dim = x.shape
        x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        dx = x_prev - x

        r = self.receptance(x + dx * self.mu_r).view(bsz, t_len, self.num_heads, self.head_dim)
        k = self.key(x + dx * self.mu_k).view(bsz, t_len, self.num_heads, self.head_dim)
        v = self.value(x + dx * self.mu_v).view(bsz, t_len, self.num_heads, self.head_dim)
        w = torch.sigmoid(self.decay(x + dx * self.mu_w)).view(
            bsz, t_len, self.num_heads, self.head_dim
        )
        a = torch.sigmoid(self.iclr(x + dx * self.mu_a)).view(
            bsz, t_len, self.num_heads, self.head_dim
        )

        rf = r.transpose(1, 2).float()
        kf = F.normalize(k.transpose(1, 2).float(), dim=-1)
        vf = v.transpose(1, 2).float()
        wf = w.transpose(1, 2).float()
        af = a.transpose(1, 2).float()

        cs = self.chunk_size
        pad = (cs - (t_len % cs)) % cs
        if pad > 0:
            rf = F.pad(rf, (0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, pad))
            wf = F.pad(wf, (0, 0, 0, pad), value=1.0)
            af = F.pad(af, (0, 0, 0, pad), value=0.0)

        n_chunks = rf.shape[2] // cs
        rc = rf.view(bsz, self.num_heads, n_chunks, cs, self.head_dim)
        kc = kf.view(bsz, self.num_heads, n_chunks, cs, self.head_dim)
        vc = vf.view(bsz, self.num_heads, n_chunks, cs, self.head_dim)
        wc = wf.view(bsz, self.num_heads, n_chunks, cs, self.head_dim)
        ac = af.view(bsz, self.num_heads, n_chunks, cs, self.head_dim)

        log_w_scalar = torch.log(wc.mean(dim=-1, keepdim=True).clamp_min(1e-4))
        cum_log_w = torch.cumsum(log_w_scalar, dim=3)
        causal = torch.tril(torch.ones(cs, cs, device=x.device, dtype=torch.bool))
        diff = (cum_log_w - cum_log_w.transpose(3, 4)).clamp(-30.0, 0.0)
        d_mat = torch.where(causal, torch.exp(diff), torch.zeros_like(diff))

        kw_write = kc * ac
        rk = torch.matmul(rc, kw_write.transpose(-1, -2)) * d_mat
        y_intra = torch.matmul(rk, vc)

        state = rf.new_zeros((bsz, self.num_heads, self.head_dim, self.head_dim))
        y_chunks: list[Tensor] = []
        d_start = torch.exp(cum_log_w.clamp(-30.0, 0.0))
        d_end = torch.exp((cum_log_w[:, :, :, -1:, :] - cum_log_w).clamp(-30.0, 0.0))
        chunk_vec_decay = torch.exp(torch.log(wc.clamp_min(1e-4)).sum(dim=3).clamp(-30.0, 0.0))

        for ci in range(n_chunks):
            r_i = rc[:, :, ci]
            k_i = kc[:, :, ci]
            v_i = vc[:, :, ci]
            a_i = ac[:, :, ci]
            ds_i = d_start[:, :, ci]
            de_i = d_end[:, :, ci]

            s_k = torch.matmul(k_i * ds_i, state.transpose(-1, -2))
            y_inter = torch.matmul(r_i * ds_i, state.transpose(-1, -2))
            y_chunks.append(y_inter + y_intra[:, :, ci])

            write = torch.matmul(((v_i - s_k) * a_i * de_i).transpose(-1, -2), k_i)
            state = state * chunk_vec_decay[:, :, ci].unsqueeze(-2) + write

        y = torch.cat(y_chunks, dim=2)[:, :, :t_len, :]
        bonus = (rf[:, :, :t_len] * kf[:, :, :t_len] * self.k_bonus.float()).sum(
            dim=-1, keepdim=True
        ) * vf[:, :, :t_len]
        y = self.norm((y + bonus).to(x.dtype)).transpose(1, 2).reshape(bsz, t_len, dim)
        return self.out_proj(y * F.silu(self.gate(x)))


class ConvNeXtV2SnakeBlock(nn.Module):
    """ConvNeXt-v2 block with Global Response Normalization (GRN), SnakeBeta & AdaLN-Zero."""

    def __init__(self, dim: int, cond_dim: int, kernel_size: int = 7, dilation: int = 1) -> None:
        """Initialize depthwise conv, GRN, SnakeBeta periodic activation & AdaLN modulation."""
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim
        )
        self.norm = RMSNorm(dim)
        self.mod = nn.Linear(cond_dim, dim * 3)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.pw1 = nn.Conv1d(dim, dim * 3, kernel_size=1)
        self.act = SnakeBeta1d(dim * 3)
        self.grn_gamma = nn.Parameter(torch.zeros(1, dim * 3, 1))
        self.grn_beta = nn.Parameter(torch.zeros(1, dim * 3, 1))
        self.pw2 = nn.Conv1d(dim * 3, dim, kernel_size=1)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """Apply ConvNeXt-v2 + SnakeBeta to ``x (B, T, D)`` conditioned on ``cond (B, T, C)``."""
        shift, scale, gate = self.mod(F.silu(cond)).chunk(3, dim=-1)
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h) * (1.0 + scale) + shift
        h_ct = self.act(self.pw1(h.transpose(1, 2)))
        gx = torch.linalg.vector_norm(h_ct.float(), ord=2, dim=-1, keepdim=True).to(h_ct.dtype)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        h_ct = self.grn_gamma * (h_ct * nx) + self.grn_beta + h_ct
        h = self.pw2(h_ct).transpose(1, 2)
        return x + gate * h


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper for optional one(few-shot)-to-one specialization."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        """Freeze ``base`` linear layer and attach trainable low-rank A/B factors."""
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(max(1, rank))
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    @property
    def weight(self) -> Tensor:
        """Expose frozen base weight for dtype/shape inspection."""
        return self.base.weight

    def forward(self, x: Tensor) -> Tensor:
        """Compute ``base(x) + scale * (x @ A^T @ B^T)``."""
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


def inject_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    min_features: int = 64,
) -> list[str]:
    """Freeze ``model`` and wrap eligible backbone/condition ``nn.Linear`` layers with LoRA."""
    for p in model.parameters():
        p.requires_grad = False
    replaced: list[str] = []
    for mod_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if (
                isinstance(child, nn.Linear)
                and not isinstance(child, LoRALinear)
                and child.in_features >= min_features
                and child.out_features >= min_features
            ):
                full_name = f"{mod_name}.{child_name}" if mod_name else child_name
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced.append(full_name)
    return replaced


def extract_lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Extract only trainable LoRA adapter parameters for tiny ~1-3 MB adapter saving."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if "lora_a" in k or "lora_b" in k
    }
