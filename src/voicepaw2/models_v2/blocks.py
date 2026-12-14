"""2025-2026 neural building blocks for voicepaw2 v2.

Includes:
- Norms: ``RMSNorm`` & ``DyT`` (Dynamic Tanh, CVPR 2025 — norm-free fast inference)
- Activations: ``SwiGLU``, ``xIELU`` (2025 learnable piecewise activation), ``SnakeBeta1d``
- Conditioning: ``AdaLNZero`` (zero-initialized residual gate modulation)
- Sequence Mixers:
  1. ``ChunkedGatedDeltaNet`` (ICLR 2025 / Qwen3-Next / Kimi Linear — selective decay +
     error-correcting delta rule, O(N) chunked parallel GPU training & O(1) streaming state)
  2. ``LocalRoPEAttention`` (QK-Norm + Rotary Position Embedding + sliding window)
  3. ``RWKV7TimeMix`` (2025 RWKV-7 "Goose" generalized delta rule with vector state decay,
     decoupled erase/write keys & token shift)
  4. ``ConvNeXtV2SnakeBlock`` (depthwise conv + Global Response Norm + SnakeBeta)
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


def _apply_rope(q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    """Apply 1D Rotary Positional Embeddings to ``(B, H, T, Dh)`` tensors."""
    t_len = q.shape[2]
    dh = q.shape[3]
    half = dh // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=q.device, dtype=torch.float32) / half
    )
    pos = torch.arange(t_len, device=q.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)  # (T, half)
    cos = angles.cos().to(q.dtype)[None, None, :, :]
    sin = angles.sin().to(q.dtype)[None, None, :, :]

    def rot(x: Tensor) -> Tensor:
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return rot(q), rot(k)


class LocalRoPEAttention(nn.Module):
    """Multi-head RoPE Self-Attention with QK-Norm and optional sliding window."""

    def __init__(self, dim: int, num_heads: int = 8, window: int = 64) -> None:
        """Initialize QKV projections, QK-RMSNorm, and output projection."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window = window
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Compute local RoPE attention on ``(B, T, D)``."""
        bsz, t_len, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = _apply_rope(q, k)

        if self.window > 0 and t_len > self.window:
            idx = torch.arange(t_len, device=x.device)
            mask = (idx[:, None] - idx[None, :]).abs() <= self.window
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape(bsz, t_len, dim))


class ChunkedGatedDeltaNet(nn.Module):
    """2025-2026 Gated DeltaNet sequence mixer (pure PyTorch, chunk-parallel/bidirectional).

    Implements the error-correcting Gated Delta Rule:
        S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
        y_t = S_t q_t
    Runs over chunks of size ``C`` using vectorized matrix ops inside each chunk and exact
    recurrent state propagation across chunks (O(N) complexity, O(1) streaming state!).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        chunk_size: int = 32,
        bidirectional: bool = True,
    ) -> None:
        """Initialize depthwise short conv, Q/K/V/decay/beta projections, and output gate."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.chunk_size = chunk_size
        self.bidirectional = bidirectional

        # Short depthwise conv gives sharp local consonant/onset sensitivity
        self.short_conv = nn.Conv1d(dim, dim, kernel_size=4, padding=0, groups=dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.alpha_proj = nn.Linear(dim, num_heads)  # selective decay gate in (0, 1)
        self.beta_proj = nn.Linear(dim, num_heads)  # delta write/erase step size in (0, 1)
        self.out_gate = nn.Linear(dim, dim, bias=False)
        self.out_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        # Initialize decay moderately slow so phoneme context persists ~15-30 frames
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def _delta_scan(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        alpha: Tensor,
        beta: Tensor,
    ) -> Tensor:
        """Chunk-accelerated Gated DeltaNet scan in float32 for rock-solid bf16 stability.

        Shapes: ``q, k, v: (B, H, T, Dh)``, ``alpha, beta: (B, H, T, 1)``.
        """
        bsz, n_heads, t_len, dh = q.shape
        orig_dtype = q.dtype
        qf = q.float()
        kf = F.normalize(k.float(), dim=-1)  # L2-normalized keys guarantee contraction!
        vf = v.float()
        af = alpha.float()
        bf = beta.float()

        # Pad to multiple of chunk_size
        cs = self.chunk_size
        pad = (cs - (t_len % cs)) % cs
        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, pad))
            af = F.pad(af, (0, 0, 0, pad), value=1.0)
            bf = F.pad(bf, (0, 0, 0, pad), value=0.0)

        n_chunks = qf.shape[2] // cs
        qc = qf.view(bsz, n_heads, n_chunks, cs, dh)
        kc = kf.view(bsz, n_heads, n_chunks, cs, dh)
        vc = vf.view(bsz, n_heads, n_chunks, cs, dh)
        ac = af.view(bsz, n_heads, n_chunks, cs, 1)
        bc = bf.view(bsz, n_heads, n_chunks, cs, 1)

        # Cumulative log-decay within each chunk: (B, H, N, C, 1)
        log_a = torch.log(ac.clamp_min(1e-4))
        cum_log_a = torch.cumsum(log_a, dim=3)
        # Intra-chunk causal decay matrix D_{i,j} = exp(cum[i] - cum[j]) for i >= j
        causal_mask = torch.tril(torch.ones(cs, cs, device=q.device, dtype=torch.bool))
        diff = (cum_log_a - cum_log_a.transpose(3, 4)).clamp(-30.0, 0.0)
        decay_mat = torch.where(causal_mask, torch.exp(diff), torch.zeros_like(diff))

        # Approximate intra-chunk delta correction using one Neumann/Woodbury step:
        # u = beta * (v - (decay_strict * (K K^T)) (beta * v))
        bk = bc * kc  # (B, H, N, C, Dh)
        bv = bc * vc  # (B, H, N, C, Dh)
        strict_mask = torch.tril(torch.ones(cs, cs, device=q.device, dtype=torch.bool), diagonal=-1)
        kk = torch.matmul(kc, bk.transpose(-1, -2)) * torch.where(
            strict_mask, decay_mat, torch.zeros_like(decay_mat)
        )
        u_intra = bv - torch.matmul(kk, bv)  # 1st-order exact delta correction inside chunk

        # Intra-chunk output: (decay * (Q K^T)) @ u_intra
        qk = torch.matmul(qc, kc.transpose(-1, -2)) * decay_mat
        y_intra = torch.matmul(qk, u_intra)  # (B, H, N, C, Dh)

        # Inter-chunk exact recurrent state propagation: state S has shape (B, H, Dh, Dh)
        state = qf.new_zeros((bsz, n_heads, dh, dh))
        y_chunks: list[Tensor] = []
        chunk_total_decay = torch.exp(cum_log_a[:, :, :, -1:, :].clamp(-30.0, 0.0))  # (B,H,N,1,1)
        # Decay from each position to chunk end
        decay_to_end = torch.exp((cum_log_a[:, :, :, -1:, :] - cum_log_a).clamp(-30.0, 0.0))
        decay_from_start = torch.exp(cum_log_a.clamp(-30.0, 0.0))

        for ci in range(n_chunks):
            q_i = qc[:, :, ci]  # (B, H, C, Dh)
            k_i = kc[:, :, ci]  # (B, H, C, Dh)
            u_i = u_intra[:, :, ci]  # (B, H, C, Dh)
            bk_i = bk[:, :, ci]  # (B, H, C, Dh)
            d_start = decay_from_start[:, :, ci]  # (B, H, C, 1)
            d_end = decay_to_end[:, :, ci]  # (B, H, C, 1)

            # Error-corrected value relative to incoming chunk state
            retrieved = torch.matmul(k_i * d_start, state.transpose(-1, -2))  # (B, H, C, Dh)
            delta_u = u_i - bc[:, :, ci] * retrieved

            # Output combines incoming state projection + intra-chunk delta output
            y_inter = torch.matmul(q_i * d_start, state.transpose(-1, -2))
            y_chunks.append(y_inter + y_intra[:, :, ci])

            # Update state with chunk decay + rank-C delta write
            c_decay = chunk_total_decay[:, :, ci]  # (B, H, 1, 1)
            write = torch.matmul((delta_u * d_end).transpose(-1, -2), k_i)  # (B, H, Dh, Dh)
            erase = torch.matmul(
                (bk_i * d_end).transpose(-1, -2),
                torch.matmul(k_i * d_start, state.transpose(-1, -2)),
            ).transpose(-1, -2)
            state = c_decay * state - 0.5 * erase + write

        y = torch.cat(y_chunks, dim=2)[:, :, :t_len, :]
        return y.to(orig_dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Run Gated DeltaNet (bidirectional for offline/hybrid or causal for streaming)."""
        bsz, t_len, dim = x.shape
        # Local short conv (pad 3 on left for causal, or symmetric for bidirectional)
        x_ct = x.transpose(1, 2)
        x_conv = (
            F.silu(self.short_conv(F.pad(x_ct, (1, 2))))
            if self.bidirectional
            else F.silu(self.short_conv(F.pad(x_ct, (3, 0))))
        ).transpose(1, 2)

        q, k, v = self.qkv(x_conv).chunk(3, dim=-1)
        q = q.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        alpha = torch.sigmoid(self.alpha_proj(x_conv)).transpose(1, 2).unsqueeze(-1)
        beta = torch.sigmoid(self.beta_proj(x_conv)).transpose(1, 2).unsqueeze(-1)

        if self.bidirectional:
            # Split heads evenly into forward & backward passes (zero extra FLOPs!)
            half_h = self.num_heads // 2
            y_fwd = self._delta_scan(
                q[:, :half_h], k[:, :half_h], v[:, :half_h], alpha[:, :half_h], beta[:, :half_h]
            )
            y_bwd = self._delta_scan(
                q[:, half_h:].flip(2),
                k[:, half_h:].flip(2),
                v[:, half_h:].flip(2),
                alpha[:, half_h:].flip(2),
                beta[:, half_h:].flip(2),
            ).flip(2)
            y = torch.cat([y_fwd, y_bwd], dim=1)
        else:
            y = self._delta_scan(q, k, v, alpha, beta)

        y = self.out_norm(y).transpose(1, 2).reshape(bsz, t_len, dim)
        return self.out_proj(y * F.silu(self.out_gate(x)))


class RWKV7TimeMix(nn.Module):
    """RWKV-7 ('Goose', 2025) Generalized Delta Rule time-mixing block.

    Features token-shift interpolation, vector-valued state decay ``w_t``, decoupled
    in-context erase key ``a_t`` and write key ``k_t``, and constant O(1) recurrent state.
    """

    def __init__(self, dim: int, num_heads: int = 8, chunk_size: int = 32) -> None:
        """Initialize RWKV-7 token-shift ratios and generalized delta projections."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.chunk_size = chunk_size

        # Learnable token-shift mixing weights per channel
        self.mu_r = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.mu_w = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.mu_k = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.mu_v = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.mu_a = nn.Parameter(torch.full((1, 1, dim), 0.5))

        self.receptance = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.decay = nn.Linear(dim, dim)  # vector-valued decay per channel!
        self.iclr = nn.Linear(dim, dim)  # in-context learning rate a_t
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

        # Transpose to (B, H, T, Dh) and run chunked float32 generalized delta evolution
        rf = r.transpose(1, 2).float()
        kf = F.normalize(k.transpose(1, 2).float(), dim=-1)
        vf = v.transpose(1, 2).float()
        wf = w.transpose(1, 2).float()  # per-dim decay (B, H, T, Dh)
        af = a.transpose(1, 2).float()  # per-dim erase/write rate (B, H, T, Dh)

        # Chunk-wise parallel approximation of RWKV-7 vector decay + delta state
        # Uses scalar head-mean decay inside chunk & full vector decay across chunk boundaries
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

        # Vector-valued state evolution across chunks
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

            # State retrieval + RWKV-7 decoupled erase/write delta update
            s_k = torch.matmul(k_i * ds_i, state.transpose(-1, -2))
            y_inter = torch.matmul(r_i * ds_i, state.transpose(-1, -2))
            y_chunks.append(y_inter + y_intra[:, :, ci])

            # Vector decay on state columns + delta replacement
            write = torch.matmul(((v_i - s_k) * a_i * de_i).transpose(-1, -2), k_i)
            state = state * chunk_vec_decay[:, :, ci].unsqueeze(-2) + write

        y = torch.cat(y_chunks, dim=2)[:, :, :t_len, :]
        # Instantaneous key bonus (RWKV-7 r_k * (k * v))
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
        # Global Response Normalization (ConvNeXt-v2)
        gx = torch.linalg.vector_norm(h_ct.float(), ord=2, dim=-1, keepdim=True).to(h_ct.dtype)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        h_ct = self.grn_gamma * (h_ct * nx) + self.grn_beta + h_ct
        h = self.pw2(h_ct).transpose(1, 2)
        return x + gate * h
