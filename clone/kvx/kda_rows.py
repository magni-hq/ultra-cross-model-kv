"""Per-request KDA cache for a GLM-5.3-Flash-style target (Kimi Delta Attention layers) from per-token tap outputs:
the writer oracle for a serving connector. Companion of kvx.glm_rows (the MLA + DSA layers of the same target).

A KDA layer caches no per-token rows. It caches two states per request:
  conv: last (kernel - 1) pre-conv [q | k | v] projections        [3 * H * D, kernel - 1]
  S:    recurrent state, fp32                                     [H, D_k, D_v]   (HF layout; vLLM/FLA keep [H, D_v, D_k])
Taps per layer (what a kvx map must predict, all pre-activation module outputs):
  k, v: k_proj / v_proj outputs  [T, H * D]   (every token: they drive S)
  b:    b_proj output            [T, H]       (beta = sigmoid(b))
  f_a:  forget_gate.f_a_proj out [T, D]       (gate = lb * sigmoid(exp(A_log) * (f_b_proj(f_a) + dt_bias)))
  q:    q_proj output            [>= kernel - 1 last tokens, H * D]   (only the conv state reads q; S never does)
Recurrence (delta rule, per-key decay; matches HF recurrent_kimi_delta_attention and FLA fused_recurrent):
  k' = l2norm(silu(conv(k))), v' = silu(conv(v))
  S *= exp(gate_t)[:, :, None];  S += k' (beta (v' - S^T k'))^T
"""
import torch
import torch.nn.functional as F


def _conv_silu(x, prev, weight):
    """x [T, C] pre-conv, prev [K-1, C] earlier pre-conv tokens, weight [C, K]. Returns silu(causal depthwise conv)."""
    full = torch.cat([prev, x], 0).T.unsqueeze(0)  # [1, C, K-1+T]
    out = F.conv1d(full, weight.unsqueeze(1), groups=weight.shape[0])  # [1, C, T]
    return F.silu(out[0].T)


def _l2n(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def gate(attn, f_a):
    """Per-key log-decay [T, H, D] from the f_a tap (lower-bounded form only, as GLM-5.3-Flash ships)."""
    fg = attn.forget_gate
    lb = fg.safe_gate_lower_bound
    if lb is None:
        raise NotImplementedError("softplus forget gate: not GLM-5.3-Flash; add it with its own oracle test")
    g = (fg.f_b_proj(f_a.to(fg.f_b_proj.weight.dtype)).float() + fg.dt_bias.float()).view(f_a.shape[0], fg.num_heads, -1)
    return lb * torch.sigmoid(torch.exp(fg.A_log.float()).view(1, -1, 1) * g)


@torch.no_grad()
def layer_state(attn, taps, conv=None, S=None):
    """Extend one request's KDA cache by T tokens. attn: the target's KDA module (weights only are read).
    taps: k, v [T, H*D], b [T, H], f_a [T, D], q [>= K-1 last tokens (or T if T < K-1), H*D].
    conv/S: the cache before these tokens (None = empty prompt start). Returns {"conv": [3HD, K-1], "S": [H, D, D] fp32}.
    """
    H, D, Kw = attn.num_heads, attn.head_dim, attn.conv_kernel_size
    C = H * D
    k, v = taps["k"].float(), taps["v"].float()
    T = k.shape[0]
    w = attn.conv1d.weight.float().squeeze(1)  # [3C, K]  rows: q | k | v
    prev = torch.zeros(Kw - 1, 3 * C) if conv is None else conv.float().T  # [K-1, 3C]
    k2 = _l2n(_conv_silu(k, prev[:, C:2 * C], w[C:2 * C]).view(T, H, D))
    v2 = _conv_silu(v, prev[:, 2 * C:], w[2 * C:]).view(T, H, D)
    beta = torch.sigmoid(taps["b"].float())  # [T, H]
    g = gate(attn, taps["f_a"])  # [T, H, D]
    S = torch.zeros(H, D, D) if S is None else S.float().clone()
    for t in range(T):
        S = S * g[t].exp()[:, :, None]
        delta = (v2[t] - (S * k2[t][:, :, None]).sum(1)) * beta[t][:, None]
        S = S + k2[t][:, :, None] * delta[:, None, :]
    q = taps["q"].float()
    need = min(Kw - 1, T)
    if q.shape[0] < need:
        raise ValueError(f"q tap needs the last {need} tokens, got {q.shape[0]}")
    new_rows = torch.cat([q[-need:], k[-need:], v[-need:]], 1)  # [need, 3C]
    tail = torch.cat([prev, new_rows], 0)[-(Kw - 1):]
    return {"conv": tail.T.contiguous(), "S": S}
