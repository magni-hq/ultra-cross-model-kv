"""vLLM v1 KV connector for GLM-5.3-Flash-style hybrid targets (KDA linear_attention + MLA/DSA indexed_attention).

Companion of kvx.kda_rows (KDA writer oracle) and kvx.glm_rows (MLA + DSA writer oracle).

Each target layer writes into its own registered cache role(s) without same-layer key collisions:
  ("kda")      KDA linear_attention: 2-tuple (conv_state, recurrent_state), one slot per request:
                 - conv_state: SD [slots, state_w, 3*local_C] (default) or DS [slots, 3*local_C, state_w],
                   where state_w = (kernel - 1) + num_spec; the (kernel - 1) pre-conv [q|k|v] tail is written
                   into indices [:kernel - 1] (matching vLLM causal_conv1d) and extra spec columns [kernel - 1:]
                   are zeroed.
                 - recurrent_state: [slots, local_H, D_v, D_k] (transposed from HF [H, D_k, D_v]).
                 - Across token chunks, BOTH conv (q/k/v tail) and S are carried via kda_rows.layer_state.
  ("mla")      MLA attention: paged [num_blocks, block_size, kv_lora_rank + qk_rope_head_dim], replicated across TP.
                 - Supports both RoPE MLA (qk_rope_head_dim > 0, interleaved pairs via glm_rows.layer_rows)
                   and NoPE MLA (qk_rope_head_dim == 0, as in Glm5Next / GLM-5.3-Flash).
  ("idx")      DSA indexer key cache (optional): paged [num_blocks, block_size, width], per-token (kpool=1) or
                 compressed kpool groups (kpool>1, carrying the unfinished group tail across chunks).
  ("idx_tail") DSA kpool unfinished tail ring/buffer (optional, when index_kpool > 1): [slots, kpool, 2*index_head_dim].

Requires vLLM's hybrid memory allocator (SupportsHMA) and enable_prefix_caching=False (one state slot per request).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch

from . import glm_rows as G
from . import kda_rows as K

_LAYER_RE = re.compile(r"layers\.(\d+)\.")

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorMetadata,
        KVConnectorRole,
        SupportsHMA,
    )
    from vllm.logger import init_logger

    logger = init_logger("vllm.kvx_kda_mla_connector")
    _HAS_VLLM = True
except ImportError:  # CPU-only unit-test environments without vLLM installed
    _HAS_VLLM = False
    logger = logging.getLogger("vllm.kvx_kda_mla_connector")

    class KVConnectorRole:  # type: ignore[no-redef]
        SCHEDULER = "scheduler"
        WORKER = "worker"

    class KVConnectorMetadata:  # type: ignore[no-redef]
        pass

    class SupportsHMA:  # type: ignore[no-redef]
        pass

    class KVConnectorBase_V1:  # type: ignore[no-redef]
        def __init__(self, vllm_config=None, role=None, kv_cache_config=None):
            self._vllm_config = vllm_config
            self._role = role
            self._kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
            self._connector_metadata = None

        def bind_connector_metadata(self, connector_metadata):
            self._connector_metadata = connector_metadata

        def _get_connector_metadata(self):
            return self._connector_metadata

        def clear_connector_metadata(self):
            self._connector_metadata = None


@dataclass
class _KdaMlaReq:
    token_ids: list[int]
    block_ids: tuple  # per KV cache group


@dataclass
class KdaMlaMeta(KVConnectorMetadata):
    requests: list[_KdaMlaReq] = field(default_factory=list)


# ---------------------------------------------------------------- low-level layout & cache writers


def classify_kv_cache_name(
    name: str,
    cache_obj: Any = None,
    spec_name: str | None = None,
) -> tuple[int, str] | None:
    """Map a vLLM kv_caches / kv_cache_groups layer name to (layer_idx, role).

    Roles: "kda", "mla", "idx", "idx_tail".
    Prevents collisions when an MLA+DSA layer registers self_attn, self_attn.indexer.k_cache,
    and self_attn.indexer.tail_cache under the same layer index.
    """
    m = _LAYER_RE.search(name)
    if not m:
        return None
    layer_idx = int(m.group(1))
    low = name.lower()
    sp = (spec_name or "").lower()
    if "tail_cache" in low or "circularbuffer" in sp:
        return layer_idx, "idx_tail"
    if "indexer" in low or "k_cache" in low:
        return layer_idx, "idx"
    if "mamba" in sp or "linear_attn" in low or (isinstance(cache_obj, (list, tuple)) and len(cache_obj) >= 2):
        return layer_idx, "kda"
    return layer_idx, "mla"


def slice_kda_for_rank(
    conv: torch.Tensor,
    S: torch.Tensor,
    num_heads: int,
    head_dim: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shard full-width KDA state (conv [3*H*D, Kw-1], S [H, D_k, D_v]) for TP rank tp_rank / tp_size.

    conv rows are concatenated [q | k | v], each of width H*D, so each section is sliced independently
    to preserve vLLM's per-rank [q_local | k_local | v_local] layout.
    """
    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"invalid TP rank/size: tp_rank={tp_rank}, tp_size={tp_size}")
    if num_heads % tp_size != 0:
        raise ValueError(f"KDA num_heads={num_heads} not divisible by tp_size={tp_size}")
    C = num_heads * head_dim
    if conv.ndim != 2 or conv.shape[0] != 3 * C:
        raise ValueError(f"conv must have shape [3*{C}, Kw-1], got {tuple(conv.shape)}")
    if S.ndim != 3 or S.shape[0] != num_heads or S.shape[1] != head_dim:
        raise ValueError(f"S must have shape [{num_heads}, {head_dim}, D_v], got {tuple(S.shape)}")
    if tp_size == 1:
        return conv, S
    local_h = num_heads // tp_size
    h0, h1 = tp_rank * local_h, (tp_rank + 1) * local_h
    c0, c1 = h0 * head_dim, h1 * head_dim
    q_s = conv[c0:c1]
    k_s = conv[C + c0 : C + c1]
    v_s = conv[2 * C + c0 : 2 * C + c1]
    return torch.cat([q_s, k_s, v_s], dim=0).contiguous(), S[h0:h1].contiguous()


@torch.no_grad()
def write_kda_state(
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    slot: int,
    conv: torch.Tensor,
    S: torch.Tensor,
    dim_first: bool = False,
) -> None:
    """Write one request's KDA (conv, S) state into vLLM's Mamba-style slot caches.

    conv: [3*local_C, Kw-1] pre-conv [q|k|v] tail from kda_rows.layer_state (already TP-sliced).
    S:    [local_H, D_k, D_v] HF layout; transposed to vLLM/FLA [local_H, D_v, D_k] on write.
    dim_first=False (SD, vLLM default): conv_cache is [num_slots, state_w, 3*local_C].
    dim_first=True  (DS):               conv_cache is [num_slots, 3*local_C, state_w].
    When state_w > Kw-1 (num_spec > 0), conv is written into [:Kw-1] (vLLM causal_conv1d convention)
    and [Kw-1:] is zeroed.
    """
    if slot < 0 or slot >= conv_cache.shape[0] or slot >= ssm_cache.shape[0]:
        raise ValueError(
            f"slot {slot} out of bounds for conv_cache ({conv_cache.shape[0]}) / ssm_cache ({ssm_cache.shape[0]})"
        )
    if conv.ndim != 2:
        raise ValueError(f"conv must be 2D [3*C, Kw-1], got {tuple(conv.shape)}")
    if S.ndim != 3:
        raise ValueError(f"S must be 3D [H, D_k, D_v], got {tuple(S.shape)}")
    ch, kw1 = conv.shape
    if dim_first:
        if conv_cache.ndim != 3 or conv_cache.shape[1] != ch or conv_cache.shape[2] < kw1:
            raise ValueError(
                f"DS conv_cache shape {tuple(conv_cache.shape)} incompatible with conv {tuple(conv.shape)}"
            )
        state_w = conv_cache.shape[2]
        conv_cache[slot, :, :kw1].copy_(conv.to(device=conv_cache.device, dtype=conv_cache.dtype))
        if state_w > kw1:
            conv_cache[slot, :, kw1:].zero_()
    else:
        if conv_cache.ndim != 3 or conv_cache.shape[2] != ch or conv_cache.shape[1] < kw1:
            raise ValueError(
                f"SD conv_cache shape {tuple(conv_cache.shape)} incompatible with conv {tuple(conv.shape)}"
            )
        state_w = conv_cache.shape[1]
        conv_cache[slot, :kw1, :].copy_(conv.T.to(device=conv_cache.device, dtype=conv_cache.dtype))
        if state_w > kw1:
            conv_cache[slot, kw1:, :].zero_()

    # HF layout [H, D_k, D_v] -> vLLM / FLA fused_recurrent_kda layout [H, D_v, D_k]
    s_vllm = S.transpose(-1, -2).contiguous()
    if tuple(ssm_cache[slot].shape) != tuple(s_vllm.shape):
        raise ValueError(
            f"ssm_cache slot shape {tuple(ssm_cache[slot].shape)} != transposed S shape {tuple(s_vllm.shape)}"
        )
    ssm_cache[slot].copy_(s_vllm.to(device=ssm_cache.device, dtype=ssm_cache.dtype))


@torch.no_grad()
def mla_rows_from_taps(
    attn: Any,
    ckv: torch.Tensor,
    ik: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    layout: str = "pairs",
    ig: torch.Tensor | None = None,
    kpool_carry: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute MLA (+ optional DSA indexer) cache rows for one chunk from pre-norm/pre-RoPE taps.

    Supports both:
      - RoPE MLA + per-token DSA (qk_rope_head_dim > 0, e.g. GlmMoeDsa): delegates to glm_rows.layer_rows.
      - NoPE MLA + kpool DSA (qk_rope_head_dim == 0, e.g. Glm5Next / GLM-5.3-Flash): applies kv_a_layernorm
        to the latent and compresses complete index_kpool groups using (gates + index_kpool_compress_ape).softmax,
        carrying the unfinished tail [rem, 2*Di] across chunks.
    """
    R = int(attn.kv_lora_rank)
    r = int(getattr(attn, "qk_rope_head_dim", 0))
    if r > 0:
        if cos is None or sin is None:
            raise ValueError(f"MLA layer with qk_rope_head_dim={r} requires cos/sin")
        out = G.layer_rows(attn, ckv, ik, cos, sin, layout=layout)
        out["kpool_tail"] = None
        return out

    # NoPE MLA (Glm5Next / GLM-5.3-Flash)
    if ckv.shape[-1] < R:
        raise ValueError(f"ckv width {ckv.shape[-1]} < kv_lora_rank {R}")
    mla = attn.kv_a_layernorm(ckv[..., :R].to(attn.kv_a_layernorm.weight.dtype))
    idx_rows = None
    next_tail = kpool_carry
    ix = getattr(attn, "indexer", None)
    if ik is not None and ix is not None:
        kpool = int(getattr(ix, "index_kpool", 1))
        if kpool > 1:
            if ig is None:
                raise ValueError(
                    f"indexer with index_kpool={kpool} requires gate tap 'ig' [T, index_head_dim]"
                )
            di = int(ix.head_dim)
            if ik.shape[-1] != di or ig.shape[-1] != di or ik.shape[0] != ig.shape[0]:
                raise ValueError(
                    f"kpool taps mismatch: ik={tuple(ik.shape)}, ig={tuple(ig.shape)}, head_dim={di}"
                )
            states = torch.cat([ik.float(), ig.float()], dim=-1)  # [T, 2*Di]
            if kpool_carry is not None and kpool_carry.numel() > 0:
                states = torch.cat([kpool_carry.float(), states], dim=0)
            n_tot = states.shape[0]
            n_full = n_tot // kpool
            rem = n_tot % kpool
            if n_full > 0:
                full = states[: n_full * kpool].view(n_full, kpool, 2 * di)
                keys, gates = full[..., :di], full[..., di:]
                ape = ix.index_kpool_compress_ape.float().to(gates.device)  # [kpool, Di]
                weights = (gates + ape.unsqueeze(0)).softmax(dim=1)
                idx_rows = (weights * keys).sum(dim=1)  # [n_full, Di]
            else:
                idx_rows = states.new_empty((0, di))
            next_tail = states[n_full * kpool :].contiguous()  # [rem, 2*Di]
        else:
            idx_rows = ik
    return {"mla": mla, "idx": idx_rows, "kpool_tail": next_tail}


def _scatter_paged(
    cache: torch.Tensor,
    block_ids: Iterable[int],
    pos_start: int,
    rows: torch.Tensor,
    block_size: int,
    label: str,
) -> None:
    if rows.ndim != 2:
        raise ValueError(f"{label}: rows must be 2D [T, W], got {tuple(rows.shape)}")
    T, W = rows.shape
    if T == 0:
        return
    if cache.ndim != 3:
        raise ValueError(f"{label}: cache must be 3D [num_blocks, block_size, W], got {tuple(cache.shape)}")
    num_blocks, bs_cache, w_cache = cache.shape
    if block_size <= 0 or bs_cache != block_size:
        raise ValueError(f"{label}: block_size mismatch ({block_size} vs cache {bs_cache})")
    if w_cache != W:
        raise ValueError(f"{label}: width mismatch ({W} vs cache {w_cache})")
    if pos_start < 0:
        raise ValueError(f"{label}: pos_start must be >= 0, got {pos_start}")
    blocks = list(block_ids)
    last_block_idx = (pos_start + T - 1) // block_size
    if last_block_idx >= len(blocks):
        raise ValueError(
            f"{label}: need block index {last_block_idx} (pos {pos_start}..{pos_start + T - 1}, bs={block_size}), "
            f"got only {len(blocks)} blocks"
        )
    used_blocks = blocks[pos_start // block_size : last_block_idx + 1]
    for b in used_blocks:
        if b < 0 or b >= num_blocks:
            raise ValueError(f"{label}: block id {b} out of range [0, {num_blocks})")
    pos = torch.arange(pos_start, pos_start + T, dtype=torch.long)
    blk_t = torch.tensor(blocks, dtype=torch.long)
    bi = blk_t[pos // block_size].to(cache.device)
    off = (pos % block_size).to(cache.device)
    cache[bi, off] = rows.to(device=cache.device, dtype=cache.dtype)


@torch.no_grad()
def write_mla_rows(
    mla_cache: torch.Tensor,
    block_ids: Iterable[int],
    pos_start: int,
    mla_rows: torch.Tensor,
    block_size: int,
    quantizer: Callable[..., None] | None = None,
) -> None:
    """Scatter [T, kv_lora_rank + qk_rope_head_dim] MLA rows into a paged cache [num_blocks, block_size, W].

    Fails closed on opaque uint8 (e.g. fp8_ds_mla 656B/tok) caches unless an explicit quantizer callback is provided.
    """
    if mla_cache.dtype == torch.uint8:
        if quantizer is None:
            raise ValueError(
                "MLA cache has uint8/opaque FP8 layout; supply an explicit mla_quantizer callback "
                "(fail closed rather than corrupting packed FP8 scales)"
            )
        quantizer(mla_cache, block_ids, pos_start, mla_rows, block_size)
        return
    _scatter_paged(mla_cache, block_ids, pos_start, mla_rows, block_size, label="mla")


@torch.no_grad()
def write_indexer_rows(
    idx_cache: torch.Tensor,
    block_ids: Iterable[int],
    pos_start: int,
    idx_rows: torch.Tensor,
    block_size: int,
    tokens_per_state: int = 1,
    quantizer: Callable[..., None] | None = None,
) -> None:
    """Scatter DSA indexer keys [N, Di] into a paged indexer cache.

    pos_start is in indexer-entry units (token index when tokens_per_state==1, pool group index when > 1).
    Fails closed on uint8 (FP8+scale packed) caches unless quantizer is provided or vLLM's
    indexer_k_quant_and_cache op is available for tokens_per_state==1.
    """
    if idx_rows.shape[0] == 0:
        return
    if idx_cache.dtype == torch.uint8:
        if quantizer is not None:
            quantizer(idx_cache, block_ids, pos_start, idx_rows, block_size, tokens_per_state)
            return
        if tokens_per_state == 1 and _HAS_VLLM:
            try:
                from vllm import _custom_ops as ops

                blocks = list(block_ids)
                pos = torch.arange(pos_start, pos_start + idx_rows.shape[0], dtype=torch.long)
                slot_mapping = (
                    torch.tensor(blocks, dtype=torch.long)[pos // block_size] * block_size + (pos % block_size)
                ).to(device=idx_cache.device, dtype=torch.int64)
                ops.indexer_k_quant_and_cache(
                    idx_rows.to(idx_cache.device), idx_cache, slot_mapping, 128, "fp8"
                )
                return
            except Exception as exc:  # pragma: no cover - GPU custom op path
                raise ValueError(f"uint8 indexer cache write via vLLM custom op failed: {exc}") from exc
        raise ValueError(
            f"indexer cache has uint8/FP8 layout (tokens_per_state={tokens_per_state}); "
            "supply an explicit idx_quantizer callback"
        )
    _scatter_paged(idx_cache, block_ids, pos_start, idx_rows, block_size, label="idx")


@torch.no_grad()
def write_indexer_tail(
    tail_cache: torch.Tensor,
    slot: int,
    tail_states: torch.Tensor | None,
) -> None:
    """Write unfinished kpool tail [rem, 2*Di] into per-request tail_cache[slot] ([slots, cap, 2*Di])."""
    if tail_cache.ndim != 3:
        raise ValueError(f"tail_cache must be 3D [num_slots, cap, 2*Di], got {tuple(tail_cache.shape)}")
    if slot < 0 or slot >= tail_cache.shape[0]:
        raise ValueError(f"tail slot {slot} out of bounds for tail_cache ({tail_cache.shape[0]})")
    cap, width = tail_cache.shape[1], tail_cache.shape[2]
    if tail_states is None or tail_states.numel() == 0:
        tail_cache[slot].zero_()
        return
    if tail_states.ndim != 2 or tail_states.shape[1] != width:
        raise ValueError(f"tail_states must have shape [rem, {width}], got {tuple(tail_states.shape)}")
    rem = tail_states.shape[0]
    if rem > cap:
        raise ValueError(f"tail_states length {rem} exceeds tail_cache capacity {cap}")
    tail_cache[slot, :rem].copy_(tail_states.to(device=tail_cache.device, dtype=tail_cache.dtype))
    if rem < cap:
        tail_cache[slot, rem:].zero_()


# ---------------------------------------------------------------- chunked KDA+MLA request writer


@torch.no_grad()
def write_kda_mla_chunks(
    target_layers: dict[int, Any],
    layer_kinds: dict[int, str],
    kv_caches: dict[tuple[int, str], Any],
    groups: list[tuple[str, int, int, list[int]]],
    layer_group: dict[tuple[int, str], int],
    block_ids_by_group: tuple | list,
    chunk_iter: Iterable[tuple[int, dict[int, dict[str, torch.Tensor]]]],
    *,
    rotary_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    dim_first: bool = False,
    rope_layout: str = "pairs",
    mla_quantizer: Callable[..., None] | None = None,
    idx_quantizer: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Stream per-chunk target taps and populate all KDA, MLA, DSA indexer, and tail caches for one request.

    - KDA layers ("kda"): carries BOTH `conv` ([3*H*D, Kw-1] q/k/v tail) and `S` ([H, D, D] fp32) across
      chunks via `kda_rows.layer_state`, then TP-slices and writes into `(l, "kda")` after the final chunk.
    - MLA/DSA layers ("mla"): computes rows per chunk at exact absolute positions `[c0, c1)`, scatters MLA rows
      into paged `(l, "mla")`, scatters indexer keys into paged `(l, "idx")` (with kpool tail carried across
      chunks when `index_kpool > 1`), and writes any final unfinished kpool tail into `(l, "idx_tail")`.
    """
    kda_carry: dict[int, dict[str, torch.Tensor]] = {}
    kpool_tail: dict[int, torch.Tensor | None] = {}
    idx_written: dict[int, int] = {}
    chunks_seen = 0
    total_tokens = 0

    for c0, taps_by_layer in chunk_iter:
        # Infer chunk token length T from the first present layer tap
        chunk_T = None
        for l, kind in layer_kinds.items():
            if l not in taps_by_layer:
                continue
            d = taps_by_layer[l]
            if kind == "kda":
                chunk_T = int(d["k"].shape[0])
            else:
                chunk_T = int(d["ckv"].shape[0])
            break
        if chunk_T is None or chunk_T == 0:
            continue
        chunks_seen += 1
        total_tokens += chunk_T

        cos = sin = None
        needs_rope = any(
            kind == "mla" and int(getattr(target_layers[l], "qk_rope_head_dim", 0)) > 0
            for l, kind in layer_kinds.items()
        )
        if needs_rope:
            if rotary_fn is None:
                raise ValueError("target has RoPE MLA layer(s) (qk_rope_head_dim > 0) but rotary_fn is None")
            pos = torch.arange(c0, c0 + chunk_T, dtype=torch.long)
            cos, sin = rotary_fn(pos)

        for l in sorted(layer_kinds):
            kind = layer_kinds[l]
            if l not in taps_by_layer:
                raise ValueError(f"missing taps for target layer {l} ({kind}) at chunk offset {c0}")
            attn = target_layers[l]
            d = taps_by_layer[l]
            if kind == "kda":
                prev = kda_carry.get(l)
                kda_carry[l] = K.layer_state(
                    attn,
                    d,
                    conv=None if prev is None else prev["conv"],
                    S=None if prev is None else prev["S"],
                )
            elif kind == "mla":
                res = mla_rows_from_taps(
                    attn,
                    d["ckv"],
                    ik=d.get("ik"),
                    cos=cos,
                    sin=sin,
                    layout=rope_layout,
                    ig=d.get("ig"),
                    kpool_carry=kpool_tail.get(l),
                )
                kpool_tail[l] = res["kpool_tail"]

                mla_cache = kv_caches.get((l, "mla"))
                if mla_cache is None:
                    raise RuntimeError(f"kvx kda+mla: target layer {l} has no registered 'mla' cache")
                g_mla = layer_group[(l, "mla")]
                _, bs_mla, _, _ = groups[g_mla]
                write_mla_rows(
                    mla_cache[0] if isinstance(mla_cache, (list, tuple)) else mla_cache,
                    block_ids_by_group[g_mla],
                    c0,
                    res["mla"],
                    bs_mla,
                    quantizer=mla_quantizer,
                )

                idx_cache = kv_caches.get((l, "idx"))
                if idx_cache is not None:
                    if res["idx"] is None:
                        raise ValueError(
                            f"target layer {l} has a registered indexer cache but no 'ik' tap was supplied"
                        )
                    g_idx = layer_group[(l, "idx")]
                    _, bs_idx, tps_idx, _ = groups[g_idx]
                    g0 = idx_written.get(l, 0)
                    write_indexer_rows(
                        idx_cache[0] if isinstance(idx_cache, (list, tuple)) else idx_cache,
                        block_ids_by_group[g_idx],
                        g0,
                        res["idx"],
                        bs_idx,
                        tokens_per_state=tps_idx,
                        quantizer=idx_quantizer,
                    )
                    idx_written[l] = g0 + int(res["idx"].shape[0])
            else:
                raise ValueError(f"unknown target layer kind {kind!r} for layer {l}")

    # Finalize per-request stateful caches (KDA conv+S, and any DSA kpool tail buffers)
    for l, st in kda_carry.items():
        attn = target_layers[l]
        conv_r, s_r = slice_kda_for_rank(
            st["conv"], st["S"], int(attn.num_heads), int(attn.head_dim), tp_rank, tp_size
        )
        cache = kv_caches.get((l, "kda"))
        if not (isinstance(cache, (list, tuple)) and len(cache) >= 2):
            raise RuntimeError(f"kvx kda+mla: target layer {l} missing 2-tensor KDA cache (conv, ssm)")
        g_kda = layer_group[(l, "kda")]
        slot = int(block_ids_by_group[g_kda][0])
        write_kda_state(cache[0], cache[1], slot, conv_r, s_r, dim_first=dim_first)

    for l, tail in kpool_tail.items():
        tail_cache = kv_caches.get((l, "idx_tail"))
        if tail_cache is not None:
            g_tail = layer_group[(l, "idx_tail")]
            slot = int(block_ids_by_group[g_tail][0])
            tc = tail_cache[0] if isinstance(tail_cache, (list, tuple)) else tail_cache
            write_indexer_tail(tc, slot, tail)

    return {"chunks": chunks_seen, "tokens": total_tokens, "kda_layers": len(kda_carry)}


# ---------------------------------------------------------------- vLLM V1 connector


def _lcp(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


class KdaMlaCrossModelConnector(KVConnectorBase_V1, SupportsHMA):
    """vLLM V1 cross-model KV connector for KDA + MLA(+DSA) hybrid targets (GLM-5.3-Flash family)."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        cfg = self._kv_transfer_config
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.tail = int(cfg.get_from_extra_config("tail", 256))
        self.align = int(cfg.get_from_extra_config("align", 1))
        self.tail_frac = float(cfg.get_from_extra_config("tail_frac", 0.25))
        self.min_len = int(cfg.get_from_extra_config("min_len", 512))
        self.chunk_size = int(cfg.get_from_extra_config("chunk_size", 4096))
        self.dim_first = bool(int(cfg.get_from_extra_config("dim_first", 0)))
        self.rope_layout = str(cfg.get_from_extra_config("rope_layout", "pairs"))
        self.map_once = bool(int(cfg.get_from_extra_config("map_once", 0)))
        self.src_name = cfg.get_from_extra_config("src", None)
        self.maps_path = cfg.get_from_extra_config("maps", None)
        self.tgt_name = vllm_config.model_config.model

        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError(
                "kvx kda+mla connector: start vLLM with enable_prefix_caching=False "
                "(one KDA / kpool-tail state slot per request)"
            )

        self.kv_cache_config = kv_cache_config
        self.groups: list[tuple[str, int, int, list[int]]] = []  # (role, block_size, tokens_per_state, layers)
        self.layer_group: dict[tuple[int, str], int] = {}
        self._group_spec_names: dict[str, str] = {}
        if kv_cache_config is not None:
            for gi, g in enumerate(kv_cache_config.kv_cache_groups):
                spec = g.kv_cache_spec
                sname = type(spec).__name__
                bs = int(getattr(spec, "block_size", 1))
                tps = int(getattr(spec, "tokens_per_state", 1) or 1)
                role_g = None
                layers_g: list[int] = []
                for lname in g.layer_names:
                    self._group_spec_names[lname] = sname
                    parsed = classify_kv_cache_name(lname, spec_name=sname)
                    if parsed is not None:
                        li, r_name = parsed
                        role_g = r_name if role_g is None else role_g
                        layers_g.append(li)
                        self.layer_group[(li, r_name)] = gi
                self.groups.append((role_g or "mla", bs, tps, layers_g))

        self._prefixes: dict[int, dict[int, int]] = {}
        self._mstats = dict(first_n=0, first_prompt=0, first_mapped=0, later_n=0, later_prompt=0, later_mapped=0)
        self._recent: list[tuple[int, ...]] = []
        self._need_load: dict[str, Any] = {}
        self._m_req: dict[str, int] = {}
        self._kv: dict[tuple[int, str], Any] = {}
        self.tp_rank = 0
        self.tp_size = 1
        self.target_layers: dict[int, Any] = {}
        self.layer_kinds: dict[int, str] = {}
        self.rotary_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None
        self.tap_stream_fn: Callable[[list[int], int], Iterable[tuple[int, dict[int, dict[str, torch.Tensor]]]]] | None = None
        self.mla_quantizer: Callable[..., None] | None = None
        self.idx_quantizer: Callable[..., None] | None = None
        self.stats = dict(requests=0, mapped_tokens=0, chunks=0)

    # ---------------- scheduler side

    def _n_mapped(self, n: int, tail: int | None = None) -> int:
        if n < self.min_len:
            return 0
        t = self.tail if tail is None else max(1, int(tail))
        t = max(1, min(t, int(self.tail_frac * n)))
        a = max(1, self.align)
        return max(0, ((n - t) // a) * a)

    @staticmethod
    def _req_tail(request) -> int | None:
        p = getattr(request, "kv_transfer_params", None) or {}
        return p.get("kvx_tail") if isinstance(p, dict) else None

    def _map_once(self, ids: list[int], tail: int | None) -> int:
        n = len(ids)
        for Klen in sorted(self._prefixes, reverse=True):
            if Klen <= n:
                L = self._prefixes[Klen].get(hash(tuple(ids[:Klen])))
                if L is not None:
                    self._mstats["later_n"] += 1
                    self._mstats["later_prompt"] += n
                    self._mstats["later_mapped"] += L
                    return L
        m = self._n_mapped(n, tail)
        self._recent = (self._recent + [tuple(ids)])[-32:]
        if m > 0:
            Klen = n - min(16, n - m)
            self._prefixes.setdefault(Klen, {})[hash(tuple(ids[:Klen]))] = m
            if sum(len(v) for v in self._prefixes.values()) > 4096:
                self._prefixes.pop(min(self._prefixes))
        self._mstats["first_n"] += 1
        self._mstats["first_prompt"] += n
        self._mstats["first_mapped"] += m
        return m

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int):
        if request.request_id in self._m_req:
            m = self._m_req[request.request_id]
        elif self.map_once:
            m = self._map_once(list(request.prompt_token_ids or []), self._req_tail(request))
        else:
            m = self._n_mapped(len(request.prompt_token_ids or []), self._req_tail(request))
        self._m_req[request.request_id] = m
        return max(0, m - num_computed_tokens), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int):
        if num_external_tokens > 0:
            self._need_load[request.request_id] = request

    def build_connector_meta(self, scheduler_output):
        meta = KdaMlaMeta()
        for nr in scheduler_output.scheduled_new_reqs:
            if nr.req_id not in self._need_load:
                continue
            ids = list(nr.prompt_token_ids or [])
            m = self._m_req.pop(nr.req_id, None)
            m = self._n_mapped(len(ids)) if m is None else m
            meta.requests.append(_KdaMlaReq(token_ids=ids[:m], block_ids=tuple(nr.block_ids)))
        self._need_load.clear()
        return meta

    def request_finished(self, request, block_ids):
        self._m_req.pop(request.request_id, None)
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        self._m_req.pop(request.request_id, None)
        return False, None

    # ---------------- worker side

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        self._kv = {}
        for name, cache_obj in kv_caches.items():
            sname = self._group_spec_names.get(name)
            parsed = classify_kv_cache_name(name, cache_obj=cache_obj, spec_name=sname)
            if parsed is None:
                continue
            if parsed in self._kv:
                raise ValueError(f"kvx kda+mla: duplicate cache registration for {parsed} (name={name!r})")
            self._kv[parsed] = cache_obj

    @torch.no_grad()
    def start_load_kv(self, forward_context, **kwargs) -> None:
        meta = self._get_connector_metadata()
        if not meta or not meta.requests:
            return
        if self.tap_stream_fn is None:
            raise RuntimeError(
                "kvx kda+mla connector: tap_stream_fn is not configured on worker "
                "(attach a source->target tap streamer before start_load_kv)"
            )
        for req in meta.requests:
            if not req.token_ids:
                continue
            res = write_kda_mla_chunks(
                self.target_layers,
                self.layer_kinds,
                self._kv,
                self.groups,
                self.layer_group,
                req.block_ids,
                self.tap_stream_fn(req.token_ids, self.chunk_size),
                rotary_fn=self.rotary_fn,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
                dim_first=self.dim_first,
                rope_layout=self.rope_layout,
                mla_quantizer=self.mla_quantizer,
                idx_quantizer=self.idx_quantizer,
            )
            self.stats["requests"] += 1
            self.stats["mapped_tokens"] += res["tokens"]
            self.stats["chunks"] += res["chunks"]

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        return

    def wait_for_save(self):
        return
