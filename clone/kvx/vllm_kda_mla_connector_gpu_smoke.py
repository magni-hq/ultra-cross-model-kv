#!/usr/bin/env python3
"""GPU smoke test for kvx.vllm_kda_mla_connector against real pinned vLLM V1 + CUDA kernels.

Verifies the two properties CPU unit tests stub out:
  1. Real vLLM V1 KVConnectorFactory / KVConnectorBase_V1 / SupportsHMA compatibility and
     scheduler -> worker lifecycle (incl. fail-closed enable_prefix_caching=True guard).
  2. Connector-written CUDA KDA (conv_state, recurrent_state) buffers feed directly into real
     vLLM causal_conv1d_fn / causal_conv1d_update + chunk_kda / fused_recurrent_kda (SD & DS
     with num_spec=2, multi-token + 3-token + 1-token continuations, and TP=2 sharding)
     within fp32 rel_err <= 2e-3, plus CUDA paged MLA + DSA kpool + tail_cache exactness.

Usage (inside pinned vLLM GPU image, PYTHONPATH=clone):
  PYTHONPATH=clone python3 clone/kvx/vllm_kda_mla_connector_gpu_smoke.py --out DONE.json
  PYTHONPATH=clone python3 clone/kvx/vllm_kda_mla_connector_gpu_smoke.py --expected-vllm-version 0.34.0 --out DONE.json
  PYTHONPATH=clone python3 clone/kvx/vllm_kda_mla_connector_gpu_smoke.py DONE.json

Consumer DONE gate (strictly requires mode=="gpu_vllm", PASS, CUDA+real vLLM, and exact pinned vllm_version):
  PYTHONPATH=clone python3 clone/kvx/vllm_kda_mla_connector_gpu_smoke.py --verify-done DONE.json

Fails closed (exit 1, status="FAIL") if CUDA, real vLLM, or the pinned vllm_version is unavailable/mismatched
unless --allow-cpu-stub is explicitly passed (reserved for CPU unit tests of the smoke harness itself).
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvx import kda_rows as K
from kvx import vllm_kda_mla_connector as C

PINNED_VLLM_VERSION = "0.34.0"
TOL_FP32 = 2e-3
TOL_MLA_ABS = 1e-5
KDA_OPS_CANDIDATES = (
    "vllm.model_executor.layers.fla.ops.kda",
    "vllm.third_party.flash_linear_attention.ops.kda",
    "vllm.models.glm5next.nvidia.ops.third_party.kda",
)


# ---------------------------------------------------------------- lightweight synthetic target modules


class _ForgetGate(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, rank: int, lb: float = -5.0):
        super().__init__()
        self.num_heads = num_heads
        self.safe_gate_lower_bound = lb
        self.f_b_proj = nn.Linear(rank, num_heads * head_dim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(num_heads * head_dim))


class _KdaLayer(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, conv_kernel_size: int = 4, rank: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.conv_kernel_size = conv_kernel_size
        self.conv1d = nn.Conv1d(
            3 * num_heads * head_dim,
            3 * num_heads * head_dim,
            kernel_size=conv_kernel_size,
            groups=3 * num_heads * head_dim,
            bias=False,
        )
        self.forget_gate = _ForgetGate(num_heads, head_dim, rank)


class _RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class _KpoolIndexer(nn.Module):
    def __init__(self, head_dim: int, kpool: int = 4):
        super().__init__()
        self.head_dim = head_dim
        self.index_kpool = kpool
        self.qk_rope_head_dim = 0
        self.index_kpool_compress_ape = nn.Parameter(torch.zeros(kpool, head_dim))


class _MlaLayer(nn.Module):
    def __init__(self, kv_lora_rank: int = 64, index_head_dim: int = 32, kpool: int = 4):
        super().__init__()
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = 0
        self.kv_a_layernorm = _RmsNorm(kv_lora_rank)
        self.indexer = _KpoolIndexer(index_head_dim, kpool=kpool)


# ---------------------------------------------------------------- exact reference helpers (matching kda_rows)


def _l2n(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float().cpu(), b.detach().float().cpu()
    denom = max(float(bf.abs().max().item()), 1e-12)
    return float((af - bf).abs().max().item() / denom)


def _ref_kda_full(attn: _KdaLayer, taps: dict[str, torch.Tensor]):
    """Exact fp32 reference returning (conv_out [T, 3C], o [T, H, D], S [H, D, D], conv_tail [3C, Kw-1])."""
    H, D, Kw = attn.num_heads, attn.head_dim, attn.conv_kernel_size
    C_dim = H * D
    T = taps["k"].shape[0]
    w = attn.conv1d.weight.detach().float().squeeze(1)  # [3C, Kw]
    x = torch.cat([taps["q"].float(), taps["k"].float(), taps["v"].float()], dim=-1)  # [T, 3C]
    pad = torch.zeros(Kw - 1, 3 * C_dim, dtype=torch.float32)
    full = torch.cat([pad, x], dim=0).T.unsqueeze(0)  # [1, 3C, Kw-1+T]
    conv_out = F.silu(F.conv1d(full, w.unsqueeze(1), groups=3 * C_dim)[0].T)  # [T, 3C]

    q2 = _l2n(conv_out[:, :C_dim].view(T, H, D))
    k2 = _l2n(conv_out[:, C_dim : 2 * C_dim].view(T, H, D))
    v2 = conv_out[:, 2 * C_dim :].view(T, H, D)
    beta = torch.sigmoid(taps["b"].float())
    g = K.gate(attn, taps["f_a"])  # [T, H, D]
    scale = D ** -0.5

    S = torch.zeros(H, D, D, dtype=torch.float32)
    outs = []
    for t in range(T):
        S = S * g[t].exp()[:, :, None]
        delta = (v2[t] - (S * k2[t][:, :, None]).sum(1)) * beta[t][:, None]
        S = S + k2[t][:, :, None] * delta[:, None, :]
        ot = (S * (q2[t] * scale)[:, :, None]).sum(1)  # [H, D]
        outs.append(ot)
    o = torch.stack(outs, dim=0)  # [T, H, D]
    conv_tail = torch.cat([pad, x], dim=0)[-(Kw - 1) :].T.contiguous()
    return conv_out, o, S, conv_tail


def _ref_conv_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> torch.Tensor:
    """CPU-stub reference matching vLLM causal_conv1d_fn (DS view [slots, dim, state_w], channel-last x)."""
    dim, T = x.shape
    if x.stride(0) != 1 or (T > 1 and x.stride(1) <= 1):
        raise ValueError(f"causal_conv1d_fn requires channel-last x (dim, T) with stride(0)==1, got {x.stride()}")
    Kw = weight.shape[1]
    slot = int(cache_indices[0].item()) if cache_indices is not None else 0
    has_init = bool(has_initial_state[0].item()) if has_initial_state is not None else False
    prev = conv_states[slot, :, : Kw - 1].float() if has_init else torch.zeros(dim, Kw - 1, dtype=torch.float32)
    full = torch.cat([prev, x.float()], dim=1).unsqueeze(0)
    y = F.conv1d(full, weight.float().unsqueeze(1), bias=bias, groups=dim)[0]
    if activation == "silu":
        y = F.silu(y)
    tail = full[0, :, -(Kw - 1) :]
    conv_states[slot, :, : Kw - 1].copy_(tail.to(conv_states.dtype))
    return y.to(x.dtype)


def _ref_conv_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    conv_state_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU-stub reference matching vLLM causal_conv1d_update for x [1, dim]."""
    slot = int(conv_state_indices[0].item()) if conv_state_indices is not None else 0
    Kw = weight.shape[1]
    prev = conv_state[slot, :, : Kw - 1].float()
    x1 = x[0].float().unsqueeze(1)  # [dim, 1]
    full = torch.cat([prev, x1], dim=1).unsqueeze(0)
    y = F.conv1d(full, weight.float().unsqueeze(1), bias=bias, groups=weight.shape[0])[0, :, 0]
    if activation == "silu":
        y = F.silu(y)
    conv_state[slot, :, : Kw - 1].copy_(full[0, :, -(Kw - 1) :].to(conv_state.dtype))
    return y.unsqueeze(0).to(x.dtype)


def _ref_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU-stub reference matching vLLM chunk_kda with [1, H, V, K] state layout."""
    _, T, H, Kdim = k.shape
    Vdim = v.shape[-1]
    if scale is None:
        scale = Kdim ** -0.5
    # vLLM / FLA state is [H, V, K]; convert to [H, K, V] for math then back.
    if initial_state is None:
        S = torch.zeros(H, Kdim, Vdim, dtype=torch.float32, device=q.device)
    else:
        S = initial_state[0].float().transpose(-1, -2).clone()
    outs = []
    qf, kf, vf, gf, bf = q[0].float(), k[0].float(), v[0].float(), g[0].float(), beta[0].float()
    for t in range(T):
        S = S * gf[t].exp()[:, :, None]
        delta = (vf[t] - (S * kf[t][:, :, None]).sum(1)) * bf[t][:, None]
        S = S + kf[t][:, :, None] * delta[:, None, :]
        outs.append((S * (qf[t] * scale)[:, :, None]).sum(1))
    o = torch.stack(outs, dim=0).unsqueeze(0).to(q.dtype)
    fs = S.transpose(-1, -2).contiguous().unsqueeze(0)  # [1, H, V, K]
    return o, fs


def _ref_fused_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_qk_l2norm_in_kernel:
        q = _l2n(q.float()).to(q.dtype)
        k = _l2n(k.float()).to(k.dtype)
    o, fs = _ref_chunk_kda(q, k, v, g, beta, scale=scale, initial_state=initial_state, output_final_state=True)
    if inplace_final_state and initial_state is not None:
        initial_state.copy_(fs.to(initial_state.dtype))
        return o, initial_state
    return o, fs


# ---------------------------------------------------------------- runtime op resolution


def _resolve_vllm_ops(allow_cpu_stub: bool) -> dict[str, Any]:
    if allow_cpu_stub:
        return {
            "kda_ops_module": "cpu_stub_reference",
            "conv_ops_module": "cpu_stub_reference",
            "causal_conv1d_fn": _ref_conv_fn,
            "causal_conv1d_update": _ref_conv_update,
            "chunk_kda": _ref_chunk_kda,
            "fused_recurrent_kda": _ref_fused_recurrent_kda,
        }

    conv_mod = importlib.import_module("vllm.model_executor.layers.mamba.ops.causal_conv1d")
    causal_conv1d_fn = getattr(conv_mod, "causal_conv1d_fn")
    causal_conv1d_update = getattr(conv_mod, "causal_conv1d_update")

    kda_mod = None
    kda_mod_name = None
    errors: list[str] = []
    for mod_name in KDA_OPS_CANDIDATES:
        try:
            m = importlib.import_module(mod_name)
            if hasattr(m, "chunk_kda"):
                kda_mod = m
                kda_mod_name = mod_name
                break
        except Exception as exc:
            errors.append(f"{mod_name}: {exc}")
    if kda_mod is None or kda_mod_name is None:
        raise ImportError("Could not import vLLM chunk_kda from any candidate module: " + "; ".join(errors))

    return {
        "kda_ops_module": kda_mod_name,
        "conv_ops_module": "vllm.model_executor.layers.mamba.ops.causal_conv1d",
        "causal_conv1d_fn": causal_conv1d_fn,
        "causal_conv1d_update": causal_conv1d_update,
        "chunk_kda": getattr(kda_mod, "chunk_kda"),
        "fused_recurrent_kda": getattr(kda_mod, "fused_recurrent_kda", None),
    }


def _call_chunk_kda(chunk_kda_fn, *, q, k, v, g, beta, scale, initial_state):
    sig = inspect.signature(chunk_kda_fn)
    kwargs: dict[str, Any] = dict(
        q=q,
        k=k,
        v=v.clone(),
        g=g.float(),
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=True,
    )
    if "use_qk_l2norm_in_kernel" in sig.parameters:
        kwargs["use_qk_l2norm_in_kernel"] = False
    return chunk_kda_fn(**kwargs)


def _call_fused_recurrent_kda(fused_fn, *, q, k, v, g, beta, scale, initial_state):
    sig = inspect.signature(fused_fn)
    kwargs: dict[str, Any] = dict(
        q=q,
        k=k,
        v=v.clone(),
        g=g.float(),
        beta=beta,
        scale=scale,
        initial_state=initial_state,
    )
    if "use_qk_l2norm_in_kernel" in sig.parameters:
        kwargs["use_qk_l2norm_in_kernel"] = False
    if "inplace_final_state" in sig.parameters:
        kwargs["inplace_final_state"] = True
    elif "output_final_state" in sig.parameters:
        kwargs["output_final_state"] = True
    return fused_fn(**kwargs)


# ---------------------------------------------------------------- synthetic config + specs


class MambaSpec:
    def __init__(self, block_size: int = 1):
        self.block_size = block_size


class MLAAttentionSpec:
    def __init__(self, block_size: int = 4):
        self.block_size = block_size


class IndexerCacheSpec:
    def __init__(self, block_size: int = 4, tokens_per_state: int = 4):
        self.block_size = block_size
        self.tokens_per_state = tokens_per_state


class CircularBufferSpec:
    def __init__(self, block_size: int = 1):
        self.block_size = block_size


def _make_kv_cache_config(mla_bs: int = 4, idx_bs: int = 4, kpool: int = 4):
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=MambaSpec(block_size=1),
                layer_names=["model.layers.0.linear_attn"],
            ),
            SimpleNamespace(
                kv_cache_spec=MLAAttentionSpec(block_size=mla_bs),
                layer_names=["model.layers.1.self_attn"],
            ),
            SimpleNamespace(
                kv_cache_spec=IndexerCacheSpec(block_size=idx_bs, tokens_per_state=kpool),
                layer_names=["model.layers.1.self_attn.indexer.k_cache"],
            ),
            SimpleNamespace(
                kv_cache_spec=CircularBufferSpec(block_size=1),
                layer_names=["model.layers.1.self_attn.indexer.tail_cache"],
            ),
        ]
    )


def _make_stub_kv_transfer_config(extra: dict[str, Any]):
    return SimpleNamespace(
        kv_connector="KdaMlaCrossModelConnector",
        kv_connector_module_path="kvx.vllm_kda_mla_connector",
        kv_role="kv_both",
        engine_id="smoke-engine",
        kv_connector_extra_config=dict(extra),
        get_from_extra_config=lambda key, default=None: extra.get(key, default),
    )


def _make_vllm_config(extra: dict[str, Any], *, allow_cpu_stub: bool, enable_prefix_caching: bool = False):
    if allow_cpu_stub:
        kt_cfg = _make_stub_kv_transfer_config(extra)
    else:
        from vllm.config.kv_transfer import KVTransferConfig

        kt_cfg = KVTransferConfig(
            kv_connector="KdaMlaCrossModelConnector",
            kv_connector_module_path="kvx.vllm_kda_mla_connector",
            kv_role="kv_both",
            kv_connector_extra_config=dict(extra),
        )
    return SimpleNamespace(
        model_config=SimpleNamespace(model="smoke-glm5next", max_model_len=4096),
        cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=kt_cfg,
    )


def _create_connector_via_factory(vllm_config, role, kv_cache_config, *, allow_cpu_stub: bool):
    if allow_cpu_stub:
        return C.KdaMlaCrossModelConnector(vllm_config, role, kv_cache_config)
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    sig = inspect.signature(KVConnectorFactory.create_connector)
    if len(sig.parameters) >= 3:
        return KVConnectorFactory.create_connector(vllm_config, role, kv_cache_config)
    conn = KVConnectorFactory.create_connector(vllm_config, role)
    return conn


# ---------------------------------------------------------------- Check 1: Factory + HMA + Lifecycle


def run_check_factory_hma_lifecycle(*, device: torch.device, allow_cpu_stub: bool) -> dict[str, Any]:
    extra = {"tail": 8, "min_len": 16, "align": 4, "chunk_size": 16, "dim_first": 0}
    cfg = _make_vllm_config(extra, allow_cpu_stub=allow_cpu_stub, enable_prefix_caching=False)
    kv_cfg = _make_kv_cache_config(mla_bs=4, idx_bs=4, kpool=4)

    factory_cls_match = True
    supports_hma_ok = True
    supports_hma_cfg_ok = True

    if not allow_cpu_stub:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
        from vllm.distributed.kv_transfer.kv_connector.v1 import supports_hma
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorBase_V1,
            KVConnectorRole,
            SupportsHMA,
        )

        cls = KVConnectorFactory.get_connector_class(cfg.kv_transfer_config)
        factory_cls_match = cls is C.KdaMlaCrossModelConnector
        supports_hma_ok = bool(supports_hma(cls))
        if hasattr(KVConnectorFactory, "supports_hma_config"):
            supports_hma_cfg_ok = bool(KVConnectorFactory.supports_hma_config(cfg.kv_transfer_config))
        role_sched, role_worker = KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER
    else:
        KVConnectorBase_V1 = C.KVConnectorBase_V1
        SupportsHMA = C.SupportsHMA
        role_sched, role_worker = C.KVConnectorRole.SCHEDULER, C.KVConnectorRole.WORKER

    sched = _create_connector_via_factory(cfg, role_sched, kv_cfg, allow_cpu_stub=allow_cpu_stub)
    worker = _create_connector_via_factory(cfg, role_worker, kv_cfg, allow_cpu_stub=allow_cpu_stub)

    is_base = isinstance(sched, KVConnectorBase_V1) and isinstance(worker, KVConnectorBase_V1)
    is_hma = isinstance(sched, SupportsHMA) and isinstance(worker, SupportsHMA)

    # Fail-closed guard when enable_prefix_caching=True
    prefix_cache_rejected = False
    bad_cfg = _make_vllm_config(extra, allow_cpu_stub=allow_cpu_stub, enable_prefix_caching=True)
    try:
        _create_connector_via_factory(bad_cfg, role_sched, kv_cfg, allow_cpu_stub=allow_cpu_stub)
    except ValueError as exc:
        prefix_cache_rejected = "enable_prefix_caching=False" in str(exc)

    # Full scheduler -> worker lifecycle
    torch.manual_seed(11)
    H, D, Kw, Rk = 2, 32, 4, 8
    kda_layer = _KdaLayer(H, D, Kw, Rk).eval()
    mla_layer = _MlaLayer(kv_lora_rank=16, index_head_dim=8, kpool=4).eval()
    worker.target_layers = {0: kda_layer, 1: mla_layer}
    worker.layer_kinds = {0: "kda", 1: "mla"}

    conv_buf = torch.zeros(4, Kw - 1, 3 * H * D, dtype=torch.float32, device=device)
    ssm_buf = torch.zeros(4, H, D, D, dtype=torch.float32, device=device)
    mla_buf = torch.zeros(12, 4, 16, dtype=torch.float32, device=device)
    idx_buf = torch.zeros(8, 4, 8, dtype=torch.float32, device=device)
    tail_buf = torch.zeros(4, 4, 16, dtype=torch.float32, device=device)
    worker.register_kv_caches(
        {
            "model.layers.0.linear_attn": (conv_buf, ssm_buf),
            "model.layers.1.self_attn": mla_buf,
            "model.layers.1.self_attn.indexer.k_cache": idx_buf,
            "model.layers.1.self_attn.indexer.tail_cache": tail_buf,
        }
    )

    prompt = list(range(100, 140))  # 40 tokens -> tail=8 -> mapped=32 tokens -> 2 chunks of 16
    req = SimpleNamespace(request_id="req-smoke-1", prompt_token_ids=prompt, kv_transfer_params={})
    n_ext, is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
    sched.update_state_after_alloc(req, blocks=None, num_external_tokens=n_ext)
    block_ids = ([2], [3, 5, 1, 7, 2, 4, 6, 8], [1, 3], [2])
    sched_out = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req-smoke-1", prompt_token_ids=prompt, block_ids=block_ids)]
    )
    meta = sched.build_connector_meta(sched_out)

    def _tap_stream(token_ids: list[int], chunk_size: int):
        gen = torch.Generator().manual_seed(123)
        C_dim = H * D
        for c0 in range(0, len(token_ids), chunk_size):
            t_len = min(chunk_size, len(token_ids) - c0)
            yield c0, {
                0: {
                    "q": torch.randn(t_len, C_dim, generator=gen),
                    "k": torch.randn(t_len, C_dim, generator=gen),
                    "v": torch.randn(t_len, C_dim, generator=gen),
                    "b": torch.randn(t_len, H, generator=gen),
                    "f_a": torch.randn(t_len, Rk, generator=gen),
                },
                1: {
                    "ckv": torch.randn(t_len, 16, generator=gen),
                    "ik": torch.randn(t_len, 8, generator=gen),
                    "ig": torch.randn(t_len, 8, generator=gen),
                },
            }

    worker.tap_stream_fn = _tap_stream
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(forward_context=None)
    worker.wait_for_layer_load("model.layers.0.linear_attn")
    worker.save_kv_layer("model.layers.0.linear_attn", (conv_buf, ssm_buf), None)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    fin = sched.request_finished_all_groups(req, block_ids)

    passed = (
        factory_cls_match
        and supports_hma_ok
        and supports_hma_cfg_ok
        and is_base
        and is_hma
        and prefix_cache_rejected
        and n_ext == 32
        and is_async is False
        and worker.stats == {"requests": 1, "mapped_tokens": 32, "chunks": 2}
        and fin == (False, None)
        and float(ssm_buf[2].abs().max().item()) > 0.0
    )
    return {
        "pass": bool(passed),
        "factory_cls_match": factory_cls_match,
        "supports_hma": supports_hma_ok,
        "supports_hma_config": supports_hma_cfg_ok,
        "isinstance_base_v1": is_base,
        "isinstance_supports_hma": is_hma,
        "prefix_cache_rejected": prefix_cache_rejected,
        "n_ext": n_ext,
        "stats": dict(worker.stats),
    }


# ---------------------------------------------------------------- Check 2: CUDA KDA Kernels (SD/DS/num_spec/TP2)


def _run_kda_single_config(
    *,
    ops: dict[str, Any],
    device: torch.device,
    attn: _KdaLayer,
    taps: dict[str, torch.Tensor],
    o_ref: torch.Tensor,
    S_ref: torch.Tensor,
    prefix: int,
    cont_len: int,
    short_len: int,
    dim_first: bool,
    num_spec: int,
    dtype: torch.dtype,
    allow_cpu_stub: bool,
) -> dict[str, Any]:
    H, D, Kw = attn.num_heads, attn.head_dim, attn.conv_kernel_size
    C_dim = H * D
    state_w = (Kw - 1) + num_spec
    slot = 1

    conv_cache = (
        torch.full((3, 3 * C_dim, state_w), 7.0, dtype=dtype, device=device)
        if dim_first
        else torch.full((3, state_w, 3 * C_dim), 7.0, dtype=dtype, device=device)
    )
    ssm_cache = torch.zeros((3, H, D, D), dtype=torch.float32, device=device)

    extra = {"tail": 1, "min_len": 1, "align": 1, "chunk_size": prefix // 2, "dim_first": int(dim_first)}
    cfg = _make_vllm_config(extra, allow_cpu_stub=allow_cpu_stub, enable_prefix_caching=False)
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=MambaSpec(block_size=1), layer_names=["model.layers.0.linear_attn"])
        ]
    )
    worker = _create_connector_via_factory(
        cfg,
        C.KVConnectorRole.WORKER if allow_cpu_stub else importlib.import_module(
            "vllm.distributed.kv_transfer.kv_connector.v1.base"
        ).KVConnectorRole.WORKER,
        kv_cfg,
        allow_cpu_stub=allow_cpu_stub,
    )
    worker.target_layers = {0: attn}
    worker.layer_kinds = {0: "kda"}
    worker.register_kv_caches({"model.layers.0.linear_attn": (conv_cache, ssm_cache)})

    def _stream(token_ids: list[int], chunk_size: int):
        for c0 in range(0, len(token_ids), chunk_size):
            c1 = min(len(token_ids), c0 + chunk_size)
            yield c0, {0: {k: v[c0:c1] for k, v in taps.items()}}

    worker.tap_stream_fn = _stream
    meta = C.KdaMlaMeta(requests=[C._KdaMlaReq(token_ids=list(range(prefix)), block_ids=([slot],))])
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(forward_context=None)
    worker.clear_connector_metadata()

    # Verify num_spec extra columns [Kw-1:] were zeroed by connector
    spec_slice = conv_cache[slot, :, Kw - 1 :] if dim_first else conv_cache[slot, Kw - 1 :, :]
    spec_tail_max = float(spec_slice.abs().max().item()) if num_spec > 0 else 0.0

    # Clone caches so we can run multi-token, short (<Kw), and 1-token decode from identical connector state
    w_conv = attn.conv1d.weight.detach().squeeze(1).to(device=device, dtype=dtype).contiguous()
    scale = D ** -0.5

    def _cont_eval(length: int, use_decode_step: bool = False):
        cc = conv_cache.clone()
        sc = ssm_cache.clone()
        # Exact glm5next/common/kda.py:565 layout view -> DS [slots, 3C, state_w]
        cc_ds = cc if dim_first else cc.transpose(-1, -2)
        c_slice = {k: v[prefix : prefix + length] for k, v in taps.items()}
        x_cat = torch.cat([c_slice["q"], c_slice["k"], c_slice["v"]], dim=-1).to(device=device, dtype=dtype)
        idx = torch.tensor([slot], dtype=torch.int32, device=device)

        if use_decode_step:
            assert length == 1
            conv_y = ops["causal_conv1d_update"](
                x=x_cat,
                conv_state=cc_ds,
                weight=w_conv,
                bias=None,
                activation="silu",
                conv_state_indices=idx,
            )  # [1, 3C]
            conv_t = conv_y
        else:
            qsl = torch.tensor([0, length], dtype=torch.int32, device=device)
            has_init = torch.tensor([True], dtype=torch.bool, device=device)
            conv_y = ops["causal_conv1d_fn"](
                x=x_cat.contiguous().transpose(0, 1),
                weight=w_conv,
                bias=None,
                conv_states=cc_ds,
                query_start_loc=qsl,
                cache_indices=idx,
                has_initial_state=has_init,
                activation="silu",
            )  # [3C, length]
            conv_t = conv_y.transpose(0, 1).contiguous()

        q2 = _l2n(conv_t[:, :C_dim].float().view(1, length, H, D)).to(dtype)
        k2 = _l2n(conv_t[:, C_dim : 2 * C_dim].float().view(1, length, H, D)).to(dtype)
        v2 = conv_t[:, 2 * C_dim :].view(1, length, H, D).to(dtype)
        beta = torch.sigmoid(c_slice["b"].float()).to(device=device, dtype=dtype).unsqueeze(0)
        g = K.gate(attn, c_slice["f_a"]).to(device=device, dtype=torch.float32).unsqueeze(0)

        h0 = sc[slot : slot + 1].contiguous()  # [1, H, V, K] directly from connector
        if use_decode_step and ops["fused_recurrent_kda"] is not None:
            o_k, fs = _call_fused_recurrent_kda(
                ops["fused_recurrent_kda"], q=q2, k=k2, v=v2, g=g, beta=beta, scale=scale, initial_state=h0
            )
            used_fused = True
        else:
            o_k, fs = _call_chunk_kda(
                ops["chunk_kda"], q=q2, k=k2, v=v2, g=g, beta=beta, scale=scale, initial_state=h0
            )
            used_fused = False

        # Compare o against full reference on [prefix : prefix + length]
        o_rel = _rel_err(o_k[0], o_ref[prefix : prefix + length])
        # Compute reference S at prefix + length for exact final state comparison
        s_ref_end = K.layer_state(attn, {k: v[: prefix + length] for k, v in taps.items()})["S"].transpose(-1, -2)
        s_rel = _rel_err(fs[0], s_ref_end)
        return o_rel, s_rel, used_fused

    o_cont_rel, s_cont_rel, _ = _cont_eval(cont_len, use_decode_step=False)
    o_short_rel, s_short_rel, _ = _cont_eval(short_len, use_decode_step=False)
    o_dec_rel, s_dec_rel, used_fused = _cont_eval(1, use_decode_step=True)

    # Also compare full end-of-sequence state if cont_len == total - prefix
    res = {
        "dim_first": dim_first,
        "num_spec": num_spec,
        "dtype": str(dtype).split(".")[-1],
        "spec_tail_max": spec_tail_max,
        "o_cont_rel": o_cont_rel,
        "S_cont_rel": s_cont_rel,
        "o_short_rel": o_short_rel,
        "S_short_rel": s_short_rel,
        "o_decode1_rel": o_dec_rel,
        "S_decode1_rel": s_dec_rel,
        "used_fused_recurrent_kda": used_fused,
    }
    if dtype == torch.float32:
        res["pass"] = (
            spec_tail_max == 0.0
            and max(o_cont_rel, s_cont_rel, o_short_rel, s_short_rel, o_dec_rel, s_dec_rel) <= TOL_FP32
        )
    return res


def _run_kda_tp2(
    *,
    ops: dict[str, Any],
    device: torch.device,
    attn: _KdaLayer,
    taps: dict[str, torch.Tensor],
    o_ref: torch.Tensor,
    prefix: int,
    cont_len: int,
    allow_cpu_stub: bool,
) -> dict[str, Any]:
    H, D, Kw = attn.num_heads, attn.head_dim, attn.conv_kernel_size
    assert H % 2 == 0
    local_H = H // 2
    C_dim = H * D
    local_C = local_H * D
    slot = 0
    scale = D ** -0.5

    o_ranks = []
    s_ranks = []
    role_worker = (
        C.KVConnectorRole.WORKER
        if allow_cpu_stub
        else importlib.import_module("vllm.distributed.kv_transfer.kv_connector.v1.base").KVConnectorRole.WORKER
    )
    for rank in (0, 1):
        conv_cache = torch.zeros((2, Kw - 1, 3 * local_C), dtype=torch.float32, device=device)
        ssm_cache = torch.zeros((2, local_H, D, D), dtype=torch.float32, device=device)
        extra = {"tail": 1, "min_len": 1, "align": 1, "chunk_size": prefix // 2, "dim_first": 0}
        cfg = _make_vllm_config(extra, allow_cpu_stub=allow_cpu_stub, enable_prefix_caching=False)
        kv_cfg = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=MambaSpec(block_size=1), layer_names=["model.layers.0.linear_attn"])
            ]
        )
        worker = _create_connector_via_factory(cfg, role_worker, kv_cfg, allow_cpu_stub=allow_cpu_stub)
        worker.tp_rank = rank
        worker.tp_size = 2
        worker.target_layers = {0: attn}
        worker.layer_kinds = {0: "kda"}
        worker.register_kv_caches({"model.layers.0.linear_attn": (conv_cache, ssm_cache)})

        def _stream(token_ids: list[int], chunk_size: int):
            for c0 in range(0, len(token_ids), chunk_size):
                c1 = min(len(token_ids), c0 + chunk_size)
                yield c0, {0: {k: v[c0:c1] for k, v in taps.items()}}

        worker.tap_stream_fn = _stream
        worker.bind_connector_metadata(
            C.KdaMlaMeta(requests=[C._KdaMlaReq(token_ids=list(range(prefix)), block_ids=([slot],))])
        )
        worker.start_load_kv(forward_context=None)
        worker.clear_connector_metadata()

        # Slice weights & continuation taps for this TP rank
        h0, h1 = rank * local_H, (rank + 1) * local_H
        c0, c1 = h0 * D, h1 * D
        w_full = attn.conv1d.weight.detach().squeeze(1).float()
        w_rank = torch.cat([w_full[c0:c1], w_full[C_dim + c0 : C_dim + c1], w_full[2 * C_dim + c0 : 2 * C_dim + c1]], 0)
        w_rank = w_rank.to(device=device).contiguous()

        c_slice = {k: v[prefix : prefix + cont_len] for k, v in taps.items()}
        x_rank = torch.cat(
            [c_slice["q"][:, c0:c1], c_slice["k"][:, c0:c1], c_slice["v"][:, c0:c1]], dim=-1
        ).to(device=device, dtype=torch.float32)

        cc_ds = conv_cache.transpose(-1, -2)
        qsl = torch.tensor([0, cont_len], dtype=torch.int32, device=device)
        idx = torch.tensor([slot], dtype=torch.int32, device=device)
        has_init = torch.tensor([True], dtype=torch.bool, device=device)
        conv_y = ops["causal_conv1d_fn"](
            x=x_rank.contiguous().transpose(0, 1),
            weight=w_rank,
            bias=None,
            conv_states=cc_ds,
            query_start_loc=qsl,
            cache_indices=idx,
            has_initial_state=has_init,
            activation="silu",
        ).transpose(0, 1).contiguous()

        q2 = _l2n(conv_y[:, :local_C].view(1, cont_len, local_H, D))
        k2 = _l2n(conv_y[:, local_C : 2 * local_C].view(1, cont_len, local_H, D))
        v2 = conv_y[:, 2 * local_C :].view(1, cont_len, local_H, D)
        beta = torch.sigmoid(c_slice["b"][:, h0:h1].float()).to(device=device).unsqueeze(0)
        g = K.gate(attn, c_slice["f_a"])[:, h0:h1, :].to(device=device, dtype=torch.float32).unsqueeze(0)

        o_r, fs_r = _call_chunk_kda(
            ops["chunk_kda"],
            q=q2,
            k=k2,
            v=v2,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=ssm_cache[slot : slot + 1].contiguous(),
        )
        o_ranks.append(o_r[0])
        s_ranks.append(fs_r[0])

    o_cat = torch.cat(o_ranks, dim=1)  # [cont_len, H, D]
    s_cat = torch.cat(s_ranks, dim=0)  # [H, V, K]
    s_ref_end = K.layer_state(attn, {k: v[: prefix + cont_len] for k, v in taps.items()})["S"].transpose(-1, -2)
    o_rel = _rel_err(o_cat, o_ref[prefix : prefix + cont_len])
    s_rel = _rel_err(s_cat, s_ref_end)
    return {
        "pass": bool(max(o_rel, s_rel) <= TOL_FP32),
        "tp_size": 2,
        "o_rel": o_rel,
        "S_rel": s_rel,
    }


def run_check_cuda_kda_kernels(*, ops: dict[str, Any], device: torch.device, allow_cpu_stub: bool) -> dict[str, Any]:
    torch.manual_seed(7)
    H, D, Kw, Rk = 4, 64, 4, 16
    C_dim = H * D
    prefix = 128
    cont_len = 9
    short_len = 3
    total = prefix + cont_len

    attn = _KdaLayer(H, D, Kw, Rk).eval()
    with torch.no_grad():
        attn.conv1d.weight.normal_(0.0, 0.35)
        attn.forget_gate.f_b_proj.weight.normal_(0.0, 0.25)
        attn.forget_gate.A_log.normal_(0.0, 0.4)
        attn.forget_gate.dt_bias.normal_(0.0, 0.4)

    taps = {
        "q": torch.randn(total, C_dim),
        "k": torch.randn(total, C_dim),
        "v": torch.randn(total, C_dim),
        "b": torch.randn(total, H),
        "f_a": torch.randn(total, Rk),
    }
    _, o_ref, S_ref, _ = _ref_kda_full(attn, taps)

    sd_fp32 = _run_kda_single_config(
        ops=ops,
        device=device,
        attn=attn,
        taps=taps,
        o_ref=o_ref,
        S_ref=S_ref,
        prefix=prefix,
        cont_len=cont_len,
        short_len=short_len,
        dim_first=False,
        num_spec=2,
        dtype=torch.float32,
        allow_cpu_stub=allow_cpu_stub,
    )
    ds_fp32 = _run_kda_single_config(
        ops=ops,
        device=device,
        attn=attn,
        taps=taps,
        o_ref=o_ref,
        S_ref=S_ref,
        prefix=prefix,
        cont_len=cont_len,
        short_len=short_len,
        dim_first=True,
        num_spec=2,
        dtype=torch.float32,
        allow_cpu_stub=allow_cpu_stub,
    )
    tp2_fp32 = _run_kda_tp2(
        ops=ops,
        device=device,
        attn=attn,
        taps=taps,
        o_ref=o_ref,
        prefix=prefix,
        cont_len=cont_len,
        allow_cpu_stub=allow_cpu_stub,
    )

    bf16_report = None
    if device.type == "cuda":
        bf16_report = _run_kda_single_config(
            ops=ops,
            device=device,
            attn=attn,
            taps=taps,
            o_ref=o_ref,
            S_ref=S_ref,
            prefix=prefix,
            cont_len=cont_len,
            short_len=short_len,
            dim_first=False,
            num_spec=2,
            dtype=torch.bfloat16,
            allow_cpu_stub=allow_cpu_stub,
        )

    passed = bool(sd_fp32["pass"] and ds_fp32["pass"] and tp2_fp32["pass"])
    return {
        "pass": passed,
        "tol_fp32": TOL_FP32,
        "sd_num_spec2_fp32": sd_fp32,
        "ds_num_spec2_fp32": ds_fp32,
        "tp2_fp32": tp2_fp32,
        "bf16_report": bf16_report,
    }


# ---------------------------------------------------------------- Check 3: CUDA Paged MLA + DSA kpool + tail


def run_check_cuda_mla_dsa_kpool(*, device: torch.device, allow_cpu_stub: bool) -> dict[str, Any]:
    torch.manual_seed(29)
    R, Di, kpool, bs = 64, 32, 4, 4
    T = 13  # 3 full kpool groups (12 toks) + 1 unfinished tail tok, streamed as 6 + 7

    mla_layer = _MlaLayer(kv_lora_rank=R, index_head_dim=Di, kpool=kpool).eval()
    with torch.no_grad():
        mla_layer.kv_a_layernorm.weight.normal_(1.0, 0.1)
        mla_layer.indexer.index_kpool_compress_ape.normal_(0.0, 0.3)

    ckv = torch.randn(T, R)
    ik = torch.randn(T, Di)
    ig = torch.randn(T, Di)
    ref = C.mla_rows_from_taps(mla_layer, ckv, ik=ik, ig=ig)

    mla_cache = torch.zeros((10, bs, R), dtype=torch.float32, device=device)
    idx_cache = torch.zeros((6, bs, Di), dtype=torch.float32, device=device)
    tail_cache = torch.full((4, kpool, 2 * Di), 9.0, dtype=torch.float32, device=device)

    extra = {"tail": 1, "min_len": 1, "align": 1, "chunk_size": 6}
    cfg = _make_vllm_config(extra, allow_cpu_stub=allow_cpu_stub, enable_prefix_caching=False)
    kv_cfg = _make_kv_cache_config(mla_bs=bs, idx_bs=bs, kpool=kpool)
    role_worker = (
        C.KVConnectorRole.WORKER
        if allow_cpu_stub
        else importlib.import_module("vllm.distributed.kv_transfer.kv_connector.v1.base").KVConnectorRole.WORKER
    )
    worker = _create_connector_via_factory(cfg, role_worker, kv_cfg, allow_cpu_stub=allow_cpu_stub)
    worker.target_layers = {1: mla_layer}
    worker.layer_kinds = {1: "mla"}
    worker.register_kv_caches(
        {
            "model.layers.1.self_attn": mla_cache,
            "model.layers.1.self_attn.indexer.k_cache": idx_cache,
            "model.layers.1.self_attn.indexer.tail_cache": tail_cache,
        }
    )

    def _stream(token_ids: list[int], chunk_size: int):
        for c0 in range(0, len(token_ids), chunk_size):
            c1 = min(len(token_ids), c0 + chunk_size)
            yield c0, {1: {"ckv": ckv[c0:c1], "ik": ik[c0:c1], "ig": ig[c0:c1]}}

    mla_blocks = [5, 2, 7, 1]
    idx_blocks = [3]
    tail_slot = 2
    worker.tap_stream_fn = _stream
    worker.bind_connector_metadata(
        C.KdaMlaMeta(requests=[C._KdaMlaReq(token_ids=list(range(T)), block_ids=([0], mla_blocks, idx_blocks, [tail_slot]))])
    )
    worker.start_load_kv(forward_context=None)
    worker.clear_connector_metadata()

    # Gather paged MLA rows back in token order
    pos = torch.arange(T)
    bi = torch.tensor(mla_blocks)[pos // bs].to(device)
    off = (pos % bs).to(device)
    got_mla = mla_cache[bi, off].cpu()
    mla_max_abs = float((got_mla - ref["mla"]).abs().max().item())

    # Gather kpool indexer rows (3 full groups in idx_blocks[0], slots 0..2)
    got_idx = idx_cache[idx_blocks[0], :3].cpu()
    idx_max_abs = float((got_idx - ref["idx"]).abs().max().item())
    idx_sentinel_max = float(idx_cache[idx_blocks[0], 3:].abs().max().item())

    # Check unfinished tail_cache[tail_slot]: [:1] == ref["kpool_tail"], [1:] == 0
    got_tail = tail_cache[tail_slot, :1].cpu()
    tail_max_abs = float((got_tail - ref["kpool_tail"]).abs().max().item())
    tail_pad_max = float(tail_cache[tail_slot, 1:].abs().max().item())

    # Untouched MLA block 0 must remain zero
    untouched_mla_max = float(mla_cache[0].abs().max().item())

    passed = (
        mla_max_abs <= TOL_MLA_ABS
        and idx_max_abs <= TOL_MLA_ABS
        and idx_sentinel_max == 0.0
        and tail_max_abs <= TOL_MLA_ABS
        and tail_pad_max == 0.0
        and untouched_mla_max == 0.0
    )
    return {
        "pass": bool(passed),
        "mla_max_abs": mla_max_abs,
        "idx_max_abs": idx_max_abs,
        "idx_sentinel_max": idx_sentinel_max,
        "tail_max_abs": tail_max_abs,
        "tail_pad_max": tail_pad_max,
        "untouched_mla_max": untouched_mla_max,
    }


# ---------------------------------------------------------------- CLI entry point


def _git_sha() -> str | None:
    try:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return (
            subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
            .strip()
        )
    except Exception:
        return None


def _atomic_write_json(path: str, payload: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def verify_done_payload(
    payload: dict[str, Any],
    *,
    expected_vllm_version: str = PINNED_VLLM_VERSION,
) -> tuple[bool, list[str]]:
    """Validate a DONE JSON artifact for downstream consumers (fail closed on cpu_stub or version drift)."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return False, ["payload must be a JSON object"]
    pin = (expected_vllm_version or "").strip()
    if not pin:
        errors.append("expected_vllm_version must be a non-empty version string")
    if payload.get("status") != "PASS":
        errors.append(f"status must be 'PASS', got {payload.get('status')!r}")
    if payload.get("pass") is not True:
        errors.append(f"pass must be True, got {payload.get('pass')!r}")
    if payload.get("mode") != "gpu_vllm":
        errors.append(f"mode must be 'gpu_vllm' (rejects cpu_stub), got {payload.get('mode')!r}")
    if payload.get("cuda_available") is not True:
        errors.append(f"cuda_available must be True, got {payload.get('cuda_available')!r}")
    if payload.get("connector_has_vllm") is not True:
        errors.append(f"connector_has_vllm must be True, got {payload.get('connector_has_vllm')!r}")
    if pin and payload.get("vllm_version") != pin:
        errors.append(f"vllm_version must equal {pin!r}, got {payload.get('vllm_version')!r}")
    if pin and payload.get("expected_vllm_version") != pin:
        errors.append(
            f"expected_vllm_version must equal {pin!r}, got {payload.get('expected_vllm_version')!r}"
        )
    if payload.get("vllm_version_match") is not True:
        errors.append(f"vllm_version_match must be True, got {payload.get('vllm_version_match')!r}")
    for ops_key in ("kda_ops_module", "conv_ops_module"):
        val = payload.get(ops_key)
        if not isinstance(val, str) or not val or val == "cpu_stub_reference":
            errors.append(f"{ops_key} must be a real vLLM module, got {val!r}")
    checks = payload.get("checks")
    if not isinstance(checks, dict):
        errors.append("checks must be an object")
    else:
        for name in ("factory_hma_lifecycle", "cuda_kda_kernels", "cuda_mla_dsa_kpool"):
            c = checks.get(name)
            if not isinstance(c, dict) or c.get("pass") is not True:
                errors.append(f"check {name!r} did not pass")
    return (len(errors) == 0), errors


def run_smoke(
    *,
    allow_cpu_stub: bool = False,
    expected_vllm_version: str = PINNED_VLLM_VERSION,
) -> dict[str, Any]:
    vllm_version = None
    try:
        import vllm  # type: ignore[import-not-found]

        vllm_version = getattr(vllm, "__version__", "unknown")
    except Exception:
        vllm_version = None

    pin = (expected_vllm_version or "").strip()
    vllm_version_match = bool(pin and vllm_version == pin)
    cuda_avail = torch.cuda.is_available()
    out: dict[str, Any] = {
        "status": "FAIL",
        "pass": False,
        "mode": "cpu_stub" if allow_cpu_stub else "gpu_vllm",
        "sha": _git_sha(),
        "torch_version": torch.__version__,
        "expected_vllm_version": pin or None,
        "vllm_version": vllm_version,
        "vllm_version_match": vllm_version_match,
        "connector_has_vllm": bool(C._HAS_VLLM),
        "cuda_available": bool(cuda_avail),
        "cuda_device": torch.cuda.get_device_name(0) if cuda_avail else None,
        "kda_ops_module": None,
        "conv_ops_module": None,
        "checks": {},
    }

    if not allow_cpu_stub:
        if not cuda_avail:
            out["error"] = "CUDA is not available (fail closed; pass --allow-cpu-stub only for CPU harness tests)"
            return out
        if not C._HAS_VLLM:
            out["error"] = "real vLLM is not installed/imported (connector _HAS_VLLM=False; fail closed)"
            return out
        if not pin:
            out["error"] = "expected_vllm_version pin must be a non-empty version string (fail closed)"
            return out
        if vllm_version != pin:
            out["error"] = (
                f"vllm_version mismatch: got {vllm_version!r}, expected pinned {pin!r} "
                "(fail closed; pass --expected-vllm-version to pin a different image)"
            )
            return out

    device = torch.device("cpu") if allow_cpu_stub else torch.device("cuda:0")

    try:
        ops = _resolve_vllm_ops(allow_cpu_stub=allow_cpu_stub)
        out["kda_ops_module"] = ops["kda_ops_module"]
        out["conv_ops_module"] = ops["conv_ops_module"]

        c1 = run_check_factory_hma_lifecycle(device=device, allow_cpu_stub=allow_cpu_stub)
        c2 = run_check_cuda_kda_kernels(ops=ops, device=device, allow_cpu_stub=allow_cpu_stub)
        c3 = run_check_cuda_mla_dsa_kpool(device=device, allow_cpu_stub=allow_cpu_stub)
        out["checks"] = {
            "factory_hma_lifecycle": c1,
            "cuda_kda_kernels": c2,
            "cuda_mla_dsa_kpool": c3,
        }
        all_ok = bool(c1["pass"] and c2["pass"] and c3["pass"])
        out["pass"] = all_ok
        out["status"] = "PASS" if all_ok else "FAIL"
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["pass"] = False
        out["status"] = "FAIL"
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="GPU smoke test for KdaMlaCrossModelConnector on pinned vLLM")
    p.add_argument("out_pos", nargs="?", default=None, help="Optional positional DONE JSON output path")
    p.add_argument("--out", default=None, help="DONE JSON output path (overrides positional path)")
    p.add_argument(
        "--expected-vllm-version",
        default=PINNED_VLLM_VERSION,
        help=f"Pinned vllm.__version__ required in gpu_vllm mode and --verify-done (default: {PINNED_VLLM_VERSION})",
    )
    p.add_argument(
        "--verify-done",
        default=None,
        help="Verify an existing DONE JSON artifact (requires mode=='gpu_vllm', PASS, pinned vllm_version)",
    )
    p.add_argument(
        "--allow-cpu-stub",
        action="store_true",
        help="Run with CPU stub ops (for CPU unit tests of the smoke harness ONLY)",
    )
    args = p.parse_args(argv)

    if args.verify_done is not None:
        try:
            with open(args.verify_done, encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception as exc:
            report = {"ok": False, "path": args.verify_done, "errors": [f"{type(exc).__name__}: {exc}"]}
            print(json.dumps(report, indent=2, sort_keys=True))
            return 1
        ok, errors = verify_done_payload(payload, expected_vllm_version=args.expected_vllm_version)
        report = {
            "ok": ok,
            "path": args.verify_done,
            "expected_vllm_version": (args.expected_vllm_version or "").strip() or None,
            "errors": errors,
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if ok else 1

    out_path = args.out or args.out_pos
    res = run_smoke(allow_cpu_stub=args.allow_cpu_stub, expected_vllm_version=args.expected_vllm_version)
    if out_path:
        _atomic_write_json(out_path, res)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
