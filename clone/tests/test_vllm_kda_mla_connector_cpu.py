"""CPU tests for kvx.vllm_kda_mla_connector (GLM-5.3-Flash KDA + MLA/DSA vLLM V1 connector).

Covers:
  - End-to-end Glm5Next hybrid (KDA linear_attention + NoPE MLA + kpool DSA indexer + tail_cache)
    against HF native cache, with multi-role cache registration (no same-layer key collision)
    and non-contiguous paged blocks.
  - Chunked streaming including 1-token and 3-token short continuations (15+1, 15+3, 4+4+4+3+1, 2+1+1)
    to prove carried q/k/v conv tail + S (and kpool tail) match single-shot HF native state.
  - KDA conv_state SD (dim_first=False) and DS (dim_first=True) layouts with num_spec=0 and num_spec=3
    (tail in [:Kw-1], extra spec columns [Kw-1:] zeroed, matching vLLM causal_conv1d).
  - KDA recurrent_state transpose HF [H, D_k, D_v] -> vLLM/FLA [H, D_v, D_k].
  - TP=2 KDA [q|k|v] per-section head sharding vs MLA replication.
  - RoPE MLA + per-token DSA (GlmMoeDsa, qk_rope_head_dim > 0) interleaved-pairs layout in paged blocks.
  - Scheduler side (enable_prefix_caching=False guard, map_once, per-request kvx_tail, lifecycle)
    and fail-closed guards (uint8 FP8 MLA/indexer without quantizer, short q tail, duplicate caches, OOB).
"""
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.glm5_next")
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig  # noqa: E402
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel  # noqa: E402

from kvx import core  # noqa: E402
from kvx import glm_rows as G  # noqa: E402
from kvx import kda_rows as K  # noqa: E402
from kvx import vllm_kda_mla_connector as C  # noqa: E402

KDA_TAPS = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "b": "b_proj", "f_a": "forget_gate.f_a_proj"}


def _tiny_glm5next(seed=0, kpool=4):
    torch.manual_seed(seed)
    cfg = Glm5NextTextConfig(
        vocab_size=101,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=32,
        q_lora_rank=48,
        v_head_dim=16,
        qk_nope_head_dim=16,
        index_topk=32,
        index_kpool=kpool,
        index_head_dim=16,
        index_n_heads=2,
        linear_head_dim=16,
        linear_num_heads=4,
        max_position_embeddings=256,
        pad_token_id=0,
        layer_types=["linear_attention", "indexed_attention", "linear_attention"],
        mlp_layer_types=["dense", "dense", "sparse"],
    )
    m = Glm5NextTextModel(cfg).eval()
    with torch.no_grad():
        for l, ty in enumerate(cfg.layer_types):
            attn = m.layers[l].self_attn
            if ty == "linear_attention":
                fg = attn.forget_gate
                fg.A_log.normal_(0, 0.5)
                fg.dt_bias.normal_(0, 0.5)
                for mod in (attn.q_proj, attn.k_proj, attn.v_proj, attn.b_proj, fg.f_a_proj, fg.f_b_proj):
                    mod.weight.normal_(0, 0.3)
            else:
                ix = attn.indexer
                ix.index_kpool_compress_gate.normal_(0, 0.25)
                ix.index_kpool_compress_ape.normal_(0, 0.25)
    return m


def _record_glm5next_taps(m, ids):
    """Run one native HF forward and record all KDA and MLA+kpool taps plus native cache."""
    taps = {}
    hooks = []
    for l, ty in enumerate(m.config.layer_types):
        attn = m.layers[l].self_attn
        if ty == "linear_attention":
            for name, path in KDA_TAPS.items():
                mod = attn.get_submodule(path)
                hooks.append(
                    mod.register_forward_hook(
                        lambda _m, _i, o, l=l, name=name: taps.setdefault(l, {}).__setitem__(
                            name, o[0].detach().clone()
                        )
                    )
                )
        else:
            hooks.append(
                attn.kv_a_proj_with_mqa.register_forward_hook(
                    lambda _m, _i, o, l=l: taps.setdefault(l, {}).__setitem__("ckv", o[0].detach().clone())
                )
            )
            ix = attn.indexer
            hooks.append(
                ix.k_norm.register_forward_hook(
                    lambda _m, _i, o, l=l: taps.setdefault(l, {}).__setitem__("ik", o[0].detach().clone())
                )
            )
            hooks.append(
                ix.wk.register_forward_hook(
                    lambda _m, inp, _o, l=l, ix=ix: taps.setdefault(l, {}).__setitem__(
                        "ig", F.linear(inp[0][0].detach(), ix.index_kpool_compress_gate.detach()).clone()
                    )
                )
            )
    try:
        with torch.no_grad():
            out = m(ids, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    return out, taps


def _slice_taps_chunk(full_taps, layer_kinds, c0, c1):
    chunk = {}
    for l, d in full_taps.items():
        chunk[l] = {k: v[c0:c1] for k, v in d.items()}
    return chunk


def _make_fake_vllm_config(extra=None, enable_prefix_caching=False, max_model_len=256):
    extra = dict(extra or {})

    class _TransferCfg:
        def get_from_extra_config(self, key, default=None):
            return extra.get(key, default)

    return NS(
        model_config=NS(model="dummy/glm5next", max_model_len=max_model_len),
        cache_config=NS(enable_prefix_caching=enable_prefix_caching, block_size=4),
        kv_transfer_config=_TransferCfg(),
    )


def _make_glm5next_kv_cache_config(mla_bs=4, idx_bs=2, kpool=4):
    class MambaSpec:
        def __init__(self, bs):
            self.block_size = bs

    class MLAAttentionSpec:
        def __init__(self, bs, tps=1):
            self.block_size = bs
            self.tokens_per_state = tps

    class CircularBufferSpec:
        def __init__(self, bs):
            self.block_size = bs

    return NS(
        kv_cache_groups=[
            NS(
                kv_cache_spec=MambaSpec(1),
                layer_names=["model.layers.0.self_attn", "model.layers.2.self_attn"],
            ),
            NS(
                kv_cache_spec=MLAAttentionSpec(mla_bs, 1),
                layer_names=["model.layers.1.self_attn"],
            ),
            NS(
                kv_cache_spec=MLAAttentionSpec(idx_bs, kpool),
                layer_names=["model.layers.1.self_attn.indexer.k_cache"],
            ),
            NS(
                kv_cache_spec=CircularBufferSpec(1),
                layer_names=["model.layers.1.self_attn.indexer.tail_cache"],
            ),
        ]
    )


def _alloc_glm5next_caches(m, mla_bs=4, idx_bs=2, num_slots=6, num_blocks=12, dim_first=False, num_spec=0, tp_size=1):
    sentinel = 7.5
    cfg = m.config
    local_h = cfg.linear_num_heads // tp_size
    local_c = local_h * cfg.linear_head_dim
    kw1 = m.layers[0].self_attn.conv_kernel_size - 1
    state_w = kw1 + num_spec
    conv_shape = (num_slots, 3 * local_c, state_w) if dim_first else (num_slots, state_w, 3 * local_c)
    ssm_shape = (num_slots, local_h, cfg.linear_head_dim, cfg.linear_head_dim)
    kv = {}
    for l in (0, 2):
        kv[f"model.layers.{l}.self_attn"] = (
            torch.full(conv_shape, sentinel, dtype=torch.float32),
            torch.full(ssm_shape, sentinel, dtype=torch.float32),
        )
    kv["model.layers.1.self_attn"] = torch.full((num_blocks, mla_bs, cfg.kv_lora_rank), sentinel, dtype=torch.float32)
    kv["model.layers.1.self_attn.indexer.k_cache"] = torch.full(
        (num_blocks, idx_bs, cfg.index_head_dim), sentinel, dtype=torch.float32
    )
    kv["model.layers.1.self_attn.indexer.tail_cache"] = torch.full(
        (num_slots, cfg.index_kpool, 2 * cfg.index_head_dim), sentinel, dtype=torch.float32
    )
    return kv, sentinel


def _close_rel(a, b, rtol=1e-4):
    return (a.float() - b.float()).abs().max() <= rtol * b.float().abs().max()


def _attach_connector(m, kv_cfg, extra=None, tp_rank=0, tp_size=1):
    conn = C.KdaMlaCrossModelConnector(_make_fake_vllm_config(extra=extra), C.KVConnectorRole.WORKER, kv_cfg)
    conn.tp_rank = tp_rank
    conn.tp_size = tp_size
    conn.target_layers = {i: m.layers[i].self_attn for i in range(len(m.layers))}
    conn.layer_kinds = {
        i: ("kda" if ty == "linear_attention" else "mla") for i, ty in enumerate(m.config.layer_types)
    }
    return conn


@pytest.mark.parametrize(
    "splits",
    [
        [18],  # single-shot
        [15, 3],  # 3-token continuation (catches zeroed carried k/v conv tail)
        [15, 1],  # 1-token continuation (T < K-1 branch + carried conv tail)
        [4, 4, 4, 3, 1],  # multi-chunk ending on 1-token continuation
        [2, 1, 1],  # every chunk shorter than kernel - 1
    ],
)
def test_glm5next_connector_chunked_and_short_continuations_match_hf(splits):
    m = _tiny_glm5next(seed=1, kpool=4)
    T = sum(splits)
    ids = torch.randint(1, 101, (1, T))
    out, full_taps = _record_glm5next_taps(m, ids)
    hf_cache = core.out_cache(out)

    mla_bs, idx_bs = 4, 2
    kv_cfg = _make_glm5next_kv_cache_config(mla_bs=mla_bs, idx_bs=idx_bs, kpool=4)
    kv_caches, sentinel = _alloc_glm5next_caches(m, mla_bs=mla_bs, idx_bs=idx_bs)
    conn = _attach_connector(m, kv_cfg)
    conn.register_kv_caches(kv_caches)

    # Non-contiguous block tables and non-zero slots
    kda_blocks = [3]
    mla_blocks = [9, 2, 7, 4, 11]
    idx_blocks = [8, 5, 1]
    tail_blocks = [4]

    def stream_fn(token_ids, _chunk_size):
        assert len(token_ids) == T
        pos = 0
        for sz in splits:
            yield pos, _slice_taps_chunk(full_taps, conn.layer_kinds, pos, pos + sz)
            pos += sz

    conn.tap_stream_fn = stream_fn
    meta = C.KdaMlaMeta(
        requests=[C._KdaMlaReq(token_ids=ids[0].tolist(), block_ids=(kda_blocks, mla_blocks, idx_blocks, tail_blocks))]
    )
    conn.bind_connector_metadata(meta)
    conn.start_load_kv(forward_context=None)

    assert conn.stats == {"requests": 1, "mapped_tokens": T, "chunks": len(splits)}

    # 1. Verify KDA layers: conv_state (SD) and transposed recurrent_state [H, V, K]
    for l in (0, 2):
        conv_c, ssm_c = kv_caches[f"model.layers.{l}.self_attn"]
        hf_conv = hf_cache.layers[l].conv_states[0][0]  # [3C, Kw] or [3C, Kw-1]
        hf_S = hf_cache.layers[l].recurrent_states[0][0]  # [H, K, V]
        kw1 = m.layers[l].self_attn.conv_kernel_size - 1

        got_conv_t = conv_c[3, :kw1, :].T  # SD -> [3C, Kw-1]
        assert torch.allclose(got_conv_t, hf_conv[:, -kw1:].float(), atol=1e-5), (l, splits)

        # vLLM stores [H, V, K] == hf_S.transpose(-1, -2); verify non-symmetric so transpose is real
        assert not torch.allclose(hf_S, hf_S.transpose(-1, -2), atol=1e-3), "S unexpectedly symmetric"
        assert _close_rel(ssm_c[3], hf_S.transpose(-1, -2), rtol=1e-4), (l, splits)
        assert hf_S.abs().max() > 1e-2
        # Non-target slots untouched
        for s in (0, 1, 2, 4, 5):
            assert (conv_c[s] == sentinel).all() and (ssm_c[s] == sentinel).all()

    # 2. Verify MLA paged cache (NoPE) on non-contiguous blocks
    mla_c = kv_caches["model.layers.1.self_attn"]
    hf_mla = hf_cache.layers[1].keys[0, 0]  # [T, kv_lora_rank]
    for p in range(T):
        b, o = mla_blocks[p // mla_bs], p % mla_bs
        assert torch.allclose(mla_c[b, o], hf_mla[p], atol=1e-5), (p, splits)
    # Unused blocks and unused tail slots in last block stay at sentinel
    used_mla = set(mla_blocks[: (T + mla_bs - 1) // mla_bs])
    for b in range(mla_c.shape[0]):
        if b not in used_mla:
            assert (mla_c[b] == sentinel).all()

    # 3. Verify kpool DSA indexer compressed cache + unfinished tail_cache
    if not hasattr(hf_cache.layers[1], "compressed_states"):  # transformers < 5.26 keeps indexer_keys (repo pin is 5.26.0)
        pytest.skip("HF reference has no compressed_states (needs transformers >= 5.26); steps 1-2 passed, "
                    "indexer step not checked (decisions/ucmkv-transformers-pin.json)")
    kpool = m.config.index_kpool
    n_full = T // kpool
    rem = T % kpool
    idx_c = kv_caches["model.layers.1.self_attn.indexer.k_cache"]
    hf_idx = hf_cache.layers[1].compressed_states["indexer"][0]  # [ceil(T/kpool), Di]
    for g in range(n_full):
        b, o = idx_blocks[g // idx_bs], g % idx_bs
        assert torch.allclose(idx_c[b, o], hf_idx[g], atol=1e-5), (g, splits)

    tail_c = kv_caches["model.layers.1.self_attn.indexer.tail_cache"]
    hf_tail = hf_cache.get_compression_tail(1)[0]  # [kpool, 2*Di]
    if rem > 0:
        assert torch.allclose(tail_c[4, :rem], hf_tail[:rem], atol=1e-5), splits
    assert (tail_c[4, rem:] == 0).all()
    for s in (0, 1, 2, 3, 5):
        assert (tail_c[s] == sentinel).all()


@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("num_spec", [0, 3])
def test_kda_conv_sd_ds_and_num_spec_padding(dim_first, num_spec):
    """Both SD and DS conv layouts put the Kw-1 tail at [:Kw-1] (causal_conv1d) and zero [Kw-1:] spec cols."""
    m = _tiny_glm5next(seed=2)
    ids = torch.randint(1, 101, (1, 14))
    out, full_taps = _record_glm5next_taps(m, ids)
    kv_cfg = _make_glm5next_kv_cache_config()
    kv_caches, sentinel = _alloc_glm5next_caches(m, dim_first=dim_first, num_spec=num_spec)
    conn = _attach_connector(m, kv_cfg, extra={"dim_first": int(dim_first)})
    conn.register_kv_caches(kv_caches)
    conn.tap_stream_fn = lambda _ids, _cs: [(0, full_taps)]
    conn.bind_connector_metadata(
        C.KdaMlaMeta(requests=[C._KdaMlaReq(token_ids=ids[0].tolist(), block_ids=([2], [1, 2, 3, 4], [1, 2], [2]))])
    )
    conn.start_load_kv(forward_context=None)

    for l in (0, 2):
        conv_c, ssm_c = kv_caches[f"model.layers.{l}.self_attn"]
        hf_conv = core.out_cache(out).layers[l].conv_states[0][0]
        hf_S = core.out_cache(out).layers[l].recurrent_states[0][0]
        kw1 = m.layers[l].self_attn.conv_kernel_size - 1
        if dim_first:
            assert torch.allclose(conv_c[2, :, :kw1], hf_conv[:, -kw1:].float(), atol=1e-5)
            if num_spec > 0:
                assert (conv_c[2, :, kw1:] == 0).all()
        else:
            assert torch.allclose(conv_c[2, :kw1, :].T, hf_conv[:, -kw1:].float(), atol=1e-5)
            if num_spec > 0:
                assert (conv_c[2, kw1:, :] == 0).all()
        assert _close_rel(ssm_c[2], hf_S.transpose(-1, -2), rtol=1e-4)
        assert (conv_c[0] == sentinel).all() and (ssm_c[0] == sentinel).all()


def test_tp2_kda_head_sharding_and_mla_replication():
    """TP=2 slices [q|k|v] conv sections independently and S by heads, while replicating MLA identically."""
    m = _tiny_glm5next(seed=3)
    ids = torch.randint(1, 101, (1, 16))
    _, full_taps = _record_glm5next_taps(m, ids)
    kv_cfg = _make_glm5next_kv_cache_config()

    # Reference TP=1
    kv_full, _ = _alloc_glm5next_caches(m, tp_size=1)
    c_full = _attach_connector(m, kv_cfg, tp_rank=0, tp_size=1)
    c_full.register_kv_caches(kv_full)
    c_full.tap_stream_fn = lambda _ids, _cs: [(0, full_taps)]
    blocks = ([1], [2, 3, 4, 5], [1, 2], [1])
    c_full.bind_connector_metadata(C.KdaMlaMeta(requests=[C._KdaMlaReq(token_ids=ids[0].tolist(), block_ids=blocks)]))
    c_full.start_load_kv(forward_context=None)

    # TP=2 ranks 0 and 1
    rank_kvs = []
    for r in (0, 1):
        kv_r, _ = _alloc_glm5next_caches(m, tp_size=2)
        c_r = _attach_connector(m, kv_cfg, tp_rank=r, tp_size=2)
        c_r.register_kv_caches(kv_r)
        c_r.tap_stream_fn = lambda _ids, _cs: [(0, full_taps)]
        c_r.bind_connector_metadata(C.KdaMlaMeta(requests=[C._KdaMlaReq(token_ids=ids[0].tolist(), block_ids=blocks)]))
        c_r.start_load_kv(forward_context=None)
        rank_kvs.append(kv_r)

    # MLA + indexer caches replicated identically
    for name in (
        "model.layers.1.self_attn",
        "model.layers.1.self_attn.indexer.k_cache",
        "model.layers.1.self_attn.indexer.tail_cache",
    ):
        assert torch.equal(rank_kvs[0][name], kv_full[name])
        assert torch.equal(rank_kvs[1][name], kv_full[name])

    # KDA conv [q|k|v] and transposed S reassemble identically to TP=1
    local_c = (m.config.linear_num_heads // 2) * m.config.linear_head_dim
    for l in (0, 2):
        conv_full, ssm_full = kv_full[f"model.layers.{l}.self_attn"]
        c0, s0 = rank_kvs[0][f"model.layers.{l}.self_attn"]
        c1, s1 = rank_kvs[1][f"model.layers.{l}.self_attn"]
        # SD layout [slots, kw1, 3*local_c]
        q_full = torch.cat([c0[1, :, :local_c], c1[1, :, :local_c]], dim=-1)
        k_full = torch.cat([c0[1, :, local_c : 2 * local_c], c1[1, :, local_c : 2 * local_c]], dim=-1)
        v_full = torch.cat([c0[1, :, 2 * local_c :], c1[1, :, 2 * local_c :]], dim=-1)
        reassembled_conv = torch.cat([q_full, k_full, v_full], dim=-1)
        assert torch.equal(reassembled_conv, conv_full[1])
        assert torch.equal(torch.cat([s0[1], s1[1]], dim=0), ssm_full[1])


def test_rope_mla_and_per_token_dsa_interleaved_pairs_paged():
    """RoPE MLA + per-token DSA (GlmMoeDsa, qk_rope_head_dim > 0) writes interleaved pairs layout across chunks."""
    pytest.importorskip("transformers.models.glm_moe_dsa")
    from test_hybrid_cpu import _record_taps, _tiny_glm

    dec = _tiny_glm("dsa", 0)
    T = 15
    ids = torch.randint(0, 101, (1, T))
    given = _record_taps(dec, ids)
    ref_pairs = G.rows(dec, given, torch.arange(T), layout="pairs")
    ref_hf = G.rows(dec, given, torch.arange(T), layout="hf")

    class MLAAttentionSpec:
        def __init__(self, bs, tps=1):
            self.block_size = bs
            self.tokens_per_state = tps

    bs = 4
    n_layers = len(dec.layers)
    kv_cfg = NS(
        kv_cache_groups=[
            NS(kv_cache_spec=MLAAttentionSpec(bs, 1), layer_names=[f"model.layers.{l}.self_attn" for l in range(n_layers)]),
            NS(
                kv_cache_spec=MLAAttentionSpec(bs, 1),
                layer_names=[f"model.layers.{l}.self_attn.indexer.k_cache" for l in range(n_layers)],
            ),
        ]
    )
    conn = C.KdaMlaCrossModelConnector(_make_fake_vllm_config(), C.KVConnectorRole.WORKER, kv_cfg)
    conn.target_layers = {l: dec.layers[l].self_attn for l in range(n_layers)}
    conn.layer_kinds = {l: "mla" for l in range(n_layers)}
    conn.rotary_fn = lambda pos: G.cos_sin(dec, pos)

    R = dec.layers[0].self_attn.kv_lora_rank
    r = dec.layers[0].self_attn.qk_rope_head_dim
    di = dec.layers[0].self_attn.indexer.head_dim
    kv = {}
    for l in range(n_layers):
        kv[f"model.layers.{l}.self_attn"] = torch.full((8, bs, R + r), -3.0)
        kv[f"model.layers.{l}.self_attn.indexer.k_cache"] = torch.full((8, bs, di), -3.0)
    conn.register_kv_caches(kv)

    # Stream in chunks 6 + 6 + 3 with non-contiguous blocks
    def stream_fn(_ids, _cs):
        for c0, c1 in ((0, 6), (6, 12), (12, 15)):
            yield c0, {
                l: {"ckv": given[l]["ckv"].reshape(T, -1)[c0:c1], "ik": given[l]["ik"].reshape(T, -1)[c0:c1]}
                for l in range(n_layers)
            }

    mla_blks = [5, 1, 7, 2]
    idx_blks = [6, 3, 0, 4]
    conn.tap_stream_fn = stream_fn
    conn.bind_connector_metadata(
        C.KdaMlaMeta(requests=[C._KdaMlaReq(token_ids=ids[0].tolist(), block_ids=(mla_blks, idx_blks))])
    )
    conn.start_load_kv(forward_context=None)

    for l in range(n_layers):
        mla_c = kv[f"model.layers.{l}.self_attn"]
        idx_c = kv[f"model.layers.{l}.self_attn.indexer.k_cache"]
        got_mla = torch.stack([mla_c[mla_blks[p // bs], p % bs] for p in range(T)])
        got_idx = torch.stack([idx_c[idx_blks[p // bs], p % bs] for p in range(T)])
        assert torch.allclose(got_mla, ref_pairs[l]["mla"], atol=1e-5), l
        assert torch.allclose(got_idx, ref_pairs[l]["idx"], atol=1e-5), l
        assert not torch.allclose(got_mla[:, R:], ref_hf[l]["mla"][:, R:], atol=1e-3)


def test_scheduler_prefix_caching_guard_map_once_and_tail():
    # enable_prefix_caching=True must fail closed
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        C.KdaMlaCrossModelConnector(
            _make_fake_vllm_config(enable_prefix_caching=True), C.KVConnectorRole.SCHEDULER
        )

    conn = C.KdaMlaCrossModelConnector(
        _make_fake_vllm_config(extra={"min_len": 16, "tail": 4, "tail_frac": 0.25, "map_once": 1}),
        C.KVConnectorRole.SCHEDULER,
    )
    base_prompt = list(range(100, 140))  # n=40 -> tail=4 -> m=36
    req1 = NS(request_id="r1", prompt_token_ids=base_prompt, kv_transfer_params=None)
    m1, async_load = conn.get_num_new_matched_tokens(req1, 0)
    assert m1 == 36 and async_load is False
    # Repeated scheduler poll returns identical decision
    assert conn.get_num_new_matched_tokens(req1, 0) == (36, False)
    conn.update_state_after_alloc(req1, None, m1)
    meta = conn.build_connector_meta(
        NS(scheduled_new_reqs=[NS(req_id="r1", prompt_token_ids=base_prompt, block_ids=([1], [2, 3]))])
    )
    assert len(meta.requests) == 1 and len(meta.requests[0].token_ids) == 36

    # Later turn with changed final 2 tokens of turn 1 + new tokens reuses exact prefix length 36
    turn2 = base_prompt[:-2] + [999, 998] + list(range(200, 230))
    req2 = NS(request_id="r2", prompt_token_ids=turn2, kv_transfer_params=None)
    assert conn.get_num_new_matched_tokens(req2, 0) == (36, False)
    assert conn._mstats["later_n"] == 1

    # Per-request kvx_tail cap (clamped to tail_frac * n = 10)
    conn2 = C.KdaMlaCrossModelConnector(
        _make_fake_vllm_config(extra={"min_len": 16, "tail": 4, "tail_frac": 0.25, "map_once": 0}),
        C.KVConnectorRole.SCHEDULER,
    )
    req3 = NS(request_id="r3", prompt_token_ids=base_prompt, kv_transfer_params={"kvx_tail": 20})
    assert conn2.get_num_new_matched_tokens(req3, 0) == (30, False)
    assert conn2.request_finished(req3, None) == (False, None)
    assert "r3" not in conn2._m_req


def test_fail_closed_guards():
    # 1. uint8 FP8 MLA cache fails closed without quantizer, succeeds with explicit quantizer
    u8_mla = torch.zeros((4, 4, 656), dtype=torch.uint8)
    rows = torch.randn(5, 32)
    with pytest.raises(ValueError, match="mla_quantizer"):
        C.write_mla_rows(u8_mla, [0, 1], 0, rows, 4)

    called = []
    C.write_mla_rows(u8_mla, [0, 1], 0, rows, 4, quantizer=lambda *a: called.append(len(a)))
    assert called == [5]

    # 2. uint8 indexer cache fails closed without quantizer
    u8_idx = torch.zeros((4, 4, 132), dtype=torch.uint8)
    with pytest.raises(ValueError, match="idx_quantizer"):
        C.write_indexer_rows(u8_idx, [0, 1], 0, torch.randn(3, 16), 4, tokens_per_state=4)

    # 3. OOB block ID fails closed
    f_mla = torch.zeros((2, 4, 32))
    with pytest.raises(ValueError, match="out of range"):
        C.write_mla_rows(f_mla, [0, 5], 0, torch.randn(5, 32), 4)

    # 4. KDA conv state_w < Kw-1 fails closed
    with pytest.raises(ValueError, match="incompatible"):
        C.write_kda_state(torch.zeros((2, 2, 12)), torch.zeros((2, 1, 4, 4)), 0, torch.zeros((12, 3)), torch.zeros((1, 4, 4)))

    # 5. kpool > 1 without ig gate tap fails closed
    m = _tiny_glm5next(seed=4, kpool=4)
    with pytest.raises(ValueError, match="gate tap 'ig'"):
        C.mla_rows_from_taps(m.layers[1].self_attn, torch.randn(4, 32), ik=torch.randn(4, 16), ig=None)

    # 6. Duplicate cache registration fails closed
    conn = C.KdaMlaCrossModelConnector(_make_fake_vllm_config(), C.KVConnectorRole.WORKER)
    with pytest.raises(ValueError, match="duplicate cache registration"):
        conn.register_kv_caches({"a.layers.1.self_attn": torch.zeros(1), "b.layers.1.self_attn": torch.zeros(1)})

    # 7. Short q tap fails closed through connector
    ids = torch.randint(1, 101, (1, 10))
    _, full_taps = _record_glm5next_taps(m, ids)
    bad_taps = {**full_taps, 0: {**full_taps[0], "q": full_taps[0]["q"][-1:]}}
    kv_cfg = _make_glm5next_kv_cache_config()
    kv_caches, _ = _alloc_glm5next_caches(m)
    conn2 = _attach_connector(m, kv_cfg)
    conn2.register_kv_caches(kv_caches)
    conn2.tap_stream_fn = lambda _ids, _cs: [(0, bad_taps)]
    conn2.bind_connector_metadata(
        C.KdaMlaMeta(requests=[C._KdaMlaReq(token_ids=ids[0].tolist(), block_ids=([1], [1, 2, 3], [1, 2], [1]))])
    )
    with pytest.raises(ValueError, match="q tap needs"):
        conn2.start_load_kv(forward_context=None)
