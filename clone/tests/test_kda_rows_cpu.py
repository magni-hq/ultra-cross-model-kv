"""CPU oracle: KDA cache (conv + recurrent state) built from tap outputs (kvx.kda_rows) == what HF caches natively
for a tiny GLM-5.3-Flash-shaped hybrid (KDA + MLA/DSA layers)."""
import inspect

import pytest
import torch

pytest.importorskip("transformers.models.glm5_next")
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig  # noqa: E402
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel  # noqa: E402

from kvx import core  # noqa: E402
from kvx import kda_rows as K  # noqa: E402

TAPS = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "b": "b_proj", "f_a": "forget_gate.f_a_proj"}


def _tiny(seed):
    torch.manual_seed(seed)
    cfg = Glm5NextTextConfig(
        vocab_size=101, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=4, n_routed_experts=4, num_experts_per_tok=2, kv_lora_rank=32,
        q_lora_rank=48, v_head_dim=16, qk_nope_head_dim=16, index_topk=32, index_kpool=16, index_head_dim=16,
        index_n_heads=2, linear_head_dim=16, linear_num_heads=4, max_position_embeddings=256, pad_token_id=0,
        layer_types=["linear_attention", "indexed_attention", "linear_attention"],
        mlp_layer_types=["dense", "dense", "sparse"])
    m = Glm5NextTextModel(cfg).eval()
    with torch.no_grad():
        for l in _kda(m):
            fg = m.layers[l].self_attn.forget_gate
            fg.A_log.normal_(0, 0.5)  # default init leaves A_log at 0: make the per-head decay rate non-trivial
            fg.dt_bias.normal_(0, 0.5)
            attn = m.layers[l].self_attn
            for mod in (attn.q_proj, attn.k_proj, attn.v_proj, attn.b_proj, fg.f_a_proj, fg.f_b_proj):
                mod.weight.normal_(0, 0.3)  # default 0.02 init leaves S ~1e-3: absolute tolerances would be vacuous
    return m


def _kda(m):
    return [i for i, t in enumerate(m.config.layer_types) if t == "linear_attention"]


def _cache_kw(m):
    params = inspect.signature(m.forward).parameters
    return "cache" if ("cache" in params and "past_key_values" not in params) else "past_key_values"


def _forward_taps(m, ids, cache=None):
    got, hooks = {}, []
    for l in _kda(m):
        attn = m.layers[l].self_attn
        for name, path in TAPS.items():
            mod = attn.get_submodule(path)
            hooks.append(mod.register_forward_hook(
                lambda _m, _i, o, l=l, name=name: got.setdefault(l, {}).__setitem__(name, o[0].detach().clone())))
    try:
        out = m(ids, **{_cache_kw(m): cache}, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    return out, got


def _close(a, b, rtol=1e-4):
    return (a - b.float()).abs().max() <= rtol * b.float().abs().max()


def _native(cache, l):
    lay = cache.layers[l]
    return lay.conv_states[0][0], lay.recurrent_states[0][0]


def test_state_from_taps_matches_hf_cache_after_prefill():
    m = _tiny(0)
    ids = torch.randint(1, 101, (1, 29))
    out, taps = _forward_taps(m, ids)
    for l in _kda(m):
        got = K.layer_state(m.layers[l].self_attn, taps[l])
        conv, S = _native(core.out_cache(out), l)
        kw1 = got["conv"].shape[1]
        assert torch.allclose(got["conv"], conv[:, -kw1:].float(), atol=1e-6), l
        assert _close(got["S"], S), (l, (got["S"] - S).abs().max())
        assert S.abs().max() > 1e-2  # far above fp32 noise, so the relative check bites


def test_state_continues_across_a_split_like_hf():
    m = _tiny(1)
    ids = torch.randint(1, 101, (1, 40))
    P = 26
    out1, t1 = _forward_taps(m, ids[:, :P])
    out2, t2 = _forward_taps(m, ids[:, P:], cache=core.out_cache(out1))
    for l in _kda(m):
        attn = m.layers[l].self_attn
        a = K.layer_state(attn, t1[l])
        b = K.layer_state(attn, {**t2[l], "q": t2[l]["q"][-3:]}, conv=a["conv"], S=a["S"])  # q tail only
        conv, S = _native(core.out_cache(out2), l)
        assert torch.allclose(b["conv"], conv[:, -b["conv"].shape[1]:].float(), atol=1e-6), l
        assert _close(b["S"], S), (l, (b["S"] - S).abs().max())


def test_injected_state_reproduces_native_continuation_and_wrong_taps_do_not():
    m = _tiny(2)
    ids = torch.randint(1, 101, (1, 34))
    P = 30
    ref = m(ids).last_hidden_state[:, P:]
    out, taps = _forward_taps(m, ids[:, :P])

    def cont(edit):
        _, again = _forward_taps(m, ids[:, :P])  # a fresh native cache to overwrite
        cache = core.out_cache(_)
        for l in _kda(m):
            st = K.layer_state(m.layers[l].self_attn, edit(taps[l]))
            lay = cache.layers[l]
            lay.conv_states[0][0, :, -st["conv"].shape[1]:] = st["conv"].to(lay.conv_states[0].dtype)
            lay.recurrent_states[0][0] = st["S"].to(lay.recurrent_states[0].dtype)
        return m(ids[:, P:], **{_cache_kw(m): cache}, use_cache=True).last_hidden_state

    good = cont(lambda d: d)
    assert _close(good, ref, 1e-4), (good - ref).abs().max()
    bad = cont(lambda d: {**d, "b": d["b"] + 2.0})  # wrong beta tap: the writer must not hide it
    assert (bad - ref).abs().max() > 1e-2 * ref.abs().max()


def test_q_tail_too_short_fails_closed():
    m = _tiny(3)
    ids = torch.randint(1, 101, (1, 12))
    _, taps = _forward_taps(m, ids)
    l = _kda(m)[0]
    with pytest.raises(ValueError):
        K.layer_state(m.layers[l].self_attn, {**taps[l], "q": taps[l]["q"][-1:]})


@pytest.mark.parametrize("P", [37, 39])  # 3-token and 1-token continuations (1 < kernel - 1 exercises the short-tail branch)
def test_short_continuation_reads_the_carried_conv_state(P):
    """With strong decay a long second chunk washes out its first K-1 tokens, so only a short one shows whether the
    k/v conv of the continuation really reads the carried conv tail."""
    m = _tiny(1)
    ids = torch.randint(1, 101, (1, 40))
    out1, t1 = _forward_taps(m, ids[:, :P])
    out2, t2 = _forward_taps(m, ids[:, P:], cache=core.out_cache(out1))
    for l in _kda(m):
        attn = m.layers[l].self_attn
        a = K.layer_state(attn, t1[l])
        b = K.layer_state(attn, t2[l], conv=a["conv"], S=a["S"])
        conv, S = _native(core.out_cache(out2), l)
        assert torch.allclose(b["conv"], conv[:, -b["conv"].shape[1]:].float(), atol=1e-6), l
        assert _close(b["S"], S), (l, (b["S"] - S).abs().max())
