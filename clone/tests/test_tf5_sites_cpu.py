"""Cache-name sites on real transformers outputs (CPU, tiny random Qwen3).

transformers >= 5.26 model outputs hold the cache in `cache`; `.past_key_values` is a deprecated alias (conftest makes a
read raise in tests) and a `past_key_values=` forward kwarg warns (FutureWarning). Each test below runs one kvx site on
a real model with warnings as errors, so a site that goes back to the old name fails here. Sites no CPU test can run
(GPU scripts) are covered by the source lint at the end."""
import ast
import gc
import os
import sys
import warnings

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvx import core  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _tiny(seed=0, layers=2, kv_heads=2):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=kv_heads, head_dim=16, max_position_embeddings=256)
    return Qwen3ForCausalLM(cfg).eval()


@pytest.fixture
def strict():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def test_capture_kv_reads_real_output(strict):
    m = _tiny()
    ids = torch.randint(0, 97, (2, 9), generator=torch.Generator().manual_seed(1))
    cs, ss = core.rope_cos_sin(m, 9, "cpu")
    Ks, Vs, logits = core.capture_kv(m, ids, cs, ss)
    assert Ks.shape == Vs.shape == (2, 2, 2, 9, 16)
    from transformers import DynamicCache
    with torch.no_grad():
        ref = core.cache_layers(core.out_cache(m(input_ids=ids, **core.ckw(DynamicCache()), use_cache=True)))
    for l, (k, v) in enumerate(ref):
        assert torch.equal(Vs[l], v)
        assert torch.allclose(core.rope(Ks[l].float(), cs[:9], ss[:9]), k.float(), atol=3e-2)


def test_dec_forward_reads_real_output(strict):
    from kvx import hybrid
    m = _tiny()
    ids = torch.randint(0, 97, (1, 7), generator=torch.Generator().manual_seed(2))
    logits, cache = hybrid.Dec(m).forward(ids, keep=1)
    with torch.no_grad():
        ref = m(input_ids=ids).logits[:, -1:]
    assert torch.allclose(logits, ref, atol=1e-5)
    lay = core.cache_layers(cache)
    assert len(lay) == 2 and lay[0][0].shape[-2] == 7


def test_write_result_closes_both_files(tmp_path, monkeypatch):
    from kvx import glm_gate
    import builtins
    opened = []

    def track(*a, **k):
        f = builtins.open(*a, **k)
        opened.append(f)
        return f
    monkeypatch.setattr(glm_gate, "open", track, raising=False)
    monkeypatch.setattr(glm_gate, "LOG", ["a", "b"])
    out = str(tmp_path / "r.json")
    res = dict(x=1)
    glm_gate._write_result(res, out, 0.0)
    assert len(opened) == 2 and all(f.closed for f in opened)
    assert [f.name for f in opened] == [out, str(tmp_path / "r.log.txt")]
    import json
    with builtins.open(out) as f:
        got = json.load(f)
    assert got["x"] == 1 and got["log"] == ["a", "b"] and got["t_total_s"] > 0
    with builtins.open(tmp_path / "r.log.txt") as f:
        assert f.read() == "a\nb\n"


def test_write_result_leaves_no_unclosed_file(tmp_path, monkeypatch):
    from kvx import glm_gate
    monkeypatch.setattr(glm_gate, "LOG", ["z"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gc.collect()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            glm_gate._write_result({}, str(tmp_path / "q.json"), 0.0)
            gc.collect()
    assert not [x for x in w if issubclass(x.category, ResourceWarning)]


class _Tok:
    bos_token_id, pad_token_id, name_or_path = None, 0, "tiny-char"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + (ord(ch) % 90) for ch in text]}


def test_bench_score_item_mapped_path_runs_strict(strict):
    """Identity map with S == T: the mapped-cache path must score like the native model (same tokens)."""
    from kvx import bench
    m = _tiny()
    cs, ss = core.rope_cos_sin(m, 64, "cpu")
    ctx, conts = "the cat sat on", [" a mat", " the dog"]
    ident = lambda Ks, Vs: (Ks, Vs)  # noqa: E731
    got = bench.score_item(_Tok(), m, m, ctx, conts, ident, cs, ss, cs, ss, "cpu")
    ref = bench.score_item(_Tok(), m, m, ctx, conts, "native", cs, ss, cs, ss, "cpu")
    assert len(got) == 2
    for g, r in zip(got, ref):
        assert abs(g - r) < 0.05 * max(1.0, abs(r)), (got, ref)


def test_distill_train_runs_strict(strict):
    from kvx import distill
    S, T = _tiny(0, 2, 2), _tiny(1, 3, 2)
    for p in list(S.parameters()) + list(T.parameters()):
        p.requires_grad_(False)
    Hs, D, Ht = 2, 16, 2
    g = torch.Generator().manual_seed(1)
    mk, mv = [], []
    for l in range(3):
        sel = [l % 2, (l + 1) % 2]
        for out in (mk, mv):
            out.append(dict(sel=sel, W=torch.randn(len(sel) * Hs * D, Ht * D, generator=g) * 0.2,
                            b=torch.zeros(Ht * D), mu=torch.zeros(Ht * D), H=Ht, D=D))
    P, L = 12, 20
    docs = torch.randint(0, 97, (4, L), generator=torch.Generator().manual_seed(2))
    cs, ss = core.rope_cos_sin(S, L, "cpu")
    ct, st = core.rope_cos_sin(T, L, "cpu")
    torch.manual_seed(3)
    rk, rv, hist = distill.train(S, T, mk, mv, docs, P, cs, ss, ct, st, rank=4, steps=2, bs=2, log=lambda *a: None)
    assert len(hist) == 2 and all(torch.isfinite(torch.tensor(hist)))


# Sites that only run on GPU or in a remote image: no read of the deprecated output alias. An attribute read
# `<expr>.past_key_values` / `.cache_params` (Load) fails; assignments (fake outputs in tests) and kwargs are fine.
LINT_DIRS = ("kvx", "research", "tools")
LINT_ALLOW = {
    "tools/fit_target_check.py",  # runs in the remote image pinned to transformers 4.56.2 (no `cache` field)
}


def _alias_reads(path):
    with open(path) as f:
        tree = ast.parse(f.read(), path)
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load)
            and n.attr in ("past_key_values", "cache_params")]


def test_no_deprecated_alias_reads_in_sources():
    bad = []
    for d in LINT_DIRS:
        for dp, _, fs in os.walk(os.path.join(ROOT, d)):
            for f in fs:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
                if rel in LINT_ALLOW:
                    continue
                bad += [f"{rel}:{n}" for n in _alias_reads(p)]
    assert not bad, bad


def test_alias_lint_sees_a_read(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("out = m(x)\nc = out.past_key_values\nd = getattr(out, 'cache')\nout.cache_params = 1\n")
    assert _alias_reads(str(p)) == [2]
