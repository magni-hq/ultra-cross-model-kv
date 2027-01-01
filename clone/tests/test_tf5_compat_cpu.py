"""CPU tests for the transformers 5.20 <-> 5.26 compatibility layer: the cache kwarg name (core._cache_kw / ckw /
call_cache / out_cache), place_on's hooks, TextLM.forward's dual kwarg and dual output, apply_yarn's two config
styles, and glm_gate.snapshot closing the refs file. No module is reloaded: each test calls the function directly."""
import dataclasses
import gc
import sys
import types
import warnings
from types import SimpleNamespace

import pytest
import torch

from kvx import core, glm_gate
from kvx.models import TextLM, apply_yarn


# ---------------------------------------------------------------- _cache_kw / call_cache / out_cache

def _fake_outputs_module(fields):
    m = types.ModuleType("transformers.modeling_outputs")
    m.BaseModelOutputWithPast = dataclasses.make_dataclass("BaseModelOutputWithPast", [(f, object, None) for f in fields])
    return m


def test_cache_kw_picks_cache_when_output_has_cache_field(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs",
                        _fake_outputs_module(["last_hidden_state", "cache", "hidden_states"]))
    assert core._cache_kw() == "cache"


def test_cache_kw_falls_back_without_cache_field(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs",
                        _fake_outputs_module(["last_hidden_state", "past_key_values", "hidden_states"]))
    assert core._cache_kw() == "past_key_values"


def test_cache_kw_falls_back_when_import_fails(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", None)  # import -> ImportError
    assert core._cache_kw() == "past_key_values"


def test_cache_kw_matches_installed_transformers():
    from transformers.modeling_outputs import BaseModelOutputWithPast as O
    want = "cache" if "cache" in O.__dataclass_fields__ else "past_key_values"
    assert core.CACHE_KW == want and core.ckw(7) == {want: 7}


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
def test_call_cache_first_non_none(monkeypatch, kw):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    obj = object()
    assert core.call_cache({"cache": None, "past_key_values": obj}) is obj
    assert core.call_cache({"past_key_values": None, "cache": obj}) is obj
    assert core.call_cache({"past_key_values": obj}) is obj
    assert core.call_cache({"cache": obj}) is obj
    assert core.call_cache({"cache": None, "past_key_values": None}) is None
    assert core.call_cache({}) is None


def test_out_cache_prefers_cache_field_then_past_key_values():
    a, b = object(), object()
    assert core.out_cache(SimpleNamespace(cache=a, past_key_values=b)) is a
    assert core.out_cache(SimpleNamespace(cache=None, past_key_values=b)) is b
    assert core.out_cache(SimpleNamespace(past_key_values=b)) is b
    assert core.out_cache(SimpleNamespace(cache=a)) is a
    assert core.out_cache(SimpleNamespace()) is None


# ---------------------------------------------------------------- place_on hooks

class _Echo(torch.nn.Module):
    """Returns the cache it was given on the output, under `out_field` only."""

    def __init__(self, out_field):
        super().__init__()
        self.out_field = out_field

    def forward(self, input_ids=None, **kw):
        c = core.call_cache(kw)
        return SimpleNamespace(logits=input_ids.float(), **{self.out_field: c})


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
@pytest.mark.parametrize("out_field", ["cache", "past_key_values"])
def test_place_on_moves_the_given_cache_both_ways(monkeypatch, kw, out_field):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    moved = []
    monkeypatch.setattr(core, "_move_cache", lambda c, dev: moved.append((c, str(dev))))
    m = core.place_on(_Echo(out_field), "cpu", "meta")
    obj = object()
    x = torch.ones(1, 3, dtype=torch.long)
    # the bug mgate2 found: an explicit cache=None hid past_key_values from the pre hook
    m(input_ids=x, cache=None, past_key_values=obj)
    assert moved == [(obj, "cpu"), (obj, "meta")]
    moved.clear()
    m(input_ids=x, **core.ckw(obj))
    assert moved == [(obj, "cpu"), (obj, "meta")]
    moved.clear()
    m(input_ids=x)
    assert moved == [(None, "cpu"), (None, "meta")]


def test_place_on_moves_tensors_to_model_device_and_logits_to_io(monkeypatch):
    seen = {}

    class M(torch.nn.Module):
        def forward(self, input_ids=None, **kw):
            seen["dev"] = input_ids.device
            return SimpleNamespace(logits=torch.zeros(1, 2), past_key_values=None)

    out = core.place_on(M(), "cpu", "meta")(input_ids=torch.ones(1, 2))
    assert seen["dev"] == torch.device("cpu") and out.logits.device == torch.device("meta")


# ---------------------------------------------------------------- TextLM.forward

@dataclasses.dataclass
class _OutCache:
    last_hidden_state: torch.Tensor = None
    cache: object = None
    hidden_states: object = None


@dataclasses.dataclass
class _OutPkv:
    last_hidden_state: torch.Tensor = None
    past_key_values: object = None
    hidden_states: object = None


class _Inner(torch.nn.Module):
    def __init__(self, out_cls):
        super().__init__()
        self.out_cls, self.calls = out_cls, []

    def forward(self, input_ids=None, **kw):
        self.calls.append(kw)
        h = torch.ones(input_ids.shape[0], input_ids.shape[1], 4)
        c = core.call_cache(kw)
        f = "cache" if "cache" in self.out_cls.__dataclass_fields__ else "past_key_values"
        return self.out_cls(last_hidden_state=h, **{f: ("out", c)}, hidden_states=("hs",))


def _textlm(out_cls, cap=None):
    inner = _Inner(out_cls)
    cg = SimpleNamespace(model=SimpleNamespace(language_model=inner), lm_head=torch.nn.Linear(4, 5, bias=False),
                         config=SimpleNamespace(text_config=SimpleNamespace(final_logit_softcapping=cap)))
    torch.nn.init.constant_(cg.lm_head.weight, 1.0)
    return TextLM(cg), inner


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
@pytest.mark.parametrize("out_cls", [_OutCache, _OutPkv])
def test_textlm_forward_accepts_either_kwarg_and_reads_either_output(monkeypatch, kw, out_cls):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    lm, inner = _textlm(out_cls)
    x = torch.ones(2, 3, dtype=torch.long)
    obj = object()
    for call in ({"past_key_values": obj}, {"cache": obj}, {"cache": None, "past_key_values": obj}):
        inner.calls.clear()
        out = lm(input_ids=x, **call)
        assert len(inner.calls) == 1
        got = inner.calls[0]
        assert got[kw] is obj  # passed on under the installed name only
        assert ({"cache", "past_key_values"} - {kw}).isdisjoint(got)
        assert got["use_cache"] is True and got["output_hidden_states"] is False
        assert out.cache == ("out", obj) and out.past_key_values == ("out", obj)
        assert out.hidden_states == ("hs",)
        assert out.logits.shape == (2, 3, 5) and torch.all(out.logits == 4.0)


def test_textlm_forward_logits_to_keep_and_softcap():
    lm, _ = _textlm(_OutPkv, cap=2.0)
    out = lm(input_ids=torch.ones(1, 6, dtype=torch.long), logits_to_keep=2)
    assert out.logits.shape == (1, 2, 5)
    assert torch.allclose(out.logits, torch.tanh(torch.tensor(4.0 / 2.0)) * 2.0)


# ---------------------------------------------------------------- apply_yarn

class _Tf4Cfg:
    """transformers 4 style: rope_scaling is a plain attribute."""

    def __init__(self, rope_parameters_raises=False):
        self.rope_theta = 1e6
        self.rope_scaling = None
        self.max_position_embeddings = 1
        self._raise = rope_parameters_raises
        self._rp = None

    @property
    def rope_parameters(self):
        return self._rp

    @rope_parameters.setter
    def rope_parameters(self, v):
        if self._raise:
            raise AttributeError("no rope_parameters on this version")
        self._rp = v


class _Tf5Cfg:
    """transformers 5 style: rope_scaling is a property alias whose setter must not be used (5.26 FutureWarning)."""

    def __init__(self):
        self.rope_parameters = {"rope_type": "default", "rope_theta": 5e5, "partial_rotary_factor": 0.5}
        self.max_position_embeddings = 1

    @property
    def rope_scaling(self):
        return self.rope_parameters

    @rope_scaling.setter
    def rope_scaling(self, v):
        raise AssertionError("apply_yarn must set rope_parameters on transformers 5, not rope_scaling")


def _yarn(theta):
    return {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 100, "rope_theta": theta}


@pytest.mark.parametrize("raises", [False, True])
def test_apply_yarn_tf4_sets_rope_scaling(raises):
    cfg = _Tf4Cfg(rope_parameters_raises=raises)
    assert apply_yarn(cfg, 4, 100) is cfg
    assert cfg.rope_scaling == _yarn(1e6)
    assert cfg.rope_parameters == (None if raises else _yarn(1e6))
    assert cfg.max_position_embeddings == 400


def test_apply_yarn_tf5_sets_rope_parameters_keeps_other_keys():
    cfg = _Tf5Cfg()
    apply_yarn(cfg, 4, 100)
    assert cfg.rope_parameters == dict(_yarn(5e5), partial_rotary_factor=0.5)
    assert cfg.max_position_embeddings == 400


def test_apply_yarn_uses_text_config():
    tc = _Tf4Cfg()
    cfg = SimpleNamespace(text_config=tc)
    apply_yarn(cfg, 4, 100)
    assert tc.rope_scaling == _yarn(1e6) and tc.max_position_embeddings == 400


# ---------------------------------------------------------------- glm_gate.snapshot

def _hub(tmp_path, ref=True):
    rd = tmp_path / "models--org--m"
    for h in ("aaa", "bbb"):
        (rd / "snapshots" / h).mkdir(parents=True)
    (rd / "snapshots" / "bbb" / "config.json").write_text("{}")
    if ref:
        (rd / "refs").mkdir()
        (rd / "refs" / "main").write_text("bbb\n")
    return rd


def test_snapshot_reads_ref_and_closes_the_file(tmp_path, monkeypatch):
    rd = _hub(tmp_path)
    leaks = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: leaks.append(u))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)  # an unclosed file -> unraisable ResourceWarning
        got = glm_gate.snapshot("org/m", root=str(tmp_path))
        gc.collect()
    assert got == f"{rd}/snapshots/bbb"
    assert not [u for u in leaks if isinstance(u.exc_value, ResourceWarning)], leaks


def test_snapshot_without_ref_picks_first_with_config(tmp_path):
    rd = _hub(tmp_path, ref=False)
    assert glm_gate.snapshot("org/m", root=str(tmp_path)) == f"{rd}/snapshots/bbb"


def test_snapshot_missing_raises(tmp_path):
    (tmp_path / "models--org--m" / "snapshots").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        glm_gate.snapshot("org/m", root=str(tmp_path))
