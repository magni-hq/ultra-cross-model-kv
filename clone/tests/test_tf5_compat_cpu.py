"""CPU tests for the transformers 5.20 <-> 5.26 compatibility layer: the cache kwarg name (core._cache_kw / ckw /
call_cache / out_cache), place_on's hooks, TextLM.forward's dual kwarg and dual output, apply_yarn's two config
styles, and glm_gate.snapshot / glm_gate.mem closing the files they read. No module is reloaded: each test calls the function directly."""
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


# ---------------------------------------------------------------- falsy caches, precedence, non-dataclass outputs

class _Falsy:
    """A cache object that is falsy (like an empty transformers DynamicCache: __len__ == 0)."""

    def __len__(self):
        return 0


def _falsy_caches():
    from transformers import DynamicCache
    d = DynamicCache()
    assert not d  # the reason every cache test must be `is not None`
    return [d, _Falsy()]


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
def test_call_cache_returns_falsy_cache(monkeypatch, kw):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    for c in _falsy_caches():
        assert core.call_cache({"cache": c}) is c
        assert core.call_cache({"past_key_values": c}) is c
        assert core.call_cache({"cache": None, "past_key_values": c}) is c
        assert core.call_cache({"past_key_values": None, "cache": c}) is c


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
def test_call_cache_both_set_installed_name_wins(monkeypatch, kw):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    a, b = object(), object()
    want = a if kw == "cache" else b
    assert core.call_cache({"cache": a, "past_key_values": b}) is want
    assert core.call_cache({"past_key_values": b, "cache": a}) is want


def test_out_cache_returns_falsy_cache():
    for c in _falsy_caches():
        assert core.out_cache(SimpleNamespace(cache=c, past_key_values="other")) is c
        assert core.out_cache(SimpleNamespace(past_key_values=c)) is c
        assert core.out_cache(_OutCache(cache=c)) is c


class _OutCacheStrict(_OutCache):
    """A transformers 5.26 style output: `cache` field plus a deprecated past_key_values alias that logs on read."""

    @property
    def past_key_values(self):
        raise AssertionError("read the deprecated past_key_values alias of a 5.26 output")


_OutCacheStrict = dataclasses.dataclass(_OutCacheStrict)


def test_out_cache_never_reads_deprecated_alias_on_cache_dataclass():
    assert core.out_cache(_OutCacheStrict(cache=None)) is None
    c = object()
    assert core.out_cache(_OutCacheStrict(cache=c)) is c


def test_out_cache_installed_output_no_deprecation_log(caplog):
    from transformers.modeling_outputs import BaseModelOutputWithPast as O
    caplog.set_level("DEBUG")
    o = O(last_hidden_state=torch.zeros(1))
    assert core.out_cache(o) is None
    assert not [r for r in caplog.records if "deprecated" in r.getMessage()], [r.getMessage() for r in caplog.records]


def test_out_cache_non_dataclass_output_falls_back():
    class Plain:  # has a `cache` attribute but is not a dataclass: cache=None must fall through to past_key_values
        cache = None

        def __init__(self, pkv):
            self.past_key_values = pkv

    b = object()
    assert core.out_cache(Plain(b)) is b


def test_cache_kw_non_dataclass_output_class(monkeypatch):
    m = types.ModuleType("transformers.modeling_outputs")

    class BaseModelOutputWithPast:  # a `cache` attribute but no dataclass fields -> not the 5.26 output
        cache = None
        past_key_values = None

    m.BaseModelOutputWithPast = BaseModelOutputWithPast
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", m)
    assert core._cache_kw() == "past_key_values"


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
@pytest.mark.parametrize("out_field", ["cache", "past_key_values"])
def test_place_on_moves_falsy_cache(monkeypatch, kw, out_field):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    moved = []
    monkeypatch.setattr(core, "_move_cache", lambda c, dev: moved.append((c, str(dev))))
    m = core.place_on(_Echo(out_field), "cpu", "meta")
    x = torch.ones(1, 3, dtype=torch.long)
    for c in _falsy_caches():
        moved.clear()
        m(input_ids=x, cache=None, past_key_values=c)
        assert [(o is c, d) for o, d in moved] == [(True, "cpu"), (True, "meta")]


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
@pytest.mark.parametrize("out_cls", [_OutCache, _OutPkv])
def test_textlm_forward_passes_falsy_cache(monkeypatch, kw, out_cls):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    lm, inner = _textlm(out_cls)
    x = torch.ones(1, 2, dtype=torch.long)
    for c in _falsy_caches():
        for call in ({"past_key_values": c}, {"cache": c}, {"cache": None, "past_key_values": c}):
            inner.calls.clear()
            out = lm(input_ids=x, **call)
            assert inner.calls[0][kw] is c
            assert out.cache[1] is c and out.past_key_values[1] is c


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
def test_textlm_forward_both_set_installed_name_wins(monkeypatch, kw):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    lm, inner = _textlm(_OutPkv)
    a, b = object(), object()
    lm(input_ids=torch.ones(1, 2, dtype=torch.long), cache=a, past_key_values=b)
    assert inner.calls[0][kw] is (a if kw == "cache" else b)


class _InnerPlain(torch.nn.Module):
    """Inner model whose output is not a dataclass (a namespace with cache=None and past_key_values set)."""

    def forward(self, input_ids=None, **kw):
        return SimpleNamespace(last_hidden_state=torch.ones(1, input_ids.shape[1], 4), cache=None,
                               past_key_values=("out", core.call_cache(kw)))


def test_textlm_forward_reads_non_dataclass_output():
    lm, _ = _textlm(_OutPkv)
    lm.model = _InnerPlain()
    obj = object()
    out = lm(input_ids=torch.ones(1, 2, dtype=torch.long), past_key_values=obj)
    assert out.cache == ("out", obj) and out.past_key_values == ("out", obj)


def test_textlm_forward_cache_dataclass_never_reads_alias():
    lm, _ = _textlm(_OutCacheStrict)
    out = lm(input_ids=torch.ones(1, 2, dtype=torch.long))
    assert out.cache == ("out", None) and out.past_key_values == ("out", None)


# ---------------------------------------------------------------- glm_gate.mem cgroup read

def test_mem_reads_cgroup_file_and_closes_it(tmp_path, monkeypatch):
    v2, v1 = tmp_path / "memory.current", tmp_path / "memory.usage_in_bytes"
    v1.write_text("3000000000\n")
    monkeypatch.setattr(glm_gate, "CGROUP_MEM", (str(v2), str(v1)))  # v2 absent -> v1
    leaks = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: leaks.append(u))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        info = glm_gate.mem("t")
        gc.collect()
    assert "err" not in info, info
    assert info["cgroup_gb"] == 3.0
    assert not [u for u in leaks if isinstance(u.exc_value, ResourceWarning)], leaks
    v2.write_text("2000000000\n")  # v2 present -> v2 wins
    assert glm_gate.mem("t")["cgroup_gb"] == 2.0


def test_mem_without_cgroup_files(tmp_path, monkeypatch):
    monkeypatch.setattr(glm_gate, "CGROUP_MEM", (str(tmp_path / "a"), str(tmp_path / "b")))
    info = glm_gate.mem("t")
    assert "err" not in info and "cgroup_gb" not in info


# ---------------------------------------------------------------- mgate2 l.236087: raw output caches, hooks, defaults

class _InnerRaw(torch.nn.Module):
    """Inner model returning `make(c)` as its output, c being the cache it was called with (no wrapping)."""

    def __init__(self, make):
        super().__init__()
        self.make = make

    def forward(self, input_ids=None, **kw):
        return self.make(core.call_cache(kw), torch.ones(1, input_ids.shape[1], 4))


def _textlm_raw(make):
    lm, _ = _textlm(_OutPkv)
    lm.model = _InnerRaw(make)
    return lm


def test_textlm_non_dataclass_output_prefers_set_cache():
    a, b = object(), object()
    lm = _textlm_raw(lambda c, h: SimpleNamespace(last_hidden_state=h, cache=a, past_key_values=b))
    out = lm(input_ids=torch.ones(1, 2, dtype=torch.long))
    assert out.cache is a and out.past_key_values is a


def test_textlm_cache_dataclass_none_stays_none():
    lm = _textlm_raw(lambda c, h: _OutCacheStrict(last_hidden_state=h, cache=None))
    out = lm(input_ids=torch.ones(1, 2, dtype=torch.long))
    assert out.cache is None and out.past_key_values is None


@pytest.mark.parametrize("out_cls", [_OutCache, _OutCacheStrict, _OutPkv])
def test_textlm_returns_raw_falsy_cache(out_cls):
    f = "cache" if "cache" in out_cls.__dataclass_fields__ else "past_key_values"
    lm = _textlm_raw(lambda c, h: out_cls(last_hidden_state=h, **{f: c}))
    for c in _falsy_caches():
        out = lm(input_ids=torch.ones(1, 2, dtype=torch.long), **core.ckw(c))
        assert out.cache is c and out.past_key_values is c


def test_textlm_non_dataclass_output_falsy_cache_field_none():
    for c in _falsy_caches():
        lm = _textlm_raw(lambda _c, h: SimpleNamespace(last_hidden_state=h, cache=None, past_key_values=c))
        assert lm(input_ids=torch.ones(1, 2, dtype=torch.long)).cache is c


def test_out_cache_cache_dataclass_returns_field_as_is():
    for c in _falsy_caches() + [None, object()]:
        assert core.out_cache(_OutCacheStrict(cache=c)) is c


class _EchoStrict(torch.nn.Module):
    """Returns a 5.26 style output dataclass carrying `value` in its cache field (alias read raises)."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, input_ids=None, **kw):
        o = _OutCacheStrict(cache=self.value)
        o.logits = input_ids.float()
        return o


@pytest.mark.parametrize("value", ["none", "falsy", "obj"])
def test_place_on_post_hook_cache_dataclass(monkeypatch, value):
    v = {"none": None, "falsy": _Falsy(), "obj": object()}[value]
    moved = []
    monkeypatch.setattr(core, "_move_cache", lambda c, dev: moved.append((c, str(dev))))
    core.place_on(_EchoStrict(v), "cpu", "meta")(input_ids=torch.ones(1, 2, dtype=torch.long))
    assert len(moved) == 2 and moved[1][0] is v and moved[1][1] == "meta"


@pytest.mark.parametrize("kw", ["cache", "past_key_values"])
def test_place_on_pre_hook_both_kwargs_installed_name_wins(monkeypatch, kw):
    monkeypatch.setattr(core, "CACHE_KW", kw)
    moved = []
    monkeypatch.setattr(core, "_move_cache", lambda c, dev: moved.append((c, str(dev))))
    a, b = object(), object()
    core.place_on(_Echo("cache"), "cpu", "meta")(input_ids=torch.ones(1, 2, dtype=torch.long), cache=a, past_key_values=b)
    want = a if kw == "cache" else b
    assert moved[0][0] is want and moved[0][1] == "cpu"


def test_snapshot_follows_ref_not_listing(tmp_path):
    rd = _hub(tmp_path)
    (rd / "snapshots" / "aaa" / "config.json").write_text("{}")  # listing alone would pick aaa
    assert glm_gate.snapshot("org/m", root=str(tmp_path)) == f"{rd}/snapshots/bbb"


def test_snapshot_ref_without_config_falls_back(tmp_path):
    rd = _hub(tmp_path)
    (rd / "refs" / "main").write_text("aaa\n")  # aaa has no config.json
    assert glm_gate.snapshot("org/m", root=str(tmp_path)) == f"{rd}/snapshots/bbb"


def test_cgroup_mem_default_paths():
    assert glm_gate.CGROUP_MEM == ("/sys/fs/cgroup/memory.current",  # cgroup v2
                                   "/sys/fs/cgroup/memory/memory.usage_in_bytes")  # cgroup v1


def test_mem_unpatched_reports_host_cgroup():
    info = glm_gate.mem("t")
    assert "err" not in info, info
    present = [f for f in glm_gate.CGROUP_MEM if __import__("os").path.exists(f)]
    assert ("cgroup_gb" in info) == bool(present)
    if present:
        assert isinstance(info["cgroup_gb"], float) and info["cgroup_gb"] > 0
