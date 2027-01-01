"""CPU: kvx.glm_gate selfcheck (tiny GLM pair): direct cache writer == override forward, whole gate flow runs, and the
selfcheck puts back every global it patches, also when the gate raises."""
import pytest

pytest.importorskip("transformers.models.glm_moe_dsa")


def _globals():
    import transformers
    from kvx import fa
    return fa._fa_func, transformers.AutoTokenizer.__dict__["from_pretrained"]


def _fa_state():
    from kvx import fa
    return fa.WINDOW, fa.FP8, dict(fa.STATS)


def test_glm_gate_selfcheck(monkeypatch, tmp_path):
    from kvx import glm_gate
    monkeypatch.setattr(glm_gate, "SPILL", str(tmp_path / "spill"))  # feature spill goes to pytest's tmp, not /tmp
    before = _globals()
    assert glm_gate.main(["--selfcheck", "1"]) == 0
    # the selfcheck stubs the tokenizer loader and kvx.fa's kernel lookup; later tests (test_hybrid_cpu) need the real ones
    after = _globals()
    assert after[0] is before[0] and after[1] is before[1]


def test_glm_gate_selfcheck_restores_globals_when_gate_raises(monkeypatch, tmp_path):
    from kvx import glm_gate
    monkeypatch.setattr(glm_gate, "SPILL", str(tmp_path / "spill"))
    before = _globals()

    def boom(ns):  # reached only after the selfcheck patched both globals
        assert _globals()[1] is not before[1]
        raise RuntimeError("gate failed")

    monkeypatch.setattr(glm_gate, "gate", boom)
    with pytest.raises(RuntimeError, match="gate failed"):
        glm_gate.main(["--selfcheck", "1"])
    after = _globals()
    assert after[0] is before[0] and after[1] is before[1]


def test_glm_gate_selfcheck_restores_fa_state_when_window_step_raises(monkeypatch, tmp_path):
    # raise inside the window step (fa.WINDOW=8 set by use_vllm_fa): WINDOW, FP8, STATS, _fa_func and the tokenizer
    # loader all come back to the caller's values
    from kvx import fa, glm_gate
    monkeypatch.setattr(glm_gate, "SPILL", str(tmp_path / "spill"))
    monkeypatch.setattr(fa, "FP8", True)
    monkeypatch.setattr(fa, "WINDOW", 3)
    monkeypatch.setitem(fa.STATS, "calls", 5)  # the probe resets STATS; the caller's counts must come back
    before, st = _globals(), _fa_state()
    real = glm_gate.source_feats

    def feats(*a, **k):
        if fa.WINDOW == 8:
            raise RuntimeError("window step failed")
        return real(*a, **k)

    monkeypatch.setattr(glm_gate, "source_feats", feats)
    with pytest.raises(RuntimeError, match="window step failed"):
        glm_gate.main(["--selfcheck", "1"])
    after = _globals()
    assert after[0] is before[0] and after[1] is before[1]
    assert _fa_state() == st
