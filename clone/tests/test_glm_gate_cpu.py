"""CPU: kvx.glm_gate selfcheck (tiny GLM pair): direct cache writer == override forward, whole gate flow runs."""
import pytest

pytest.importorskip("transformers.models.glm_moe_dsa")


def test_glm_gate_selfcheck():
    import transformers
    from kvx import glm_gate
    before = transformers.AutoTokenizer.__dict__["from_pretrained"]
    assert glm_gate.main(["--selfcheck", "1"]) == 0
    # the selfcheck stubs the tokenizer loader; it must put the real one back for later tests (test_hybrid_cpu)
    assert transformers.AutoTokenizer.__dict__["from_pretrained"] is before
