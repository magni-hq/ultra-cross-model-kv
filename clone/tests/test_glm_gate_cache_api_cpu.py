"""glm_gate's indexer-cache helpers on both transformers cache APIs, without needing either transformers version:
5.20-5.25 (update_indexer -> layer.indexer_keys) and 5.26+ (update_compressed_states -> layer.compressed_states)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvx.glm_gate import indexer_keys, write_indexer  # noqa: E402


class Old:  # 5.20-5.25 DynamicCache surface
    def __init__(self):
        self.calls = []

    def update_indexer(self, k, layer):
        self.calls.append((k, layer))
        return k


class New:  # 5.26+ DynamicCache surface; no update_indexer
    def __init__(self):
        self.calls = []

    def update_compressed_states(self, states, layer_idx, attention_mask, query_length, **kw):
        self.calls.append((states, layer_idx, attention_mask, query_length, kw))
        return states


class Lay:
    pass


def test_write_indexer_old_api():
    c, k = Old(), torch.randn(1, 5, 4)
    assert write_indexer(c, k, 3, 7, 12) is k
    assert len(c.calls) == 1 and c.calls[0][0] is k and c.calls[0][1] == 3


def test_write_indexer_new_api_counts_and_query_length():
    c, k = New(), torch.randn(1, 5, 4)
    assert write_indexer(c, k, 2, 7, 12) is k
    states, layer, mask, q, kw = c.calls[0]
    assert states is k and layer == 2 and q == 5 and kw == {}
    assert mask.shape == (1, 13) and torch.equal(mask[0], torch.arange(13))  # counts 0..b, so past_groups = a
    assert int(mask[0, 7]) == 7


def test_write_indexer_prefers_old_api_when_both_exist():
    class Both(Old, New):
        pass

    c = Both()
    write_indexer(c, torch.randn(1, 2, 4), 0, 0, 2)
    assert len(c.calls) == 1 and len(c.calls[0]) == 2  # update_indexer form


def test_indexer_keys_reads_either_layer():
    k = torch.randn(1, 6, 4)
    old, new, none = Lay(), Lay(), Lay()
    old.indexer_keys = k
    new.compressed_states = {"indexer": k}
    assert indexer_keys(old) is k and indexer_keys(new) is k and indexer_keys(none) is None
    new.compressed_states = {}
    assert indexer_keys(new) is None


def test_spill_dir_env_override(monkeypatch):
    # No importlib.reload: a reload would recompute SPILL under the test's env (losing a caller's KVX_GATE_SPILL)
    # and reset module state such as LOG. spill_dir() is what SPILL is computed from at import.
    import kvx.glm_gate as g

    caller = os.environ.get("KVX_GATE_SPILL")
    assert g.SPILL == (caller or "/tmp/kvx_gate_feats") == g.spill_dir()
    before = g.SPILL
    monkeypatch.setenv("KVX_GATE_SPILL", "/var/tmp/kvx_x")
    assert g.spill_dir() == "/var/tmp/kvx_x"
    monkeypatch.delenv("KVX_GATE_SPILL")
    assert g.spill_dir() == "/tmp/kvx_gate_feats"
    assert g.SPILL == before  # module state untouched


def test_spill_dir_empty_env_is_unset(monkeypatch):
    import kvx.glm_gate as g
    monkeypatch.setenv("KVX_GATE_SPILL", "")
    assert g.spill_dir() == "/tmp/kvx_gate_feats"  # "" would make os.makedirs(SPILL) raise FileNotFoundError


@pytest.mark.parametrize("env", ["/var/tmp/kvx_isolated", "", None])
def test_spill_import_time_wiring(env, tmp_path):
    # SPILL is computed at import: check it in a fresh interpreter (no reload in this process)
    import subprocess
    import sys
    clone = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    e = {k: v for k, v in os.environ.items() if k != "KVX_GATE_SPILL"}
    if env is not None:
        e["KVX_GATE_SPILL"] = env
    e["PYTHONPATH"] = os.pathsep.join([clone, os.path.join(clone, "..", "src")] + [e["PYTHONPATH"]] * ("PYTHONPATH" in e))
    out = subprocess.run([sys.executable, "-c", "import kvx.glm_gate as g; print(g.SPILL)"], env=e, cwd=tmp_path,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == (env or "/tmp/kvx_gate_feats")
