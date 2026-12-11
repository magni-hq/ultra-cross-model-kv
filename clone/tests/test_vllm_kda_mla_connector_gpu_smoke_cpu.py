"""CPU unit tests for kvx.vllm_kda_mla_connector_gpu_smoke (fail-closed, schema, ABC/Factory contract, orientation)."""
from __future__ import annotations

import abc
import importlib
import inspect
import json
import sys
import types
from pathlib import Path

import pytest
import torch

from kvx import vllm_kda_mla_connector as C
from kvx import vllm_kda_mla_connector_gpu_smoke as S


def test_fail_closed_without_cuda_or_vllm(tmp_path: Path):
    if torch.cuda.is_available() and C._HAS_VLLM:
        pytest.skip("environment has both CUDA and real vLLM; fail-closed CPU path not applicable")
    out = tmp_path / "nested" / "smoke.DONE.json"
    rc = S.main(["--out", str(out)])
    assert rc == 1
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["status"] == "FAIL"
    assert data["pass"] is False
    assert data["mode"] == "gpu_vllm"
    assert isinstance(data.get("error"), str) and len(data["error"]) > 0
    if not torch.cuda.is_available():
        assert "CUDA" in data["error"]
    # Atomic write left no .tmp files behind
    assert list(out.parent.glob("*.tmp.*")) == []


def test_allow_cpu_stub_end_to_end_cli_and_done_schema(tmp_path: Path):
    out_flag = tmp_path / "flag.DONE.json"
    rc = S.main(["--allow-cpu-stub", "--out", str(out_flag)])
    assert rc == 0
    data = json.loads(out_flag.read_text(encoding="utf-8"))
    assert data["status"] == "PASS"
    assert data["pass"] is True
    assert data["mode"] == "cpu_stub"
    assert data["kda_ops_module"] == "cpu_stub_reference"
    assert data["conv_ops_module"] == "cpu_stub_reference"

    c1 = data["checks"]["factory_hma_lifecycle"]
    assert c1["pass"] is True
    assert c1["prefix_cache_rejected"] is True
    assert c1["stats"] == {"requests": 1, "mapped_tokens": 32, "chunks": 2}

    c2 = data["checks"]["cuda_kda_kernels"]
    assert c2["pass"] is True
    for key in ("sd_num_spec2_fp32", "ds_num_spec2_fp32"):
        row = c2[key]
        assert row["pass"] is True
        assert row["spec_tail_max"] == 0.0
        assert row["used_fused_recurrent_kda"] is True
        for metric in ("o_cont_rel", "S_cont_rel", "o_short_rel", "S_short_rel", "o_decode1_rel", "S_decode1_rel"):
            assert row[metric] <= S.TOL_FP32
    assert c2["tp2_fp32"]["pass"] is True
    assert c2["tp2_fp32"]["o_rel"] <= S.TOL_FP32
    assert c2["tp2_fp32"]["S_rel"] <= S.TOL_FP32

    c3 = data["checks"]["cuda_mla_dsa_kpool"]
    assert c3["pass"] is True
    assert c3["mla_max_abs"] <= 1e-5
    assert c3["idx_max_abs"] <= 1e-5
    assert c3["idx_sentinel_max"] == 0.0
    assert c3["tail_max_abs"] <= 1e-5
    assert c3["tail_pad_max"] == 0.0
    assert c3["untouched_mla_max"] == 0.0

    # Positional output path also supported
    out_pos = tmp_path / "pos.DONE.json"
    assert S.main(["--allow-cpu-stub", str(out_pos)]) == 0
    assert json.loads(out_pos.read_text(encoding="utf-8"))["status"] == "PASS"


def test_vllm_v1_abc_and_factory_contract_enforcement(monkeypatch):
    """Build a strict ABC vLLM V1 shim mirroring vllm-0.34.0 and verify allow_cpu_stub=False factory path."""
    if C._HAS_VLLM:
        pytest.skip("real vLLM installed; shim reload not needed")

    class FakeKVTransferConfig:
        def __init__(self, kv_connector, kv_connector_module_path, kv_role, kv_connector_extra_config=None):
            self.kv_connector = kv_connector
            self.kv_connector_module_path = kv_connector_module_path
            self.kv_role = kv_role
            self.engine_id = "fake-engine"
            self.kv_connector_extra_config = dict(kv_connector_extra_config or {})

        def get_from_extra_config(self, key, default=None):
            return self.kv_connector_extra_config.get(key, default)

    class FakeKVConnectorRole:
        SCHEDULER = 0
        WORKER = 1

    class FakeKVConnectorMetadata(abc.ABC):
        pass

    class FakeSupportsHMA(abc.ABC):
        @abc.abstractmethod
        def request_finished_all_groups(self, request, block_ids): ...

    class FakeKVConnectorBaseV1(abc.ABC):
        def __init__(self, vllm_config, role, kv_cache_config=None):
            if vllm_config.kv_transfer_config is None:
                raise ValueError("kv_transfer_config must be set")
            self._vllm_config = vllm_config
            self._kv_transfer_config = vllm_config.kv_transfer_config
            self._kv_cache_config = kv_cache_config
            self._role = role
            self._connector_metadata = None

        def bind_connector_metadata(self, connector_metadata):
            self._connector_metadata = connector_metadata

        def _get_connector_metadata(self):
            return self._connector_metadata

        def clear_connector_metadata(self):
            self._connector_metadata = None

        @abc.abstractmethod
        def start_load_kv(self, forward_context, **kwargs): ...

        @abc.abstractmethod
        def wait_for_layer_load(self, layer_name): ...

        @abc.abstractmethod
        def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs): ...

        @abc.abstractmethod
        def wait_for_save(self): ...

        @abc.abstractmethod
        def get_num_new_matched_tokens(self, request, num_computed_tokens): ...

        @abc.abstractmethod
        def update_state_after_alloc(self, request, blocks, num_external_tokens): ...

        @abc.abstractmethod
        def build_connector_meta(self, scheduler_output): ...

    def fake_supports_hma(cls):
        return issubclass(cls, FakeSupportsHMA)

    class FakeKVConnectorFactory:
        @classmethod
        def get_connector_class(cls, kv_transfer_config):
            mod = importlib.import_module(kv_transfer_config.kv_connector_module_path)
            c = getattr(mod, kv_transfer_config.kv_connector)
            sig = inspect.signature(c.__init__)
            if "kv_cache_config" not in sig.parameters:
                raise ValueError("missing kv_cache_config parameter")
            return c

        @classmethod
        def supports_hma_config(cls, kv_transfer_config):
            return fake_supports_hma(cls.get_connector_class(kv_transfer_config))

        @classmethod
        def create_connector(cls, config, role, kv_cache_config):
            c = cls.get_connector_class(config.kv_transfer_config)
            if not config.scheduler_config.disable_hybrid_kv_cache_manager and not cls.supports_hma_config(
                config.kv_transfer_config
            ):
                raise ValueError("HMA unsupported")
            return c(config, role, kv_cache_config)

    # Install fake vllm package hierarchy
    fake_mods = {
        "vllm": types.ModuleType("vllm"),
        "vllm.logger": types.ModuleType("vllm.logger"),
        "vllm.config": types.ModuleType("vllm.config"),
        "vllm.config.kv_transfer": types.ModuleType("vllm.config.kv_transfer"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.kv_transfer": types.ModuleType("vllm.distributed.kv_transfer"),
        "vllm.distributed.kv_transfer.kv_connector": types.ModuleType("vllm.distributed.kv_transfer.kv_connector"),
        "vllm.distributed.kv_transfer.kv_connector.factory": types.ModuleType(
            "vllm.distributed.kv_transfer.kv_connector.factory"
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1": types.ModuleType(
            "vllm.distributed.kv_transfer.kv_connector.v1"
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1.base": types.ModuleType(
            "vllm.distributed.kv_transfer.kv_connector.v1.base"
        ),
    }
    fake_mods["vllm.logger"].init_logger = lambda name: C.logging.getLogger(name)
    fake_mods["vllm.config.kv_transfer"].KVTransferConfig = FakeKVTransferConfig
    fake_mods["vllm.distributed.kv_transfer.kv_connector.factory"].KVConnectorFactory = FakeKVConnectorFactory
    fake_mods["vllm.distributed.kv_transfer.kv_connector.v1"].supports_hma = fake_supports_hma
    base_mod = fake_mods["vllm.distributed.kv_transfer.kv_connector.v1.base"]
    base_mod.KVConnectorBase_V1 = FakeKVConnectorBaseV1
    base_mod.KVConnectorMetadata = FakeKVConnectorMetadata
    base_mod.KVConnectorRole = FakeKVConnectorRole
    base_mod.SupportsHMA = FakeSupportsHMA

    for k, m in fake_mods.items():
        monkeypatch.setitem(sys.modules, k, m)

    try:
        importlib.reload(C)
        assert C._HAS_VLLM is True
        res = S.run_check_factory_hma_lifecycle(device=torch.device("cpu"), allow_cpu_stub=False)
        assert res["pass"] is True
        assert res["factory_cls_match"] is True
        assert res["supports_hma"] is True
        assert res["supports_hma_config"] is True
        assert res["isinstance_base_v1"] is True
        assert res["isinstance_supports_hma"] is True
        assert res["prefix_cache_rejected"] is True
    finally:
        for k in list(fake_mods):
            sys.modules.pop(k, None)
        importlib.reload(C)
        assert C._HAS_VLLM is False


def test_kda_state_transpose_mismatch_caught():
    """Confirm the kernel reference catches HF [H, K, V] vs vLLM [H, V, K] state orientation bugs."""
    torch.manual_seed(99)
    H, D, T = 2, 16, 5
    q = S._l2n(torch.randn(1, T, H, D))
    k = S._l2n(torch.randn(1, T, H, D))
    v = torch.randn(1, T, H, D)
    g = -torch.rand(1, T, H, D) * 0.5
    beta = torch.sigmoid(torch.randn(1, T, H))
    # Strongly asymmetric initial state
    s_hf = torch.randn(H, D, D)
    s_hf[:, 0, :] += 3.0
    s_vllm = s_hf.transpose(-1, -2).contiguous().unsqueeze(0)
    s_wrong = s_hf.contiguous().unsqueeze(0)

    o_ok, _ = S._ref_chunk_kda(q, k, v, g, beta, initial_state=s_vllm)
    o_bad, _ = S._ref_chunk_kda(q, k, v, g, beta, initial_state=s_wrong)
    assert S._rel_err(o_bad, o_ok) > 0.1


def test_conv_channel_last_stride_enforced():
    """Confirm non-channel-last x (dim, T) is rejected so GPU causal_conv1d_fn stride bugs fail on CPU."""
    x_bad = torch.randn(12, 5).contiguous()  # stride (5, 1) -> NOT channel-last
    w = torch.randn(12, 4)
    st = torch.zeros(2, 12, 3)
    with pytest.raises(ValueError, match="channel-last"):
        S._ref_conv_fn(
            x=x_bad,
            weight=w,
            bias=None,
            conv_states=st,
            query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
            cache_indices=torch.tensor([0], dtype=torch.int32),
            has_initial_state=torch.tensor([True], dtype=torch.bool),
        )


def test_run_smoke_enforces_pinned_vllm_version(monkeypatch):
    """run_smoke must fail closed when installed vllm.__version__ != expected_vllm_version (or pin is empty)."""
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__version__ = "0.99.0-wrong"
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx: "Fake-GPU")
    monkeypatch.setattr(C, "_HAS_VLLM", True)

    res_wrong = S.run_smoke(allow_cpu_stub=False, expected_vllm_version=S.PINNED_VLLM_VERSION)
    assert res_wrong["pass"] is False
    assert res_wrong["status"] == "FAIL"
    assert res_wrong["mode"] == "gpu_vllm"
    assert res_wrong["vllm_version"] == "0.99.0-wrong"
    assert res_wrong["expected_vllm_version"] == S.PINNED_VLLM_VERSION
    assert res_wrong["vllm_version_match"] is False
    assert "vllm_version mismatch" in res_wrong["error"]

    res_empty = S.run_smoke(allow_cpu_stub=False, expected_vllm_version="")
    assert res_empty["pass"] is False
    assert res_empty["status"] == "FAIL"
    assert "non-empty" in res_empty["error"]

    # Matching version passes the pin guard and reaches ops resolution
    fake_vllm.__version__ = S.PINNED_VLLM_VERSION
    seen: dict[str, bool] = {"resolved": False}

    def _sentinel_ops(*, allow_cpu_stub: bool = False):
        seen["resolved"] = True
        raise RuntimeError("sentinel-after-version-check")

    monkeypatch.setattr(S, "_resolve_vllm_ops", _sentinel_ops)
    res_match = S.run_smoke(allow_cpu_stub=False, expected_vllm_version=S.PINNED_VLLM_VERSION)
    assert seen["resolved"] is True
    assert res_match["vllm_version"] == S.PINNED_VLLM_VERSION
    assert res_match["vllm_version_match"] is True
    assert "sentinel-after-version-check" in res_match["error"]


@pytest.mark.parametrize(
    ("perturb_key", "metric_name"),
    [
        ("mla", "mla_max_abs"),
        ("idx", "idx_max_abs"),
        ("kpool_tail", "tail_max_abs"),
    ],
)
def test_mla_dsa_kpool_tolerance_enforced(monkeypatch, perturb_key: str, metric_name: str):
    """Inject a 1e-3 error into ONLY the targeted MLA/DSA metric so 1e-5 -> 1e9 mutants are individually killed."""
    orig = C.mla_rows_from_taps
    calls = {"n": 0}

    def _perturbed(*args, **kwargs):
        out = orig(*args, **kwargs)
        calls["n"] += 1
        # Call 1 computes ref over full T=13; worker chunks are calls 2, 3, 4 (6, 6, 1 tokens).
        # For kpool_tail, perturb ONLY the final unfinished tail (call 4: no full idx groups emitted)
        # so carried intermediate tails do not leak into idx_max_abs.
        should_perturb = calls["n"] >= 2 and perturb_key in out and out[perturb_key].numel() > 0
        if perturb_key == "kpool_tail":
            should_perturb = should_perturb and out["idx"].shape[0] == 0
        if should_perturb:
            out = dict(out)
            out[perturb_key] = out[perturb_key] + 1e-3
        return out

    monkeypatch.setattr(C, "mla_rows_from_taps", _perturbed)
    res = S.run_check_cuda_mla_dsa_kpool(device=torch.device("cpu"), allow_cpu_stub=True)
    assert res["pass"] is False
    assert 5e-4 <= res[metric_name] <= 2e-3
    # Ensure every non-target metric stayed clean so only the target tolerance guard can catch this failure
    for other in ("mla_max_abs", "idx_max_abs", "tail_max_abs"):
        if other != metric_name:
            assert res[other] <= S.TOL_MLA_ABS
    assert res["idx_sentinel_max"] == 0.0
    assert res["tail_pad_max"] == 0.0
    assert res["untouched_mla_max"] == 0.0


def test_kda_kernel_tolerance_enforced():
    """Inject a 1e-2 error into chunk_kda so relaxing TOL_FP32 (e.g. 2e-3 -> 1e9) is killed on CPU."""
    ops = S._resolve_vllm_ops(allow_cpu_stub=True)
    orig_chunk = ops["chunk_kda"]

    def _perturbed_chunk(*args, **kwargs):
        o, st = orig_chunk(*args, **kwargs)
        return o + 1e-2, st

    bad_ops = dict(ops, chunk_kda=_perturbed_chunk)
    res = S.run_check_cuda_kda_kernels(ops=bad_ops, device=torch.device("cpu"), allow_cpu_stub=True)
    assert res["pass"] is False


def test_verify_done_gate_requires_gpu_vllm_and_pin(tmp_path: Path):
    """DONE consumers must reject cpu_stub PASS artifacts and accept only pinned gpu_vllm PASS artifacts."""
    stub_path = tmp_path / "stub.DONE.json"
    assert S.main(["--allow-cpu-stub", "--out", str(stub_path)]) == 0
    # cpu_stub PASS must be REJECTED by --verify-done
    assert S.main(["--verify-done", str(stub_path)]) == 1
    stub_payload = json.loads(stub_path.read_text(encoding="utf-8"))
    ok_stub, errs_stub = S.verify_done_payload(stub_payload)
    assert ok_stub is False
    assert any("gpu_vllm" in e for e in errs_stub)

    # Construct a valid gpu_vllm DONE artifact matching PINNED_VLLM_VERSION
    valid = dict(stub_payload)
    valid.update(
        {
            "status": "PASS",
            "pass": True,
            "mode": "gpu_vllm",
            "cuda_available": True,
            "connector_has_vllm": True,
            "expected_vllm_version": S.PINNED_VLLM_VERSION,
            "vllm_version": S.PINNED_VLLM_VERSION,
            "vllm_version_match": True,
            "kda_ops_module": "vllm.model_executor.layers.fla.ops.kda",
            "conv_ops_module": "vllm.model_executor.layers.mamba.ops.causal_conv1d",
        }
    )
    ok_valid, errs_valid = S.verify_done_payload(valid)
    assert ok_valid is True and errs_valid == []

    valid_path = tmp_path / "valid.DONE.json"
    valid_path.write_text(json.dumps(valid), encoding="utf-8")
    assert S.main(["--verify-done", str(valid_path)]) == 0
    assert S.main(["--verify-done", str(valid_path), "--expected-vllm-version", "0.35.0rc2"]) == 1

    # Each security/contract field must fail closed when violated
    mutations = [
        {"mode": "cpu_stub"},
        {"status": "FAIL"},
        {"pass": False},
        {"cuda_available": False},
        {"connector_has_vllm": False},
        {"vllm_version": "0.99.0"},
        {"expected_vllm_version": "0.99.0"},
        {"vllm_version_match": False},
        {"kda_ops_module": "cpu_stub_reference"},
        {"conv_ops_module": "cpu_stub_reference"},
        {
            "checks": {
                **valid["checks"],
                "cuda_mla_dsa_kpool": {**valid["checks"]["cuda_mla_dsa_kpool"], "pass": False},
            }
        },
    ]
    for mut in mutations:
        bad = {**valid, **mut}
        ok_bad, errs_bad = S.verify_done_payload(bad)
        assert ok_bad is False and len(errs_bad) >= 1, mut
