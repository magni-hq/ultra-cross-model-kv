"""One vLLM stub for the CPU tests that import kvx.vllm_* connectors without vLLM installed.

install() is idempotent and always leaves a COMPLETE stub: every name any kvx.vllm_* module imports from
vllm.distributed.kv_transfer.kv_connector.v1.base, plus vllm.logger.init_logger. Before this helper, test_core_cpu
left a partial stub (no SupportsHMA) in sys.modules, and test_map_once_cpu saw `import vllm` succeed and skipped
its own stub, so map_once passed alone and failed in the full suite. When the real vLLM is importable, nothing is
stubbed (later imports must see the real thing)."""
import importlib
import logging
import sys
import types

BASE = "vllm.distributed.kv_transfer.kv_connector.v1.base"
NAMES = ["vllm", "vllm.distributed", "vllm.distributed.kv_transfer", "vllm.distributed.kv_transfer.kv_connector",
         "vllm.distributed.kv_transfer.kv_connector.v1", BASE, "vllm.logger"]
CLASSES = ("KVConnectorBase_V1", "KVConnectorMetadata", "KVConnectorRole", "SupportsHMA")


def real_vllm() -> bool:
    """True only for an installed vLLM (a stub ModuleType has no __file__)."""
    m = sys.modules.get("vllm")
    if m is not None:
        return getattr(m, "__file__", None) is not None
    try:
        importlib.import_module(BASE)
        importlib.import_module("vllm.logger")
    except ImportError:
        sys.modules.pop("vllm", None)  # a failed partial import must not look like vLLM
        return False
    return True


def install() -> None:
    if real_vllm():
        return
    for n in NAMES:
        sys.modules.setdefault(n, types.ModuleType(n))
    base = sys.modules[BASE]
    for k in CLASSES:
        if not hasattr(base, k):
            setattr(base, k, type(k, (), {}))
    lg = sys.modules["vllm.logger"]
    if not hasattr(lg, "init_logger"):
        lg.init_logger = logging.getLogger
