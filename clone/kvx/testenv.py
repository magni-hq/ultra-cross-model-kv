"""CPU test environment for clone/ tests. Call cpu_test_env() before triton or transformers model modules import:
clone/conftest.py does it for the pytest process, and test modules that mp.spawn workers call it at module top,
because spawned workers re-import the test module but never load conftest.

On hosts with no CUDA device:
- TRITON_INTERPRET=1: triton reads it when a @triton.jit module is imported, so setting it inside a test is too late
  once an earlier module imported kvx.triton_kernels.
- block `fla` (flash-linear-attention): transformers' use_kernel_func_from_hub_with_fallback picks fla's KDA/GDN
  kernels whenever `import fla` succeeds, with no device check, and they fail on CPU ('torch.cpu has no attribute
  device'). Without triton fla fails to import anyway; this keeps the torch reference path once triton is installed.
  KVX_TEST_ALLOW_FLA=1 opts out.
GPU hosts are left alone (compiled triton, fla kernels)."""
import os
import sys


def cpu_test_env():
    try:
        import torch

        if torch.cuda.is_available():
            return False
    except Exception:  # torch missing or broken: nothing to compile on
        pass
    os.environ.setdefault("TRITON_INTERPRET", "1")
    if os.environ.get("KVX_TEST_ALLOW_FLA") != "1":
        sys.modules.setdefault("fla", None)  # import fla -> ImportError -> torch reference path
    return True
