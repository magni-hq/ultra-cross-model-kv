"""Shared pytest setup for clone/ (tests, research, tools).

CPU runs execute the Triton kernels in interpreter mode. Triton reads
TRITON_INTERPRET when a module with @triton.jit is imported, so setting it
inside a test (test_core_cpu, test_tp_source_cpu) is too late once any earlier
test module has imported kvx.triton_kernels. Set it here, before collection,
and only when no CUDA device exists, so GPU runs keep the compiled path.
"""
import os

try:
    import torch

    _cuda = torch.cuda.is_available()
except Exception:  # torch missing or broken: nothing to compile on
    _cuda = False

if not _cuda:
    os.environ.setdefault("TRITON_INTERPRET", "1")
