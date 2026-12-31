"""kvx.testenv.cpu_test_env: on a host with no CUDA it sets TRITON_INTERPRET (unless already set) and blocks fla,
KVX_TEST_ALLOW_FLA=1 keeps fla importable, and a CUDA host is left untouched."""
import sys

import pytest

torch = pytest.importorskip("torch")

from kvx.testenv import cpu_test_env

_SENTINEL = object()


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.delenv("KVX_TEST_ALLOW_FLA", raising=False)
    monkeypatch.delitem(sys.modules, "fla", raising=False)  # monkeypatch puts the real entry back afterwards
    return monkeypatch


def _cuda(monkeypatch, yes):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: yes)


def test_cpu_host_sets_interpret_and_blocks_fla(env):
    import os
    _cuda(env, False)
    assert cpu_test_env() is True
    assert os.environ["TRITON_INTERPRET"] == "1"
    assert "fla" in sys.modules and sys.modules["fla"] is None
    with pytest.raises(ImportError):
        import fla  # noqa: F401


def test_cpu_host_keeps_existing_interpret(env):
    import os
    _cuda(env, False)
    env.setenv("TRITON_INTERPRET", "0")
    cpu_test_env()
    assert os.environ["TRITON_INTERPRET"] == "0"


def test_allow_fla_opt_out(env):
    _cuda(env, False)
    env.setenv("KVX_TEST_ALLOW_FLA", "1")
    assert cpu_test_env() is True
    assert sys.modules.get("fla", _SENTINEL) is not None  # not blocked


def test_allow_fla_needs_exact_1(env):
    _cuda(env, False)
    env.setenv("KVX_TEST_ALLOW_FLA", "yes")
    cpu_test_env()
    assert sys.modules.get("fla", _SENTINEL) is None


def test_cuda_host_untouched(env):
    import os
    _cuda(env, True)
    assert cpu_test_env() is False
    assert "TRITON_INTERPRET" not in os.environ
    assert "fla" not in sys.modules
