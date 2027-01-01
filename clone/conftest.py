"""Shared pytest setup for clone/ (tests, research, tools): CPU-only hosts run triton in interpreter mode and
transformers' torch reference path for linear attention. See kvx/testenv.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvx.testenv import cpu_test_env  # noqa: E402

cpu_test_env()

import pytest  # noqa: E402


class DeprecatedCacheAliasRead(AssertionError):
    pass


@pytest.fixture(autouse=True)
def _no_deprecated_cache_alias(monkeypatch):
    """transformers >= 5.26 model outputs hold the cache in `cache`; `.past_key_values` / `.cache_params` are aliases
    that log a deprecation only once per process (warning_once), so a stray read passes every later test unnoticed.
    Make a read raise in tests (AssertionError, so getattr(out, name, default) cannot swallow it). Use core.out_cache.
    Restored after each test by monkeypatch; a no-op on transformers without the alias property."""
    try:
        from transformers.utils.generic import ModelOutput
    except Exception:
        yield
        return
    for name in ("past_key_values", "cache_params"):
        if isinstance(ModelOutput.__dict__.get(name), property) and name not in getattr(ModelOutput, "__dataclass_fields__", {}):
            def read(self, _n=name):
                raise DeprecatedCacheAliasRead(f"read deprecated {type(self).__name__}.{_n}; use kvx.core.out_cache(out)")
            monkeypatch.setattr(ModelOutput, name, property(read))
    yield
