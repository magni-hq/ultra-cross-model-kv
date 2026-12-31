"""Shared pytest setup for clone/ (tests, research, tools): CPU-only hosts run triton in interpreter mode and
transformers' torch reference path for linear attention. See kvx/testenv.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvx.testenv import cpu_test_env  # noqa: E402

cpu_test_env()
