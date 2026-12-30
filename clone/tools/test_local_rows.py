"""Synthetic exporter fixtures. No performance or quality claims."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Export(unittest.TestCase):
    def test_new_and_existing(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            inputs = root / "inputs"
            inputs.mkdir()
            dest = root / "rows.json"
            cmd = [sys.executable, "-B", str(Path(__file__).with_name("w8_rows.py")), str(inputs), "--write"]
            env = dict(os.environ, KVX_SPEED_ROWS=str(dest))
            subprocess.run(cmd, env=env, check=True)
            self.assertFalse(dest.exists())
            for i, mode in enumerate(("native", "mapped")):
                cfg = dict(mode=mode, src="Qwen/Qwen3.5-4B", tgt="Qwen/Qwen3.8-27B", extra={})
                data = dict(cfg=cfg, result=dict(rows=[dict(len=262144, ttft_s=1)]))
                (inputs / f"{i}.json").write_text(json.dumps(data))
            subprocess.run(cmd, env=env, check=True, capture_output=True)
            rows = json.loads(dest.read_text())
            self.assertFalse(next(iter(rows.values()))["quality_ok"])
            dest.write_text('{"previous": 1}')
            subprocess.run(cmd, env=env, check=True, capture_output=True)
            self.assertEqual(json.loads(dest.read_text()), dict(rows, previous=1))
