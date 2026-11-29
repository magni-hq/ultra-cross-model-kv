"""CPU check for awsq box jobs: in magni's pinned vLLM image WITHOUT the modal package (as on the awsq box),
modal_vllm imports via its stand-in, tools/box_speed.py imports, and serve_impl accepts every key of the plan.
  AWSQ_SNAP=<snapshot dir> PLAN=plans/X.json modal run tests/modal_awsq_box_check.py"""
import json, os, modal
SNAP, PLAN = os.environ.get("AWSQ_SNAP", ""), os.environ.get("PLAN", "")  # re-imported in the container without them
img = (modal.Image.from_registry("vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1")
       .entrypoint([]).run_commands("[ -e /usr/bin/python ] || ln -s $(command -v python3) /usr/bin/python")
       )
if SNAP:
    img = img.add_local_dir(SNAP, "/work/ours", copy=True)
app = modal.App("clone-push-kvx-speed-awsq-check", image=img)


@app.function(cpu=2.0, memory=8192, timeout=900)
def check(plan_rel: str):
    import subprocess
    code = ("import sys, json, inspect; sys.modules.pop('modal', None); import importlib.util as u; "
            "print('modal importable in image:', u.find_spec('modal') is not None); "
            "import modal_vllm; from modal_vllm import serve_impl; import tools.box_speed as b; "
            "sig = set(inspect.signature(serve_impl).parameters); "
            f"plan = json.load(open('{plan_rel}')); "
            "bad = [(c.get('tag'), sorted(set(c) - sig)) for c in plan if set(c) - sig]; "
            "print('configs', len(plan), 'unknown keys', bad); assert not bad")
    p = subprocess.run(["python3", "-c", code], cwd="/work/ours", capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH="/work/ours"))
    return p.returncode, (p.stdout + p.stderr)[-3000:]


@app.local_entrypoint()
def main():
    rc, out = check.remote(PLAN)
    print("rc", rc); print(out)
