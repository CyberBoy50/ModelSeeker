"""Local round-trip test: synthetic safetensors -> stats/edit/compare."""
import os
import subprocess
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from modelseeker import write_safetensors, read_local_header, tensor_array

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "modelseeker.py")
A = os.path.join(HERE, "tiny.safetensors")
B = os.path.join(HERE, "tiny-modified.safetensors")

rng = np.random.default_rng(42)
tensors = OrderedDict([
    ("wte.weight", rng.standard_normal((100, 16)).astype(np.float32)),
    ("h.0.attn.c_attn.weight", rng.standard_normal((16, 48)).astype(np.float32)),
    ("h.0.mlp.c_fc.weight", rng.standard_normal((16, 64)).astype(np.float32)),
    ("h.1.attn.c_attn.weight", rng.standard_normal((16, 48)).astype(np.float32)),
])
write_safetensors(A, tensors)

def run(*args):
    r = subprocess.run([sys.executable, TOOL, *args],
                       capture_output=True, text=True)
    print("$ modelseeker", " ".join(args))
    print(r.stdout, end="")
    assert r.returncode == 0, r.stderr
    return r.stdout

out = run("stats", A, "--tensor", "h.0.mlp.c_fc.weight")
assert "mean=" in out and "std=" in out

out = run("edit", A, "--tensor", "h.0.attn.c_attn.weight",
          "--scale", "0.0", "--out", B)
assert "verified" in out

# verify edited tensor is truly zero and others untouched
h, ds = read_local_header(B)
assert np.all(tensor_array(B, h, ds, "h.0.attn.c_attn.weight") == 0)
ha, dsa = read_local_header(A)
assert np.array_equal(tensor_array(A, ha, dsa, "wte.weight"),
                      tensor_array(B, h, ds, "wte.weight"))

out = run("compare", A, B)
assert "1 of 4 tensors differ" in out, out
assert "h.0.attn.c_attn.weight: CHANGED" in out

print("ALL ROUND-TRIP TESTS PASSED")
