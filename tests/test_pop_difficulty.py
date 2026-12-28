"""
|---|---|
| `test_pop_difficulty.py` | Luis Jaime Ledesma. |
| `TwoQuarksResearch` | Break it. |
-----

End to end check of tools/pop_difficulty.py on a tiny model and a fake shard.
It validates the tool, not the result on real text.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SMALL = {
    "VOCAB_SIZE": "64", "NUM_LAYERS": "4", "MODEL_DIM": "64", "NUM_HEADS": "4", "NUM_KV_HEADS": "4",
    "DENDRITE_FIELD_HEADS": "2,1,1", "DENDRITE_KV_HEADS": "1", "DENDRITE_LOCAL_SPAN": "4",
    "DENDRITE_MID_SPAN": "8", "PERCEPTION_HEADS": "4", "RESONANCE_SLOTS": "8", "RESONANCE_MEM_SPAN": "2",
    "DEVICE": "cpu", "SEED": "7", "NEURON_POPULATION": "1", "POP_NEURONS": "128",
}
MAKE = r'''
import sys, torch
sys.path.insert(0, sys.argv[3])
from belen.config import Hyperparameters
from belen.model import Belen
from belen.checkpoint import save_checkpoint
torch.manual_seed(0)
m = Belen(Hyperparameters()).float()
if sys.argv[2] == "adaptive_tilted":
    with torch.no_grad():
        for _, pop in m.populations():
            pop.pop_ctrl_a.fill_(4.0)
save_checkpoint(sys.argv[1], m)
'''
FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAIL.append(name)


def run(mode, variant, tmp, shard):
    env = dict(os.environ, **SMALL, POP_MODE=mode)
    ck = os.path.join(tmp, f"{variant}.pt")
    subprocess.run([sys.executable, "-c", MAKE, ck, variant, str(ROOT)], env=env, check=True)
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "pop_difficulty.py"), "--ckpt", ck, "--val", shard, "--seqs", "6", "--seq-len", "32", "--device", "cpu"],
        env=env, capture_output=True, text=True,
    )
    if r.returncode != 0:
        return None, r.stderr[-400:]
    import json
    return json.loads(r.stdout), ""


def main():
    print("pop_difficulty checks")
    with tempfile.TemporaryDirectory() as tmp:
        shard = os.path.join(tmp, "fineweb_val_000000.bin")
        header = np.zeros(256, dtype="<i4")
        header[:3] = [20240520, 1, 4096]
        toks = np.random.default_rng(0).integers(0, 64, 4096).astype("<u2")
        with open(shard, "wb") as f:
            f.write(header.tobytes())
            f.write(toks.tobytes())
        res, err = run("fixed", "fixed", tmp, shard)
        check("fixed: the test does not apply and says so", res is not None and "not applicable" in res.get("verdict", ""), err or str(res))
        res, err = run("adaptive", "adaptive_tilted", tmp, shard)
        ok = res is not None and "spearman" in res and abs(res["spearman_shuffled_control"]) < 0.3 and res["branches_std"] > 0
        check("adaptive: correlation reported, shuffled control near 0", ok, err or str(res))
    print("Honesty: random weights and random tokens. It validates the TOOL, not the result on real text.")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
