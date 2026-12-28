"""
|---|---|
| `pop_difficulty.py` | Luis Jaime Ledesma. |
| `TwoQuarksResearch` | Measure it. |
-----

The test that decides POP_MODE=adaptive: on real validation text, do the hard tokens
open more branches than the easy ones?

Loads trained raw weights, runs validation sequences with the resonance memory frozen,
and reports the Spearman correlation between branches used per token (mean over the
population blocks) and the loss of that token. A shuffled control is reported next to
it and must stay near 0. In fixed and learned mode the branch count does not change per
token, so the test does not apply and the tool says so.

    python tools/pop_difficulty.py --ckpt run_raw.pt --val path/fineweb_val_000000.bin
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from belen.config import Hyperparameters  # noqa: E402
from belen.data import load_data_shard  # noqa: E402
from belen.model import Belen  # noqa: E402
from belen.population import difficulty_correlation  # noqa: E402


def build(ckpt_path: str, device: str) -> Belen:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "belen-raw-state-dict-v1":
        raise ValueError(f"unknown checkpoint format: {payload.get('format')}")
    args = Hyperparameters()
    for k, v in payload["hparams"].items():
        setattr(args, k, v)
    model = Belen(args).float()
    model.load_state_dict(payload["model_state_dict"])
    if not model.pop_enabled:
        raise SystemExit("this checkpoint has NEURON_POPULATION=0, there is no population to measure")
    return model.to(device).eval()


@torch.no_grad()
def measure(model: Belen, tokens: torch.Tensor, n_seqs: int, seq_len: int, device: str, seed: int = 0) -> dict:
    model.resonance.frozen = True
    branches, losses = [], []
    n_seqs = min(n_seqs, (tokens.numel() - 1) // seq_len)
    for i in range(n_seqs):
        chunk = tokens[i * seq_len : i * seq_len + seq_len + 1].to(device=device, dtype=torch.long)
        x, y = chunk[:-1][None], chunk[1:][None]
        logits = model.get_logits(x).float()
        losses.append(F.cross_entropy(logits, y.reshape(-1), reduction="none").cpu())
        per_block = [pop._last["branches_per_token"].reshape(-1).float().cpu() for _, pop in model.populations()]
        branches.append(torch.stack(per_block).mean(0))
    b, l = torch.cat(branches), torch.cat(losses)
    out = {
        "mode": model.args.pop_mode,
        "tokens": int(b.numel()),
        "branches_mean": float(b.mean()),
        "branches_std": float(b.std()),
    }
    if float(b.std()) < 1e-6:
        out["verdict"] = "not applicable: branches do not change per token in this mode"
        return out
    g = torch.Generator().manual_seed(seed)
    out["spearman"] = difficulty_correlation(b, l)
    out["spearman_shuffled_control"] = difficulty_correlation(b, l[torch.randperm(l.numel(), generator=g)])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True, help="a fineweb_val_*.bin shard")
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    model = build(a.ckpt, a.device)
    res = measure(model, load_data_shard(Path(a.val)), a.seqs, a.seq_len, a.device)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
