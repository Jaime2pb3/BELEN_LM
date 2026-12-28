"""
|---|---|
| `test_population.py` | Luis Jaime Ledesma. |
| `TwoQuarksResearch` | Break it. |
-----

Checks for NEURON_POPULATION. Every layer is checked twice: intact it must pass, and
sabotaged on purpose it must fail. A check that does not go red under sabotage is
not an alarm.

Tiny model on CPU with random data. It validates the MECHANICS, not whether the
population learns better than the MLP.
"""

import copy
import io
import math
import os
import sys
from pathlib import Path

SMALL = {
    "VOCAB_SIZE": "64", "NUM_LAYERS": "4", "MODEL_DIM": "64", "NUM_HEADS": "4", "NUM_KV_HEADS": "4",
    "DENDRITE_FIELD_HEADS": "2,1,1", "DENDRITE_KV_HEADS": "1", "DENDRITE_LOCAL_SPAN": "4",
    "DENDRITE_MID_SPAN": "8", "PERCEPTION_HEADS": "4", "RESONANCE_SLOTS": "8", "RESONANCE_MEM_SPAN": "2",
    "TRAIN_SEQ_LEN": "16", "DEVICE": "cpu", "SEED": "7", "GEOMETRIC_DENDRITE": "0",
}
os.environ.update(SMALL)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from belen.config import Hyperparameters  # noqa: E402
from belen.model import Belen  # noqa: E402
from belen.optim import build_param_groups  # noqa: E402
from belen.population import (  # noqa: E402
    NeuronPopulation,
    difficulty_correlation,
    isomeric_polarization,
    match_neurons,
)

FAIL = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def expect_red(name: str, ok_under_sabotage: bool, detail: str = ""):
    """The check must FAIL when the layer is sabotaged."""
    check(f"sabotage: {name}", not ok_under_sabotage, detail)


def tiny(mode: str, **over) -> Belen:
    args = Hyperparameters()
    args.neuron_population = 1
    args.pop_mode = mode
    args.pop_branch_in = 16
    args.pop_neurons = 128
    for k, v in over.items():
        setattr(args, k, v)
    torch.manual_seed(7)
    return Belen(args).float()


def ids(seed=0, B=2, T=16):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 64, (B, T), generator=g)


# ---------------- checks that take the layer as an argument ----------------

def is_causal(model: Belen, tol=1e-5) -> tuple[bool, float]:
    model.eval()
    model.resonance.frozen = True  # same protocol as test_ach_and_geometry.py
    a = ids(1)
    b = a.clone()
    b[:, 10:] = ids(2)[:, 10:]
    with torch.no_grad():
        la = model.get_logits(a).reshape(2, 16, -1)[:, :10]
        lb = model.get_logits(b).reshape(2, 16, -1)[:, :10]
    d = (la - lb).abs().max().item()
    return d < tol, d


def k_winners_ok(pop: NeuronPopulation, x: torch.Tensor, p_t=None) -> tuple[bool, str]:
    """Exactly k neurons fire per token, and k is a small part of the population."""
    pop.eval()
    with torch.no_grad():
        out = pop(x, p_t)
    active = pop._last["active_per_token"]
    ok = bool((active == pop.k).all()) and pop.k <= 0.5 * pop.n_neurons and out.shape == x.shape
    return ok, f"fired per token {int(active.min())}..{int(active.max())}, k={pop.k} of N={pop.n_neurons}"


def alive_after(pop: NeuronPopulation, steps=60) -> float:
    pop.train()
    for s in range(steps):
        pop(torch.randn(4, 16, pop.dim, generator=torch.Generator().manual_seed(s)), torch.rand(4, 16))
    return pop.snapshot()["alive_frac"]


def budget_moves(scale: float, steps=300) -> float:
    torch.manual_seed(0)
    pop = NeuronPopulation(dim=32, n_neurons=64, n_branches=8, branch_in=8, d_max=4, mode="adaptive", budget=0.5)
    pop.budget = 0.25
    pop.train()
    opt = torch.optim.Adam([p for n, p in pop.named_parameters() if "pop_ctrl_" in n], lr=0.05)
    x, p_t = torch.randn(2, 16, 32), torch.rand(2, 16)
    for _ in range(steps):
        opt.zero_grad()
        pop(x, p_t)
        _, budget = pop.aux_losses()
        (scale * budget).backward() if scale > 0 else None
        opt.step()
    with torch.no_grad():
        return pop.branch_count_adaptive(x.reshape(-1, 32), p_t.reshape(-1)).mean().item() / 8


def p_t_moves_branches(feed_constant: bool) -> float:
    torch.manual_seed(0)
    pop = NeuronPopulation(dim=32, n_neurons=64, n_branches=8, branch_in=8, d_max=4, mode="adaptive").eval()
    with torch.no_grad():
        pop.pop_ctrl_a.fill_(4.0)
        x2 = torch.randn(32, 32)
        lo, hi = torch.zeros(32), torch.ones(32)
        if feed_constant:
            hi = lo
        return (pop.branch_count_adaptive(x2, hi) - pop.branch_count_adaptive(x2, lo)).abs().mean().item()


def default_switches_ok(args) -> tuple[bool, str]:
    """Inside the population every protective layer must be on by default."""
    found = {
        "pop_active < 1 (k winners take all)": 0.0 < args.pop_active < 1.0,
        "pop_balance_scale > 0 (balance loss)": args.pop_balance_scale > 0.0,
        "pop_budget_scale > 0 (budget loss)": args.pop_budget_scale > 0.0,
    }
    if not found:
        return False, "no switches found"
    off = [k for k, v in found.items() if not v]
    return not off, ("off: " + ", ".join(off)) if off else f"{len(found)} switches read, all on"


# ---------------- run ----------------

def main() -> int:
    print("NEURON_POPULATION checks")

    # 0. switch off leaves BELEN untouched
    args = Hyperparameters()
    torch.manual_seed(7)
    base = Belen(args).float()
    check("off by default: no population parameters", not any("pop_ctrl" in n or "w_in" in n for n, _ in base.named_parameters()))

    # 1. parameter budget against the MLP of the same block, at the A100 size
    D, mult, Bb, S, d = 768, 4, 8, 96, 4
    n = match_neurons(D, mult, Bb, S, d)
    pop_p = n * (Bb * S + Bb * d + d * D)
    mlp_p = 2 * D * mult * D
    check("parameter match at 768", abs(pop_p - mlp_p) / mlp_p < 0.03, f"N={n}  population {pop_p:,} vs MLP {mlp_p:,} ({(pop_p - mlp_p) / mlp_p:+.2%}, fixed mode, without control params)")

    # 2. polarization signal
    v = torch.randn(2, 5, 8)
    p_same = isomeric_polarization([v, v.clone()]).abs().max().item()
    e = torch.eye(8)[None, None]
    p_orth = isomeric_polarization([e[..., 0, :].expand(2, 5, 8), e[..., 1, :].expand(2, 5, 8)]).mean().item()
    check("P_t: equal views give 0, orthogonal views give 1", p_same < 1e-6 and abs(p_orth - 1.0) < 1e-6, f"{p_same:.1e} / {p_orth:.4f}")

    # 3. per mode: trains, every parameter gets gradient, save and load, deterministic, causal
    for mode in ("fixed", "learned", "adaptive"):
        m = tiny(mode)
        if mode == "adaptive":
            with torch.no_grad():
                for _, pop in m.populations():
                    pop.pop_ctrl_b.fill_(0.01)  # see findings/pop_adaptive_zone_grad_at_init.py
        m.train()
        loss = m(ids(0), ids(3))
        loss.backward()
        no_grad = [n for n, p in m.named_parameters() if ".mlp." in n and (p.grad is None or p.grad.abs().sum() == 0)]
        check(f"{mode}: every population parameter gets gradient", not no_grad, f"loss {loss.item():.4f}" + (f"  missing {no_grad}" if no_grad else ""))
        try:
            build_param_groups(m)
            check(f"{mode}: optimizer groups complete", True)
        except RuntimeError as ex:
            check(f"{mode}: optimizer groups complete", False, str(ex))
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        buf.seek(0)
        m2 = tiny(mode)
        m2.load_state_dict(torch.load(buf))
        same = all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
        check(f"{mode}: save and load exact", same)
        m.eval()
        m.resonance.frozen = True
        with torch.no_grad():
            det = (m.get_logits(ids(4)) - m.get_logits(ids(4))).abs().max().item()
        check(f"{mode}: eval deterministic", det == 0.0, f"{det:.1e}")
        ok, dist = is_causal(m)
        check(f"{mode}: causal", ok, f"max change in past logits {dist:.1e}")

    # 4. causality alarm: a population that peeks at the future must be caught
    m = tiny("fixed")
    pop = m.populations()[0][1]
    orig = pop.forward
    pop.forward = lambda x, p_t=None: orig(x, p_t) + x.mean(dim=1, keepdim=True)
    ok, dist = is_causal(m)
    expect_red("population that averages over time", ok, f"change {dist:.1e}")

    # 5. k winners take all, and its alarm
    torch.manual_seed(0)
    for mode in ("fixed", "learned", "adaptive"):
        pop = NeuronPopulation(dim=32, n_neurons=64, n_branches=8, branch_in=8, d_max=4, mode=mode, active_frac=0.1)
        ok, det = k_winners_ok(pop, torch.randn(2, 16, 32), torch.rand(2, 16))
        check(f"{mode}: sparse firing", ok, det)
    pop = NeuronPopulation(dim=32, n_neurons=64, n_branches=8, branch_in=8, d_max=4, mode="fixed", active_frac=0.1)
    pop.k = pop.n_neurons
    ok, det = k_winners_ok(pop, torch.randn(2, 16, 32))
    expect_red("every neuron fires", ok, det)

    # 6. alive neurons and its alarm
    torch.manual_seed(0)
    pop = NeuronPopulation(dim=32, n_neurons=64, n_branches=8, branch_in=8, d_max=4, mode="fixed", active_frac=0.1)
    alive = alive_after(pop)
    check("alive neurons intact", alive > 0.9, f"alive {alive:.2f}")
    torch.manual_seed(0)
    pop = NeuronPopulation(dim=32, n_neurons=64, n_branches=8, branch_in=8, d_max=4, mode="fixed", active_frac=0.1)
    with torch.no_grad():
        pop.soma[: pop.n_neurons // 2].zero_()
    dead = alive_after(pop)
    expect_red("half of the neurons killed", dead > 0.9, f"alive {dead:.2f}")

    # 6b. balance loss has the right size, and its alarm
    def balance_value(pop):
        pop.train()
        pop(torch.randn(4, 16, pop.dim, generator=torch.Generator().manual_seed(0)), torch.rand(4, 16))
        return pop.aux_losses()[0].item()

    torch.manual_seed(0)
    pop = NeuronPopulation(dim=32, n_neurons=64, n_branches=8, branch_in=8, d_max=4, mode="fixed", active_frac=0.1)
    val = balance_value(pop)
    check("balance loss near 1 with a spread population", 0.9 < val < 2.0, f"value {val:.2f}, k={pop.k}")
    pop.balance_loss = lambda frac, strength: pop.n_neurons * (frac.detach() * torch.softmax(strength / (strength.mean(-1, keepdim=True) + 1e-6), dim=-1).mean(0)).sum()
    val = balance_value(pop)
    expect_red("balance loss without dividing by k", 0.9 < val < 2.0, f"value {val:.2f}")

    # 7. branch budget and its alarm
    reached = budget_moves(1.0)
    check("budget pulls branch count to target 0.25", abs(reached - 0.25) < 0.05, f"reached {reached:.3f}")
    stuck = budget_moves(0.0)
    expect_red("budget loss switched off", abs(stuck - 0.25) < 0.05, f"stayed at {stuck:.3f}")

    # 8. P_t drives branch count, and its alarm
    moved = p_t_moves_branches(False)
    check("P_t changes how many branches open", moved > 0.5, f"mean change {moved:.3f} branches")
    flat = p_t_moves_branches(True)
    expect_red("P_t replaced by a constant", flat > 0.5, f"mean change {flat:.3f} branches")

    # 9. difficulty correlation
    g = torch.Generator().manual_seed(0)
    loss_tok = torch.rand(500, generator=g)
    r_pos = difficulty_correlation(loss_tok * 3 + 0.05 * torch.rand(500, generator=g), loss_tok)
    r_neg = difficulty_correlation(-loss_tok, loss_tok)
    r_rand = difficulty_correlation(torch.rand(500, generator=g), loss_tok)
    check("difficulty correlation: +1, -1 and near 0 where expected", r_pos > 0.95 and r_neg < -0.99 and abs(r_rand) < 0.15, f"{r_pos:+.3f} {r_neg:+.3f} {r_rand:+.3f}")

    # 10. automated switch check, and its alarm
    ok, det = default_switches_ok(Hyperparameters())
    check("protective switches on by default", ok, det)
    bad = copy.copy(Hyperparameters())
    bad.pop_balance_scale = 0.0
    ok, det = default_switches_ok(bad)
    expect_red("balance loss off in a config", ok, det)

    print("Honesty: tiny model with random data. It validates the MECHANICS, not whether the population beats the MLP.")
    if FAIL:
        print(f"FAILED: {FAIL}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
