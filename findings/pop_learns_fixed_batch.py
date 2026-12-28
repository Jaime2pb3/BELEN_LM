"""Mecanica: un modelo diminuto con poblacion baja la perdida sobre un batch fijo, en los tres modos."""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "tests")
import torch, test_population as tp
from belen.optim import build_param_groups
for mode in ("fixed", "learned", "adaptive"):
    m = tp.tiny(mode); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x, y = tp.ids(0), tp.ids(3)
    l0 = None
    for s in range(40):
        opt.zero_grad(); loss = m(x, y); loss.backward(); opt.step(); l0 = l0 or loss.item()
    sn = m.population_snapshot()[0]
    print(f"{mode:8s} loss {l0:.3f} -> {loss.item():.3f} en 40 pasos  alive {sn['alive_frac']:.2f}  " + (f"ramas/token {sn['branches_token_mean']:.2f}±{sn['branches_token_std']:.2f}" if 'branches_token_mean' in sn else ""))
