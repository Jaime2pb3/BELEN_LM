"""Hallazgo: en POP_MODE=adaptive, plane y theta no reciben gradiente en el paso 0.
Hipotesis: pop_ctrl_b nace en 0 y multiplica la relevancia. Se comprueba dando un paso a b."""
import sys, torch
sys.path.insert(0, ".")
from belen.population import NeuronPopulation
torch.manual_seed(0)
pop = NeuronPopulation(dim=32, n_neurons=64, n_branches=8, branch_in=8, d_max=4, mode="adaptive").train()
x = torch.randn(2, 16, 32); p_t = torch.rand(2, 16)
def grads():
    pop.zero_grad(); pop(x, p_t).square().mean().backward()
    return {n: float(p.grad.abs().sum()) if p.grad is not None else 0.0 for n, p in pop.named_parameters() if "ctrl" in n}
g0 = grads(); print("paso 0:", {k: f"{v:.1e}" for k, v in g0.items()})
with torch.no_grad(): pop.pop_ctrl_b.add_(0.01)
g1 = grads(); print("b=0.01:", {k: f"{v:.1e}" for k, v in g1.items()})
assert g0["pop_ctrl_b"] > 0 and g0["pop_ctrl_plane"] == 0 and g1["pop_ctrl_plane"] > 0 and g1["pop_ctrl_theta"] > 0
print("confirmado: es la inicializacion de b, el camino no esta roto")
