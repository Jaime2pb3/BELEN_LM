"""Hallazgo: la perdida de balance usa fracciones que suman k (neuronas que disparan), no 1.
Con reparto uniforme deberia valer 1 por bloque. Se mide su valor real a tamano completo."""
import os, sys
sys.path.insert(0, ".")
os.environ.update({"DEVICE": "cpu", "NEURON_POPULATION": "1", "POP_MODE": "fixed", "SEED": "7"})
import torch
from belen.config import Hyperparameters
from belen.model import Belen
torch.manual_seed(0); m = Belen(Hyperparameters()).float().train()
x = torch.randint(0, 1024, (1, 1024), generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    total = m(x, x).item(); aux = m.population_aux_loss().item()
    bal = [pop.aux_losses()[0].item() for _, pop in m.populations()]
pop = m.populations()[0][1]
print(f"perdida total {total:.3f} = CE {total - aux:.3f} + aux {aux:.3f}")
print(f"balance por bloque: {min(bal):.1f} a {max(bal):.1f}  (k = {pop.k}, N = {pop.n_neurons}; con reparto uniforme deberia ser 1)")
