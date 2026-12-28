"""Hallazgo: la prueba de determinismo y causalidad fallaba en los tres modos de poblacion.
Se repite con la poblacion APAGADA y con la memoria de resonancia congelada y sin congelar."""
import os, sys
sys.path.insert(0, "."); sys.path.insert(0, "tests")
import torch
import test_population as tp
from belen.config import Hyperparameters
from belen.model import Belen
for pop in (0, 1):
    for frozen in (False, True):
        a = Hyperparameters(); a.neuron_population = pop; a.pop_branch_in = 16; a.pop_neurons = 128
        torch.manual_seed(7); m = Belen(a).float().eval(); m.resonance.frozen = frozen
        with torch.no_grad(): det = (m.get_logits(tp.ids(4)) - m.get_logits(tp.ids(4))).abs().max().item()
        ok, d = tp.is_causal(m)
        print(f"poblacion={pop} memoria_congelada={frozen}: det {det:.1e}  causal {d:.1e}")
