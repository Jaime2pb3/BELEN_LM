"""Hallazgo: en GPU, paso 0, la perdida fue 20.10 con NEURON_POPULATION=1 contra 6.94 en base.
Se mide a tamano real (768, 14 bloques) en CPU: perdida inicial y RMS de la salida del MLP o de la poblacion por bloque."""
import os, sys
sys.path.insert(0, ".")
import torch
def run(pop):
    os.environ.update({"DEVICE": "cpu", "NEURON_POPULATION": str(pop), "POP_MODE": "fixed", "SEED": "7"})
    import importlib, belen.config as C; importlib.reload(C)
    from belen.model import Belen
    torch.manual_seed(0); m = Belen(C.Hyperparameters()).float().eval(); m.resonance.frozen = True
    rms = []
    hooks = [b.mlp.register_forward_hook(lambda mod, i, o: rms.append(o.float().pow(2).mean().sqrt().item())) for b in m.blocks]
    x = torch.randint(0, 1024, (1, 1024), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        loss = m(x, x).item()
        lg = m.get_logits(x)
    rms = rms[:len(m.blocks)]
    print(f"poblacion={pop}: perdida inicial {loss:.3f}  |logit| max {lg.abs().max():.1f}  RMS salida ffn bloques 0/7/13: {rms[0]:.3g} / {rms[7]:.3g} / {rms[13]:.3g}")
run(0); run(1)
