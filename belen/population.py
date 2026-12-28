"""
|---|---|
| `population.py` | Luis Jaime Ledesma. |
| `TwoQuarksResearch` | Populate it. |
-----

A population of small neurons that takes the place of the MLP inside a SomaBlock.

Each neuron has
  - branches (dendrites) that each read a fixed subset of the input,
  - a soma that integrates the open branches into a small output vector,
  - an axon that writes that vector back to the residual stream.

Only a few neurons fire per token (k winners take all), so information lives in
which neurons fire together and not in how wide one neuron is.

Three modes, one factor each:
  fixed     every branch open, every neuron has d_max output dims
  learned   each branch has a hard concrete gate, the number of open branches per
            neuron is learned once for all tokens
  adaptive  the number of open branches per neuron changes per token, driven by the
            isomeric polarization P_t of the previous views and by how close the token
            sits to the zone of the neuron in a learned X, Y plane

In learned and adaptive mode the output dims are nested: a neuron with B open
branches uses its first ceil(log2 B) + 1 dims.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MODES = ("fixed", "learned", "adaptive")

# Hard concrete constants (Louizos, Welling and Kingma, 2018).
HC_BETA = 2.0 / 3.0
HC_GAMMA = -0.1
HC_ZETA = 1.1


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def match_neurons(dim: int, mlp_mult: int, n_branches: int, branch_in: int, d_max: int, multiple: int = 64) -> int:
    """Number of neurons whose parameters come closest to the MLP of the same block."""
    mlp = 2 * dim * mlp_mult * dim
    per_neuron = n_branches * branch_in + n_branches * d_max + d_max * dim + 3
    n = mlp / per_neuron
    return max(multiple, int(round(n / multiple)) * multiple)


def isomeric_polarization(views: list[Tensor]) -> Tensor:
    """P_t = mean over pairs i<j of d(Φ(r_i), Φ(r_j)), with Φ = unit vector and d = 1 - cos.

    views: list of (B, T, D) tensors. Returns (B, T). Causal, it only mixes views of the
    same position.
    """
    if len(views) < 2:
        raise ValueError("isomeric polarization needs at least two views")
    phi = [F.normalize(v.float(), dim=-1) for v in views]
    total = torch.zeros(phi[0].shape[:-1], device=phi[0].device, dtype=torch.float32)
    pairs = 0
    for i in range(len(phi)):
        for j in range(i + 1, len(phi)):
            total = total + (1.0 - (phi[i] * phi[j]).sum(-1))
            pairs += 1
    return total / pairs


class NeuronPopulation(nn.Module):
    def __init__(
        self,
        dim: int,
        n_neurons: int,
        n_branches: int = 8,
        branch_in: int = 96,
        d_max: int = 4,
        mode: str = "fixed",
        active_frac: float = 0.05,
        budget: float = 0.5,
        min_branches: int = 1,
        mask_tau: float = 0.5,
        alive_momentum: float = 0.99,
        seed: int = 0,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"POP_MODE must be one of {MODES}, got {mode!r}")
        if not 0.0 < active_frac <= 1.0:
            raise ValueError("POP_ACTIVE must be in (0, 1]")
        if not 0.0 < budget <= 1.0:
            raise ValueError("POP_BUDGET must be in (0, 1]")
        if not 1 <= min_branches <= n_branches:
            raise ValueError("POP_MIN_BRANCHES must be in [1, POP_BRANCHES]")
        if branch_in > dim:
            raise ValueError("POP_BRANCH_IN cannot be larger than MODEL_DIM")
        self.dim = dim
        self.n_neurons = n_neurons
        self.n_branches = n_branches
        self.branch_in = branch_in
        self.d_max = d_max
        self.mode = mode
        self.k = max(1, int(round(active_frac * n_neurons)))
        self.budget = float(budget)
        self.min_branches = int(min_branches)
        self.mask_tau = float(mask_tau)
        self.alive_momentum = float(alive_momentum)

        NB = n_neurons * n_branches
        g = torch.Generator().manual_seed(int(seed))
        idx = torch.rand(NB, dim, generator=g).argsort(dim=1)[:, :branch_in].sort(dim=1).values
        if dim > 32767:
            raise ValueError("MODEL_DIM above 32767 does not fit the int16 branch indices")
        # int16 is enough for any input dim here and takes a quarter of int64 in the checkpoint
        self.register_buffer("branch_idx", idx.to(torch.int16), persistent=True)

        bound = 1.0 / math.sqrt(branch_in)
        self.w_in = nn.Parameter(torch.empty(NB, branch_in).uniform_(-bound, bound))
        self.soma = nn.Parameter(torch.randn(n_neurons, n_branches, d_max) / math.sqrt(n_branches))
        bound = 1.0 / math.sqrt(self.k * d_max)
        self.axon = nn.Parameter(torch.empty(dim, n_neurons * d_max).uniform_(-bound, bound))

        if mode == "learned":
            init = _logit(budget) + HC_BETA * math.log(-HC_GAMMA / HC_ZETA)
            self.pop_ctrl_log_alpha = nn.Parameter(torch.full((n_neurons, n_branches), init))
        if mode == "adaptive":
            span = n_branches - min_branches
            frac = (budget * n_branches - min_branches) / span if span > 0 else 0.5
            self.pop_ctrl_a = nn.Parameter(torch.zeros(n_neurons))
            self.pop_ctrl_b = nn.Parameter(torch.zeros(n_neurons))
            self.pop_ctrl_c = nn.Parameter(torch.full((n_neurons,), -_logit(frac)))
            self.pop_ctrl_plane = nn.Parameter(torch.randn(dim, 2, generator=g) / math.sqrt(dim))
            theta = torch.arange(n_neurons, dtype=torch.float32) * (2.0 * math.pi / n_neurons)
            self.pop_ctrl_theta = nn.Parameter(theta)

        # starts at 0: a neuron counts as alive only after it has fired
        self.register_buffer("fire_ema", torch.zeros(n_neurons), persistent=True)
        self._aux: Tensor | None = None
        self._last: dict = {}

    # ---------- branch gates ----------

    def _branch_count_learned(self) -> tuple[Tensor, Tensor]:
        """Returns gate z (N, B) and expected open count per neuron (N,)."""
        la = self.pop_ctrl_log_alpha.float()
        if self.training:
            u = torch.rand_like(la).clamp(1e-6, 1.0 - 1e-6)
            s = torch.sigmoid((u.log() - (1.0 - u).log() + la) / HC_BETA)
        else:
            s = torch.sigmoid(la)
        z = (s * (HC_ZETA - HC_GAMMA) + HC_GAMMA).clamp(0.0, 1.0)
        p_open = torch.sigmoid(la - HC_BETA * math.log(-HC_GAMMA / HC_ZETA))
        return z, p_open.sum(-1)

    def relevance(self, x2: Tensor) -> Tensor:
        """How close each token sits to the zone of each neuron in the X, Y plane. (M, N)."""
        c = x2.float() @ self.pop_ctrl_plane.float()
        r = c.norm(dim=-1, keepdim=True)
        phi = torch.atan2(c[:, 1:2], c[:, 0:1])
        return torch.tanh(r) * torch.cos(phi - self.pop_ctrl_theta.float()[None, :])

    def branch_count_adaptive(self, x2: Tensor, p_t: Tensor) -> Tensor:
        """B_n(t) = B_min + (B_max - B_min) σ(a_n P_t + b_n rel_n(t) - c_n). (M, N)."""
        rel = self.relevance(x2)
        z = self.pop_ctrl_a.float()[None] * p_t.float()[:, None] + self.pop_ctrl_b.float()[None] * rel - self.pop_ctrl_c.float()[None]
        return self.min_branches + (self.n_branches - self.min_branches) * torch.sigmoid(z)

    def _nested(self, count: Tensor, size: int) -> Tensor:
        """Soft mask that opens the first `count` of `size` slots, ordered."""
        pos = torch.arange(size, device=count.device, dtype=torch.float32)
        return torch.sigmoid((count.unsqueeze(-1) - pos - 0.5) / self.mask_tau)

    def _dims_for(self, count: Tensor) -> Tensor:
        d_eff = torch.log2(count.clamp_min(1.0)) + 1.0
        return self._nested(d_eff, self.d_max)

    # ---------- forward ----------

    def forward(self, x: Tensor, p_t: Tensor | None = None) -> Tensor:
        B, T, D = x.shape
        N, Bb, d = self.n_neurons, self.n_branches, self.d_max
        dtype = x.dtype
        x2 = x.reshape(-1, D)
        M = x2.size(0)

        W = torch.zeros(N * Bb, D, device=x.device, dtype=dtype).scatter(1, self.branch_idx.long(), self.w_in.to(dtype))
        p = torch.relu(F.linear(x2, W)).square().reshape(M, N, Bb)

        budget_term = x.new_zeros((), dtype=torch.float32)
        if self.mode == "fixed":
            count = torch.full((N,), float(Bb), device=x.device)
            p_g = p
            dmask = None
        elif self.mode == "learned":
            z, count = self._branch_count_learned()
            p_g = p * z.to(dtype)[None]
            dmask = self._dims_for(count).to(dtype)[None]
            budget_term = (count.mean() / Bb - self.budget).square()
        else:
            if p_t is None:
                raise ValueError("adaptive mode needs P_t")
            count = self.branch_count_adaptive(x2, p_t.reshape(-1))
            p_g = p * self._nested(count, Bb).to(dtype)
            dmask = self._dims_for(count).to(dtype)
            budget_term = (count.mean() / Bb - self.budget).square()

        o = torch.einsum("mnb,nbd->mnd", p_g, self.soma.to(dtype))
        if dmask is not None:
            o = o * dmask
        strength = o.float().square().mean(-1)
        top = strength.topk(self.k, dim=-1).indices
        sel = torch.zeros(M, N, device=x.device, dtype=dtype).scatter(1, top, 1.0)
        o = o * sel.unsqueeze(-1)
        out = F.linear(o.reshape(M, N * d), self.axon.to(dtype))

        if self.training:
            frac = sel.float().mean(0)
            self._aux = (self.balance_loss(frac, strength), budget_term)
            with torch.no_grad():
                self.fire_ema.mul_(self.alive_momentum).add_((1.0 - self.alive_momentum) * frac)
        else:
            self._aux = None

        with torch.no_grad():
            if self.mode == "adaptive":
                used = (count * sel.float()).sum(-1) / self.k
            else:
                used = (sel.float() * count.float()[None]).sum(-1) / self.k
            self._last = {
                "branches_per_token": used.reshape(B, T).detach(),
                "active_per_token": sel.float().sum(-1).reshape(B, T),
            }
        return out.reshape(B, T, D)

    # ---------- losses and diagnostics ----------

    def balance_loss(self, frac: Tensor, strength: Tensor) -> Tensor:
        """Load balancing loss of Switch Transformers adapted to k winners.

        frac is the fraction of tokens where each neuron fired and sums to k, so it is
        divided by k to sum to 1, like the routing fraction of Switch. With an even spread
        the loss is 1, and it grows as a few neurons take the tokens.
        """
        share = frac.detach() / self.k
        prob = torch.softmax(strength / (strength.mean(-1, keepdim=True) + 1e-6), dim=-1).mean(0)
        return self.n_neurons * (share * prob).sum()

    def aux_losses(self) -> tuple[Tensor, Tensor]:
        if self._aux is None:
            z = self.w_in.new_zeros(())
            return z, z
        return self._aux

    @torch.no_grad()
    def snapshot(self) -> dict:
        expected = self.k / self.n_neurons
        alive = (self.fire_ema > 0.1 * expected).float().mean().item()
        f = self.fire_ema / self.fire_ema.sum().clamp_min(1e-12)
        ent = -(f * f.clamp_min(1e-12).log()).sum().item()
        out = {
            "mode": self.mode,
            "neurons": self.n_neurons,
            "active_k": self.k,
            "alive_frac": alive,
            "usage_entropy_norm": ent / math.log(self.n_neurons),
        }
        if self.mode == "learned":
            _, count = self._branch_count_learned()
            out["branches_mean"] = count.mean().item()
            out["branches_std"] = count.std().item()
        if "branches_per_token" in self._last:
            b = self._last["branches_per_token"].float()
            out["branches_token_mean"] = b.mean().item()
            out["branches_token_std"] = b.std().item()
        return out


def difficulty_correlation(branches_per_token: Tensor, token_loss: Tensor) -> float:
    """Spearman correlation between branches used and per-token loss.

    The adaptive idea works only if this is clearly positive: hard tokens open more
    branches than easy ones.
    """
    a = branches_per_token.reshape(-1).float()
    b = token_loss.reshape(-1).float()
    if a.numel() != b.numel() or a.numel() < 3:
        raise ValueError("need two tensors of the same size with at least 3 tokens")
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = (ra.norm() * rb.norm()).clamp_min(1e-12)
    return float((ra * rb).sum() / den)
