# Neuron population

Until now BELEN had one dendrite, at the input, and after it 14 blocks of a regular transformer. One neuron drawn on paper sat in front of the whole model. Reasoning in a brain does not live in one neuron, it lives in a population of many small ones, each with its own dendrites, soma and axon, and in which of them fire together.

`NEURON_POPULATION=1` replaces the MLP inside every SomaBlock with that population. Attention stays, it moves information between tokens. The population is where each token is transformed.

## One neuron

- **Branches.** Each neuron has `POP_BRANCHES` branches. Each branch reads a fixed random subset of `POP_BRANCH_IN` input dims (0, the default, means one eighth of `MODEL_DIM`: 96 at 768), not the whole vector, so the branches can specialize. A branch gives one potential, `relu(w · x_subset)²`, the same nonlinearity as the MLP it replaces.
- **Soma.** It integrates the open branches into a small vector of at most `POP_DMAX` dims.
- **Axon.** It writes that vector back to the residual stream.
- **Firing.** Only `POP_ACTIVE` of the neurons fire per token, the ones with the strongest soma. With 1216 neurons and 5% that is 61 neurons per token, and the number of possible patterns is C(1216, 61), around 10^104.

The density does not come from how wide one neuron is. It comes from many narrow neurons and the combinations of the ones that fire.

## How many branches open

| `POP_MODE` | Branches per neuron | Output dims |
|---|---|---|
| `fixed` | all of them | `POP_DMAX` |
| `learned` | each branch has a hard concrete gate (Louizos, Welling and Kingma, 2018), learned once for all tokens | nested, ⌈log₂ B⌉ + 1 |
| `adaptive` | per token, B_n(t) = B_min + (B_max − B_min) σ(a_n P_t + b_n rel_n(t) − c_n) | nested, ⌈log₂ B⌉ + 1 |

In `adaptive`:

- **P_t** is the isomeric polarization of the last `POP_VIEWS` states of the residual stream before the block, P_t = mean over pairs of (1 − cos). When the views agree the step is easy, when they split it is hard. It is detached, it is a sensor and the model cannot buy branches by making its views disagree.
- **rel_n(t)** places the token in a learned X, Y plane and compares its angle with the angle of neuron n, so each neuron has a zone. A neuron of one zone has no reason to grow for a token of another.

Nested dims follow the idea of Matryoshka representations (Kusupati et al., 2022): a neuron keeps its dims ordered by importance and uses the first ones.

## Losses that keep it honest

- **Balance**, `POP_BALANCE_SCALE` (0.01). The load balancing loss of Switch Transformers. Without it a few neurons take every token and the rest die, the same collapse the gates of ACH and BELEN showed.
- **Budget**, `POP_BUDGET` (0.5) and `POP_BUDGET_SCALE` (0.1). The mean fraction of open branches is pulled to the budget. Without it the model opens every branch for every token, or none.

## What is measured, on CPU

Commit e64d58c as the base, the tests of main were green before the change and are green after it.

- `tests/test_population.py`: 34 of 34 checks pass. On: the three modes, balance and budget losses at their defaults. Each protective piece has a sabotage check that goes red when that piece is broken on purpose: a population that averages over time is caught by the causality check, firing every neuron by the sparsity check, killing half of the neurons by the alive check, switching off the budget loss by the budget check, replacing P_t with a constant by the P_t check, a balance loss that is not divided by k by the balance size check, and a config with the balance loss at 0 by the switch check.
- Parameters at the A100 size (768 wide, 14 blocks, `POP_NEURONS` 0 so the size is matched automatically to 1216 neurons): base 103,855,023, `fixed` 103,711,663 (−0.14%), `learned` 103,847,855 (−0.01%), `adaptive` 103,801,263 (−0.05%).
- With the switch off the regression test matches the audited reference exactly.

## What is not known yet

- **No GPU run.** There is no bpb for any mode. Whether the population beats the MLP is the open question, and the control is the `base` arm with the same parameters and tokens.
- **Compute.** The branch weights are stored compact but multiplied as a dense matrix. Per token and block that is 11.2M multiplications against 4.7M for the MLP, about 2.4×, before counting the top k. Sparsity saves parameters here, not time. Saving time needs a sparse kernel.
- **Early deaths.** In a 40 step run on a fixed batch with a tiny model (128 neurons, 6 fire), `fixed` ended with 66% of its neurons alive, `adaptive` with 59%, `learned` with 98%. The balance loss at 0.01 may be weak. Watch `POP[... alive ...]` in the validation log from the first steps.
- **Memory.** Measured at full size on CPU in float32, forward and backward of one 1024 token sequence: about 1.35 GB of activations for `base` and about 3.3 GB with the population, about 2.4×. On an RTX 4050 Laptop (6 GB) the preflight with one sequence per micro batch peaked at 2,820 MiB for `base` and 4,510 MiB for `fixed`.
- **Output scale at init.** The population writes about 2.9× the RMS of the MLP it replaces (0.67 against 0.24 per block at full size). The loss at init stays sane (5.75 against 5.22 on the same text), `mlp_scale` is learnable and can absorb it, but it is not matched.
- **Jumps.** Choosing the top k is discontinuous. With the resonance memory alive between two calls, the logits move about 37 times more with the population than without it (3.3e-3 against 9.0e-5). With the memory frozen both are exactly deterministic.
- **Fixed bug: the balance loss was k times too large.** Its routing fractions summed to k instead of 1, so it was about 90 per block instead of about 1, and at full size it added 12.5 to a language loss of 5.7. Found in the first GPU preflight (loss 20.10 at step 0 against 6.94 for `base`), see `findings/pop_balance_scale_bug.py`. It now divides by k and has its own sabotage check.
- **Artifact size.** `compress.py` runs with the population, but the compressed model at full size is 29.3 MB against 11.3 MB for `base`, above the 16 MB of Parameter Golf. Most of it is the fixed branch indices (26.1 MB raw as int16). Regenerating them from the seed would remove them from the artifact, not done yet.
- **The zones start neutral.** `b_n` starts at 0, so the plane and the angles get no gradient on the first step, they get it from the second. See `findings/pop_adaptive_zone_grad_at_init.py`.
- **The test that matters for `adaptive`**: `difficulty_correlation` between branches per token and loss per token must come out clearly positive on real text. If it does not, the bpb could improve for some other reason and the idea would not be what is working.

## Running it

```bash
python tests/test_population.py
python tests/test_pop_difficulty.py
python tools/pop_difficulty.py --ckpt run_raw.pt --val path/fineweb_val_000000.bin
python tools/ab_runs.py --arms base pop_fixed pop_learned pop_adaptive --seeds 42 43 44
```
