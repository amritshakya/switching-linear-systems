# Switching Linear Systems

Simulations and figures illustrating discrete-time switched linear systems of the form

```
x_{t+1} = A_{s(t)} x_t
```

where `x_t` is the state at time `t` and `s(t)` selects which matrix governs the
dynamics at that step. The scripts here build up the central idea in stages: a
fixed (non-switching) baseline, an alternating two-matrix regime that breaks
stability, and a randomized Markov-switching regime.

## Model overview

**Fixed baseline.** With a single constant matrix `A`, the system is just
`x_{t+1} = A x_t`, and stability is governed by the spectral radius `rho(A)`:
if `rho(A) < 1`, `||x_t||` decays to zero. `fixed_linear_model.py` simulates
this with `A = [[0.5, 2.0], [0.0, 0.5]]` (`rho(A) = 0.5`) and plots the decay.

**Alternating switching can destroy stability.** `alternating_regime.py` uses
two matrices, `A_1` and `A_2`, each individually stable (`rho(A_1) = rho(A_2)
= 0.5`), and simulates three cases: `A_1` applied repeatedly, `A_2` applied
repeatedly, and the two alternated every step (`A_1, A_2, A_1, A_2, ...`).
Even though both matrices are stable on their own, the alternating sequence
grows without bound, because stability of a switched system depends on the
spectral radius of the *product* `A_2 A_1` (here `rho(A_2 A_1) ~ 4.486 > 1`),
not on the spectral radii of the individual matrices. This is the classic
counterexample showing that switching between stable systems does not
guarantee overall stability.

**Markov-switching demonstration.** `random_regime_switch.py` simulates a
more realistic setting where the active regime `s_t` follows a two-state
Markov chain (with a persistence-heavy transition matrix `P`) rather than a
fixed alternation, using economically-flavored "expansion" and "recession"
matrices. It plots the state norm over time with the active regime shaded,
showing how the trajectory responds as the system switches stochastically
between regimes. The regime path is generated with a fixed random seed
(`np.random.default_rng(4)`), so the simulated path — and the resulting
figure — is reproducible across runs.

## Repository layout

- **`paper/`** — static-figure versions of the fixed-baseline and alternating-
  switching simulations, generating the polished PNGs used in write-ups.
- **`presentation/`** — animated (`FuncAnimation`) versions of the same
  simulations, plus the Markov-switching demo, intended for live/talk use;
  some also save a static PNG (e.g. the final animation frame) for reuse in
  a paper.
- **`figures/`** — output directory for all generated PNGs, each produced by
  one script:
  - `fixed_baseline_model.png` — `paper/fixed_linear_model.py` or
    `presentation/fixed_linear_model.py`
  - `stable_vs_alternating_vertical.png` — `paper/alternating_regime.py`
  - `stable_vs_alternating_horizontal.png` — `presentation/alternating_regime.py`
  - `random_switching_path.png` — `presentation/random_regime_switch.py`

## Running the scripts

Each script is standalone and can be run directly, from any working
directory — figure output paths are resolved relative to the repository root:

```bash
python paper/fixed_linear_model.py
python paper/alternating_regime.py
python presentation/fixed_linear_model.py
python presentation/alternating_regime.py
python presentation/random_regime_switch.py
```

Scripts that produce a static figure write it into `figures/` (created
automatically if missing). Animated scripts open an interactive matplotlib
window.

## Requirements

- Python 3.9+
- numpy
- matplotlib

Install with:

```bash
pip install -r requirements.txt
```
