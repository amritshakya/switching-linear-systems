from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

def spectral_radius(A):
    return np.max(np.abs(np.linalg.eigvals(A)))

# ============================================================
# Fixed baseline model: x_{t+1} = A x_t
# ============================================================

A = np.array([
    [0.5, 2.0],
    [0.0, 0.5]
], dtype=float)

x0 = np.array([1.0, 1.0])
T = 25

rho_A = spectral_radius(A)

def simulate_fixed(A, x0, T):
    x = np.zeros((T + 1, 2))
    x[0] = x0

    for t in range(T):
        x[t + 1] = A @ x[t]

    return x

states = simulate_fixed(A, x0, T)
norms = np.linalg.norm(states, axis=1)
times = np.arange(T + 1)

# ============================================================
# Static figure for paper
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(times, norms, linewidth=2.5, color="black", marker="o", markersize=4)

ax.set_title(r"Fixed baseline model: $x_{t+1}=A x_t$", fontsize=14)
ax.set_xlabel("time step", fontsize=12)
ax.set_ylabel(r"state size $\|x_t\|_2$", fontsize=12)
ax.set_yscale("log")
ax.set_xlim(0, T)
ax.set_ylim(max(1e-3, norms.min() * 0.8), norms.max() * 1.25)

ax.grid(True, which="major", alpha=0.45)
ax.grid(True, which="minor", alpha=0.18)

text = (
    "A = [[0.5, 2.0],\n"
    "     [0.0, 0.5]]\n"
    "eigenvalues: 0.5, 0.5\n"
    rf"$\rho(A)={rho_A:.3g}<1$"
)

ax.text(
    0.98, 0.95, text,
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=11,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9)
)

plt.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "fixed_baseline_model.png", dpi=300, bbox_inches="tight")
plt.show()