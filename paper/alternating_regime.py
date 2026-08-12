from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

def spectral_radius(A):
    return np.max(np.abs(np.linalg.eigvals(A)))

# ============================================================
# Matrices
# ============================================================

A1 = np.array([
    [0.5, 2.0],
    [0.0, 0.5]
], dtype=float)

A2 = np.array([
    [0.5, 0.0],
    [2.0, 0.5]
], dtype=float)

x0 = np.array([1.0, 1.0])
T = 25

rho_A1 = spectral_radius(A1)
rho_A2 = spectral_radius(A2)
rho_A2A1 = spectral_radius(A2 @ A1)

# ============================================================
# Simulation helpers
# ============================================================

def simulate_fixed(A, x0, T):
    x = np.zeros((T + 1, 2))
    x[0] = x0

    for t in range(T):
        x[t + 1] = A @ x[t]

    return x

def simulate_alternating(A1, A2, x0, T):
    x = np.zeros((T + 1, 2))
    x[0] = x0
    regimes = []

    for t in range(T):
        if t % 2 == 0:
            x[t + 1] = A1 @ x[t]
            regimes.append(1)
        else:
            x[t + 1] = A2 @ x[t]
            regimes.append(2)

    return x, regimes

# ============================================================
# Run simulations
# ============================================================

x_fixed1 = simulate_fixed(A1, x0, T)
x_fixed2 = simulate_fixed(A2, x0, T)
x_alt, regimes = simulate_alternating(A1, A2, x0, T)

norm1 = np.linalg.norm(x_fixed1, axis=1)
norm2 = np.linalg.norm(x_fixed2, axis=1)
norm_alt = np.linalg.norm(x_alt, axis=1)

times = np.arange(T + 1)

# Common y-limits for fair visual comparison
all_norms = np.concatenate([norm1, norm2, norm_alt])
ymin = max(1e-3, all_norms.min() * 0.8)
ymax = all_norms.max() * 1.25

# ============================================================
# Static figure for paper
# ============================================================

fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

fig.suptitle(
    "Stable individual systems can become unstable under alternating switching",
    fontsize=14
)

titles = [
    r"$A_1$ applied repeatedly: decay",
    r"$A_2$ applied repeatedly: decay",
    r"Alternating $A_1,A_2,A_1,A_2,\ldots$: growth"
]

norms = [norm1, norm2, norm_alt]

for i, ax in enumerate(axes):
    ax.plot(
        times,
        norms[i],
        linewidth=2.4,
        marker="o",
        markersize=3.8,
        color="black"
    )

    ax.set_title(titles[i], fontsize=11)
    ax.set_ylabel(r"$\|x_t\|_2$", fontsize=11)
    ax.set_xlim(0, T)
    ax.set_ylim(ymin, ymax)
    ax.set_yscale("log")
    ax.grid(True, which="major", alpha=0.45)
    ax.grid(True, which="minor", alpha=0.18)

axes[2].set_xlabel("time step", fontsize=11)

axes[0].text(
    0.03, 0.90,
    rf"$\rho(A_1)={rho_A1:.3g}<1$",
    transform=axes[0].transAxes,
    fontsize=10,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9)
)

axes[1].text(
    0.03, 0.90,
    rf"$\rho(A_2)={rho_A2:.3g}<1$",
    transform=axes[1].transAxes,
    fontsize=10,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9)
)

axes[2].text(
    0.03, 0.90,
    rf"$\rho(A_2A_1)\approx {rho_A2A1:.3f}>1$",
    transform=axes[2].transAxes,
    fontsize=10,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9)
)

plt.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "stable_vs_alternating_vertical.png", dpi=300, bbox_inches="tight")
plt.show()