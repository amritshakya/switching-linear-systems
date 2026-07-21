from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

# ============================================================
# 1. Regime matrices
# ============================================================

# Regime 1: expansion-like
A1 = np.array([
    [1.06,  0.28],
    [-0.10, 0.99]
], dtype=float)

# Regime 2: recession-like
A2 = np.array([
    [0.90,  0.22],
    [-0.12, 0.84]
], dtype=float)

# Regime transition matrix
# P[i, j] = probability of switching from regime i+1 to regime j+1
P = np.array([
    [0.82, 0.18],
    [0.18, 0.82]
])

T = 100
x0 = np.array([1.0, 0.8])

# Fixed seed so the plot is reproducible
rng = np.random.default_rng(4)

# Clear regime colors
regime1_color = "#1f77b4"   # blue
regime2_color = "#d62728"   # red


# ============================================================
# 2. Simulate regime path s_t in {1, 2}
# ============================================================

s = np.zeros(T, dtype=int)
s[0] = 1

for t in range(1, T):
    if s[t - 1] == 1:
        s[t] = 1 if rng.random() < P[0, 0] else 2
    else:
        s[t] = 2 if rng.random() < P[1, 1] else 1


# ============================================================
# 3. Simulate x_{t+1} = A_{s_t} x_t
# ============================================================

x = np.zeros((T + 1, 2))
x[0] = x0

for t in range(T):
    A = A1 if s[t] == 1 else A2
    x[t + 1] = A @ x[t]

norms = np.linalg.norm(x, axis=1)
times = np.arange(T + 1)


# ============================================================
# 4. Figure setup
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

ax.set_title(r"Markov switching simulation", fontsize=14)
ax.set_xlabel("time step", fontsize=12)
ax.set_ylabel(r"state size $\|x_t\|_2$", fontsize=12)

ax.set_yscale("log")
ax.set_xlim(0, T)

ymin = max(1e-3, norms.min() * 0.8)
ymax = norms.max() * 1.25
ax.set_ylim(ymin, ymax)

ax.grid(True, which="major", alpha=0.42)
ax.grid(True, which="minor", alpha=0.18)

# Shade regimes directly in the main plot
# Higher alpha gives stronger contrast.
for t in range(T):
    color = regime1_color if s[t] == 1 else regime2_color
    ax.axvspan(t, t + 1, color=color, alpha=0.75, linewidth=0)

# Add vertical separators at regime switches
switch_times = np.where(s[1:] != s[:-1])[0] + 1
for st in switch_times:
    ax.axvline(st, color="white", linewidth=1.2, alpha=0.95)

# Plot state norm on top of shading
ax.plot(times, norms, linewidth=2.8, color="black", marker="o", markersize=3.5)

# Legend
legend_handles = [
    Patch(facecolor=regime1_color, alpha=0.75, label=r"Regime 1: $A_1$ active"),
    Patch(facecolor=regime2_color, alpha=0.75, label=r"Regime 2: $A_2$ active")
]

ax.legend(
    handles=legend_handles,
    loc="lower left",
    framealpha=0.92,
    fontsize=10
)

plt.tight_layout()

# Save static figure for paper
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "random_switching_path.png", dpi=300, bbox_inches="tight")

plt.show()