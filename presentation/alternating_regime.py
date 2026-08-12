from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

def spectral_radius(A):
    return np.max(np.abs(np.linalg.eigvals(A)))

# ============================================================
# 1. Matrices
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
# 2. Simulation helpers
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

# Run simulations
x_fixed1 = simulate_fixed(A1, x0, T)
x_fixed2 = simulate_fixed(A2, x0, T)
x_alt, regimes = simulate_alternating(A1, A2, x0, T)

norm1 = np.linalg.norm(x_fixed1, axis=1)
norm2 = np.linalg.norm(x_fixed2, axis=1)
norm_alt = np.linalg.norm(x_alt, axis=1)

# Common y-limits for fair comparison
all_norms = np.concatenate([norm1, norm2, norm_alt])
ymin = max(1e-3, all_norms.min() * 0.8)
ymax = all_norms.max() * 1.25

# ============================================================
# 3. Figure setup
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
fig.suptitle("Stable individual models vs unstable alternating switching", fontsize=15)


manager = plt.get_current_fig_manager()
try:
    manager.window.showMaximized()
except AttributeError:
    try:
        manager.full_screen_toggle()
    except Exception:
        pass

titles = [
    r"Fixed model: $x_{t+1}=A_1x_t$",
    r"Fixed model: $x_{t+1}=A_2x_t$",
    r"Alternating model: $A_1,A_2,A_1,A_2,\dots$"
]

# Store artists
lines = []
points = []
time_lines = []
info_boxes = []

for i, ax in enumerate(axes):
    ax.set_title(titles[i], fontsize=12)
    ax.set_xlabel("time step", fontsize=11)
    ax.set_xlim(0, T)
    ax.set_ylim(ymin, ymax)
    ax.set_yscale("log")
    ax.grid(True, which="major", alpha=0.45)
    ax.grid(True, which="minor", alpha=0.18)

    if i == 0:
        ax.set_ylabel(r"$\|x_t\|$", fontsize=12)

    # Add regime shading only for alternating panel
    if i == 2:
        for t in range(T):
            if regimes[t] == 1:
                ax.axvspan(t, t + 1, color="lightblue", alpha=0.18)
            else:
                ax.axvspan(t, t + 1, color="mistyrose", alpha=0.22)

        ax.text(
            0.02, 0.08,
            "blue = $A_1$ active\npink = $A_2$ active",
            transform=ax.transAxes,
            fontsize=9,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none")
        )

    line, = ax.plot([], [], linewidth=2.5, color="black")
    point, = ax.plot([], [], marker="o", markersize=6.5, color="black")
    tline = ax.axvline(0, color="gray", linewidth=1.4, linestyle="--")

    box = ax.text(
        0.03, 0.97, "",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9)
    )

    lines.append(line)
    points.append(point)
    time_lines.append(tline)
    info_boxes.append(box)

# Add spectral radius notes
axes[0].text(
    0.03, 0.20,
    rf"$\rho(A_1)={rho_A1:.3g}<1$",
    transform=axes[0].transAxes,
    fontsize=10,
    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none")
)

axes[1].text(
    0.03, 0.20,
    rf"$\rho(A_2)={rho_A2:.3g}<1$",
    transform=axes[1].transAxes,
    fontsize=10,
    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none")
)

axes[2].text(
    0.03, 0.20,
    rf"$\rho(A_2A_1)\approx {rho_A2A1:.3f}>1$",
    transform=axes[2].transAxes,
    fontsize=10,
    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none")
)

# ============================================================
# 4. Animation functions
# ============================================================

def init():
    for i in range(3):
        lines[i].set_data([], [])
        points[i].set_data([], [])
        time_lines[i].set_xdata([0, 0])
        info_boxes[i].set_text("")
    return (*lines, *points, *time_lines, *info_boxes)

def update(frame):
    # Panel 1: fixed A1
    lines[0].set_data(np.arange(frame + 1), norm1[:frame + 1])
    points[0].set_data([frame], [norm1[frame]])
    time_lines[0].set_xdata([frame, frame])
    info_boxes[0].set_text(
        f"step = {frame}\n"
        f"$||x_t||$ = {norm1[frame]:.4f}"
    )

    # Panel 2: fixed A2
    lines[1].set_data(np.arange(frame + 1), norm2[:frame + 1])
    points[1].set_data([frame], [norm2[frame]])
    time_lines[1].set_xdata([frame, frame])
    info_boxes[1].set_text(
        f"step = {frame}\n"
        f"$||x_t||$ = {norm2[frame]:.4f}"
    )

    # Panel 3: alternating
    lines[2].set_data(np.arange(frame + 1), norm_alt[:frame + 1])
    points[2].set_data([frame], [norm_alt[frame]])
    time_lines[2].set_xdata([frame, frame])

    if frame == 0:
        active_text = "initial state"
    else:
        active_text = f"$A_{regimes[frame-1]}$ active"

    info_boxes[2].set_text(
        f"step = {frame}\n"
        f"{active_text}\n"
        f"$||x_t||$ = {norm_alt[frame]:.4f}"
    )

    return (*lines, *points, *time_lines, *info_boxes)

anim = FuncAnimation(
    fig,
    update,
    frames=T + 1,
    init_func=init,
    interval=350,
    blit=True
)

plt.tight_layout()

# Save final-frame PNG for paper
update(T)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "stable_vs_alternating_horizontal.png", dpi=300, bbox_inches="tight")

plt.show()

# ============================================================
# 5. Optional save
# ============================================================

# MP4
# writer = FFMpegWriter(fps=3)
# anim.save("three_way_comparison.mp4", writer=writer, dpi=150)

# GIF
# writer = PillowWriter(fps=3)
# anim.save("three_way_comparison.gif", writer=writer, dpi=120)