from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

# ============================================================
# Fixed baseline model: x_{t+1} = A x_t
# ============================================================

A = np.array([
    [0.5, 2.0],
    [0.0, 0.5]
], dtype=float)
# eigenvalues of A are 0.5 and 0.5

x0 = np.array([1.0, 1.0])
T = 25

def simulate_fixed(A, x0, T):
    x = np.zeros((T + 1, 2))
    x[0] = x0

    for t in range(T):
        x[t + 1] = A @ x[t]

    return x

states = simulate_fixed(A, x0, T)
norms = np.linalg.norm(states, axis=1)

fig, ax = plt.subplots(figsize=(9, 5))
manager = plt.get_current_fig_manager()

try:
    manager.window.showMaximized()   # works for Qt backend
except AttributeError:
    try:
        manager.full_screen_toggle() # works for some backends
    except Exception:
        pass

ax.set_title(r"Fixed baseline model: $x_{t+1}=A x_t$", fontsize=14)
ax.set_xlabel("time step", fontsize=12)
ax.set_ylabel(r"$\|x_t\|$", fontsize=12)
ax.set_yscale("log")
ax.set_xlim(0, T)
ax.set_ylim(max(1e-3, norms.min() * 0.8), norms.max() * 1.25)
ax.grid(True, which="major", alpha=0.45)
ax.grid(True, which="minor", alpha=0.18)

line, = ax.plot([], [], linewidth=2.5, color="black")
point, = ax.plot([], [], marker="o", markersize=7, color="black")
time_line = ax.axvline(0, color="gray", linewidth=1.5, linestyle="--")

info_box = ax.text(
    0.02, 0.97, "",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=11,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9)
)

def init():
    line.set_data([], [])
    point.set_data([], [])
    time_line.set_xdata([0, 0])
    info_box.set_text("")
    return line, point, time_line, info_box

def update(frame):
    line.set_data(np.arange(frame + 1), norms[:frame + 1])
    point.set_data([frame], [norms[frame]])
    time_line.set_xdata([frame, frame])

    info_box.set_text(
        f"step = {frame}\n"
        f"$||x_t||$ = {norms[frame]:.4f}\n"
        f"$x_t$ = ({states[frame, 0]:.4f}, {states[frame, 1]:.4f})"
    )

    return line, point, time_line, info_box

anim = FuncAnimation(
    fig,
    update,
    frames=T + 1,
    init_func=init,
    interval=250,
    blit=True
)

plt.tight_layout()

# Save final-frame PNG for paper
update(T)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "fixed_baseline_model.png", dpi=300, bbox_inches="tight")

plt.show()

# Optional save as MP4:
# writer = FFMpegWriter(fps=4)
# anim.save("fixed_baseline_model.mp4", writer=writer, dpi=150)

# Optional save as GIF:
# writer = PillowWriter(fps=4)
# anim.save("fixed_baseline_model.gif", writer=writer, dpi=120)