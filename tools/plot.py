"""Regenerate the training figure and check the published rolling means."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "results/training.csv").open() as f:
    rows = list(csv.DictReader(f))

games = np.array([int(r["game"]) for r in rows])
steps = np.array([int(r["steps"]) for r in rows])
rewards = np.array([float(r["reward"]) for r in rows])
sums = np.r_[0, rewards.cumsum()]
starts = np.maximum(games - 30, 0)
rolling = (sums[games] - sums[starts]) / (games - starts)
np.testing.assert_allclose(rolling, [float(r["average_last_30"]) for r in rows])
boundary = games[np.searchsorted(steps, 1_000_000)]
peak = rolling.argmax()

fig, ax = plt.subplots(figsize=(9, 3.7), dpi=180)
ink = "#1b2e40"
ax.set_axisbelow(True)
ax.grid(axis="y", color="#dce3e9", linewidth=.65)
ax.axvspan(0, boundary, color="#f1f5f9")
ax.axvline(boundary, color="#718599", linewidth=1, linestyle="--")
ax.plot(games, rolling, lw=.9, color="#076d80")
ax.text(boundary - 140, 63, f"Exploration reaches 10%\nat game {boundary:,}",
        ha="right", color=ink, fontsize=9)
ax.scatter(games[peak], rolling[peak], s=26, color="#b23e16", zorder=4)
ax.text(games[peak] - 115, rolling[peak] + 1.8,
        f"Peak {rolling[peak]:.1f} at game {games[peak]:,}", ha="right",
        color="#9c3212", fontsize=9)
ax.set(xlim=(0, games[-1]), ylim=(0, 78), xlabel="Training game",
       ylabel="Mean clipped reward (last 30 games)")
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax.tick_params(length=0, pad=5, colors=ink, labelsize=9)
for axis in (ax.xaxis, ax.yaxis):
    axis.label.set_color(ink)
    axis.labelpad = 9
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "media/learning-curve.png")
