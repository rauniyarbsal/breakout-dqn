"""Rebuild the learning curve and the evaluation and replay plots."""

import csv
import json
from collections import Counter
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
plt.close(fig)

# Test scores and the separate local replay have different units of observation.
with (ROOT / "results/evaluation.csv").open() as f:
    counts = Counter(int(row["score"]) for row in csv.DictReader(f))
trace = json.loads((ROOT / "results/replay-11045.json").read_text())
changes = sorted((int(k), v) for k, v in trace["score_by_decision"].items())
last, final = changes[-1]
end = trace["time_limit_step"]
decisions, points = zip((0, 0), *changes, (end, final))

teal, rust = "#076d80", "#b23e16"
fig, (scores, replay) = plt.subplots(
    1, 2, figsize=(9, 2.85), dpi=180, gridspec_kw={"width_ratios": [1, 1.55]}
)
fig.subplots_adjust(left=.095, right=.965, bottom=.23, top=.80, wspace=.36)
for panel in (scores, replay):
    panel.spines[:].set_visible(False)
    panel.tick_params(length=0, pad=6, colors=ink, labelsize=9)
    panel.set_axisbelow(True)
    panel.xaxis.label.set_color(ink)
    panel.xaxis.labelpad = 9

scores.set_title(f"Scores across {sum(counts.values())} games", loc="left",
                 fontsize=11, color=ink, weight="bold", pad=14)
for i, (score, count) in enumerate(sorted(counts.items())):
    scores.barh(i, count, height=.59, color=teal)
    scores.text(count + .8, i, str(count), va="center", color=ink, fontsize=10)
scores.set_yticks(range(len(counts)), [f"{s} pts" for s in sorted(counts)])
scores.set(xlim=(0, max(counts.values()) * 1.16), xticks=[], xlabel="Number of games")
for panel in (scores, replay):
    panel.xaxis.set_label_coords(.5, -.21)

replay.set_title(f"Score in one {final}-point replay", loc="left", fontsize=11,
                 color=ink, weight="bold", pad=14)
replay.grid(axis="y", color="#dce3e9", linewidth=.65)
replay.step(decisions, points, where="post", color=teal, lw=1.8)
replay.scatter(last, final, color=rust, s=26, zorder=3)
replay.text(last + 700, final - 32, f"Last points at decision {last:,}",
            color=rust, va="top", fontsize=9)
replay.text((last + end) / 2, final * .42, f"{end - last:,} decisions\nwithout scoring",
            ha="center", va="center", fontsize=10, color=ink, backgroundcolor="white")
replay.set(xlim=(0, end), ylim=(0, 430), xlabel="Agent decisions",
           xticks=[0, 10_000, 20_000, end], yticks=[0, 100, 200, 300, 400])
replay.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
fig.savefig(ROOT / "media/test-and-replay.png")
plt.close(fig)
