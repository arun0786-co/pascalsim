"""Predicted against measured time for every row (log-log).

usage: uv run python report/plot.py
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(p):
    return [(float(r["measured_ms"]), float(r["predicted_ms"])) for r in csv.DictReader(open(p)) if r["role"] != "calibration"]


dev, test = load("results/dev.csv"), load("results/phase2.csv")
fig, ax = plt.subplots(figsize=(5.2, 5.2))
lo, hi = 1e-3, 5e3
ax.plot([lo, hi], [lo, hi], color="#888", lw=0.8)
for n, f in enumerate((0.75, 1.25)):
    ax.plot([lo, hi], [lo * f, hi * f], color="#bbb", lw=0.6, ls="--", label="25% either side" if n == 0 else None)
ax.scatter(*zip(*dev), s=14, color="#999", label=f"development ({len(dev)} rows)")
ax.scatter(*zip(*test), s=14, color="#1f5aa6", label=f"held out ({len(test)} rows)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("measured on a GTX 1080 Ti (ms)")
ax.set_ylabel("predicted by pascalsim (ms)")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("docs/img/predicted_vs_measured.png", dpi=150)
print("docs/img/predicted_vs_measured.png")
