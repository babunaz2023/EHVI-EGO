"""
Plot the results of one EHVI-EGO run: hypervolume convergence and the
obtained Pareto front against the true DTLZ2 front.

Usage:
    python plot_results.py                      # uses results/Zone_0
    python plot_results.py results/Zone_3 out.png
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

run_dir = sys.argv[1] if len(sys.argv) > 1 else "results/Zone_0"
out_png = sys.argv[2] if len(sys.argv) > 2 else "docs/example_run.png"

hv = pd.read_csv(f"{run_dir}/HyperVolume.csv")
F = pd.read_csv(f"{run_dir}/cumulative_F.csv", header=None).values
front = F[NonDominatedSorting().do(F, only_non_dominated_front=True)]
front = front[np.argsort(front[:, 0])]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.plot(hv["Iteration"], hv["HV_Ratio"], color="#2a6fdb", lw=2)
ax1.axhline(1.0, color="grey", ls="--", lw=1, label="True Pareto front")
ax1.set_xlabel("Iteration (function evaluations after initial design)")
ax1.set_ylabel("HV ratio  (HV / HV of true PF)")
ax1.set_title("Hypervolume convergence")
ax1.set_ylim(0, 1.05)
ax1.legend(loc="lower right")
ax1.grid(alpha=0.3)

t = np.linspace(0, np.pi / 2, 200)
ax2.plot(np.cos(t), np.sin(t), color="grey", ls="--", lw=1, label="True Pareto front")
ax2.scatter(F[:, 0], F[:, 1], s=12, color="#bbbbbb", label="All evaluated points")
ax2.scatter(front[:, 0], front[:, 1], s=28, color="#d9480f", label="Non-dominated points")
ax2.set_xlabel("$f_1$")
ax2.set_ylabel("$f_2$")
ax2.set_title("Objective space")
ax2.set_xlim(0, 1.6)
ax2.set_ylim(0, 1.6)
ax2.set_aspect("equal")
ax2.legend(loc="upper right", fontsize=8)
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(out_png, dpi=150)
print(f"Saved {out_png}")
