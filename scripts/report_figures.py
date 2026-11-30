"""Render the paired efficiency differences and the published point estimates."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATASETS = ("Blog", "Fb1", "Fb2")


def main():
    summaries = json.loads((RESULTS / "summary.json").read_text())
    if any(summaries[dataset]["pairs"] != 30 for dataset in DATASETS):
        raise SystemExit("A scientific figure requires all 90 formal pairs.")
    values = {}
    with (RESULTS / "paired_runs.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["method"] in ("PCP", "ORCA-MILP"):
                key = row["dataset"], int(row["seed"])
                values.setdefault(key, {})[row["method"]] = float(row["eff"])

    fig, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for index, dataset in enumerate(DATASETS):
        per_seed = np.array([values[dataset, i]["PCP"] - values[dataset, i]["ORCA-MILP"] for i in range(30)])
        entry = summaries[dataset]
        mean = entry["comparisons"]["PCP vs ORCA-MILP"]["eff_difference"]["mean"]
        low, high = entry["comparisons"]["PCP vs ORCA-MILP"]["eff_difference"]["ci95"]
        published = entry["paper"][0] - entry["paper"][2]
        jitter = np.random.default_rng(index).uniform(-0.075, 0.075, len(per_seed))
        axis.scatter(per_seed, index + 0.12 + jitter, color="#468e9c", alpha=0.50, s=18,
                     label="Paired seed" if index == 0 else None)
        axis.errorbar(mean, index - 0.12, xerr=[[mean - low], [high - mean]], capsize=4,
                      c="#143145", marker="o", lw=2, zorder=3,
                      label="Local mean and 95% paired CI" if index == 0 else None)
        axis.scatter(published, index - 0.12, color="#a94b1f", marker="D", s=47, zorder=3,
                     label="Paper mean difference" if index == 0 else None)
    axis.axvline(0, lw=1, c="#7e858c", linestyle="--")
    axis.set_yticks(range(len(DATASETS)), DATASETS)
    axis.set_ylim(len(DATASETS) - 0.45, -0.55)
    axis.set_xlabel("Mean set length difference (PCP − ORCA), in comments")
    axis.set_title("Paired efficiency differences across 30 seeds per dataset", loc="left", pad=15)
    axis.grid(axis="x", alpha=0.23)
    for spine in ("right", "top", "left"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, ncols=3)
    fig.savefig(RESULTS / "paired-efficiency.png", dpi=200)


if __name__ == "__main__":
    main()
