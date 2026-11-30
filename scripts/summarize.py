"""Aggregate complete or in-progress formal results without mixing in pilot runs."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
PAPER = {"Blog": (8.27, 0.21, 3.61, 1.27), "Fb1": (7.79, 0.28, 3.70, 1.75),
         "Fb2": (9.35, 0.21, 5.68, 1.62)}
PAPER_COVERAGE = {
    "Blog": {"PCP": ("0.90 ± 0.01", "0.81 ± 0.04"), "ORCA": ("0.90 ± 0.01", "0.82 ± 0.05")},
    "Fb1": {"PCP": ("0.90 ± 0.01", "0.82 ± 0.03"), "ORCA": ("0.90 ± 0.02", "0.80 ± 0.05")},
    "Fb2": {"PCP": ("0.90 ± 0.01", "0.83 ± 0.02"), "ORCA": ("0.90 ± 0.01", "0.80 ± 0.04")},
}
PAPER_BASELINES = {
    "Blog": {"CQR": "16.18 ± 2.61", "CHR": "10.26 ± 1.77", "DCP-CQR": "11.37 ± 1.76",
             "DistSplit": "16.93 ± 2.13", "CDSplit": "39.95 ± 3.30",
             "CRD": "63.07 ± 37.05", "R2CCP": "10.95 ± 1.82"},
    "Fb1": {"CQR": "14.78 ± 2.31", "CHR": "11.23 ± 1.34", "DCP-CQR": "13.73 ± 1.55",
            "DistSplit": "15.88 ± 2.07", "CDSplit": "35.09 ± 2.69",
            "CRD": "54.07 ± 40.50", "R2CCP": "12.97 ± 0.82"},
    "Fb2": {"CQR": "18.31 ± 1.57", "CHR": "10.12 ± 1.04", "DCP-CQR": "10.54 ± 1.12",
            "DistSplit": "12.48 ± 1.43", "CDSplit": "44.41 ± 1.61",
            "CRD": "56.26 ± 26.64", "R2CCP": "13.39 ± 1.65"},
}
FIELDS = ("cover", "cond_cover", "eff", "runtime_sec", "peak_mib")


def statistics(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return {"mean": mean, "sd": None, "se": None, "ci95": None}
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(len(values))
    half_width = float(t.ppf(0.975, len(values) - 1)) * se
    return {"mean": mean, "sd": sd, "se": se, "ci95": [mean - half_width, mean + half_width]}


def pair(pcp, orca, paper):
    reduction = 1 - np.mean([row["eff"] for row in orca]) / np.mean([row["eff"] for row in pcp])
    gap = statistics([a["eff"] - b["eff"] for a, b in zip(pcp, orca)])
    cover_gap = statistics([a["cover"] - b["cover"] for a, b in zip(pcp, orca)])
    covers = [np.mean([row["cover"] for row in group]) for group in (pcp, orca)]
    combined_se = math.hypot(paper[1], paper[3])
    return {
        "pairs": len(orca), "average_eff_reduction": float(reduction),
        "eff_difference": gap, "coverage_difference": cover_gap,
        "published_se_threshold": combined_se, "published_se_sum": paper[1] + paper[3],
        "within_published_se_threshold": bool(gap["mean"] <= combined_se),
        "within_published_se_sum": bool(gap["mean"] <= paper[1] + paper[3]),
        "within_replicated_paired_se": None if gap["se"] is None else bool(gap["mean"] <= gap["se"]),
        "similar_coverage": bool(all(0.89 <= v <= 0.91 for v in covers) and abs(covers[0] - covers[1]) <= 0.01),
        "orca_smaller_below_coverage_floor": bool(gap["mean"] > 0 and covers[1] < 0.89),
    }


def mean_se(stats, places=3):
    mean = f"{stats['mean']:.{places}f}"
    if stats["se"] is None:
        return f"{mean} (SE unavailable)"
    return f"{mean} ± {stats['se']:.{places}f}"


def main():
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    combined = {}
    raw = []
    for dataset, paper in PAPER.items():
        directory = output / "formal" / dataset
        runs = [json.loads(file.read_text(encoding="utf-8")) for file in
                sorted(directory.glob("seed-[0-9][0-9][0-9][0-9][0-9].json"))]
        if not runs:
            combined[dataset] = {"pairs": 0}
            continue
        reference = (runs[0]["signature"], runs[0]["config"])
        assert all(run["dataset"] == dataset and run["test_points"] == 1000
                   and (run["signature"], run["config"]) == reference for run in runs)
        seeds = [run["seed"] for run in runs]
        assert len(set(seeds)) == len(seeds) and set(seeds).issubset(range(30))
        methods = list(runs[0]["methods"])
        certified_indices = [i for i, run in enumerate(runs) if run["solvers"]["ORCA-MILP"]["certified_optimal"]]
        entries = {
            "pairs": len(runs), "paper": paper, "methods": {}, "comparisons": {},
            "additional_baselines": {},
            "milp_status": dict(Counter(run["solvers"]["ORCA-MILP"]["status"] for run in runs)),
            "milp_certified": sum(run["solvers"]["ORCA-MILP"]["certified_optimal"] for run in runs),
            "milp_gap": statistics([run["solvers"]["ORCA-MILP"]["optimality_gap"] for run in runs]),
            "run_wall_seconds": statistics([run["wall_sec"] for run in runs]),
            "peak_mib_max": max(run["process_peak_bytes"] for run in runs) / 2**20,
        }
        methods_by_seed = {}
        for method in methods:
            metrics = []
            for run in runs:
                row = run["methods"][method]
                solver = run["solvers"].get(method, {})
                record = {
                    "dataset": dataset, "seed": run["seed"], "method": method,
                    **{field: row[field] for field in ("cover", "cond_cover", "eff")},
                    "runtime_sec": sum(row[field] for field in ("optimize_sec", "calibrate_sec", "evaluate_sec")),
                    "peak_mib": run["process_peak_bytes"] / 2**20,
                    "solver_status": solver.get("status"),
                    "certified_optimal": solver.get("certified_optimal"),
                    "objective_total": solver.get("objective_total"), "best_bound": solver.get("best_bound"),
                    "optimality_gap": solver.get("optimality_gap"), "time_limit": solver.get("time_limit"),
                }
                raw.append(record)
                metrics.append(record)
            methods_by_seed[method] = metrics
            entries["methods"][method] = {metric: statistics([row[metric] for row in metrics]) for metric in FIELDS}
        for baseline in ("PCP", "PCP-1000"):
            for solver in ("ORCA-MILP", "ORCA-LP", "ORCA-Greedy"):
                entries["comparisons"][f"{baseline} vs {solver}"] = pair(
                    methods_by_seed[baseline], methods_by_seed[solver], paper,
                )
        if certified_indices:
            entries["certified_only_comparison"] = pair(
                [methods_by_seed["PCP"][i] for i in certified_indices],
                [methods_by_seed["ORCA-MILP"][i] for i in certified_indices], paper,
            )
        extra = ROOT / "results/additional/formal" / dataset
        core_seeds = set(seeds)
        for method in ("CHR", "DistSplit", "CQR2", "CRD-residual"):
            results = [json.loads(path.read_text(encoding="utf-8")) for path in
                       sorted((extra / method).glob("seed-[0-9][0-9][0-9][0-9][0-9].json"))]
            if not results:
                continue
            assert all(row["dataset"] == dataset and row["method"] == method
                       and row["seed"] in core_seeds and row["signature"] == reference[0] for row in results)
            entries["additional_baselines"][method] = {"seeds": len(results), **{
                field: statistics([row[field] for row in results]) for field in FIELDS
            }}
            raw.extend({key: row.get(key) for key in raw[0]} for row in results)
        combined[dataset] = entries

    table = [
        "# Table 3 core comparison", "",
        "Formal runs only. Efficiency is mean interval-union length across 1,000 test points per seed.",
        "Time per method covers fitting the allocation if applicable, calibrating and evaluating.",
        "Memory is the experiment process peak, shared across methods.", "",
        "| Dataset | Method | Formal seeds | Cover | Cond_Cover | Eff | Time (s) | Process peak (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset, (pcp, pcp_se, orca, orca_se) in PAPER.items():
        for method, value, se in [("PCP", pcp, pcp_se), ("ORCA", orca, orca_se)]:
            cover, conditional = PAPER_COVERAGE[dataset][method]
            table.append(f"| {dataset} | {method} (paper) | 30 | {cover} | {conditional} | {value:.2f} ± {se:.2f} | | |")
        section = combined[dataset]
        for method, metrics in section.get("methods", {}).items():
            cells = " | ".join(mean_se(metrics[metric]) for metric in FIELDS)
            table.append(f"| {dataset} | {method} | {section['pairs']} / 30 | {cells} |")
    table.extend(["", "## Paired primary comparison", "",
                  "| Dataset | Pairs | Eff PCP − ORCA (95% CI) | Relative reduction | Comparable coverage | Published SE rule triggered | Certified MILP |",
                  "| --- | ---: | ---: | ---: | --- | --- | ---: |"])
    for dataset, section in combined.items():
        if not section["pairs"]:
            table.append(f"| {dataset} | 0 / 30 | | | | | |")
            continue
        p = section["comparisons"]["PCP vs ORCA-MILP"]
        delta = p["eff_difference"]
        interval = "" if delta["ci95"] is None else f" [{delta['ci95'][0]:.3f}, {delta['ci95'][1]:.3f}]"
        table.append(f"| {dataset} | {p['pairs']} / 30 | {delta['mean']:.3f}{interval} | "
                     f"{100 * p['average_eff_reduction']:.2f}% | {p['similar_coverage']} | "
                     f"{p['within_published_se_threshold']} | {section['milp_certified']} / {p['pairs']} |")
    table.extend(["", "## Additional baselines", "",
                  "CQR2 is the public inverse-quantile-plus-CQR implementation audited as a counterpart to DCP-CQR.",
                  "", "| Dataset | Paper method | Paper Eff | Local method | Seeds | Cover | Cond_Cover | Eff | Time (s) |",
                  "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"])
    for dataset, entries in PAPER_BASELINES.items():
        section = combined[dataset]
        for paper_name, paper_eff in entries.items():
            method = {"DCP-CQR": "CQR2", "CRD": "CRD-residual"}.get(paper_name, paper_name)
            stats = section.get("additional_baselines", {}).get(method)
            if paper_name == "CQR" and "CQR" in section.get("methods", {}):
                stats = {"seeds": section["pairs"], **section["methods"]["CQR"]}
            if stats:
                cells = " | ".join(mean_se(stats[key]) for key in FIELDS[:-1])
                table.append(f"| {dataset} | {paper_name} | {paper_eff} | {method} | {stats['seeds']} / 30 | {cells} |")
            else:
                table.append(f"| {dataset} | {paper_name} | {paper_eff} | | 0 / 30 | | | | |")
    (output / "TABLE_3.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(combined, indent=2, allow_nan=False), encoding="utf-8")
    if raw:
        with (output / "paired_runs.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, list(raw[0]))
            writer.writeheader()
            writer.writerows(raw)
    print({dataset: section["pairs"] for dataset, section in combined.items()})


if __name__ == "__main__":
    main()
