"""Measure pairing sensitivity to the original PCP code and nonnegative support."""

import json
from pathlib import Path

import numpy as np

from reproduce import DATASETS, GRID, ROOT, load_data, sampling
from summarize import PAPER, pair
from verify_runs import interval_union_length


def metrics(centers, responses, radius, nonnegative=False):
    lengths = interval_union_length(centers, radius, lower_bound=0 if nonnegative else None)
    covered = (np.abs(centers - responses[:, None]) <= radius).any(axis=1)
    return {"eff": float(lengths.mean()), "cover": float(covered.mean())}


def main():
    output = {}
    for dataset in DATASETS:
        directory = ROOT / "results/formal" / dataset
        files = list(sorted(directory.glob("seed-[0-9][0-9][0-9][0-9][0-9].json")))
        if not files:
            continue
        _, y = load_data(dataset)
        pcp_source, pcp_nonnegative, orca_primary, orca_nonnegative = [], [], [], []
        for path in files:
            run = json.loads(path.read_text(encoding="utf-8"))
            signature = run["signature"]
            cache_path = path.with_name(f"{path.stem}-{signature[:12]}.npz")
            with np.load(cache_path) as predictions:
                held, quantiles = predictions["indices"], predictions["quantiles"]
            uniform = run["shared_uniform_levels"]
            centers = np.vstack([np.interp(uniform, GRID, row) for row in quantiles])
            original_pcp_scores = np.abs(centers[500:1000] - y[held[500:1000], None]).min(axis=1)
            original_pcp_radius = np.quantile(original_pcp_scores, 0.90)
            test_y = y[held[1000:]]
            pcp_source.append(metrics(centers[1000:], test_y, original_pcp_radius))
            pcp_radius = run["methods"]["PCP"]["radius"]
            pcp_nonnegative.append(metrics(centers[1000:], test_y, pcp_radius, nonnegative=True))
            ranked = sampling.rank_samples_by_density(centers[1000:, :, None], k_neighbor=4)[..., 0]
            orca_radius = np.array(run["methods"]["ORCA-MILP"]["radius"])
            orca_primary.append(run["methods"]["ORCA-MILP"])
            orca_nonnegative.append(metrics(ranked, test_y, orca_radius, nonnegative=True))
        output[dataset] = {
            "PCP_interpolated_reference_quantile": pair(pcp_source, orca_primary, PAPER[dataset]),
            "both_sets_intersected_with_nonnegative_support": pair(
                pcp_nonnegative, orca_nonnegative, PAPER[dataset],
            ),
            "PCP_interpolated_reference_means": {
                key: float(np.mean([result[key] for result in pcp_source])) for key in ("cover", "eff")
            },
        }
    path = ROOT / "results" / "calibration-and-support-sensitivity.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print({dataset: result["PCP_interpolated_reference_quantile"]["pairs"] for dataset, result in output.items()})


if __name__ == "__main__":
    main()
