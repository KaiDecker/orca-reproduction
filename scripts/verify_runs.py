"""Check formal inputs, calibration, metric calculations and MILP certificates."""

import json
import math
from pathlib import Path

import numpy as np

from reproduce import ALPHA, DATASETS, GRID, ROOT, load_data, sampling


def interval_union_length(centers, radii, lower_bound=None):
    left, right = centers - radii, centers + radii
    if lower_bound is not None:
        left = np.maximum(left, lower_bound)
    order = np.argsort(left, axis=1)
    left = np.take_along_axis(left, order, axis=1)
    right = np.take_along_axis(right, order, axis=1)
    rightmost = np.maximum.accumulate(right, axis=1)
    novel_start = np.maximum(left, np.column_stack((np.full(len(left), -np.inf), rightmost[:, :-1])))
    return np.maximum(0, right - novel_start).sum(axis=1)


def verify_method(name, run, centers, ranked, responses):
    entry = run["methods"][name]
    is_orca = name.startswith("ORCA")
    predictions = ranked if is_orca else centers
    residuals = np.abs(predictions - responses[:, None])
    radius = np.array(entry["radius"])
    if is_orca:
        solver = run["solvers"][name]
        threshold = np.array(solver["thresholds"])
        covered_explore = (residuals[:500] <= threshold).any(axis=1).sum()
        assert covered_explore == solver["exploration_count"] and covered_explore >= 450
        if name == "ORCA-MILP":
            assert np.isclose(threshold.sum(), solver["objective_total"], atol=1e-7)
            assert solver["best_bound"] <= solver["objective_total"] + 1e-7
            if solver["certified_optimal"]:
                assert solver["status"] == "Optimal" and solver["optimality_gap"] <= 1e-7
        cal_residuals = residuals[500:1000]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = cal_residuals / threshold
        ratios = np.where((threshold == 0) & (cal_residuals == 0), 0, ratios)
        scores = ratios.min(axis=1)
        multiplier = np.sort(scores)[450]
        assert np.isclose(multiplier, solver["scale"])
        assert np.allclose(radius, multiplier * threshold)
    else:
        calibration = residuals[:1000] if name == "PCP-1000" else residuals[500:1000]
        position = math.ceil((1 - ALPHA) * (len(calibration) + 1)) - 1
        assert np.isclose(np.sort(calibration.min(axis=1))[position], radius)

    test_residuals = residuals[1000:]
    assert len(test_residuals) == 1000
    assert np.isclose((test_residuals <= radius).any(axis=1).mean(), entry["cover"])
    independently_computed = interval_union_length(predictions[1000:], radius)
    assert np.isclose(independently_computed.mean(), entry["eff"])


def validate_file(path, dataset, y):
    run = json.loads(path.read_text(encoding="utf-8"))
    seed = run["seed"]
    assert run["dataset"] == dataset and path.stem == f"seed-{seed:05d}"
    assert run["test_points"] == 1000
    signature = run["signature"]
    with np.load(path.with_name(f"seed-{seed:05d}-{signature[:12]}.npz")) as cache:
        held, quantiles = cache["indices"], cache["quantiles"]
    assert np.array_equal(held, np.random.default_rng(seed).permutation(len(y))[:2000])
    assert len(np.unique(held)) == 2000 and quantiles.shape == (2000, 99)
    assert np.isfinite(quantiles).all() and np.all(np.diff(quantiles, axis=1) >= 0)
    expected = np.random.default_rng(np.random.SeedSequence([seed, 719])).uniform(size=20)
    assert np.array_equal(run["shared_uniform_levels"], expected)
    centers = np.vstack([np.interp(expected, GRID, row) for row in quantiles])
    ranked = sampling.rank_samples_by_density(centers[..., None], k_neighbor=4)[..., 0]
    for name in ("PCP", "PCP-1000", "ORCA-MILP", "ORCA-LP", "ORCA-Greedy"):
        verify_method(name, run, centers, ranked, y[held])
    return seed


def main():
    checks = {}
    for dataset in DATASETS:
        _, responses = load_data(dataset)
        directory = ROOT / "results/formal" / dataset
        files = sorted(directory.glob("seed-[0-9][0-9][0-9][0-9][0-9].json"))
        completed = [validate_file(file, dataset, responses) for file in files]
        assert set(completed).issubset(range(30)) and len(completed) == len(set(completed))
        checks[dataset] = {"verified_seeds": completed, "all_30_present": completed == list(range(30)),
                           "saved_failures": len(list(directory.glob("*-failed-*.log")))}
        print(f"{dataset} {len(completed)}/30 seed files verified")
    document = {"datasets": checks, "checks": [
        "pinned data checksums and shape", "seeded disjoint partition and shared draw levels",
        "exploration quota and MILP objective/bound", "independent calibration order statistic",
        "marginal coverage", "independent vectorized interval-union length across 1000 points",
    ]}
    output = ROOT / "results" / "validation.json"
    output.write_text(json.dumps(document, indent=2), encoding="utf-8")
    if not all(report["all_30_present"] for report in checks.values()):
        raise SystemExit("The formal result set is incomplete.")


if __name__ == "__main__":
    main()
