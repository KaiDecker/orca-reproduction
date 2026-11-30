"""Run paired Table 3 experiments with isolated pilot and resumable formal results."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import highspy
import numpy as np
import psutil
import sklearn

from allocation import quota_alpha, solve_milp
from data_qrf import GRID, ROOT, load_data, predict_quantiles, train_forest

sys.path.insert(0, str(ROOT / "work" / "author-orca"))
from orca import conformal, metrics, optimize, sampling

AUTHOR_COMMIT = "596d98b2a6668467cba43181ef14be4e888e7b85"
DATASETS = ("Blog", "Fb1", "Fb2")
ALPHA = 0.1
K = 20
N_EXPLORATION, N_CALIBRATION, N_TEST = 500, 500, 1000
N_HELD = N_EXPLORATION + N_CALIBRATION + N_TEST
METHODS = ("PCP", "PCP-1000", "ORCA-MILP", "ORCA-LP", "ORCA-Greedy", "CQR")
PROCESS = psutil.Process()
BASE = ROOT / "results"


def save_json(path, document):
    temporary = path.with_suffix(".temporary")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def config_hash():
    digest = hashlib.sha256(AUTHOR_COMMIT.encode())
    for file in (
        ROOT / "DATA_MANIFEST.json", Path(__file__),
        ROOT / "scripts" / "allocation.py", ROOT / "scripts" / "data_qrf.py",
    ):
        digest.update(file.read_bytes())
    for version in (platform.python_version(), np.__version__, sklearn.__version__, highspy.Highs().version()):
        digest.update(version.encode())
    return digest.hexdigest()


def cached_predictions(x, y, seed, jobs, cache_path):
    if cache_path.exists():
        with np.load(cache_path) as saved:
            return saved["indices"], saved["quantiles"], float(saved["fit"]), float(saved["predict"])

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(y))
    held, train = permutation[:N_HELD], permutation[N_HELD:]
    x_train = x[train]
    y_train = y[train]
    start = perf_counter()
    forest = train_forest(x_train, y_train, seed, jobs)
    fit_time = perf_counter() - start
    print(f"  QRF fit {fit_time:.1f}s", flush=True)
    start = perf_counter()
    quantiles = predict_quantiles(forest, x_train, y_train, x[held])
    predict_time = perf_counter() - start
    temporary = cache_path.with_suffix(".temporary.npz")
    np.savez_compressed(temporary, indices=held, quantiles=quantiles, fit=fit_time, predict=predict_time)
    temporary.replace(cache_path)
    print(f"  QRF prediction {predict_time:.1f}s", flush=True)
    return held, quantiles, fit_time, predict_time


def slab_coverage(x, coverages, seed):
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((x.shape[1], 100))
    directions /= np.linalg.norm(directions, axis=0)
    projected = x @ directions
    quota = math.ceil(0.2 * len(x))
    worst = np.ones(coverages.shape[1])
    for projection in projected.T:
        order = projection.argsort(kind="stable")
        sorted_projection = projection[order]
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_projection)) + 1, len(x)]
        starts, ends = np.triu_indices(len(boundaries), k=1)
        starts, ends = boundaries[starts], boundaries[ends]
        counts = ends - starts
        valid = counts >= quota
        starts, ends, counts = starts[valid], ends[valid], counts[valid]
        prefix = np.vstack([np.zeros(coverages.shape[1]), coverages[order].cumsum(axis=0)])
        for i in range(coverages.shape[1]):
            worst[i] = min(worst[i], ((prefix[ends, i] - prefix[starts, i]) / counts).min())
    return worst


def memory_peak():
    snapshot = PROCESS.memory_info()
    return getattr(snapshot, "peak_wset", snapshot.rss)


def record_set(name, residuals, centers, radius, methods, coverage, times):
    start = perf_counter()
    covered = (residuals <= radius).any(axis=1)
    lengths = metrics.region_size(centers, radius)
    if not np.isfinite(lengths).all() or len(lengths) != N_TEST:
        raise RuntimeError(f"{name}: missing or nonfinite interval lengths")
    methods[name] = {
        "cover": float(covered.mean()), "eff": float(lengths.mean()),
        "radius": np.asarray(radius).tolist(),
        **times, "evaluate_sec": perf_counter() - start,
    }
    coverage.append(covered)
    print(f"  {name} ready", flush=True)


def run_seed(dataset, x, y, seed, directory, jobs, limit, threads, signature):
    started = perf_counter()
    peak_before = memory_peak()
    cache_path = directory / f"seed-{seed:05d}-{signature[:12]}.npz"
    held, quantiles, fit_time, predict_time = cached_predictions(x, y, seed, jobs, cache_path)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 719]))
    start = perf_counter()
    levels = rng.uniform(size=K)
    draws = np.vstack([np.interp(levels, GRID, row) for row in quantiles])[..., None]
    ranked = sampling.rank_samples_by_density(draws, k_neighbor=4)
    raw_residual = sampling.residual_matrix(y[held], draws)
    ranked_residual = sampling.residual_matrix(y[held], ranked)
    sample_time = perf_counter() - start
    end_cal = N_EXPLORATION + N_CALIBRATION
    exploration = slice(0, N_EXPLORATION)
    calibration = slice(N_EXPLORATION, end_cal)
    test = slice(end_cal, N_HELD)

    rows = {}
    coverages = []
    for name, segment in (("PCP", calibration), ("PCP-1000", slice(0, end_cal))):
        start = perf_counter()
        pcp = conformal.PCP(alpha=ALPHA)
        radius = pcp.calibrate(raw_residual[segment])
        record_set(name, raw_residual[test], draws[test], radius, rows, coverages, {
            "optimize_sec": 0.0, "calibrate_sec": perf_counter() - start,
        })

    results = {}
    for name, method in (
        ("ORCA-MILP", lambda e, a, d: solve_milp(e, a, d, optimize, limit, threads)),
        ("ORCA-LP", lambda e, a, d: optimize.solve_orca_lp(e, quota_alpha(len(e), a), d, with_zero=True)),
        ("ORCA-Greedy", lambda e, a, d: optimize.solve_orca_greedy(e, quota_alpha(len(e), a), d)),
    ):
        start = perf_counter()
        orca = conformal.ORCA(alpha=ALPHA, solver=method)
        orca.fit(ranked_residual[exploration])
        optimize_time = perf_counter() - start
        exploration_count = int((ranked_residual[exploration] <= orca.thresholds).any(axis=1).sum())
        if exploration_count < 450:
            raise RuntimeError(f"{name} returned an infeasible allocation ({exploration_count} / 450)")
        start = perf_counter()
        radius = orca.calibrate(ranked_residual[calibration])
        record_set(name, ranked_residual[test], ranked[test], radius, rows, coverages, {
            "optimize_sec": optimize_time, "calibrate_sec": perf_counter() - start,
        })
        results[name] = {
            **orca.solver_result["details"],
            "exploration_count": exploration_count,
            "scale": float(orca.scale), "thresholds": orca.thresholds.tolist(),
        }

    start = perf_counter()
    lower, upper = quantiles[:, 4], quantiles[:, 94]
    scores = np.maximum(lower[calibration] - y[held][calibration], y[held][calibration] - upper[calibration])
    q = conformal.conformal_quantile(scores, ALPHA)
    calibration_time = perf_counter() - start
    start = perf_counter()
    lo, hi = lower[test] - q, upper[test] + q
    covered = (y[held][test] >= lo) & (y[held][test] <= hi)
    rows["CQR"] = {
        "cover": float(covered.mean()), "eff": float(np.maximum(0, hi - lo).mean()),
        "optimize_sec": 0.0, "calibrate_sec": calibration_time, "evaluate_sec": perf_counter() - start,
    }
    coverages.append(covered)

    start = perf_counter()
    slab = slab_coverage(x[held][test], np.column_stack(coverages), seed)
    worst_slab_time = perf_counter() - start
    for name, value in zip(METHODS, slab):
        rows[name]["cond_cover"] = float(value)
    return {
        "dataset": dataset, "seed": seed, "signature": signature,
        "config": {"qrf_jobs": jobs, "milp_threads": threads, "milp_time_limit": limit},
        "test_points": N_TEST, "shared_uniform_levels": levels.tolist(),
        "fit_sec": fit_time, "predict_quantiles_sec": predict_time, "sample_and_rank_sec": sample_time,
        "worst_slab_sec": worst_slab_time, "wall_sec": perf_counter() - started,
        "process_peak_bytes": memory_peak(), "process_peak_before_run_bytes": peak_before,
        "methods": rows, "solvers": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "formal"), required=True)
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--solver-threads", type=int, default=4)
    parser.add_argument("--milp-limit", type=float, default=60)
    args = parser.parse_args()
    count_failed = 0
    signature = config_hash()
    seeds = [10000] if args.mode == "pilot" else range(30)
    for dataset in args.dataset:
        path = BASE / args.mode / dataset
        path.mkdir(parents=True, exist_ok=True)
        x, y = load_data(dataset)
        print(f"{dataset} {x.shape}, raw response [{y.min()}, {y.max()}]", flush=True)
        for seed in seeds:
            file = path / f"seed-{seed:05d}.json"
            if file.exists():
                previous = json.loads(file.read_text(encoding="utf-8"))
                expected = {"qrf_jobs": args.jobs, "milp_threads": args.solver_threads,
                            "milp_time_limit": args.milp_limit}
                if previous["signature"] != signature or previous["config"] != expected:
                    raise RuntimeError(f"Existing result uses a different configuration: {file}")
                print(f"{dataset} seed {seed}: checkpoint exists", flush=True)
                continue
            print(f"{dataset} seed {seed} ({args.mode})", flush=True)
            try:
                report = run_seed(dataset, x, y, seed, path, args.jobs, args.milp_limit,
                                  args.solver_threads, signature)
                save_json(file, report)
                print(f"  saved in {report['wall_sec']:.1f}s; process peak {report['process_peak_bytes']/2**20:.0f} MiB",
                      flush=True)
            except Exception:
                count_failed += 1
                failure = traceback.format_exc()
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                (path / f"seed-{seed:05d}-failed-{stamp}.log").write_text(failure, encoding="utf-8")
                print(failure, file=sys.stderr, flush=True)
            if args.mode == "formal":
                time.sleep(0.1)
    return int(count_failed > 0)


if __name__ == "__main__":
    sys.exit(main())
