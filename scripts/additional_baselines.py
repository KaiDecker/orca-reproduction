"""Evaluate the released DistSplit and CHR implementations with the same QRF cache."""

import argparse
import importlib.util
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import psutil
from scipy.stats.mstats import mquantiles

from reproduce import ALPHA, DATASETS, GRID, N_EXPLORATION, N_HELD, N_TEST, ROOT
from reproduce import load_data, memory_peak, save_json, slab_coverage


class CachedQuantiles:
    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, indices):
        return self.predictions[indices.ravel().astype(int)]

    def get_quantiles(self):
        return GRID


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chr_predict(quantiles, calibration_y, y_min, y_max):
    source = ROOT / "work/chr/chr"
    histogram = load_module("chr_histogram", source / "histogram.py")
    grey_boxes = load_module("chr_grey_boxes", source / "grey_boxes.py")
    grid = np.linspace(y_min, y_max, 1000)
    estimator = histogram.Histogram(GRID, grid)
    end_cal = N_HELD - N_TEST
    start = perf_counter()
    masses = estimator.compute_histogram(quantiles[N_EXPLORATION:end_cal], y_min, y_max, ALPHA)
    accumulator = grey_boxes.HistogramAccumulator(masses, grid, ALPHA)
    epsilon = np.random.uniform(size=len(calibration_y))
    scores = accumulator.calibrate_intervals(calibration_y, epsilon=epsilon, verbose=False)
    level = (1 - ALPHA) * (1 + 1 / len(scores))
    adjusted_alpha = np.round(1 - mquantiles(scores, prob=level)[0], 4)
    calibration_seconds = perf_counter() - start
    masses = estimator.compute_histogram(quantiles[end_cal:], y_min, y_max, ALPHA)
    accumulator = grey_boxes.HistogramAccumulator(masses, grid, ALPHA)
    epsilon = np.random.uniform(size=N_TEST)
    _, intervals = accumulator.predict_intervals(adjusted_alpha, epsilon=epsilon)
    return intervals, calibration_seconds


def dist_split_predict(quantiles, calibration_y, y_min, y_max):
    if str(ROOT / "work" / "pcp") not in sys.path:
        sys.path.insert(0, str(ROOT / "work" / "pcp"))
    from other_baselines.dist_split import DistSplit

    estimator = DistSplit(CachedQuantiles(quantiles), ymin=y_min, ymax=y_max)
    end_cal = N_HELD - N_TEST
    indices = np.arange(N_HELD)[:, None]
    start = perf_counter()
    estimator.calibrate(indices[N_EXPLORATION:end_cal], calibration_y, ALPHA)
    calibration_seconds = perf_counter() - start
    return estimator.predict(indices[end_cal:]), calibration_seconds


def cqr2_predict(quantiles, calibration_y, y_min, y_max):
    # CHR's inverse quantile scores followed by its CQR correction.
    end_cal = N_HELD - N_TEST
    start = perf_counter()
    calibration = quantiles[N_EXPLORATION:end_cal]
    lower_indices = np.arange(48, -1, -1)
    upper_indices = np.arange(50, 99)
    nested = (calibration_y[:, None] >= calibration[:, lower_indices]) & (
        calibration_y[:, None] <= calibration[:, upper_indices]
    )
    levels = np.argmax(np.column_stack([nested, np.ones(len(calibration), dtype=bool)]), axis=1)
    probability = (1 - ALPHA) * (1 + 1 / len(calibration))
    position = min(48, int(mquantiles(levels, prob=probability)[0]))
    low, high = lower_indices[position], upper_indices[position]
    scores = np.maximum(calibration[:, low] - calibration_y, calibration_y - calibration[:, high])
    correction = np.quantile(scores, probability)
    calibration_seconds = perf_counter() - start
    return np.column_stack([
        quantiles[end_cal:, low] - correction, quantiles[end_cal:, high] + correction,
    ]), calibration_seconds


def run_baseline(method, dataset, seed_file, x, y, output):
    run = json.loads(seed_file.read_text(encoding="utf-8"))
    seed = run["seed"]
    signature = run["signature"]
    cache_path = seed_file.with_name(f"seed-{seed:05d}-{signature[:12]}.npz")
    with np.load(cache_path) as cache:
        held, quantiles = cache["indices"], cache["quantiles"]
    train = np.ones(len(y), dtype=bool)
    train[held] = False
    # The author examples use full-dataset bounds. Here use the training split.
    y_min, y_max = y[train].min(), y[train].max()
    end_cal = N_HELD - N_TEST
    cal_y = y[held[N_EXPLORATION:end_cal]]
    test_y, test_x = y[held[end_cal:]], x[held[end_cal:]]
    np.random.seed(seed)
    start = perf_counter()
    if method == "CRD-residual":
        from crd_adapter import predict

        covers, efficiency, calibrate_sec = predict(quantiles, y[held[:N_EXPLORATION]], cal_y, test_y)
    else:
        predictor = {"DistSplit": dist_split_predict, "CHR": chr_predict, "CQR2": cqr2_predict}[method]
        intervals, calibrate_sec = predictor(quantiles, cal_y, y_min, y_max)
        if intervals.shape != (N_TEST, 2) or not np.isfinite(intervals).all():
            raise ValueError(f"{method} returned invalid prediction intervals")
        covers = (test_y >= intervals[:, 0]) & (test_y <= intervals[:, 1])
        efficiency = np.maximum(0, intervals[:, 1] - intervals[:, 0]).mean()
    runtime = perf_counter() - start
    conditional = slab_coverage(test_x, covers[:, None], seed)[0]
    row = {
        "dataset": dataset, "seed": seed, "method": method, "signature": signature,
        "cover": float(covers.mean()), "cond_cover": float(conditional), "eff": float(efficiency),
        "runtime_sec": runtime, "calibrate_sec": calibrate_sec,
        "wall_sec": perf_counter() - start, "peak_mib": memory_peak() / 2**20,
    }
    save_json(output, row)
    print(f"{dataset} {method} seed {seed}: saved in {row['wall_sec']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "formal"), required=True)
    parser.add_argument("--method", choices=("DistSplit", "CHR", "CQR2", "CRD-residual"), nargs="+", required=True)
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--follow-pid", type=int, help="Wait for new formal seed files from this process.")
    args = parser.parse_args()
    failures = 0
    data = {}
    attempted = set()
    while True:
        still_running = args.follow_pid and psutil.pid_exists(args.follow_pid)
        for dataset in args.dataset:
            source = ROOT / "results" / args.mode / dataset
            pattern = "seed-[0-9][0-9][0-9][0-9][0-9].json"
            for core_result, method in (
                (file, method) for file in sorted(source.glob(pattern)) for method in args.method
            ):
                directory = ROOT / "results/additional" / args.mode / dataset / method
                directory.mkdir(parents=True, exist_ok=True)
                output = directory / core_result.name
                if output.exists() or output in attempted:
                    continue
                attempted.add(output)
                if dataset not in data:
                    data[dataset] = load_data(dataset)
                x, y = data[dataset]
                try:
                    run_baseline(method, dataset, core_result, x, y, output)
                except (Exception, SystemExit):
                    failures += 1
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    (directory / f"{output.stem}-failed-{stamp}.log").write_text(
                        traceback.format_exc(), encoding="utf-8",
                    )
                    traceback.print_exc()
        if not still_running:
            break
        time.sleep(15)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
