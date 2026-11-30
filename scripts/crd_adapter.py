"""Scalar residual-space adapter for the published Conformal Region Designer."""

import sys
from time import perf_counter

import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth

from reproduce import ALPHA, N_EXPLORATION, N_HELD, N_TEST, ROOT


class ResidualClusters:
    def fit(self, points):
        bandwidth = max(0.01, estimate_bandwidth(points))
        self.labels = MeanShift(bandwidth=bandwidth, n_jobs=1).fit_predict(points)

    def generate_clustered_points(self, points):
        return [points[self.labels == label] for label in np.unique(self.labels)]


class ScalarInterval:
    def fit_shape(self, points):
        self.lower = float(points.min())
        self.upper = float(points.max())

    def score_points(self, points):
        return np.maximum(self.lower - points[:, 0], points[:, 0] - self.upper)

    def adjust_shape(self, margin):
        self.lower -= margin
        self.upper += margin


def predict(quantiles, exploration_y, calibration_y, test_y):
    source = str(ROOT / "work/crd")
    if source not in sys.path:
        sys.path.insert(0, source)
    from conformal_region_designer import ConformalRegion

    center = quantiles[:, 49]
    end_cal = N_HELD - N_TEST
    exploration = exploration_y - center[:N_EXPLORATION]
    calibration = calibration_y - center[N_EXPLORATION:end_cal]
    test = test_y - center[end_cal:]
    start = perf_counter()
    estimator = ConformalRegion(cl=ResidualClusters(), st=ScalarInterval, delta=1 - ALPHA)
    estimator.fit(exploration[:, None])
    estimator.conformalize(calibration[:, None])
    calibrate_sec = perf_counter() - start
    intervals = sorted((shape.lower, shape.upper) for shape in estimator.shapes if shape.lower <= shape.upper)
    covered = np.zeros(N_TEST, dtype=bool)
    length = 0.0
    rightmost = -np.inf
    for left, right in intervals:
        covered |= (left <= test) & (test <= right)
        length += max(0, right - max(left, rightmost))
        rightmost = max(rightmost, right)
    return covered, length, calibrate_sec
