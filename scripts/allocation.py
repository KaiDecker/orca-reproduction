"""Sparse, real-cost reformulation of the paper's exploration MILP."""

import math

import highspy
import numpy as np
from scipy.sparse import coo_matrix


def quota_alpha(rows, alpha):
    # The released helper uses n+1. Pass an adjusted alpha only at exploration.
    return 1 - (math.ceil(rows * (1 - alpha)) - 0.25) / (rows + 1)


def solve_milp(errors, alpha, d, optimize, limit, threads):
    n, k = errors.shape
    quota = math.ceil(n * (1 - alpha))
    # A common-radius direction supplies a guaranteed incumbent even if the
    # lower-cost released greedy heuristic has numerical or tie issues.
    level_indices = np.argsort(errors.min(axis=1), kind="stable")[:quota]
    common = errors[level_indices].min(axis=1).max()
    per_rank = [np.unique(np.r_[0.0, errors[:, rank]]) for rank in range(k)]
    common_direction = np.array([levels[levels <= common][-1] for levels in per_rank])
    warm, _, _ = optimize.greedy_warm_start(errors, quota_alpha(n, alpha), d, with_zero=True)
    if np.any(errors <= warm, axis=1).sum() < quota or warm.sum() > common_direction.sum():
        warm = common_direction

    # Positive increments above the incumbent's total cost cannot improve it.
    upper_cost = float((warm ** d).sum())
    levels = [lv[lv ** d <= np.nextafter(upper_cost, np.inf)] for lv in per_rank]
    offsets = np.cumsum([0] + [len(lv) - 1 for lv in levels])
    count = int(offsets[-1])
    costs = np.concatenate([np.diff(lv ** d) for lv in levels])
    matrix_rows, matrix_cols, values = [], [], []
    row_upper = []

    def add_row(columns, coefficients, upper):
        matrix_rows.extend([len(row_upper)] * len(columns))
        matrix_cols.extend(columns)
        values.extend(coefficients)
        row_upper.append(upper)

    for tile, start in zip(levels, offsets):
        for col in range(start, start + len(tile) - 2):
            add_row([col, col + 1], [-1.0, 1.0], 0.0)
    for row, residuals in enumerate(errors):
        included = [count + row]
        if (residuals == 0).any():
            continue
        for rank, residual in enumerate(residuals):
            index = np.searchsorted(levels[rank], residual)
            if index < len(levels[rank]):
                included.append(offsets[rank] + index - 1)
        add_row(included, [1.0] + [-1.0] * (len(included) - 1), 0.0)
    add_row(list(range(count, count + n)), [-1.0] * n, -float(quota))
    matrix = coo_matrix(
        (values, (matrix_rows, matrix_cols)), shape=(len(row_upper), count + n),
    ).tocsc()

    model = highspy.HighsLp()
    model.num_col_ = count + n
    model.num_row_ = len(row_upper)
    model.col_cost_ = np.r_[costs, np.zeros(n)]
    model.col_lower_ = np.zeros(count + n)
    model.col_upper_ = np.ones(count + n)
    model.row_lower_ = np.full(len(row_upper), -highspy.kHighsInf)
    model.row_upper_ = row_upper
    model.integrality_ = (
        [highspy.HighsVarType.kInteger] * count + [highspy.HighsVarType.kContinuous] * n
    )
    model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    model.a_matrix_.start_ = matrix.indptr
    model.a_matrix_.index_ = matrix.indices
    model.a_matrix_.value_ = matrix.data

    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("time_limit", float(limit))
    solver.setOptionValue("threads", threads)
    # With presolve on, HiGHS 1.16.0 can report the reduced-space incumbent
    # objective and return the original-space warm start for these tiny costs.
    solver.setOptionValue("presolve", "off")
    solver.setOptionValue("mip_rel_gap", 0.0)
    solver.setOptionValue("mip_abs_gap", 0.0)
    if solver.passModel(model) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS rejected the exploration model")
    start = highspy.HighsSolution()
    start.value_valid = True
    start.col_value = np.r_[
        np.concatenate([lv[1:] <= radius for lv, radius in zip(levels, warm)]),
        (errors <= warm).any(axis=1),
    ].astype(float)
    if solver.setSolution(start) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS rejected the feasible warm start")
    solver.run()
    info = solver.getInfo()
    solution = solver.getSolution()
    status = solver.getModelStatus()
    incumbent = warm
    used_warm_start = True
    if solution.value_valid:
        active = np.asarray(solution.col_value[:count]) > 0.5
        candidate = np.array([
            levels[rank][active[offsets[rank]:offsets[rank + 1]].sum()] for rank in range(k)
        ])
        if (errors <= candidate).any(axis=1).sum() >= quota:
            incumbent = candidate
            used_warm_start = False
    objective = float((incumbent ** d).sum())
    bound = float(info.mip_dual_bound)
    gap = max(0.0, objective - bound) / max(objective, 1e-12)
    solver_objective = float(info.objective_function_value)
    certified = status == highspy.HighsModelStatus.kOptimal and not used_warm_start
    if certified and (not math.isclose(objective, solver_objective, rel_tol=1e-8, abs_tol=1e-8)
                      or not math.isclose(objective, bound, rel_tol=1e-8, abs_tol=1e-8)):
        raise RuntimeError(
            f"HiGHS returned an inconsistent optimum: radius cost {objective}, "
            f"reported cost {solver_objective}, reported bound {bound}"
        )
    return {
        "thresholds": incumbent,
        "details": {
            "solver": "HiGHS",
            "status": solver.modelStatusToString(status),
            "certified_optimal": certified,
            "objective_total": objective,
            "solver_reported_objective": solver_objective,
            "best_bound": bound,
            "optimality_gap": gap,
            "time_limit": limit,
            "wall_time": solver.getRunTime(),
            "nodes": info.mip_node_count,
            "warm_start_used_as_output": used_warm_start,
            "exploration_count": int((errors <= incumbent).any(axis=1).sum()),
            "exploration_quota": quota,
        },
    }
