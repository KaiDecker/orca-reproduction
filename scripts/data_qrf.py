"""Load pinned UCI data and reconstruct the paper's conditional quantile forest."""

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
GRID = np.arange(1, 100, dtype=float) / 100


def load_data(dataset):
    entry = json.loads((ROOT / "DATA_MANIFEST.json").read_text())[dataset]
    path = ROOT / "data" / entry["archive"]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(entry["url"], timeout=120) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != entry["archive_sha256"]:
            raise ValueError(f"Unexpected archive checksum: {path}")
        temporary = path.with_suffix(".download")
        temporary.write_bytes(archive)
        temporary.replace(path)
    with path.open("rb") as archive:
        checksum = hashlib.file_digest(archive, "sha256").hexdigest()
    if checksum != entry["archive_sha256"]:
        raise ValueError(f"Unexpected archive checksum: {path}")
    with zipfile.ZipFile(path) as archive:
        csv = archive.read(entry["member"])
    if hashlib.sha256(csv).hexdigest() != entry["member_sha256"]:
        raise ValueError(f"Unexpected CSV checksum: {entry['member']}")
    data = np.loadtxt(io.BytesIO(csv), delimiter=",", skiprows=entry["skip_initial_rows"])
    if data.shape != (entry["rows"], entry["features"] + 1) or not np.isfinite(data).all():
        raise ValueError(f"Unexpected shape or nonfinite observations: {dataset} {data.shape}")
    return np.ascontiguousarray(data[:, :-1], dtype=np.float32), data[:, -1].copy()


def train_forest(x, y, seed, jobs):
    return RandomForestRegressor(
        n_estimators=100, min_samples_split=50, min_samples_leaf=1, max_features=1.0,
        bootstrap=True, random_state=seed, n_jobs=jobs,
    ).fit(x, y)


def predict_quantiles(forest, x_train, y_train, x):
    # Each bootstrap leaf contributes unit total mass. Bootstrap occurrences
    # receive equal weights inside a leaf. Aggregate mass by training observation.
    query_leaves = forest.apply(x)
    leaf_members = []
    for tree, bootstrap in zip(forest.estimators_, forest.estimators_samples_):
        leaves = tree.apply(x_train[bootstrap], check_input=False)
        order = np.argsort(leaves, kind="stable")
        distinct, starts = np.unique(leaves[order], return_index=True)
        members = np.split(bootstrap[order], starts[1:])
        leaf_members.append(dict(zip(distinct, members)))

    output = np.empty((len(x), len(GRID)))
    for row, leaves in enumerate(query_leaves):
        members = [mapping[leaf] for mapping, leaf in zip(leaf_members, leaves)]
        indices = np.concatenate(members)
        weights = np.concatenate([np.full(len(group), 1.0 / len(group)) for group in members])
        distinct, inverse = np.unique(indices, return_inverse=True)
        masses = np.bincount(inverse, weights=weights)
        order = np.argsort(y_train[distinct], kind="stable")
        masses = masses[order]
        cdf_midpoints = (np.cumsum(masses) - 0.5 * masses) / len(members)
        output[row] = np.interp(GRID, cdf_midpoints, y_train[distinct[order]])
    return output
