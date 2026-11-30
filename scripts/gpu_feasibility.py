"""Time two training epochs of the neural baseline configurations on CUDA."""

import io
import json
import math
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def training_split(dataset):
    entry = json.loads((ROOT / "DATA_MANIFEST.json").read_text())[dataset]
    with zipfile.ZipFile(ROOT / "data" / entry["archive"]) as archive:
        content = archive.read(entry["member"])
    rows = np.loadtxt(io.BytesIO(content), dtype=np.float32, delimiter=",",
                      skiprows=entry["skip_initial_rows"])
    training = np.random.default_rng(10000).permutation(len(rows))[2000:]
    data = torch.from_numpy(rows[training]).to("cuda")
    return (data - data.mean(dim=0)) / data.std(dim=0).clamp_min(1e-8)


def mdn_loss(model, x, y, centers):
    weight, location, scale = model(x).chunk(3, dim=1)
    deviation = torch.nn.functional.softplus(scale) + 1e-4
    log_pdf = -0.5 * (((y[:, None] - location) / deviation) ** 2 + math.log(2 * math.pi))
    log_pdf -= deviation.log()
    return -torch.logsumexp(log_pdf + weight.log_softmax(dim=1), dim=1).mean()


def r2ccp_loss(model, x, y, centers):
    log_prob = model(x).log_softmax(dim=1)
    prob = log_prob.exp()
    error = (centers[None, :] - y[:, None]).abs().sqrt()
    return (prob * (error + 0.01 * log_prob)).sum(dim=1).mean()


def benchmark(method, data):
    dimensions = data.shape[1] - 1
    if method == "CDSplit-MDN":
        model = nn.Sequential(nn.Linear(dimensions, 100), nn.Tanh(), nn.Dropout(0.2),
                              nn.Linear(100, 100), nn.Tanh(), nn.Dropout(0.2), nn.Linear(100, 30))
        batch, loss = 256, mdn_loss
    else:
        model = nn.Sequential(nn.Linear(dimensions, 256), nn.ReLU(), nn.Linear(256, 256),
                              nn.ReLU(), nn.Linear(256, 50))
        batch, loss = 32, r2ccp_loss
    model.to("cuda")
    optimizer = torch.optim.Adam(model.parameters())
    centers = torch.linspace(data[:, -1].min(), data[:, -1].max(), 50, device="cuda")
    times = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(3):
        started = perf_counter()
        for idx in torch.randperm(len(data), device="cuda").split(batch):
            minibatch = data[idx]
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model, minibatch[:, :-1], minibatch[:, -1], centers)
            objective.backward()
            optimizer.step()
        torch.cuda.synchronize()
        if not torch.isfinite(objective):
            raise ValueError(f"Nonfinite training loss in {method}")
        if epoch:
            times.append(perf_counter() - started)
    return {
        "method": method, "training_rows": len(data), "batch_size": batch,
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "epoch_seconds": times, "extrapolated_500_epoch_hours": sum(times) / 2 * 500 / 3600,
    }


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device unavailable")
    torch.manual_seed(10000)
    measurements = []
    # Blog has the largest feature dimension. Fb2 has the most examples.
    for dataset in ("Blog", "Fb2"):
        data = training_split(dataset)
        for method in ("CDSplit-MDN", "R2CCP"):
            result = {"dataset": dataset, **benchmark(method, data)}
            measurements.append(result)
            print(result, flush=True)
            torch.cuda.empty_cache()
    output = ROOT / "results/gpu_feasibility.json"
    output.write_text(json.dumps({"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                                  "benchmarks": measurements}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
