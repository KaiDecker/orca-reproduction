# ORCA Table 3 reproduction

**Verdict: Inconclusive.** This independent reconstruction tested the efficiency claim in *Generative Conformal Prediction with Optimized Coverage Allocation* on Blog, Fb1, and Fb2. All 90 paired runs passed independent recomputation. The primary ORCA-MILP sets were larger on average on each dataset. PCP's marginal coverage exceeded the prespecified comparability window, the exact Table 3 implementation is unresolved, and restricting the output domain to nonnegative counts changes the direction of the efficiency difference. [English report](docs/REPRODUCTION_REPORT.md) · [Paper](https://arxiv.org/abs/2410.13735v3)

| Data | Pairs | PCP cover | ORCA cover | PCP length ± SE | ORCA-MILP length ± SE | ORCA length change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blog | 30 | 91.2% | 90.2% | 7.131 ± 0.247 | 7.850 ± 0.626 | +10.1% |
| Fb1 | 30 | 91.7% | 90.1% | 8.510 ± 0.125 | 10.976 ± 0.765 | +29.0% |
| Fb2 | 30 | 92.2% | 90.1% | 8.084 ± 0.194 | 9.722 ± 0.615 | +20.3% |

Efficiency is the mean Lebesgue measure of the interval unions at 1,000 test points per seed. Results include three ORCA variants, both PCP split sizes, CQR, CHR, and DistSplit. CQR2 and CRD-residual are documented reconstructions. CDSplit and R2CCP have GPU feasibility measurements. [Table 3 comparison and paired intervals](results/TABLE_3.md) · [Protocol audit](docs/PROTOCOL_AUDIT.md)

## Reproduce on a local CPU

The recorded environment used Windows, PowerShell, Python 3.11.6, and the pinned packages. The first invocation prepares an isolated environment using Git and uv. The launcher checks the two UCI download hashes. The raw inputs come from UCI. [Exact environment](requirements.txt) · [Data manifest](DATA_MANIFEST.json)

```powershell
# Independently verify the bundled cache and regenerate the core tables.
.\run.ps1 -Mode formal

# In a fresh checkout, preserve the released snapshot and train all forests again.
Move-Item -LiteralPath results -Destination recorded-results
.\run.ps1 -Mode formal
.\run.ps1 -Mode additional
```

The checkout includes 90 fitted-quantile caches. The validator recomputes splits, draw levels, calibration, marginal coverage and interval-union lengths using the original targets downloaded from UCI. The check also compares the published per-seed solver objectives and bounds. Fresh fitting writes its own timings and metrics. The public CHR runner uses the unmodified upstream interval search. The recorded results used an accelerated search that matched 200 reference cases and the Fb1 pilot. [Validator](scripts/verify_runs.py) · [Validation output](results/validation.json)

## Evidence and audit

- The paired source records, CSV, and summary include all 30 seeds per dataset. [Results](results/) · [Paired differences](results/paired-efficiency.png)
- The original and corrected solver outputs are retained with paths redacted. The ten superseded seed records preserve the presolve discrepancy and are excluded from the formal summary. [Solver audit](docs/PROTOCOL_AUDIT.md) · [Logs](work/logs/) · [Superseded records](archive/formal-presolve-on/)
- The trace preserves the sequence of user and assistant events and tool call pairings. Free-text message bodies, tool arguments, and tool outputs are redacted. [Agent trace](results/agent-trace.jsonl)
- Third-party rights, attribution, and cache contents are described in the release audit. [Third-party materials](THIRD_PARTY.md)
