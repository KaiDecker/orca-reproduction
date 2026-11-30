# ORCA Table 3 core reproduction

## Verdict

**Inconclusive for the original Table 3 claim.** The full local reconstruction produced larger ORCA-MILP prediction sets on all three datasets. Around the 90% target, PCP's higher observed coverage placed all three primary comparisons outside the prespecified coverage match. With the original PCP code's interpolated calibration quantile, Blog satisfied the coverage match and still fell below the published efficiency difference and the published-SE threshold. The original Table 3 configuration remains unverified, and the treatment of negative endpoints changes the direction of the efficiency difference. [Formal comparison](../results/TABLE_3.md) · [Protocol audit](PROTOCOL_AUDIT.md)

## Question

Zheng and Zhu report that Optimized Ranking and Coverage Allocation (ORCA) yields roughly 39–56% shorter prediction sets than Probabilistic Conformal Prediction (PCP) at about 90% marginal coverage on Blog, Fb1, and Fb2. The reproduction uses the competition's target in Table 3 of the paper, Appendix F.2. The published efficiency estimates for PCP and ORCA respectively are 8.27 ± 0.21 and 3.61 ± 1.27 on Blog, 7.79 ± 0.28 and 3.70 ± 1.75 on Fb1, and 9.35 ± 0.21 and 5.68 ± 1.62 on Fb2. [Competition record](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/raw/8187c351d8201824c2e606d9fb8e299b4709a98c/site/p/2410.13735.json) · [Paper v3](https://arxiv.org/abs/2410.13735v3)

## Design

Each repetition reserves 500 exploration observations, 500 independent calibration observations, and 1,000 test observations. All remaining observations train a 100-tree quantile regression forest with minimum split size 50. The methods share the same split and 20 generative draws, created by interpolation over the 1st to 99th percentile grid. ORCA ranks the draws by the mean of five nearest distances as defined in Appendix A. It minimizes the sum of exploration radii subject to coverage of 450 exploration observations. It then rescales the radii on the independent calibration split. PCP calibrates one common radius on the same 500 observations. PCP-1000 measures sensitivity to giving PCP both held-out allocation splits, as in the author's synthetic pipeline. [Frozen protocol](../EXPERIMENT_PLAN.md)

The efficiency metric is the mean Lebesgue measure of the 1,000 test prediction sets, computed as interval-union length in raw comment units. The primary comparison uses paired differences across seeds 0–29 on each dataset. The report uses sample SD, SE equal to SD divided by the square root of 30, and 95% Student t intervals on paired differences. Relative efficiency gain is one minus the ratio of the ORCA and PCP average set lengths. Worst-slab conditional coverage uses 100 random directions and a minimum mass of 20%. Process peak resident memory includes all work performed by that process up to the recorded seed. [Evaluation and rerun scripts](../run.ps1)

With 500 calibration observations, the finite-sample conformal rank is the 451st smallest of 500 scores at nominal coverage 0.90. ORCA's score is the smallest ratio of residual to exploration radius across ranks. A zero radius admits a zero residual and assigns an infinite score to a positive residual. PCP instead uses the smallest absolute residual across the same generated samples. The reference PCP interpolation uses the linearly interpolated empirical 90th percentile. The 1,000-point alternative uses the 901st order statistic. Primary coverage comparability requires both methods' unrounded mean coverages to lie in [0.89, 0.91] and their absolute difference to be at most 0.01. [Conformal evaluation](../scripts/reproduce.py) · [Sensitivity analysis](../scripts/check_sensitivity.py)

## Provenance and protocol differences

The MIT-licensed ORCA release is pinned at commit `596d98b2a6668467cba43181ef14be4e888e7b85`. Its real-data Table 3 implementation, original seeds, and solver settings remain unverified. The UCI Blog training CSV and Facebook Variants 1 and 2 match the CHR and PCP references. The numeric Facebook CSVs lose their first row under the references' default header inference, matching the paper's stated sample counts. The forest follows the paper's minimum split size of 50. The older CHR implementation instead uses a minimum leaf size of 50. Quantile interpolation, zero-radius candidate handling, deterministic tie order, and slab parameters are reconstruction decisions. [Data manifest](../DATA_MANIFEST.json) · [Protocol audit](PROTOCOL_AUDIT.md)

The first formal batch exposed an inconsistency in HiGHS 1.16.0 with presolve enabled. The solver reported the reduced-model cost alongside a radius direction with a different original-model cost. The archived attempts preserve this evidence. The corrected run disables presolve and accepts an optimal certificate only if the returned radius cost, reported incumbent and reported bound agree. It reuses the identical QRF predictions for the already computed seeds. [Certificate diagnosis](../work/logs/milp-no-presolve.log)

## Formal results

Each row summarizes 30 paired seeds. Marginal coverage and set length are mean ± SE. The paired difference is PCP length minus ORCA length, so a positive value favors ORCA.

| Dataset | PCP coverage | ORCA coverage | PCP length | ORCA-MILP length | Mean paired difference [95% CI] | ORCA set-size change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blog | 0.912 ± 0.004 | 0.902 ± 0.003 | 7.131 ± 0.247 | 7.850 ± 0.626 | −0.719 [−1.939, 0.501] | +10.1% |
| Fb1 | 0.917 ± 0.003 | 0.901 ± 0.003 | 8.510 ± 0.125 | 10.976 ± 0.765 | −2.466 [−4.084, −0.848] | +29.0% |
| Fb2 | 0.922 ± 0.003 | 0.901 ± 0.002 | 8.084 ± 0.194 | 9.722 ± 0.615 | −1.638 [−2.803, −0.474] | +20.3% |

All 90 allocation solutions passed the original-scale optimality check. Independent recomputation confirmed the split and draw seeds, exploration quota, calibration order statistic, marginal coverage and interval-union length on 1,000 test points. Conditional coverage, run timing, SD, solver metrics and the LP and Greedy comparisons are available in the full table and data files. The corrected formal process used approximately 597 MiB of peak resident memory and completed in about 47 minutes with ten prediction caches from the archived batch. [Validation](../results/validation.json) · [Paired figure](../results/paired-efficiency.png) · [Runtime measurements](../COMPUTE_BUDGET.md)

## Falsification assessment

The published-SE thresholds for a positive PCP-minus-ORCA advantage were 1.287 for Blog, 1.772 for Fb1 and 1.634 for Fb2. In each primary comparison even the upper endpoint of the paired 95% interval was below the corresponding threshold. The same three comparisons triggered the sensitivity rules based on adding the two paper SEs or using the measured paired SE. The mean ORCA coverage stayed above the 0.89 floor. The primary PCP mean coverage exceeded 0.91 on each dataset, and the mean PCP-minus-ORCA coverage differences were 0.0102, 0.0155 and 0.0203. [Statistics](../results/summary.json)

The original PCP interpolation moved Blog coverage to 0.9085 while ORCA achieved 0.9016. At this comparable coverage the paired length difference was −0.902 with a 95% CI of [−2.137, 0.333]. Fb1 and Fb2 still fell outside the coverage match. Giving PCP 1,000 calibration points also left the primary MILP advantage below the published-SE threshold on every dataset. ORCA-LP and ORCA-Greedy likewise had larger mean sets than the 500-point PCP on all three datasets. [Calibration sensitivity](../results/calibration-and-support-sensitivity.json) · [Full comparison](../results/TABLE_3.md)

Intersecting both methods' sets with the nonnegative response domain produced reductions of 14.1%, 2.0% and 7.8%, respectively. The realized coverage stayed the same because all observed responses were nonnegative. This exploratory check shows that output support changes the sign of the efficiency difference, and its largest local reduction remains well below the paper's 39–56% range. The coverage mismatch and unrecovered original settings limit attribution to the published method. [Support sensitivity](../results/calibration-and-support-sensitivity.json)

## Additional baselines

CQR, CHR and DistSplit each have 30 formal runs per dataset. CQR2 and CRD-residual each have the same coverage of seeds and are documented reconstructions of the DCP-CQR and CRD comparisons. CDSplit and R2CCP were assessed for RTX 4060 training feasibility. Their full 500-epoch repeated predictive evaluations are outside the completed set of results. The two measured configurations fit in GPU memory, with single-run 500-epoch timing estimates of 0.06–0.36 hours for the CDSplit density model and 0.68–2.04 hours for the R2CCP-sized model on the two tested datasets. [Baseline scope](PROTOCOL_AUDIT.md) · [GPU measurements](../results/gpu_feasibility.json)

## Evidence files

- [Table 3 comparison](../results/TABLE_3.md) and [machine-readable statistics](../results/summary.json)
- [Per-seed table](../results/paired_runs.csv), with the corresponding JSON and prediction caches under `results/formal/`
- [Independent validation output](../results/validation.json) and [resource measurements](../COMPUTE_BUDGET.md)
- [Run logs](../work/logs/) and [redacted agent event sequence](../results/agent-trace.jsonl)
