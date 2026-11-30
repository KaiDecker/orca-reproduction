# Protocol and provenance audit

## Source and release

The official challenge record identifies arXiv 2410.13735, OpenReview lgTafhvFUa, Table 3 and the Blog, Fb1 and Fb2 claim. The paper's author names match the repository README and the Minxing Zheng release history. The MIT-licensed implementation is frozen at `596d98b2a6668467cba43181ef14be4e888e7b85`. Algorithm modules entered the repository in the October 21, 2026 release at `6d259fc`. The `pcp-vcr` tag points to the 2024 predecessor. The pinned tree includes a synthetic pipeline and demo assets. The real-data entry point, solver settings, original splits and seed list for Table 3 are unavailable in that tree. The public release supports an implementation audit. The connection to the exact Table 3 run remains unverified.

[Official challenge record](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/raw/8187c351d8201824c2e606d9fb8e299b4709a98c/site/p/2410.13735.json) · [arXiv v3](https://arxiv.org/abs/2410.13735v3) · [Pinned release](https://github.com/Minxing-Zheng/ORCA/tree/596d98b2a6668467cba43181ef14be4e888e7b85)

## Audited decisions

| Topic | Evidence and reproduction decision |
| --- | --- |
| Data | The three shapes match the paper. The apparent header removal on each numeric Facebook CSV follows the exact loading behavior of CHR and PCP. Blog uses all UCI training rows. Targets stay on the original comment-count scale. |
| QRF | Appendix E.1 gives 100 trees, 50 as the minimum split size and the 1%–99% grid. CHR's old scikit-garden reference specifies min_samples_leaf=50 and scales input features. ORCA's public wrapper defaults to 120 trees and min_samples_leaf=40. The reconstructed model follows the paper's split parameter, with sklearn and explicit bootstrap-weighted leaf quantiles. WSC uses raw features in the primary analysis. |
| Sampling and ranking | PCP reference sampling uses a common uniform quantile level across inputs, drawing directly from the fitted forest. The runner uses a shared level with linear interpolation over the paper grid. The released ORCA ranking includes one more sorted distance than its argument. Setting that argument to 4 implements Appendix A's five distances including the zero self-distance. |
| ORCA MILP | Paper Eq. (7) requires 450 out of 500 exploration points. The public optimization helper requires 451. Public CP-SAT rounds objectives to 1e-6, defaults to 1% relative gap and falls back to a greedy incumbent. The runner uses the paper quota and a real-cost sparse MILP with an explicit status, bound, optimum gap and time limit per seed. The formulation uses one indicator at the first covering threshold per rank and sample. With binary prefixes it has the same set of feasible radius vectors. |
| ORCA LP and Greedy | The released GLOP cutoff rounding and greedy rank-jump implementations are used with 450 exploration points and zero candidate radii. Their objective and feasible solutions are tracked independently of MILP certification. A time-limited MILP can return a worse exploration solution than an approximation. |
| ORCA calibration | Public ORCA calibrates a fresh split via the finite-sample order statistic. It assigns infinite ratios to nonzero errors divided by a zero exploration radius. The runner checks that deployed sets have finite measured length. |
| PCP calibration | The original PCP Python repository uses an interpolated 90th percentile for the score, while the ORCA release implements the 451st of 500 sorted scores. The primary analysis implements the finite-sample PCP score calibration and 500-point split. The ORCA synthetic path gives PCP both held-out halves. The runner reports that 1,000-point alternative as PCP-1000. |
| Efficiency | No observed-range cap is passed to the public one-dimensional union-length routine in the real-data experiment. This computes the requested Lebesgue measure independently of response values from the test set. |
| Worst slab | The paper reports the minimum over eligible slabs on the test set. The public ORCA routine independently splits slab selection and evaluation. The runner follows the paper metric with reconstructed values for the number of directions and slab mass. |

[CHR commit](https://github.com/msesia/chr/tree/4f02607f2c7f35237b4e042132db9a6404294b04) · [PCP commit](https://github.com/Zhendong-Wang/Probabilistic-Conformal-Prediction/tree/54a31cbfe0c87182cbc4351f1d12a59a65452a40)

An independent audit flagged an inconsistency in the first formal batch. Blog seed 4 returned an original-space radius cost of 1.994103494 while HiGHS 1.16.0 reported 0.165273962 as both incumbent and bound. Disabling presolve produced a feasible 450-point solution with independently recomputed cost and bound of 0.984531480. The solver now checks all three quantities before accepting an optimal status. The initial batch and diagnosis logs are retained. All formal runs use the corrected solver with the original data splits and cached QRF quantiles.

## Additional baselines

| Baseline | Scope |
| --- | --- |
| CQR | Shared QRF quantile predictions, 5th and 95th percentile intervals and finite-sample conformal calibration are implemented in the runner. |
| CHR | The reference histogram and randomized interval accumulator are used with the shared QRF predictions. Response bounds come from the training subset. A compiled interval search matched 200 reference interval checks and all three Fb1 pilot metrics. |
| DCP-CQR | The CHR reference cited by the paper provides CQR2, which chooses an interval using inverse quantile scores and applies a CQR correction. This concrete hybrid is tracked under its public name CQR2. The exact Table 3 DCP-CQR configuration remains unverified. |
| DistSplit | The released PCP adapter runs on the shared QRF cache with training-only output bounds. Fb1 pilot completed. |
| CDSplit | The paper's MDN requires 10 Gaussian components, two 100-wide hidden layers, dropout 0.2 and 500 epochs. The CUDA probe checked feasibility on the actual training sizes. Density clustering and full conformal results remain pending. |
| CRD | The pinned reference handles a residual-space fit followed by a separate conformalization. The scalar adapter uses the QRF median, the author's KDE, mean-shift clustering and one-dimensional interval templates. The Table 3 choice of template and residual representation are unavailable, so this adapter is labeled CRD-residual. |
| R2CCP | The pinned repository provides a 256-wide two-hidden-layer ReLU model, output grid of 50 and batch size 32. A CUDA probe trained a matching-size model to estimate memory and epoch time. The reference pipeline uses an internal calibration split. Further adaptation is required to use the designated 500-point split. |

[R2CCP commit](https://github.com/etashguha/R2CCP/tree/9d822b5bf3d24efe75a92f849bfc4005454d7931) · [CRD paper](https://proceedings.mlr.press/v242/tumu24a.html) · [CRD commit](https://github.com/nandantumu/conformal_region_designer/tree/47ff4f5183b3a4299c8ee554feb03980c1461b36)
