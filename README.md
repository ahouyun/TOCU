# TOCU-Topology-Aware-Calibrated-Uncertainty-Modeling-for-Probabilistic-Traffic-Flow-Forecasting

Code and selected result snapshots for the TOCU probabilistic traffic forecasting study.

The repository contains the TOCU uncertainty head, causal history adapter, training and refit entry points, fail-closed result audits, and representative TOCU figures. Raw datasets, runtime-only resources, checkpoints, full prediction arrays, and private infrastructure are intentionally excluded.

## Repository layout

```text
tocu/       Core implementation and command-line entry points
tests/      Lightweight unit tests
results/    Sanitized metrics and representative figures
docs/       Data, reproducibility, and scope notes
```

## Installation

Use Python 3.10 or newer. Install the public dependencies with:

```bash
python -m pip install -r requirements.txt
```

The training path uses locally prepared runtime resources that are intentionally not included in this repository.

## Quick checks

From the repository root:

```bash
python -m unittest discover -s tests -p "test_*.py"
python -m compileall -q tocu tests
```

## Training

The training entry point accepts local runtime and run directories containing the prepared configuration and frozen point-prediction checkpoint:

```bash
python -m tocu.train \
  --root /path/to/runtime-root \
  --run-root /path/to/run-root \
  --dataset PEMS08 \
  --seed 0 \
  --output runs/tocu/PEMS08/seed0
```

Use `--help` to inspect the complete set of TOCU training and ablation options. Runtime artifacts are written to the local output directory supplied by the user.

The refit entry point provides the TOCU calibration refitting workflow:

```bash
python -m tocu.refit --help
```

## Auditing results

For a complete four-dataset run with seeds `0`, `1`, and `2`:

```bash
python -m tocu.audit \
  --root runs/tocu \
  --output results/audit.json
```

For the standalone Seattle formal run:

```bash
python -m tocu.audit_seattle \
  --root runs/tocu/seattle-formal \
  --output results/seattle-audit.json
```

The auditors verify artifact completeness, target hashes, metric recomputation, split configuration, innovation flags, and the validation-only test-read policy.

## Result snapshot

`results/metrics.json` records the audited three-seed mean and sample standard deviation for the four datasets. The values are provided as a provenance snapshot; they do not replace a fresh run on a newly prepared environment.

The result files contain TOCU-only audited snapshots and do not include comparison-model code or metrics.

## Appendix

### A. Seattle settings for Tables 2 and 3

The Seattle TOCU runs in Tables 2 and 3 share the chronological 60/20/20 train/validation/test split, 12 input steps, and 12 forecast steps. Both use the same 1,729 test windows across 323 sensors, seeds 0, 1, and 2, and 50 samples per forecast. Table 2 reports the mean and sample standard deviation across seeds. Table 3 reports the mean across seeds.

- **Table 2, main comparison.** The final Seattle configuration freezes the point backbone and uses a causal, graph-aware history adapter. Validation RMSE guides selection of the history adapter and horizon-wise affine calibration settings. After selection, the history adapter, affine calibration, and uncertainty head are refitted on training plus validation data. Test outcomes are used for final scoring.
- **Table 3, module ablation.** The full reference and the three ablations share a point-backbone fine-tuning recipe with validation MAPE guiding point-model selection. Each run uses the trained point-correction adapter at a fixed blend of 1.0. Variants within each seed use the same evaluation random seed. The variants disable Frequency Conditioning (FC), Orthogonal Two-Source Uncertainty (OTU), or Sample-Mean Consistency (SMC) one at a time.

The full-model rows below reflect these two configurations. Each ablated variant in Table 3 is compared with the full reference from Table 3. Point scores use the sample mean. With SMC enabled, this mean aligns with the point forecast. The SMC ablation scores the uncorrected sample mean.

| Seattle TOCU configuration | MAE | RMSE | MAPE (%) | CRPS | MIS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Table 2, final configuration | 93.21 | 152.24 | 16.80 | 0.0889 | 1065.53 |
| Table 3, full ablation reference | 97.49 | 163.77 | 16.02 | 0.0944 | 1157.40 |

The Table 2 TOCU means and sample standard deviations are available in the [audited metrics snapshot](results/metrics.json).

### B. Predictive distributions for the point baselines in Table 2

DTAF, RAST, and HyperD were re-evaluated with the same chronological split and 12-to-12 forecasting window. For each dataset and seed, the checkpoint was selected by validation MAE. The predictive distributions received no post-hoc calibration or residual fitting. Test outcomes were used to score the forecasts.

| Baseline | Distribution construction and sampling |
| --- | --- |
| DTAF | Run the selected checkpoint 50 times per test window with dropout active and gradients disabled. The 50 forecast trajectories form a Monte Carlo dropout ensemble. |
| RAST | Put the checkpoint in evaluation mode, re-enable its four dropout modules, and run 50 forward passes per test window. The resulting trajectories form a Monte Carlo dropout ensemble. |
| HyperD | The evaluation enables zero dropout modules. All 50 forecasts are identical, so the reported CRPS and MIS score a point mass at the deterministic forecast. Both interval endpoints equal that forecast. |

Point metrics use the sample mean. MIS uses the 2.5th and 97.5th sample percentiles. CRPS is approximated using quantile losses at 19 levels from 0.05 through 0.95 in steps of 0.05, with normalization by the sum of absolute targets on the original scale. The six earlier baseline columns in Table 2 retain the values from the published comparison.

## License

No license is included yet. Add one after all authors confirm the intended terms.
