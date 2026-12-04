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

The TOCU runs in both tables use the same chronological 60/20/20 split and forecast 12 steps from 12 observations. They share 1,729 test windows across 323 sensors. Each run uses 50 samples per forecast, and both tables use seeds 0, 1, and 2.

**Table 2 (main comparison).** We froze the point backbone and used validation RMSE to select settings for the graph-aware causal history adapter and the horizon-wise affine correction. We then refitted the adapter, correction, and uncertainty head on the combined training and validation data. Table 2 reports the mean and sample standard deviation across seeds.

**Table 3 (ablation).** The four variants share the same backbone fine-tuning procedure, with validation MAPE guiding checkpoint selection. We set the point-correction adapter's blend weight to 1.0 and used the same evaluation seed across variants for each run seed. The three ablations each disable one component from the full Table 3 setting. These components are Frequency Conditioning (FC), Orthogonal Two-Source Uncertainty (OTU), and Sample-Mean Consistency (SMC). Table 3 reports the mean across seeds. In both tables, we used the test targets for final scoring.

| Seattle TOCU configuration | MAE | RMSE | MAPE (%) | CRPS | MIS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Table 2, final configuration | 93.21 | 152.24 | 16.80 | 0.0889 | 1065.53 |
| Table 3, full ablation reference | 97.49 | 163.77 | 16.02 | 0.0944 | 1157.40 |

Point metrics use the sample mean. SMC aligns it with the point forecast. The SMC ablation scores the raw sample mean. The Table 2 TOCU results are in [results/metrics.json](results/metrics.json).

### B. Predictive distributions for the point baselines in Table 2

We re-evaluated DTAF, RAST, and HyperD with the same chronological split and 12-to-12 forecast window. For each dataset and seed, we chose the checkpoint with the lowest validation MAE. We scored the test forecasts directly, with no residual fitting or post-hoc calibration.

| Baseline | Test-time sampling |
| --- | --- |
| DTAF | We ran 50 Monte Carlo dropout passes per window with gradients disabled. |
| RAST | We kept the model in evaluation mode except for its four dropout modules and ran 50 Monte Carlo dropout passes per window. |
| HyperD | Dropout was inactive, so all 50 passes returned the same point forecast. CRPS and MIS score this point mass. Its interval width is zero. |

We computed point metrics from the sample mean and MIS from the 2.5th and 97.5th sample percentiles. We approximated CRPS with quantile losses at 0.05, 0.10, …, 0.95 and normalized it by the sum of absolute targets on the original scale. The six earlier baselines in Table 2 use their previously published scores.

## License

No license is included yet. Add one after all authors confirm the intended terms.
