# Table 1 — Redshift Prediction Benchmark

Evaluates how much redshift information is retained in, or removed from, each embedding type using linear and MLP probes.

## Files

| File | Description |
|---|---|
| `export_redshift_table.py` | Exports the manuscript tabular body from the 36 saved score CSVs |
| `table_1.ipynb` | Aggregates results from all CSV files and prints the summary table |
| `z_linear_prediction.py` | Fits a linear probe (OLS) on each embedding type to predict redshift `z` |
| `z_linear_prediction.sh` | Shell script to run `z_linear_prediction.py` across multiple models/splits |
| `z_mlp_prediction_v2.py` | Fits an MLP probe with two 64-unit hidden layers on each embedding type to predict `z` |
| `z_mlp_prediction_v2.sh` | Shell script to run `z_mlp_prediction_v2.py` across multiple models/splits |

## What it measures

For each base model (Spender I, Spender II) and each embedding type (`orig`, `cond`, `uncond`), a probe is trained to predict spectroscopic redshift `z` from the embedding. The reported metric is R² on a held-out test set, summarised across three embedding/flow runs (`idx=0,1,2`) using the mean and sample standard deviation. These scripts do not bootstrap the test set.

Lower R² for `cond` indicates more redshift information has been removed by the conditional flow transport.

## Reproducing the table

From the repository root:

```bash
.venv/bin/python results/table_1/export_redshift_table.py
```

## Full training reproduction

The [main README](../../README.md#retrain-the-flux-limited-flows-and-reproduce-table-1)
provides commands for the shared training and GPU embedding entry points,
all 36 probe fits, and the table exporter. It lists required inputs, smoke checks,
optional W&B logging, and numerical/order limitations when comparing archived scores.

For refitting individual probes with new embeddings, supply
`--embeddings-root /path/to/embeddings/best --output-directory /path/to/new/scores`
to either prediction script. This avoids the historical hardcoded run layout
and preserves the archived results. The fitting recipe is unchanged.
