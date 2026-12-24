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

This reads the 36 saved score CSVs and writes
`results/table_1/generated/redshift_prediction.tex`. It uses the mean and
sample standard deviation (n - 1 denominator) across the three flow runs,
rounds to three decimal places and bolds the conditional column as in the
manuscript. It validates each file's run index, representation and finite score.
No fitting is performed.

Use `--results /path/to/scores` or `--output /path/to/table.tex` to override
the defaults. The output contains only `tabular`, so retain the manuscript's
caption, label and enclosing `table` when inserting it. The script does not
edit manuscript files.

## Historical protocol and portable invocation

This is the manuscript's original redshift benchmark, not the later
explicit-validation physical-probe comparison in `results/table_2/`.
The MLP uses `(64, 64)`, random state 42, batch size 256 and sklearn internal
early stopping; `idx` selects the embedding run, not a new MLP random state.
The saved 36 result CSVs reproduce every displayed mean/SD to three decimals.

Run from `results/table_1/`, with the repository environment activated and
`DATA_ROOT` set. Supply `--base_model` explicitly (the old MLP default spelling
does not match its accepted branch):

```bash
python z_linear_prediction.py --base_model spender_I --idx 0 --embed_type orig
python z_mlp_prediction_v2.py --base_model spender_I --idx 0 --embed_type orig
```

Repeat for `spender_I`/`spender_II`, `idx=0,1,2`, and `orig`/`uncond`/`cond`
only when intentionally refitting; preserve archived result CSVs first.
The `.sh` files are historical SLURM wrappers tied to `$DATA/venvs` and are
not required for local execution. `table_1.ipynb` aggregates saved CSVs without
training, and remains available for interactive inspection.
