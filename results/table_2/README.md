# Physical-property probes

Use the [top-level reproduction guide](../../README.md) for input acquisition,
preparation, fitting and manuscript table commands.

## Active files

| File | Purpose |
| --- | --- |
| `prepare_physical_probes.py` | Match existing embedding splits to the AstroML SDSS DR8 catalogue and optionally join flux normalisations. |
| `physical_probes.py` | Run and resume linear/MLP fits using the shared library implementation. |
| `export_physical_probes.py` | Validate completed fits and export LaTeX; `--comparison` produces the manuscript comparison table body. |
| `../../src/wwdc_spectra/evaluation/physical_probes.py` | Target cuts, input construction, model fitting, scoring and seed summaries. |

## Inputs and outputs

Both original and volume runs use the same preparation script. Supply an
embedding directory containing `train/`, `val/` and `test/` Parquet shards.
Original shards use raw redshift `z`; fresh volume shards use `Z`. Preparation
accepts either and writes `z`, never substituting the standardised condition `y`.
Existing split membership is preserved; no new random splits are created.

Use `--include-flux` for original-sample normalisations, or
`--volume-samples /path/to/samples.parquet` for the matching volume preparation.
The latter automatically includes flux. Exact spectrum-ID joins, redshift checks
and finite-positive normalisation cuts apply to all compared arms on identical rows.

Preparation writes `*_prepared.parquet` and a provenance manifest. Fitting writes
per-fit checkpoints, `full_table.csv`, `summary.csv` and `protocol.json`.
`--resume` requires unchanged inputs and settings. Use fresh directories after
changing preprocessing, samples, embeddings or model settings.

MLP results summarise training seeds; they are not bootstrap confidence intervals.
The current archived fits are under
`inputs/flux_probes_20261213/{original_fits,volume_fits}/`. They can be exported
without refitting. For new models, generate all three embedding splits directly;
no archived-source conversion script is required.

Older notebooks and bootstrap CSVs retained in this directory are historical
artifacts, not the current linear/MLP reproduction workflow.
