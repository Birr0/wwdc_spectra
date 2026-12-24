> **Current resubmission guide (24 December 2026):** [manuscript reproduction commands](../../README.md). Older dated run/service instructions below are historical. Current submitted physical-probe tables use flux_probes_20261213/original_fits and volume_fits, with the shared exporter. Do not use the old sibling-Flower archive path as the current reproduction route.

# Table 2 — Parameter Regression Benchmark

Bootstrap R² results for predicting galaxy physical parameters from each embedding type.

## Files

| File | Description |
|---|---|
| `parameter_regression.ipynb` | Main notebook; loads CSVs and formats the LaTeX tables |
| `model_bootstrap_results.csv` | Bootstrap R² results (with scaling applied) |
| `model_bootstrap_results_no_scaling.csv` | Bootstrap R² results (without input scaling) |
| `r2_results_table.tex` | Generated LaTeX table (full parameter set) |
| `split_r2_tables.tex` | Generated LaTeX table (split by parameter group) |

## What it measures

For each embedding type (`orig`, `cond`, `uncond`) and each galaxy property (e.g. stellar mass `logM*`, SFR `logSFR`, dust attenuation `A_v`), a regression model is trained and evaluated via bootstrap resampling. The reported metric is mean ± 95% CI R² across bootstrap samples.

The table reveals which physical information is retained in (or disentangled from) each embedding.

## Reproducing the table

Run `parameter_regression.ipynb` top-to-bottom. The notebook reads from the pre-computed CSV files and outputs LaTeX source.


## Reproducible linear/MLP probe inputs

Run the following from the **repository root** (`/home/birr0/Desktop/wwdc_spectra`).
Install the standalone preparation and fitting dependencies:

```bash
uv sync --only-group probes --inexact
```

First review `prepare_physical_probes.py`, in this order:

1. `spectrum_ids`: parse exact integer IDs (adapted from the symbolic-regression
   reproduction parser); reject malformed or floating-point IDs.
2. `resolve_catalogue`: use local files or fetch missing standard DR8 parts
   with AstroML. `read_catalogue` reads the FITS parts and rejects duplicate IDs.
   Catalogue redshift is excluded; `z` always comes from the embeddings.
3. `prepare_split`: apply `mask_ratio <= 0.5`, reject duplicate selected IDs,
   and perform a one-to-one inner join. Unmatched spectra are excluded.
4. `prepare_inputs`: retain existing split membership, reject cross-split
   overlap, and write the matched inputs and their manifest.
5. `main`: expose those choices as command-line arguments. It does not fit models.

Prepare the single-arm stellar-mass check from the original sources:

```bash
.venv/bin/python results/table_2/prepare_physical_probes.py \
  --embeddings-root /home/birr0/local_data/sdss_II/spender_I_flow_v2/spender_I_flow_v2/embeddings/7655991_0 \
  --catalogue /home/birr0/local_data/sdss/SDSSspecgalsDR8_1.fit.gz /home/birr0/local_data/sdss/SDSSspecgalsDR8_2.fit.gz \
  --output results/table_2/inputs/cond_mass_reproduced \
  --representations cond \
  --targets lgm_tot_p50
```

The embedding root must contain `train/`, `val/`, and `test/` parquet shards.
Shards are read in lexicographic pathname order, retaining row order within
shards and after matching. No random split, target-valid filtering, target log
transformation, or model fitting occurs during preparation. Those target
operations remain in the reviewed `target_rows` function.

The new output directory contains `train_prepared.parquet`,
`val_prepared.parquet`, `test_prepared.parquet`, and `manifest.json`. The manifest
records every source file's path and SHA-256, the preparation script hash,
dependency versions, selection settings, raw/selected/matched/unmatched counts,
and output hashes. Only a `complete` manifest denotes a successful preparation.
Existing output directories are refused, including partial failed runs.

After reviewing preparation, run the independent fitting step:

```bash
.venv/bin/python results/table_2/physical_probes.py \
  --train results/table_2/inputs/cond_mass_reproduced/train_prepared.parquet \
  --validation results/table_2/inputs/cond_mass_reproduced/val_prepared.parquet \
  --test results/table_2/inputs/cond_mass_reproduced/test_prepared.parquet \
  --output results/table_2/outputs/cond_mass_reproduced \
  --targets lgm_tot_p50 --arms cond --seeds 42
```

For all targets and representations, omit `--representations` and `--targets`
from preparation, then omit `--targets`, `--arms`, and `--seeds` from fitting.
Choose new output directories for each run. The symbolic-regression workflow's
other catalogues, sample cuts, and first-match duplicate handling are not used.


### Missing catalogue files

The preparation command's explicit standard DR8 paths are still supported.
If both standard files are absent, the script calls
`astroML.datasets.fetch_sdss_specgals(data_home=home, download_if_missing=True)`
directly. If only one part is present, it raises a clear error: supply the
missing part or choose an empty cache directory to download both files.
Existing files are not modified in that case.

Alternatively replace `--catalogue ...` with:

```bash
--catalogue-home /home/birr0/local_data/sdss
```

Omitting both options uses `~/astroML_data`. Missing custom-named files raise
an error rather than silently selecting another catalogue. Existing corrupt
files also raise an error. The manifest records the acquisition method,
AstroML version when used, downloaded filenames, and hashes of all final
catalogue inputs. Downloads require network access; fetch failures propagate.


## Fixed LaTeX inputs for the manuscript

`export_physical_probes.py` follows the symbolic-regression exporter pattern:
read saved scores, validate the run, and render complete table floats without
refitting or changing any numeric results. Review `load_results`,
`render_table`, and `export_results` in that order.

From the repository root, after the fit protocol reports `complete`:

```bash
.venv/bin/python results/table_2/export_physical_probes.py \
  --results results/table_2/inputs/physical_probes_20261117/fits_resumable \
  --output results/table_2/inputs/physical_probes_20261117/fits_resumable/latex
```

The exporter writes `physical_probes_flux.tex`, `physical_probes_physical.tex`,
and a manifest with source-result and output hashes. Only tables represented
in the run are produced. Existing export directories are refused. The exporter
checks expected target/arm/seed combinations, finite scores, paired sample
counts, and agreement of linear scores across seeds before rendering.

Copy the generated `.tex` files to the paper's table folder, load
`\usepackage{booktabs}` in its preamble, and include them with:

```latex
\input{tables/physical_probes_flux.tex}
\input{tables/physical_probes_physical.tex}
```

Tables use labels `tab:physical_probes_flux` and `tab:physical_probes_physical`.
They report direct linear test R2 and the MLP mean/min/max across training seeds,
with test sample counts and iteration-cap totals. These are not the original
paper's bootstrap intervals; the captions make that distinction explicit.
Full precision scores and RMSE remain in `full_table.csv`. The exporter does
not overwrite manuscript sources or archived paper tables.


## Resumable fitting and progress

`physical_probes.py` now saves one atomic JSON result per completed
(target, arm, seed) under `completed/`. `--workers 8` runs independent fits in
parallel with one numerical thread per worker; the reviewed fitting function
and model settings are unchanged. `--resume` skips completed fits only when
input hashes, split roles, implementation hash, dependency versions and model
settings match. Changing these requires a new output directory. The process
holds a lock to prevent simultaneous runners writing the same checkpoints.

The current full run uses `inputs/physical_probes_20261117/fits_resumable/`.
Monitor it from the repository root:

```bash
tail -f results/table_2/inputs/physical_probes_20261117/fits_resumable/progress.log
systemctl --user status wwdc-physical-probes-20261117
```

It runs as a user service independent of the launching terminal, resumes on
service failure, and exports LaTeX after completing all 114 fits. The machine
must remain awake. To rerun or resume manually when the service is stopped:

```bash
.venv/bin/python results/table_2/physical_probes.py \
  --train results/table_2/inputs/physical_probes_20261117/train_prepared.parquet \
  --validation results/table_2/inputs/physical_probes_20261117/val_prepared.parquet \
  --test results/table_2/inputs/physical_probes_20261117/test_prepared.parquet \
  --output results/table_2/inputs/physical_probes_20261117/fits_resumable \
  --workers 8 --resume --export-latex
```

The final `full_table.csv` and `summary.csv` appear when all fits finish;
`protocol.json` reports the completed-fit count during the run. LaTeX files
and their provenance manifest are written under `latex/`. No fits from the
previous terminated run were recoverable; its protocol is marked failed.


## Volume-trained 50:50 comparison (18 November 2026)

The volume rerun uses the same `prepare_physical_probes.py`, resumable
`physical_probes.py`, `src/wwdc_spectra/evaluation/physical_probes.py`, and
`export_physical_probes.py` as the full-sample run. It uses all eight targets,
including the redshift diagnostic omitted from the archived volume table,
five applicable arms, seeds 42--44, and the existing validation split.

One explicit source-conversion step is needed because the existing volume
shards contain validation/test but no training split. Review
`prepare_volume_probe_sources.py`: it preserves archived training/test
embeddings and uses the original validation shards. It checks model/encoder
checkpoint hashes, IDs and split membership against the volume manifest,
redshifts, mask ratios, and numerical agreement of archived/current test
embeddings (absolute tolerance 1e-6). It does not fit or tune models. The
archived training/test rows are already quality-selected and catalogue-matched;
this is recorded rather than represented as an unfiltered source population.

From the repository root, use fresh output directories for these commands:

```bash
.venv/bin/python results/table_2/prepare_volume_probe_sources.py \
  --archive /home/birr0/Desktop/flower/papers/wwdc_spectra/reviewer/volume_physical_probes_5050_results \
  --embeddings-root /home/birr0/local_data/sdss_II/spender_I_retrained_flow_pilot_v2_volume/seed_42/embeddings/volume/last \
  --output results/table_2/inputs/volume_physical_probes_20261118/source_embeddings

.venv/bin/python results/table_2/prepare_physical_probes.py \
  --embeddings-root results/table_2/inputs/volume_physical_probes_20261118/source_embeddings \
  --catalogue-home /home/birr0/local_data/sdss \
  --output results/table_2/inputs/volume_physical_probes_20261118/prepared

.venv/bin/python results/table_2/physical_probes.py \
  --train results/table_2/inputs/volume_physical_probes_20261118/prepared/train_prepared.parquet \
  --validation results/table_2/inputs/volume_physical_probes_20261118/prepared/val_prepared.parquet \
  --test results/table_2/inputs/volume_physical_probes_20261118/prepared/test_prepared.parquet \
  --output results/table_2/inputs/volume_physical_probes_20261118/fits \
  --workers 8 --resume --export-latex
```

The full-sample and volume-trained populations differ; their absolute R2 scores
do not isolate the effect of volume selection. The source audit, preparation
manifest, fitting protocol and export manifest retain the provenance chain.
The current service is `wwdc-volume-physical-probes-20261118`; do not start a
second runner while it is active. Progress is in `fits/progress.log`.

## Flux-normalisation comparison (2026-12-13)

`prepare_physical_probes.py --include-flux` joins the positive Spender normalisation by exact spectrum
ID to the existing prepared train/validation/test splits, checks redshift agreement,
and records input/output hashes and exclusions. Original factors come from the
SDSS preprocessing cache; volume factors come from the `volume` arm of the prepared
sample catalogue. Invalid factors are excluded from every arm, including controls.
No new splits are made. The rest-frame normalisation itself uses observed redshift.

`physical_probes.py --arms orig uncond cond orig+z cond+z orig+flux uncond+flux
cond+flux orig+z+flux cond+z+flux` compares ten arms with the same reviewed linear/MLP
fitter. `+flux` appends log10(norm), followed by the usual training-only scaling.
Defaults remain the original five arms. Redshift-supplied arms are excluded when
predicting redshift. These are flux amplitude features, not full-spectrum inputs.

Results: `inputs/flux_probes_20261213/{original_fits,volume_fits}/`.
Use `compare_flux_probes.py --results <run-directory>` after a completed run to
produce paired per-seed scores, a comparison CSV and a plot. The standard LaTeX
exporter supports the new labels. Existing note/paper tables are not replaced.
The failed initial preparation directories `original` and `volume` contain no
completed manifest; `original_matched` and `volume_matched` are the adopted inputs.


### Unified preparation with optional flux inputs

Use `prepare_physical_probes.py` for both catalogue preparation and flux joins.
The former standalone `prepare_flux_probes.py` has been removed. Existing
manifests retain its historical filename and hashes.

To prepare directly from embedding shards and add the original SDSS
normalisation in one step:

```bash
.venv/bin/python results/table_2/prepare_physical_probes.py \
  --embeddings-root /path/to/embeddings \
  --catalogue-home /home/birr0/local_data/sdss \
  --include-flux --output /path/to/new/prepared
```

For volume data, pass `--volume-samples /path/to/samples.parquet`; this
automatically includes normalisations, so `--include-flux` is optional.
Without `--volume-samples`, the original SDSS loader and its normalisation
cache under `DATA_ROOT/sdss/normalisation_cache` are used. This optional path
requires the scientific environment's dataset dependencies.

To reuse already reviewed prepared splits:

```bash
.venv/bin/python results/table_2/prepare_physical_probes.py \
  --prepared /path/to/existing/prepared \
  --volume-samples /path/to/samples.parquet \
  --output /path/to/new/flux_prepared
```

For original-sample inputs, use `--include-flux` without `--volume-samples`. `--prepared` and
`--embeddings-root` are mutually exclusive; catalogue options apply only to
embedding inputs. Specify `--representations` and `--targets` when reusing
inputs containing only a subset of the defaults. Existing normalisation
columns are rejected rather than overwritten.

The exact-ID join, redshift agreement check and positive-finite normalisation
cut apply identically to both routes. All baseline and flux-added arms must
use the same retained tables. No new splits or target transformations are
introduced. The manifest records flux source hashes, exclusions and output
hashes; failures are recorded as failed runs. Without either flux option, the
catalogue-only preparation retains its existing behaviour.
