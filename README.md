# WWDC spectra

Conditional flow matching for galaxy spectra using Spender representations.
The current manuscript covers redshift prediction, physical-property prediction,
and counterfactual spectra with Dn4000 aperture corrections.

## Installation

Use Python 3.12 or later. Run from the repository root:

```bash
uv sync --frozen
uv pip install --python .venv/bin/python \
  -r results/counterfactuals/requirements-manga.txt
export PYTHONPATH="$PWD/src:$PWD"
export DATA_ROOT=/path/to/data
```

The additional requirements provide MaNGA DAP for Dn4000 measurements.
`DATA_ROOT` is the parent directory containing `sdss/` and `sdss_II/`.

## Code used by the manuscript

| Location | Purpose |
| --- | --- |
| `src/wwdc_spectra/data/` | SDSS preprocessing and volume-limited sample preparation |
| `src/wwdc_spectra/models/` | Spender encoders and conditional flow models |
| `src/wwdc_spectra/training/`, `inference/` | Model training and embedding generation |
| `src/conf/` | Data, model and training configurations |
| `src/wwdc_spectra/evaluation/physical_probes.py` | Linear and MLP physical-property fitting and scoring |
| `results/figure_1/` | Manuscript Figure 1: t-SNE panels |
| `results/table_1/` | Redshift-prediction results and aggregation |
| `results/table_2/` | Physical-property preparation, fit runner and table exporter |
| `results/counterfactuals/` | Counterfactual generation, Dn4000 measurement, aperture correction and population statistics |

## Regenerate manuscript figures and tables from saved results

The minimal public archive is [Birr001/wwdc-spectra](https://huggingface.co/datasets/Birr001/wwdc-spectra)
(about 5.8 MB). It includes the numerical inputs and rendering/export code for
all four manuscript figures and the redshift, physical-property and aperture-correction
tables. This route reuses saved results; it does not retrain models or repeat the
counterfactual, t-SNE or bootstrap calculations.

```bash
hf download Birr001/wwdc-spectra --repo-type dataset \
  --revision e4a94f9f7fba920a30a51d83c9fdd9e1b4bd2e6b \
  --local-dir data/manuscript_release
uv pip install --python .venv/bin/python -r data/manuscript_release/requirements.txt
.venv/bin/python data/manuscript_release/reproduce.py --output generated/manuscript
```

Figure 1 requires LaTeX, `dvipng`, `type1cm` and `cm-super` fonts; on Ubuntu these
are provided by `texlive-latex-extra`, `dvipng` and `cm-super-minimal`.
The runner verifies archived checksums. All four t-SNE panels matched the submitted
PNGs exactly; all three PDF figures matched after rasterisation, and exported table
bodies matched the manuscript. Captions and LaTeX float wrappers remain in the manuscript.
Reviewer-report instructions and materials are excluded from this release.

## Required inputs and preparation

### Inputs for reproducing the saved paper results

| Input | Required files and location |
| --- | --- |
| Archived SDSS splits | Hugging Face `DatasetDict` at `$DATA_ROOT/sdss/sdss_II_catalog`, including `dataset_dict.json` and train/validation/test Arrow data. Preserve the original split membership and order; do not make new random splits. |
| Original embeddings | Spender I runs `7655991_0`, `7655991_1`, `7655991_2` and Spender II runs `7655992_0`, `7655992_1`, `7655992_2`, with `train/`, `val/`, `test/` Parquet shards. Figure 1 uses run 0; Table 1 uses all three. The older scripts expect `$DATA_ROOT/sdss_II/spender_I_flow_v2/embeddings/` and the corresponding `spender_II_flow_v2/embeddings/`; use --embeddings-root to specify the directory containing the train/ and test/ embedding folders. |
| Saved redshift results | The 36 CSVs in `results/table_1/{linear,mlp}_predictions_spender_{I,II}_v2/` are sufficient to regenerate Table 1 without refitting. Saved t-SNE coordinates are under `results/figure_1/tsne_embeddings/`. |
| Prepared volume samples | `$DATA_ROOT/sdss_II/spender_I_volume_samples_v1/`: `samples.parquet`, `flux.npy`, `weight.npy`, and `audit.json`. Keep these together: the loader verifies the sample hash and array shapes. |
| Volume model artifacts | Encoder seed 42: `spender_I_retrain_pilot_v1_volume/seed_42/ckpts/best.ckpt`; flows: `spender_I_retrained_flow_pilot_v2_volume/seed_{seed}/ckpts/last.ckpt` for seeds 42–44, all under `$DATA_ROOT/sdss_II/`. Keep each flow's `metrics/flow_volume_seed{seed}/version_0/hparams.yaml`, which supplies its trained redshift scaler. Also supply the published `spender.sdss.paperI-08798cbc.pt` architecture weights. |
| Physical-probe fits | `results/table_2/inputs/flux_probes_20261213/{original_fits,volume_fits}/`, each containing `full_table.csv` and a completed `protocol.json`. These suffice for the physical-property table exporters. |
| Counterfactual results | A complete copy of the `rebuilt_native_fixed_neighbours_covered_20261214` result directory: nominal measurements/galaxy inputs, all three `noise_propagation_seed{seed}_draws128/` directories, corrected draws, zero controls, and `mc_three_seed_summary/`. Keep completion/signature records. Set the local config's `output_directory` to this copy. |

**Full-analysis archive:** the minimal plotting release above is sufficient for
regenerating the manuscript outputs from saved results. It does not contain the
complete training and inference inputs listed here. The commands below require
those additional upstream data and model artifacts.

### Download catalogue inputs

The volume preparation uses these exact Hugging Face catalogue revisions:

```bash
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for repository, revision in [
    ("Birr001/VACG_raw_cross_match", "a7fd663496aad2dc249c0f025dbdecce57e8e1cf"),
    ("Birr001/kcorrect_VAC", "365d3e63fe4edbc3464bac51823258a2cc8564bf"),
]:
    print(snapshot_download(repo_id=repository, repo_type="dataset",
                            revision=revision, allow_patterns="data/*"))
PY

# MPA–JHU/SDSS DR8 catalogue parts used for physical properties
.venv/bin/python - <<'PY'
import os
from astroML.datasets import fetch_sdss_specgals
fetch_sdss_specgals(data_home=os.path.join(os.environ["DATA_ROOT"], "sdss"),
                   download_if_missing=True)
PY
```

The pinned snapshot `data/` directories are the defaults in
`src/conf/experiment/spender_I_retrain/prepare.yaml`; override
`preparation.crossmatch_dir` and `preparation.magnitude_dir` if stored elsewhere.
Preparation also requires the exact identity-exclusion file
`src/wwdc_spectra/data/sdss_II_resources/sdss_first_mjd_clashes.csv`;
include it in the release alongside the raw splits. Catalogue access may require
Hugging Face authentication. These commands are not a downloader for raw spectra.

### Prepare the volume sample and counterfactual configuration

Skip sample preparation if the complete prepared cache above is supplied.
Otherwise, with the raw splits, pinned catalogues and exclusion CSV present,
run once into a new sample directory:

```bash
.venv/bin/python -m wwdc_spectra.data.prepare_sdss_retraining \
  sample_dir="$DATA_ROOT/sdss_II/spender_I_volume_samples_v1"
```

The expected volume train/validation/test counts are **101,077 / 12,803 / 12,625**.
This prepares data, not model weights. Obtain the matching archived weights or
train separately before generating counterfactuals.

Create `results/counterfactuals/config.json` from `config.example.json` if it
is absent. Fill in these paths; the config is local and Git-ignored:

- `sample_directory`: the complete prepared sample directory.
- `dr8_catalogues`: both downloaded `SDSSspecgalsDR8_1.fit.gz` and
  `SDSSspecgalsDR8_2.fit.gz`; `photometry_directory`: the pinned kcorrect
  snapshot's `data/` directory.
- `encoder_checkpoint`, `architecture_checkpoint`, `flow_checkpoint_template`
  and `flow_training_config_template`: the artifacts listed above. Both flow
  templates must retain `{seed}`.
- `calibration_fits` and `radius_error_catalogue`: writable paths for the
  CALIFA FITS and DR17 radius-error Parquet downloads below.
- `output_directory`: the supplied completed result directory for reproduction,
  or a **new directory** for new inference. Keep the example's seeds, offsets
  and numerical settings.

The published architecture weights can be obtained with
`huggingface_hub.hf_hub_download("pmelchior/spender", "spender.sdss.paperI-08798cbc.pt")`;
use its returned filename as `architecture_checkpoint`.

```bash
# Uses calibration_fits from the adjacent local config; verifies its checksum
.venv/bin/python -m results.counterfactuals.aperture --download

# Downloads DR17 radii/errors for the selected DR8 object IDs
.venv/bin/python -m results.counterfactuals.radius_catalogue \
  --config results/counterfactuals/config.json
```

The radius downloader requires the prepared sample and DR8 catalogues first.
Existing calibration/radius files are validated without being replaced.

### Retrain the flux-limited flows and reproduce Table 1

This trains fresh conditional flows on the published, frozen Spender I and II
encoders (10 and 6 latent dimensions), using seeds 42–44 for each. It then
regenerates train/validation/test embeddings, fits all 36 redshift probes, and
exports the table. It does not retrain the published Spender autoencoders.

Required inputs are the archived `$DATA_ROOT/sdss/sdss_II_catalog` DatasetDict
above and the published `sdss_I`/`sdss_II` weights, which `spender.hub.load`
downloads on first use. No archived flow checkpoints or embeddings are needed.
The small public figure archive does **not** contain the raw training splits.
Use a CUDA-capable PyTorch installation compatible with your GPU; verify with
`.venv/bin/python -c "import torch; print(torch.cuda.is_available())"`.

Run the following Bash commands from the repository root in a persistent
session such as `tmux`. Choose a new output directory and stop on command failure:

```bash
set -e
export PYTHONPATH="$PWD/src:$PWD"
RUN="$PWD/outputs/redshift_reproduction_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$(dirname "$RUN")"
mkdir "$RUN"
git rev-parse HEAD > "$RUN/source_commit.txt"
uv pip freeze --python .venv/bin/python > "$RUN/environment.txt"

# Train six flows using the existing shared entry point.
for MODEL in spender_I spender_II; do
  for SEED in 42 43 44; do
    JOB="$(basename "$RUN")_${MODEL}_seed${SEED}"
    .venv/bin/python -m wwdc_spectra.training.train \
      --config-name "experiment/${MODEL}_latent_flow/train" \
      hydra.mode=RUN hydra/launcher=basic hydra.verbose=false \
      hydra.job.id="$JOB" +seed="$SEED" \
      paths.experiment_path="$RUN/$MODEL/seed_$SEED" \
      data.loader.num_workers=4 model_checkpoint.filename=best \
      +test_after_fit=false \
      'trainer.logger=[${logger.csv}]' '~logger.wandb'
  done
done

# Embed each existing split with its best-validation checkpoint on GPU.
for MODEL in spender_I spender_II; do
  for SEED in 42 43 44; do
    JOB="$(basename "$RUN")_${MODEL}_seed${SEED}"
    .venv/bin/python -m wwdc_spectra.inference.embed \
      --config-name "experiment/${MODEL}_latent_flow/embed" \
      hydra.mode=RUN hydra/launcher=basic hydra.verbose=false \
      hydra.job.id="$JOB" +seed="$SEED" \
      paths.experiment_path="$RUN/$MODEL/seed_$SEED" \
      data.loader.num_workers=4 \
      lightning_loader.ckpt_path="$RUN/$MODEL/seed_$SEED/ckpts/best.ckpt" \
      +embedding_device=cuda +lightning_loader.n_steps=20 \
      'splits=[train,val,test]' \
      +data.loader.datasets.train.return_id=true \
      +data.loader.datasets.train.return_pos=true \
      +data.loader.datasets.train.return_mask_ratio=true \
      +data.loader.datasets.val.return_id=true \
      +data.loader.datasets.val.return_pos=true \
      +data.loader.datasets.val.return_mask_ratio=true \
      +data.loader.datasets.test.return_id=true \
      +data.loader.datasets.test.return_pos=true \
      +data.loader.datasets.test.return_mask_ratio=true
  done
done

# Fit the 36 historical Table 1 probes, preserving archived scores.
for MODEL in spender_I spender_II; do
  for INDEX in 0 1 2; do
    SEED=$((42 + INDEX))
    for ARM in orig uncond cond; do
      for SCRIPT in z_linear_prediction.py z_mlp_prediction_v2.py; do
        .venv/bin/python "results/table_1/$SCRIPT" \
          --base_model "$MODEL" --idx "$INDEX" --embed_type "$ARM" \
          --embeddings-root "$RUN/$MODEL/seed_$SEED/embeddings/best" \
          --output-directory "$RUN/scores"
      done
    done
  done
done
.venv/bin/python results/table_1/export_redshift_table.py \
  --results "$RUN/scores" --output "$RUN/redshift_prediction.tex"
```

For W&B, run
`wandb login` and replace the two CSV-only logging arguments in the training
command with `logger.wandb.project=YOUR_PROJECT logger.wandb.entity=YOUR_ENTITY`.
The unique `hydra.job.id` identifies each run; CSV logging remains enabled.

For a quick check, run only seed 42 for each model in a separate output directory,
appending `trainer.max_epochs=1 +trainer.limit_train_batches=2
+trainer.limit_val_batches=2 +trainer.num_sanity_val_steps=0` to training and
`batch_limit=2` to embedding. These smoke outputs are not manuscript results.
After an interruption, run only the unfinished commands; use the saved checkpoint
for embedding rather than retraining a completed flow. Keep partial embedding
outputs separately before restarting that stage.

Training uses AdamW at `1e-4`, batch size 512, hidden width 1024, three layers,
FP16 mixed precision, at most 100 epochs, and early stopping on validation loss
(patience 10, minimum improvement `1e-4`). Embedding loads the lowest-validation-loss
checkpoint and uses 20 midpoint integration steps on the GPU in float32, with
TF32 disabled. Set `+embedding_device=cpu` for CPU inference. Redshift conditioning
uses raw catalogue `Z`; these flux-limited models do not use the volume training
scaler. The existing data splits and shared original preprocessing are retained.

Table 1 retains its historical probe recipe: OLS and an unscaled `(64, 64)` MLP,
random state 42, batch size 256, at most 500 iterations, with sklearn internal
early stopping. This is distinct from the explicit-validation physical probes.
It excludes fully masked spectra (`mask_ratio == 1`), not the Table 2 quality
cuts. The table reports test R² mean and sample SD across three flow runs.
The shared embedder writes one Parquet file per split; its dataset row order
differs from the historical numbered shards read in filename order. That can
change the MLP's internal validation subset even with the same random seed.
GPU/software differences can also change training and early stopping; these
commands reproduce the recipe, not bitwise-identical archived scores.

Each model directory contains checkpoints, saved Hydra configuration, CSV metrics
and embeddings. The final table is `$RUN/redshift_prediction.tex`; the probe
models and scores are under `$RUN/scores`. Existing manuscript files are untouched.

### Train the volume-limited Spender and flows

Skip this section when using the archived checkpoints. For new training, first
prepare the volume sample above. These are full training commands for one GPU;
choose a new `TRAINING_OUTPUT` directory to preserve earlier runs.

The Spender autoencoder is **randomly initialised**: the published checkpoint
supplies its architecture and wavelength grid, not pretrained weights. Both
encoder and decoder are trained on the volume-limited sample. Its best encoder
is then shared by all three flow runs.

| Setting | Spender autoencoder | Conditional flows |
| --- | --- | --- |
| Seed | 42 | 42, 43, 44; encoder seed always 42 |
| Optimizer / learning rate | Adam / `0.001`, weight decay `0` | AdamW / `0.0001`, default weight decay `0.01` |
| Batch size | 64 | 512 |
| Epochs | At most 100 | 100 |
| Precision | `32-true` | `16-mixed` |
| Selection | Lowest validation reconstruction loss; early stopping patience 15, minimum improvement `0.0001` | Final epoch (`last.ckpt`); no early stopping |
| Redshift | Raw observed redshift for reconstruction | `(z - mean_train) / std_train`, loaded from the sample audit |

The flow has ten latent coordinates, hidden width 1024 and three layers, with
equal conditional/unconditional loss weighting. Preparation calculates the redshift
mean and population standard deviation (`ddof=0`, float32) from the final retained
training rows and saves them in `audit.json`. Every split and inference reuse those
values; validation and test never fit their own scalers. New training requires a
new preparation containing these statistics. For existing models, retain the
explicit scaler in their saved training configuration. Neither training command
evaluates the held-out test split (`test_after_fit=false`).

```bash
SAMPLES="$DATA_ROOT/sdss_II/spender_I_volume_samples_v1"
ARCHITECTURE=/path/to/spender.sdss.paperI-08798cbc.pt
TRAINING_OUTPUT="$PWD/outputs/volume_retraining"

# 1. Train one Spender autoencoder; save the best validation checkpoint.
.venv/bin/python -m wwdc_spectra.training.train_retrained \
  --config-name experiment/spender_I_retrain/train \
  hydra.mode=RUN arm=volume seed=42 run_label=reproduction \
  sample_dir="$SAMPLES" architecture_checkpoint="$ARCHITECTURE" \
  paths.experiment_path="$TRAINING_OUTPUT/encoder/seed_42" \
  'trainer.logger=[${logger.csv}]' '~logger.wandb'

# 2. Load that same encoder and train three independent flows.
ENCODER="$TRAINING_OUTPUT/encoder/seed_42/ckpts/best.ckpt"
for SEED in 42 43 44; do
  .venv/bin/python -m wwdc_spectra.training.train_retrained \
    --config-name experiment/spender_I_retrained_flow/train \
    hydra.mode=RUN arm=volume seed="$SEED" encoder_seed=42 run_label=reproduction \
    sample_dir="$SAMPLES" architecture_checkpoint="$ARCHITECTURE" \
    encoder_checkpoint="$ENCODER" \
    paths.experiment_path="$TRAINING_OUTPUT/flow/seed_$SEED" \
    'trainer.logger=[${logger.csv}]' '~logger.wandb'
done
```

The adapter freezes all Spender parameters and keeps it in evaluation mode
throughout flow training. It checks the encoder seed, sample-manifest hash and
architecture hash. The commands use local CSV logging, so no W&B account is
required. `hydra.mode=RUN` ensures each loop iteration uses its requested seed.

Each flow writes `ckpts/last.ckpt` and
`metrics/flow_volume_seed{seed}/version_0/hparams.yaml`. Keep both. To analyse
these new fits, set the counterfactual config's `encoder_checkpoint` to
`$ENCODER`, `flow_checkpoint_template` to
`$TRAINING_OUTPUT/flow/seed_{seed}/ckpts/last.ckpt`, and
`flow_training_config_template` to
`$TRAINING_OUTPUT/flow/seed_{seed}/metrics/flow_volume_seed{seed}/version_0/hparams.yaml`.
Expand the shell variables to actual paths in JSON, and use a new analysis
`output_directory` rather than combining new weights with archived measurements.

For a CPU smoke test, append `trainer.accelerator=cpu trainer.precision=32-true
trainer.max_epochs=1 +trainer.limit_train_batches=1 +trainer.limit_val_batches=1
+trainer.num_sanity_val_steps=0 data.loader.batch_size=2 data.loader.num_workers=0`
to each training invocation and use a separate smoke output directory.
A smoke checkpoint is not a replacement for a fully trained paper model.

### Generate counterfactual measurements if no completed run is supplied

With the prepared inputs and trained checkpoints available, set the config's
`output_directory` to a new directory and run:

```bash
CONFIG=results/counterfactuals/config.json
.venv/bin/python -m results.counterfactuals.pipeline --config "$CONFIG" --stage prepare
.venv/bin/python -m results.counterfactuals.pipeline --config "$CONFIG" --stage infer
for SEED in 42 43 44; do
  .venv/bin/python -m results.counterfactuals.propagate_noise \
    --config "$CONFIG" --flow-seed "$SEED" --draws 128 --device cuda
done
```

The noise propagation is a substantial inference run; use `--device cpu` if
CUDA is unavailable. After all three seeds finish, run the summary/export
commands below. Do not bypass source-signature checks to resume historical
caches with changed code.

### Prepare physical-probe inputs if refitting

Skip this step when using the saved `original_fits` and `volume_fits` tables.
For a refit, use the embedding roots produced by the original and volume seed-42
models being compared. Each must contain `train/`, `val/` and `test/` shards;
generate all three splits with the embedding commands above. Use the sample
manifest belonging to that volume model. Shared preparation accepts raw `z`
(original) or `Z` (volume); no archived-source conversion step is required.

```bash
ORIGINAL_EMBEDDINGS=/path/to/7655991_0
VOLUME_EMBEDDINGS=/path/to/volume_flow/seed_42/embeddings/volume/last
VOLUME_SAMPLES=/path/to/matching_volume_samples/samples.parquet
PREPARED=/path/to/new/probe_inputs

.venv/bin/python results/table_2/prepare_physical_probes.py \
  --embeddings-root "$ORIGINAL_EMBEDDINGS" --catalogue-home "$DATA_ROOT/sdss" \
  --include-flux --output "$PREPARED/original"
.venv/bin/python results/table_2/prepare_physical_probes.py \
  --embeddings-root "$VOLUME_EMBEDDINGS" --catalogue-home "$DATA_ROOT/sdss" \
  --volume-samples "$VOLUME_SAMPLES" \
  --output "$PREPARED/volume"
```

Each produces `train_prepared.parquet`, `val_prepared.parquet`,
`test_prepared.parquet` and a manifest. Existing splits are preserved; flux
normalisation is joined by spectrum ID. Original-sample normalisations require
the raw SDSS archive and are cached under `$DATA_ROOT/sdss/normalisation_cache`.
The saved fits used all ten arms and MLP seeds 42–44. To refit one prepared sample:

```bash
SAMPLE=original  # repeat with volume
.venv/bin/python results/table_2/physical_probes.py \
  --train "$PREPARED/$SAMPLE/train_prepared.parquet" \
  --validation "$PREPARED/$SAMPLE/val_prepared.parquet" \
  --test "$PREPARED/$SAMPLE/test_prepared.parquet" \
  --output "/path/to/new/${SAMPLE}_fits" --seeds 42 43 44 \
  --arms orig uncond cond orig+z cond+z orig+flux uncond+flux cond+flux orig+z+flux cond+z+flux
```

Use new output directories. The regeneration commands below select the archived
fits; deliberately update their source paths if you intend to use new fits.

## Regenerate manuscript figures and tables

Run from the repository root using the saved data, fits and checkpoints.
These commands do not retrain the models.

```bash
COUNTERFACTUALS=results/counterfactuals
CONFIG=results/counterfactuals/config.json
WORK=papers/wwdc_spectra/reviewer/additional_note_aas
mkdir -p "$WORK/figures" "$WORK/tables/generated"
```

Use a local config populated from `results/counterfactuals/config.example.json`,
with paths to the intended inputs and result directory. Prepared data, checkpoints
and saved results are not included in a Git clone.

### Figure 1: t-SNE panels

Run `results/figure_1/tsne_embed.ipynb` from `results/figure_1/`.
The two plotting cells display the panels and save 300-dpi PNGs under
`results/figure_1/figures/`: `tsne_orig.png`, `tsne_wwdc.png`,
`spender_II_tsne.png`, and `wwdc_spender_II_tsne.png`.

### Figure 2: counterfactual spectra

```bash
.venv/bin/python "$COUNTERFACTUALS/plot_random_counterfactuals.py" --config "$CONFIG"
```

Produces `random_counterfactual_spectra.pdf` using the trained checkpoints.

### Figures 3–4: Dn4000 distributions and mean changes

```bash
.venv/bin/python -m results.counterfactuals.summarise_mc_seeds \
  --config "$CONFIG" --resamples 100000
```

Produces `dn4000_four_offset_distributions.pdf` and
`dn4000_mc_nominal_means.pdf`. This recomputes summaries and bootstrap intervals
from saved results; preserve archived summaries before rerunning.

### Table 1: redshift prediction

```bash
.venv/bin/python results/table_1/export_redshift_table.py
```

Writes `results/table_1/generated/redshift_prediction.tex` from the 36 saved
score CSVs: mean and sample SD across three flow runs, rounded to three decimals.
Replace only the manuscript's `tabular` block with this generated body (or an
`\input` of it), retaining the existing caption, label and table placement.

### Original-sample physical-property table

```bash
.venv/bin/python results/table_2/export_physical_probes.py \
  --results results/table_2/inputs/flux_probes_20261213/original_fits \
  --output "$WORK/tables/generated" --comparison
```

Produces `mlp_comparison.tex`.

### Dn4000 attenuation table

```bash
.venv/bin/python "$COUNTERFACTUALS/export_tables.py" --config "$CONFIG"
```

Produces `dn4000_attenuation_summary.tex` (and a separate p-value table).

### Appendix: volume-limited physical-property table

```bash
.venv/bin/python "$WORK/export_volume_mlp_table.py"
```

Produces `mlp_volume_comparison.tex`.

Generated PDFs go to `$WORK/figures`; table bodies go to
`$WORK/tables/generated`. Copy the approved figures and tabular contents into
the manuscript, preserving its captions and prose.
