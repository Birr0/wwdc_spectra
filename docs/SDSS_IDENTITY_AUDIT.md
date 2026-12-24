# SDSS identity audit and sample correction

The previous volume-limited preparation treated spectra within 3 arcsec as the
same galaxy. That exclusion has been removed: proximity alone does not establish
identity. Existing prepared samples, checkpoints and published outputs have not
been overwritten. They still describe the previous selection.

## Recover the catalogue identifiers

Use the original SDSS DR17 `specObj-dr17.fits` catalogue and the saved raw
train/validation/test datasets:

```bash
python -m wwdc_spectra.data.audit_sdss_identities \
  --raw-path "$DATA_ROOT/sdss/sdss_II_catalog" \
  --catalogue "$DATA_ROOT/sdss/specObj-dr17.fits" \
  --output data/sdss_identity_audit
```

The output directory must be new. The command matches exact spectrum IDs, retains
every input row and split, and records BESTOBJID and FLUXOBJID separately. It writes
`spectrum_object_ids.parquet`, repeated-ID CSVs and `summary.json`, including source
and output SHA256 hashes. It does not apply exclusions or prepare spectra.
Identifiers are parsed as decimal strings, never through floating point.

The audited source catalogue SHA256 is
`47757651feec576f5207becb3aad6cc820db041e81a68b7c0aaf4d572bc5235c`.
All 528,102 saved spectra match. Source BESTOBJID is missing for 3,541 rows;
FLUXOBJID is missing for 1,235. Across the raw splits, 3 BESTOBJIDs repeat (6 rows),
whereas 396 FLUXOBJIDs repeat (827 rows). These are audit counts, not removal counts.

[SDSS describes the two associations](https://www.sdss4.org/dr17/algorithms/match/):
BESTOBJID uses the nearest primary photometric object within 2 arcsec; FLUXOBJID
identifies the dominant contributor to fibre flux. Blending can affect these
associations. Neither agreement nor disagreement between them should be converted
into an automatic exclusion without reviewing the intended identity rule.

## Before retraining

The candidate-selection change restores exactly the 57 rows removed by the old
proximity rule. Of these, 22 satisfy the volume magnitude cut before spectral
quality checks (19 train, 2 validation, 1 test). Final sample counts require fresh
spectral preparation. The existing VAC_ID policy is unchanged.

1. Review the exact-ID audit and decide how repeated catalogue associations should
   affect sample membership and split independence.
2. Prepare into a new directory, preserving the existing split assignments.
3. Recompute the redshift-condition mean and standard deviation from the new
   training split; the existing constants describe the previous sample.
4. Retrain the volume-limited encoder and three flows, then regenerate dependent
   embeddings, probes and counterfactual results. Retain the old outputs as a baseline.

## Consolidated code

`training/train.py` and `inference/embed.py` now contain the shared runners;
`train_retrained.py` and `embed_retrained.py` retain their existing command defaults.
`models/flow_components.py` holds identical network building blocks. The original
and volume-model loss implementations remain separate because their noise sampling
and conditional-prior behavior differ. Existing checkpoint parameter names remain
compatible. Consolidation does not itself change sample selection or model losses.
