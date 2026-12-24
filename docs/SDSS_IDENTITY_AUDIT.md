# SDSS identity audit and sample correction

The previous volume-limited preparation treated spectra within 3 arcsec as the
same galaxy. That exclusion has been removed: proximity alone does not establish
identity. Existing prepared samples, checkpoints and published outputs have not
been overwritten. They still describe the previous selection.

## Completed identity audit

The reporting-only script and its tests have been archived with the local audit
results; neither is required by sample preparation or training. Their original
source remains available in Git commit `5ad59e2` at
`src/wwdc_spectra/data/audit_sdss_identities.py` and
`tests/test_audit_sdss_identities.py`.

The audit matched exact spectrum IDs, retained every input row and split, and
recorded BESTOBJID and FLUXOBJID separately. Outputs include
`spectrum_object_ids.parquet`, repeated-ID CSVs and `summary.json`, with source
and output SHA256 hashes. Identifiers were parsed without floating-point
conversion. No exclusions were applied.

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

## Verified sample change

Removing the proximity rule restores exactly 57 candidates. Of these, 22 satisfy
the volume magnitude cut before spectral quality checks. Fresh preparation retains
21 additional galaxies: 19 training, 1 validation and 1 test. All previously
retained spectra and their metadata are unchanged. Final counts are 101,096
training, 12,804 validation and 12,626 test galaxies.

The existing VAC_ID policy is unchanged; no new BESTOBJID or FLUXOBJID exclusion
was introduced. Redshift scaling was recomputed from the revised training split.
The revised sample is being used for a separate retraining run; existing published
outputs remain the baseline until the new models and dependent results are checked.

## Consolidated code

`training/train.py` and `inference/embed.py` now contain the shared runners;
`train_retrained.py` and `embed_retrained.py` retain their existing command defaults.
`models/flow_components.py` holds identical network building blocks. The original
and volume-model loss implementations remain separate because their noise sampling
and conditional-prior behavior differ. Existing checkpoint parameter names remain
compatible. Consolidation does not itself change sample selection or model losses.
