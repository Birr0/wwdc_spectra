# Counterfactual spectra and Dn4000

This directory contains the manuscript counterfactual analysis alongside the
other analyses in `results/`. Figure and table commands are in the
[top-level README](../../README.md#regenerate-manuscript-figures-and-tables).

| File | Purpose |
| --- | --- |
| `pipeline.py` | Prepare catalogue-matched inputs and generate nominal reconstructed/counterfactual Dn4000 measurements |
| `manga_dn4000.py` | Measure Dn4000 using MaNGA DAP |
| `radius_catalogue.py` | Retrieve and match SDSS radius uncertainties |
| `aperture.py` | Load CALIFA calibration and select fixed separate correction neighbours |
| `propagate_noise.py` | Propagate spectral noise and apply aperture corrections |
| `summarise_mc_seeds.py` | Population summaries, bootstrap intervals and manuscript plots |
| `export_tables.py` | Export generated LaTeX table bodies |
| `plot_random_counterfactuals.py` | Generate the five example counterfactual spectra |
| `observed_dn4000_check.py` | Compare observed and reconstructed Dn4000 |

Copy `config.example.json` to `config.json` and populate the input and
output paths.

Run `python -m results.counterfactuals.pipeline --help`. New inference proceeds through
`pipeline --stage prepare`, `pipeline --stage infer`, `propagate_noise` for seeds
42–44, `summarise_mc_seeds`, then `export_tables`, all with the same config.
