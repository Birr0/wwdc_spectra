"""Compare observed-input, reconstructed and saved counterfactual Dn4000.

Run as a module from the repository root with PYTHONPATH=src. No inference,
new sample selection, aperture correction or stellar-population fitting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from spender.data.sdss import SDSS

from results.counterfactuals import manga_dn4000
from results.counterfactuals.pipeline import load_inference_results
from wwdc_spectra.data.sdss_retraining import RetrainingSpectra
from wwdc_spectra.file_utils import file_sha256


def measure_observed(rows, dataset):
    """Measure input spectra on their native rest-frame wavelength grids.

    Parameters
    ----------
    rows : pandas.DataFrame
        Selected galaxies, with sid, Z and cache_row matched to dataset.rows.
    dataset : RetrainingSpectra
        Existing volume-limited test spectra and inverse-variance weights.

    Returns
    -------
    pandas.DataFrame
        Observed indices and band-quality audit in input row order. The primary
        observed_dn4000 is NaN if either band overlaps an invalid pixel, lacks
        wavelength coverage, or has a nonpositive mean flux. observed_dn4000_error is the propagated one-sigma pixel-noise error.
        No masked-pixel interpolation or inverse-variance weighting of band means is applied.
    """
    wave_observed = SDSS._wave_obs.numpy().astype(float)
    records = []
    for number, row in enumerate(rows.itertuples()):
        flux = np.asarray(dataset.x[row.cache_row], dtype=float)
        weight = np.asarray(dataset.w[row.cache_row], dtype=float)
        wave = wave_observed / (1 + row.Z)
        valid = np.isfinite(flux) & np.isfinite(weight) & (weight > 0)
        sigma = np.zeros_like(weight)
        sigma[valid] = 1 / np.sqrt(weight[valid])
        index, index_error, coverage = manga_dn4000.dn4000(
            np.ma.array(flux, mask=~valid),
            wave,
            log=True,
            err=np.ma.array(sigma, mask=~valid),
            return_coverage=True,
        )
        complete = not (coverage["blue_incomplete"] or coverage["red_incomplete"])
        measured = float(index) if complete else np.nan
        measured_error = float(index_error) if complete else np.nan
        records.append(
            dict(
                sid=int(row.sid),
                observed_dn4000=measured,
                observed_dn4000_error=measured_error,
                complete_bands=bool(complete),
                valid_observed=bool(np.isfinite(measured)),
                blue_incomplete=bool(coverage["blue_incomplete"]),
                red_incomplete=bool(coverage["red_incomplete"]),
            )
        )
        if (number + 1) % 400 == 0:
            print(f"Measured {number + 1}/{len(rows)} observed spectra", flush=True)
    return pd.DataFrame(records)


def distribution(values):
    """Return finite-value counts and index quantiles."""
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError("No finite indices for comparison")
    quantiles = np.quantile(
        finite, [0, 0.01, 0.16, 0.5, 0.84, 0.99, 1]
    )  # get quantiles
    return dict(
        n=len(finite),
        **dict(
            zip(
                ("minimum", "p01", "p16", "median", "p84", "p99", "maximum"),
                quantiles,
                strict=True,
            )
        ),
    )


def main():
    """Validate identities, measure observed inputs and save review outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config["output_directory"])
    output = args.output or root / "observed_dn4000_check"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    rows = pd.read_parquet(root / "galaxies.parquet")
    saved = load_inference_results(root / "changes.npz")
    np.testing.assert_array_equal(rows.sid, saved["ids"])
    np.testing.assert_array_equal(rows.Z, saved["actual_z"])
    dataset = RetrainingSpectra(config["sample_directory"], "volume", "test")
    if not rows.sid.is_unique or not dataset.rows.sid.is_unique:
        raise ValueError("Spectrum IDs must be unique")
    aligned = dataset.rows.set_index("sid").loc[rows.sid]
    np.testing.assert_array_equal(rows.cache_row, aligned.cache_row)
    np.testing.assert_array_equal(rows.Z, aligned.Z)
    observed = measure_observed(rows, dataset)
    observed["Z"] = rows.Z.to_numpy()
    observed["reconstruction_dn4000"] = saved["reconstruction_dn4000"]
    observed["reconstruction_minus_observed"] = (
        observed.reconstruction_dn4000 - observed.observed_dn4000
    )
    keep = observed.valid_observed.to_numpy()
    if not keep.any():
        raise ValueError("No spectra have valid observed indices")
    reference = saved["reconstruction_dn4000"]
    quantity = list(saved["quantities"]).index("fibre")
    targets = reference[:, None, None] + saved["changes"][:, :, quantity, :]
    if not np.isfinite(reference).all() or not np.isfinite(targets).all():
        raise ValueError("Saved generated indices must be finite")
    summaries = [
        dict(quantity="observed", **distribution(observed.observed_dn4000[keep])),
        dict(quantity="reconstruction", **distribution(reference[keep])),
    ]
    for offset_index, offset in enumerate(saved["offsets"]):
        for seed_index, seed in enumerate(saved["seeds"]):
            summaries.append(
                dict(
                    quantity="counterfactual",
                    offset=float(offset),
                    seed=int(seed),
                    **distribution(targets[keep, offset_index, seed_index]),
                )
            )
    errors = observed.reconstruction_minus_observed[keep].to_numpy()
    sigma = observed.observed_dn4000_error[keep].to_numpy()
    if not (np.isfinite(sigma).all() and (sigma > 0).all()):
        raise ValueError("Expected positive finite observed Dn4000 uncertainties")
    metrics = dict(
        median_observed_dn4000_error=float(np.median(sigma)),
        n_parent=len(rows),
        n_observed_valid=int(keep.sum()),
        n_incomplete_bands=int((~observed.complete_bands).sum()),
        n_invalid_index_with_complete_bands=int(
            (observed.complete_bands & ~observed.valid_observed).sum()
        ),
        median_bias=float(np.median(errors)),
        rmse=float(np.sqrt(np.mean(errors**2))),
        median_absolute_error=float(np.median(abs(errors))),
        observed_minimum=float(observed.observed_dn4000[keep].min()),
        observed_maximum=float(observed.observed_dn4000[keep].max()),
        counterfactual_minimum=float(targets[keep].min()),
        counterfactual_maximum=float(targets[keep].max()),
    )
    output.mkdir(parents=True, exist_ok=False)
    observed.to_csv(output / "per_galaxy.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "distributions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    inputs = [
        args.config,
        root / "galaxies.parquet",
        root / "changes.npz",
        Path(config["sample_directory"]) / "samples.parquet",
        Path(config["sample_directory"]) / "audit.json",
        Path(manga_dn4000.__file__),
        Path(__file__),
    ]
    protocol = dict(
        config=config,
        source_hashes={str(path.resolve()): file_sha256(path) for path in inputs},
        observed="Independent pixel errors propagated by MaNGA DAP from 1/sqrt(inverse variance), converted to F_nu with flux. Original prepared normalised F_lambda model inputs; existing inverse-variance masks; native log wavelength grid divided by 1+observed z; log=True. Reject MaNGA DAP blue_incomplete or red_incomplete flags, requiring complete unmasked coverage of both bands. Normalisation cancels in the index.",
        reconstruction="Saved unperturbed native linear decoder-grid Dn4000, measured using the same manga_dn4000 function with log=False. No new inference.",
        comparison="Exact spectrum ID, cache-row and redshift alignment. Reported metrics and distribution summaries use only galaxies with valid observed indices. Exclusions apply only to this comparison, not the main counterfactual analysis.",
        limitations="No emission subtraction or aperture correction. Reconstruction errors include observed measurement noise and differences in spectral sampling/resolution; RMSE is not intrinsic model error. Reconstructions share the noisy observed input. Observed distributions are at actual redshift, not a target-redshift control population. No physical outlier threshold or evolution inference.",
        metrics=metrics,
    )
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Saved outputs: {output}")


if __name__ == "__main__":
    main()
