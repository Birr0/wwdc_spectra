"""
This pipeline script produces the information needed from counterfactual Dn4000 measurement without any applied aperture correction.

Subsequent steps:
  - propagate_noise.py: estimate Dn4000 uncertainties from perturbed input
    spectra, correct nominal measurements, and propagate saved noise draws
    through the aperture correction.
  - summarise_mc_seeds.py: combine the flow-seed results, calculate
    population statistics, bootstrap intervals and p-values, and generate
    the manuscript distribution and nominal-mean plots.
  - export_tables.py: write the manuscript LaTeX tables from saved summaries.
"""

import argparse
import math
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from astropy.io import fits
from flow_matching.solver import ODESolver

from .manga_dn4000 import dn4000
from .radius_catalogue import attach_radius_errors
from results.counterfactuals.aperture import (
    COSMOLOGY,
    H0,
)
from wwdc_spectra.data.sdss_retraining import (
    RetrainingSpectra,
    load_redshift_standardisation,
)
from wwdc_spectra.models.spender_retraining import RetrainedSpender
from wwdc_spectra.models.retraining_modules import VelocityField
from wwdc_spectra.models.flow_components import WrappedModel


def redshift_scaling(config, seed):
    """Read the redshift standardisation parameters saved during flow training.

    Parameters
    ----------
    config : dict
        Analysis configuration containing ``flow_training_config_template``,
        a path template to the saved training YAML file. The ``{seed}``
        placeholder is replaced with the requested flow seed.
    seed : int
        Initialisation seed identifying the trained flow.

    Returns
    -------
    mean : float
        Redshift mean recorded in the flow's training configuration.
    std : float
        Positive redshift standard deviation recorded in that configuration.

    Raises
    ------
    FileNotFoundError
        If the saved training configuration does not exist.
    KeyError
        If a required configuration field is missing.
    ValueError
        If the saved transform is not a supported standardisation, either
        parameter is non-finite, or the standard deviation is non-positive.

    Notes
    -----
    New training configurations reference the sample audit's saved statistics;
    historical configurations contain explicit mean/std values.
    This function reads parameters; it does not fit a scaler or transform
    redshifts. Callers apply ``(z - mean) / std`` to the flow condition,
    preserving the preprocessing used during training. No statistics are
    estimated from the counterfactual analysis sample.
    """
    path = Path(config["flow_training_config_template"].format(seed=seed))
    saved = OmegaConf.load(path)
    transform = OmegaConf.select(saved, "data.y_catalog.variables.Z.processing_fn")
    target = str(transform.get("_target_", "")) if transform is not None else ""
    if target.endswith(".load_redshift_standardisation"):
        scaler = load_redshift_standardisation(transform["sample_dir"])
        mean, std = scaler.keywords["mean"], scaler.keywords["std"]
    elif target.endswith(".standardise"):
        # Historical models must retain the numerical scaler saved with them.
        mean, std = float(transform["mean"]), float(transform["std"])
    else:
        raise ValueError(f"Expected a saved redshift standardisation in {path}")
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid redshift scaling in {path}")
    return mean, std


def read_columns(path, columns):
    """Read selected catalogue columns from the first FITS table extension.
    Used for reading the SDSS DR8 catalogues.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a FITS catalogue whose table is in extension 1 (i.e., hdus[1]).
    columns : sequence of str
        Names of the columns to read.

    Returns
    -------
    pd.DataFrame
        Requested columns with native byte order for pandas compatibility.
        No catalogue matching, selection cuts or unit conversions are applied.

    Notes
    -----
    This pipeline uses the helper to read:

    - SDSS DR8 catalogue parts 1 and 2 (``SDSSspecgalsDR8_1.fit.gz`` and
      ``SDSSspecgalsDR8_2.fit.gz``): spectrum ID, r-band angular half-light
      radius, photometric object ID and catalogue stellar mass. Mass is
      loaded but is not a cut. Radius errors are read separately by objID.
    """
    with fits.open(path, memmap=True) as hdus:
        return pd.DataFrame(
            {
                name: np.array(hdus[1].data[name]).astype(
                    hdus[1].data[name].dtype.newbyteorder("=")
                )
                for name in columns
            }
        )


def prepare(config, out):
    """Select test galaxies and save their catalogue values.

    Parameters
    ----------
    config : dict
        See ./config.json
    out : pathlib.Path
        Existing output directory. Writes ``galaxies.parquet`` (selected rows,
        sorted by spectrum ID) and ``selection.json`` (counts after the cuts),
        replacing these files if they already exist.

    Returns
    -------
    None
        Saves the selected table and counts, and prints the counts.

    Raises
    ------
    FileNotFoundError
        If an input file is missing or no photometry Parquet files are found.
    pandas.errors.MergeError
        If a catalogue merge violates its one-to-one validation.
    ValueError
        If the final spectrum IDs are not unique or fewer than two rows remain.

    Notes
    -----
    Retains galaxies for which every requested redshift displacement stays
    within the counterfactual range. Matches DR8 by spectrum ID and photometry
    by VAC_ID. Duplicate photometry VAC_ID entries retain their first occurrence.

    Computes g-r colour, absolute r-band magnitude at H0, physical
    half-light radius at the observed redshift, and its base-10 logarithm.
    Photometric uncertainties come from the supplied inverse variances; the
    colour and magnitude uncertainties have no imposed floors.
    Radius errors come from supplementary DR8 petroR50Err_r measurements
    joined by the exact photometric objID saved in the original extract.
    Their propagated logarithmic uncertainties
    remain fixed across counterfactuals; distance uncertainty is not included.
    Requires finite derived correction inputs and positive angular radius.
    """
    sample_dir = Path(config["sample_directory"])  # saved spectra filepath
    dataset = RetrainingSpectra(
        sample_dir, "volume", "test"
    )  # load the volume limited samples from the test set.
    rows = dataset.rows.copy()
    counts = {"volume_test": len(rows)}
    offsets = np.asarray(config["offsets"])  # redshift counterfactual deltas
    low, high = config["counterfactual_redshift_range"]  # max and min redshifts
    # check whether all four assigned counterfactual redshifts remain within the specified redshift range.
    eligible = np.logical_and.reduce(
        [(rows.Z + delta).between(low, high) for delta in offsets]
    )
    rows = rows.loc[eligible].copy()  # save the eligible galaxies
    counts["all_offsets_inside_range"] = len(rows)

    # DR8 catalogue supplies the angular half-light radius (R50) and catalogue coverage.
    dr8 = pd.concat(
        [
            read_columns(p, ["specObjID", "objID", "petroR50_r", "lgm_tot_p50"])
            for p in config["dr8_catalogues"]
        ],
        ignore_index=True,
    )
    rows = rows.merge(
        dr8, left_on="sid", right_on="specObjID", validate="one_to_one"
    )  # merge dr8 with the spectra metadata provided in sample_dir
    counts["dr8_match"] = len(rows)

    columns = [
        "VAC_ID",
        "ABSMAG_g",
        "ABSMAG_r",
        "ABSMAG_IVAR_g",
        "ABSMAG_IVAR_r",
    ]  # columns for the photometry catalog
    paths = sorted(
        Path(config["photometry_directory"]).glob("*.parquet")
    )  # get the paths to the NYU VACG catalog
    if not paths:
        raise FileNotFoundError("No photometry parquet files")
    photo = pd.concat(
        [pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True
    ).drop_duplicates("VAC_ID")  # read the NYU_VAC catalogue files
    photo = photo.rename(
        columns={name: "photo_" + name for name in columns[1:]}
    )  # add photo_ prefix
    rows = rows.merge(
        photo, on="VAC_ID", validate="one_to_one"
    )  # merge with the catalogue
    counts["photometry_match"] = len(rows)
    rows = attach_radius_errors(rows, config["radius_error_catalogue"])
    valid_radius_error = np.isfinite(rows.sigma_log_radius) & (
        rows.sigma_log_radius > 0
    )
    rows.loc[
        ~valid_radius_error, ["sid", "objID", "petroR50_r", "petroR50Err_r"]
    ].to_csv(out / "excluded_radius_errors.csv", index=False)
    counts["invalid_radius_error"] = int((~valid_radius_error).sum())
    rows = rows.loc[valid_radius_error].copy()
    counts["valid_radius_error"] = len(rows)
    rows["colour"] = rows.photo_ABSMAG_g - rows.photo_ABSMAG_r
    rows["magnitude"] = rows.photo_ABSMAG_r + 5 * np.log10(
        H0 / 100
    )  # magnitude conversion: http://kcorrect.org
    rows["radius_kpc"] = (
        rows.petroR50_r * COSMOLOGY.kpc_proper_per_arcmin(rows.Z.to_numpy()).value / 60
    )  # compute radius in kpc fron petroR50_r
    rows["log_radius"] = np.log10(rows.radius_kpc)
    rows["sigma_colour"] = np.sqrt(
        1 / rows.photo_ABSMAG_IVAR_g + 1 / rows.photo_ABSMAG_IVAR_r
    )
    rows["sigma_magnitude"] = 1 / np.sqrt(rows.photo_ABSMAG_IVAR_r)
    keep = np.isfinite(
        rows[["colour", "magnitude", "log_radius", "sigma_colour", "sigma_magnitude"]]
    ).all(axis=1)  # check all inputs are finite
    keep &= rows.petroR50_r > 0
    rows = rows.loc[keep].sort_values("sid").reset_index(drop=True)
    counts["valid_correction_inputs"] = len(rows)
    if not rows.sid.is_unique or len(rows) < 2:
        raise ValueError("Invalid galaxy selection")
    rows.to_parquet(out / "galaxies.parquet", index=False)
    (out / "selection.json").write_text(json.dumps(counts, indent=2) + "\n")
    print("Selection:", counts, flush=True)


def load_inference_results(path):
    """Read saved inference arrays, accepting the historical index-field name.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a ``changes.npz`` inference file.

    Returns
    -------
    dict
        Saved arrays. ``reconstruction_dn4000`` contains one measured index
        per galaxy, not decoded spectra. Historical files used the ambiguous
        name ``reconstruction``; that key is renamed in memory only.
    """
    with np.load(path) as saved:
        results = {key: saved[key] for key in saved.files}
    if "reconstruction_dn4000" not in results:
        results["reconstruction_dn4000"] = results.pop("reconstruction")
    return results


def load_spender(config, device="cpu"):
    """Load the reviewed Spender model and its Dn4000 measurement function.

    Parameters
    ----------
    config : dict
        Configuration containing encoder and architecture checkpoints and
        the sample directory used for the volume-trained model.
    device : str or torch.device, optional
        Device for inference; defaults to CPU.

    Returns
    -------
    model : RetrainedSpender
        Volume-trained encoder and decoder in evaluation mode (seed 42).
    measure : callable
        Decode latent vectors and measure Dn4000 on the native wavelength
        grid. Call inside ``torch.inference_mode()``.
    """
    model = (
        RetrainedSpender(
            config["encoder_checkpoint"],
            config["architecture_checkpoint"],
            Path(config["sample_directory"]) / "samples.parquet",
            "volume",
            42,
        )
        .to(device)
        .eval()
    )  # load the volume-trained Spender base model
    wave = (
        model.model.decoder.wave_rest.cpu().numpy()
    )  # wavelegnths defined by the spender decoder

    def measure(code):
        recon_spectra = (
            model.decoder(code).cpu().numpy()
        )  # create the reconstructed spectrum
        return dn4000(recon_spectra, wave, log=False)  # return the Dn4000 measurement

    return model, measure


def load_flow(config, seed, device="cpu"):
    """Load a reviewed conditional flow and return its transport function.

    Parameters
    ----------
    config : dict
        Checkpoint and training-YAML path templates and integration steps.
    seed : int
        Trained flow seed to load.
    device : str or torch.device, optional
        Device for inference; defaults to CPU.

    Returns
    -------
    transport : callable
        ``transport(code, redshift, reverse=False)`` standardises redshift
        using the saved training statistics and integrates with the midpoint
        solver. Reverse transport runs from time 1 to 0; forward transport
        runs from 0 to 1. Call inside ``torch.inference_mode()``.

    Notes
    -----
    Uses the same velocity architecture, strict ``vf.`` checkpoint loading,
    guidance scale of 1, and configured step count as the reviewed inference.
    """
    z_mean, z_std = redshift_scaling(
        config, seed
    )  # get redshift standard scaling params
    checkpoint = config["flow_checkpoint_template"].format(seed=seed)  # loca
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)[
        "state_dict"
    ]  # load checkpoint
    field = VelocityField(10, 1024, 1, 3, use_conditional_prior=False)
    field.load_state_dict(
        {key[3:]: value for key, value in state.items() if key.startswith("vf.")},
        strict=True,
    )  # extract the model dictionary
    solver = ODESolver(
        velocity_model=WrappedModel(field.to(device).eval())
    )  # get the numerical ode solver

    def transport(code, redshift, reverse=False):
        condition = torch.tensor(
            (redshift - z_mean) / z_std, dtype=torch.float32, device=device
        ).reshape(-1, 1)  # standardise redshift condition
        return solver.sample(
            x_init=code,
            y=condition,
            cfg_scale=1.0,
            step_size=1 / config["integration_steps"],
            method="midpoint",
            time_grid=torch.tensor(
                [1.0, 0.0] if reverse else [0.0, 1.0], device=device
            ),
        )

    return transport


def infer(config, out, limit=None):
    """Generate counterfactuals and save Dn4000 changes relative to the reconstructed spectrum.

    Parameters
    ----------
    config : dict
        Run configuration file (see config.json)
    out : pathlib.Path
        Existing output directory containing  ``galaxies.parquet`` from
        ``prepare()``
    limit : int or None, optional
        If supplied, use only the first ``limit`` selected rows for a trial
        run and prefix output filenames with ``smoke_``.

    Returns
    -------
    None
        Writes ``changes.npz`` and ``zero_displacement.csv``

    Raises
    ------
    ValueError
        If model metadata or saved redshift scaling is incompatible, or any
        counterfactual Dn4000 change is non-finite.
    RuntimeError
        If the saved velocity-network parameters do not match its architecture.
    """
    torch.set_num_threads(config["threads"])  # set CPU threads
    torch.set_float32_matmul_precision("highest")
    rows = pd.read_parquet(
        out / "galaxies.parquet"
    )  # read the spectra of the galaxies saved by prepare(...)
    if limit is not None:
        rows = rows.iloc[:limit].copy()
    dataset = RetrainingSpectra(
        config["sample_directory"], "volume", "test"
    )  # create data class for the volume-limited test galaxies
    model, measure = load_spender(config)
    seeds = config["flow_seeds"]
    offsets = np.asarray(config["offsets"])  # load the redshift offsets
    n = len(rows)
    batch_size = config["batch_size"]

    codes = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            part = rows.iloc[start : start + batch_size]
            flux = torch.from_numpy(
                np.array(dataset.x[part.cache_row.to_numpy()], dtype=np.float32)
            )
            codes.append(
                model.encode(flux)["z"].cpu()
            )  # z here is the latent vector from spender
        codes = torch.cat(codes)
        reconstruction_dn4000 = np.concatenate(
            [
                measure(codes[start : start + batch_size])
                for start in range(0, n, batch_size)
            ]
        )  # add computed Dn4000 for the reconstructions using the representations to a single array
    changes = np.empty((n, len(offsets), 1, len(seeds)))  # create array for results
    zero_errors = []  # round trip measures of Dn4000 in the flow saved here.
    tick = time.monotonic()
    for s, seed in enumerate(seeds):
        transport = load_flow(config, seed)

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                part = rows.iloc[start:stop]
                z = part.Z.to_numpy()  # get redshifts
                base = transport(
                    codes[start:stop], z, reverse=True
                )  # solve for conditional representations
                returned = measure(
                    transport(base, z)
                )  # measure Dn4000 for the 'round-trip' flow
                zero_errors.extend(
                    [
                        dict(seed=seed, sid=int(sid), error=float(err))
                        for sid, err in zip(
                            part.sid,
                            returned - reconstruction_dn4000[start:stop],
                            strict=True,
                        )
                    ]
                )
                for k, delta in enumerate(offsets):
                    # generate the counterfactuals
                    target = z + delta  # target counterfactual redshift
                    fibre = measure(
                        transport(base, target)
                    )  # measure counterfactual Dn4000
                    changes[start:stop, k, 0, s] = (
                        fibre - reconstruction_dn4000[start:stop]
                    )  # get counterfactual change in Dn4000 from recon
                print(
                    f"Seed {seed}: {stop}/{n}, elapsed {time.monotonic() - tick:.1f}s",
                    flush=True,
                )
    if not np.isfinite(changes).all():
        raise ValueError(
            "Non-finite measurements; inspect before defining population summaries"
        )
    prefix = "smoke_" if limit is not None else ""  # add smoke if not full sample
    np.savez_compressed(
        out / f"{prefix}changes.npz",
        ids=rows.sid.to_numpy(),
        actual_z=rows.Z.to_numpy(),
        offsets=offsets,
        seeds=seeds,
        changes=changes,
        reconstruction_dn4000=reconstruction_dn4000,
        encoder_codes=codes.numpy(),
        quantities=np.array(["fibre"]),
    )
    pd.DataFrame(zero_errors).to_csv(
        out / f"{prefix}zero_displacement.csv", index=False
    )  # save round trip check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config.json",
        help="Run configuration; defaults to config.json beside this script",
    )
    parser.add_argument("--stage", choices=["prepare", "infer", "all"], default="all")
    parser.add_argument(
        "--limit",
        type=int,
        help="Small inference check; writes smoke_ files, never the full plot",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    out = Path(config["output_directory"])
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ["prepare", "all"]:
        if (out / "changes.npz").exists():
            raise FileExistsError(
                "Existing inference cache: use a new output_directory for a new preparation"
            )
        prepare(config, out)
    if args.stage in ["infer", "all"]:
        infer(config, out, args.limit)
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
