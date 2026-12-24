"""Generate counterfactual spectra directly for five random test galaxies."""

from pathlib import Path
import sys
import argparse
import json
import hashlib
import numpy as np
import torch
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import scienceplots  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
NOTE = ROOT / "papers/wwdc_spectra/reviewer/additional_note_aas"
sys.path.insert(0, str(ROOT))
from results.counterfactuals.pipeline import load_flow, load_spender  # noqa: E402 - repository path set above
from wwdc_spectra.data.sdss_retraining import RetrainingSpectra  # noqa: E402 - repository path set above
from spender.data.sdss import SDSS  # noqa: E402 - repository path set above

OUT = NOTE / "random_counterfactuals"
RNG_SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
        help="Configuration used by the reviewed Dn4000 pipeline.",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    sample_directory = Path(config["sample_directory"])
    seeds = config["flow_seeds"]
    sources = [
        args.config,
        Path(__file__),
        Path(__file__).with_name("pipeline.py"),
        sample_directory / "samples.parquet",
        Path(config["encoder_checkpoint"]),
        Path(config["architecture_checkpoint"]),
    ]
    for seed in seeds:
        sources.extend(
            [
                Path(config["flow_checkpoint_template"].format(seed=seed)),
                Path(config["flow_training_config_template"].format(seed=seed)),
            ]
        )

    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    ds = RetrainingSpectra(sample_directory, "volume", "test")
    # The reviewed loader selects these rows from samples.parquet.
    test_sample = ds.rows
    assert test_sample.sid.is_unique
    ids = np.random.default_rng(RNG_SEED).choice(
        np.sort(test_sample.sid.to_numpy()), 5, replace=False
    )  # get five random galaxies
    selected = test_sample.set_index("sid").loc[ids].reset_index()
    selected.insert(0, "example", np.arange(1, 6))
    selected.to_csv(OUT / "selection.csv", index=False)
    targets = np.array([0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.15])
    rows = ds.rows.set_index("sid").loc[ids]
    np.testing.assert_allclose(rows.Z, selected.Z, rtol=0, atol=1e-10)
    flux = np.array(ds.x[rows.cache_row.to_numpy()], dtype="float32")
    weights = np.array(ds.w[rows.cache_row.to_numpy()])
    observed_wave = SDSS._wave_obs.numpy()[None, :] / (1 + rows.Z.to_numpy()[:, None])
    valid = np.isfinite(flux) & np.isfinite(weights) & (weights > 0)
    observed = np.where(valid, flux, np.nan)
    enc, _ = load_spender(config)
    native = enc.model.decoder.wave_rest.cpu().numpy()
    spectra = []
    with torch.inference_mode():
        codes = enc.encode(torch.from_numpy(flux))["z"]
        reconstruction = enc.decoder(codes).cpu().numpy()
        for seed in seeds:
            transport = load_flow(config, seed)
            # Reverse the observed-redshift flow once for each selected galaxy.
            base_codes = transport(codes, rows.Z.to_numpy(), reverse=True)
            target_spectra = []
            for target_redshift in targets:
                # Keep the base representation fixed while changing redshift.
                target_codes = transport(base_codes, np.full(len(ids), target_redshift))
                target_spectra.append(enc.decoder(target_codes).cpu().numpy())
            spectra.append(np.stack(target_spectra))
    spectra = np.stack(spectra)
    assert np.isfinite(spectra).all() and np.isfinite(reconstruction).all()
    np.savez_compressed(
        OUT / "spectra.npz",
        ids=ids,
        true_z=rows.Z.to_numpy(),
        targets=targets,
        seeds=seeds,
        wave=native,
        observed_wave=observed_wave,
        observed=observed,
        reconstruction=reconstruction,
        counterfactuals=spectra,
    )
    with (
        plt.style.context(["science", "no-latex"]),
        plt.rc_context(
            {
                "font.size": 10,
                "axes.titlesize": 10,
                "axes.labelsize": 10,
                "axes.edgecolor": "black",
                "axes.labelcolor": "black",
                "text.color": "black",
                "xtick.color": "black",
                "ytick.color": "black",
                "figure.facecolor": "white",
                "axes.facecolor": "white",
                "pdf.fonttype": 42,
            }
        ),
    ):
        fig, axes = plt.subplots(
            5,
            2,
            figsize=(10, 11.7),
            sharex=True,
            layout="constrained",
            gridspec_kw={"width_ratios": [1.5, 1]},
        )
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            "redshift", plt.cm.viridis(np.linspace(0, 0.9, 256))
        )  # redshift colour map
        mapping = mpl.cm.ScalarMappable(
            norm=mpl.colors.Normalize(targets.min(), targets.max()), cmap=cmap
        )  # normalise z map
        # Axis 0 contains the three flow seeds; retain target, galaxy and wavelength.
        mean_spectra = np.mean(spectra, axis=0)
        seed_std = np.std(spectra, axis=0, ddof=1)  # sample std
        for i in range(5):
            left, right = axes[i]
            left.plot(observed_wave[i], observed[i], color=".65", lw=0.5)
            for k, z in enumerate(targets):
                color = mapping.to_rgba(z)
                low = mean_spectra[k, i] - seed_std[k, i]
                high = mean_spectra[k, i] + seed_std[k, i]
                left.fill_between(native, low, high, color=color, alpha=0.12, lw=0)
                left.plot(native, mean_spectra[k, i], color=color, lw=0.65)
                right.fill_between(
                    native,
                    low - reconstruction[i],
                    high - reconstruction[i],
                    color=color,
                    alpha=0.12,
                    lw=0,
                )
                right.plot(
                    native,
                    mean_spectra[k, i] - reconstruction[i],
                    color=color,
                    lw=0.65,
                )
            left.plot(native, reconstruction[i], color="black", ls="--", lw=0.8)
            left.set(
                title=f"Example {i + 1}: $z={rows.Z.iloc[i]:.5f}$",
                ylabel="Normalised flux",
            )
            right.set(title="", ylabel="Flux difference from reconstruction")
            right.axhline(0, color=".5", lw=0.6, ls=":")
            for ax in axes[i]:
                ax.set_xlim(3650, 7950)
        for ax in axes[-1]:
            ax.set_xlabel(r"Rest-frame wavelength [$\AA$]")
        cb = fig.colorbar(
            mapping,
            ax=axes.ravel().tolist(),
            location="right",
            fraction=0.023,
            pad=0.02,
            shrink=0.85,
            ticks=targets,
        )
        cb.set_label(r"Counterfactual redshift $z^\prime$")
        fig.legend(
            handles=[
                Line2D([], [], color=".65", label="Observed"),
                Line2D([], [], color="black", ls="--", label="True-$z$ reconstruction"),
                Patch(facecolor=".7", alpha=0.4, label="Mean ± 1 seed SD (3 seeds)"),
            ],
            loc="outside lower center",
            ncol=3,
            frameon=False,
            fontsize=9,
        )
        for ext in ["pdf", "png"]:
            fig.savefig(NOTE / f"figures/random_counterfactual_spectra.{ext}", dpi=200)
        plt.close(fig)
    audit = dict(
        random_seed=RNG_SEED,
        population_size=len(test_sample),
        sampling="Uniform without replacement from sorted IDs of the volume-limited test rows in samples.parquet; no morphology, activity, aperture-eligibility or response selection",
        ids=[int(x) for x in ids],
        flow_seeds=seeds,
        targets=targets.tolist(),
        generation="Direct inference using pipeline.load_spender and pipeline.load_flow; reverse at observed redshift, then forward at each assigned target redshift",
        integration_steps=config["integration_steps"],
        solver="midpoint",
        wavelength_grid="Native rest-frame decoder grid; no interpolation",
        curves="Pointwise mean across three flow seeds; shading plus/minus one sample standard deviation (ddof=1), not confidence intervals",
        normalisation="Prepared Spender inputs and direct decoder outputs; no additional per-spectrum rescaling; observed invalid pixels masked",
        sources={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)
        },
    )
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(selected[["example", "sid", "Z"]].to_string(index=False))


if __name__ == "__main__":
    main()
