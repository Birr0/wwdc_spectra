"""Summarise population Dn4000 changes for each flow model,
estimate uncertainty in the Dn4000 changes by bootstrapping galaxies, and compare models."""

import argparse
import json
import tempfile
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401 - registers matplotlib styles
import numpy as np
import pandas as pd
from scipy.stats import monte_carlo_test

from .pipeline import prepare


def save_corrected_mean_bootstrap_tests(source):
    """Save per-seed p-values and pointwise intervals from the paired bootstrap.

    Parameters
    ----------
    source : pathlib.Path
        Summary directory containing population_statistics.csv, bootstrap.npz
        and selection/galaxies.parquet.

    Returns
    -------
    None
        Writes nominal_unadjusted_tests.csv. Each two-sided test compares a
        corrected population mean with zero, without multiple-test adjustment.
        Intervals use the 95th percentile of absolute centred bootstrap means.

    Notes
    -----
    SciPy's monte_carlo_test resamples centred galaxy changes. Using the
    absolute mean with alternative='greater' gives our two-sided test of
    the signed mean, rather than SciPy's default doubled-smaller-tail rule.
    Resetting the generator to 42 for every comparison preserves the galaxy
    pairing across offsets and flows. Resampled means are checked against
    the saved bootstrap. This remains an approximate centred-bootstrap test.
    """
    frame = pd.read_csv(source / "population_statistics.csv")
    selected_ids = pd.read_parquet(source / "selection/galaxies.parquet").sid.to_numpy()
    saved = np.load(source / "bootstrap.npz")
    np.testing.assert_array_equal(saved["ids"], selected_ids)  # check ids match
    boot = saved["nominal_means"]
    assert boot.ndim == 3 and boot.shape[1:] == (4, 3) and len(boot) >= 2
    tests = []
    for j, seed in enumerate(saved["seeds"]):
        run = source.parent / f"noise_propagation_seed{seed}_draws128"
        with np.load(run / "results.npz") as measurements:
            positions = pd.Index(measurements["ids"]).get_indexer(selected_ids)
            if (positions < 0).any():
                raise ValueError("Missing galaxies in saved flow results")
            np.testing.assert_array_equal(measurements["offsets"], saved["offsets"])
            corrected_changes = measurements["corrected_propagated"][positions]
        for k, delta in enumerate(saved["offsets"]):
            # loop over each redshift offset
            row = frame[frame.seed.eq(seed) & frame.offset.eq(delta)].iloc[0]
            mean = row.nominal_corrected_mean
            fluctuation = (
                boot[:, k, j] - mean
            )  # measures how population means vary when galaxies are resampled using bootstrap
            galaxy_changes = corrected_changes[:, k]
            np.testing.assert_allclose(galaxy_changes.mean(), mean, rtol=0, atol=1e-14)
            centred_changes = (
                galaxy_changes - galaxy_changes.mean()
            )  # each galaxy's corrected change minus population mean
            # this produces the zero-mean sample used for the null-hypothesis test
            rng = np.random.default_rng(42)
            processed = 0

            def sample_under_zero_mean(size):
                """
                Helper function for SciPy to generate the resampled data under
                the zero-mean null hypothesis (i.e., center the data).
                """
                nonlocal processed  # use processed above
                indices = rng.integers(
                    len(galaxy_changes), size=size
                )  # draw random galaxies with replacement
                stop = processed + size[0]
                np.testing.assert_allclose(
                    galaxy_changes[indices].mean(axis=-1),
                    boot[processed:stop, k, j],
                    rtol=0,
                    atol=1e-14,
                )  # check the newly generated galaxy selections reproduce the previous bootstreap means
                processed = stop  # update counters
                return centred_changes[indices]

            def absolute_mean(sample, axis):
                return np.abs(np.mean(sample, axis=axis))

            result = monte_carlo_test(
                galaxy_changes,
                sample_under_zero_mean,
                absolute_mean,
                vectorized=True,
                n_resamples=len(boot),
                batch=50,
                alternative="greater",
            )
            assert processed == len(boot)
            pvalue = float(result.pvalue)
            # Recover the count from SciPy's (count + 1)/(resamples + 1).
            exceedances = int(round(pvalue * (len(boot) + 1) - 1))
            pointwise_95_half_width = np.quantile(abs(fluctuation), 0.95)
            tests.append(
                dict(
                    seed=int(seed),
                    offset=float(delta),
                    mean=mean,
                    unadjusted_p=pvalue,
                    bootstrap_resamples=len(boot),
                    exceedances=exceedances,
                    pointwise_95_low=mean - pointwise_95_half_width,
                    pointwise_95_high=mean + pointwise_95_half_width,
                )
            )
    tests = pd.DataFrame(tests)
    tests.to_csv(source / "nominal_unadjusted_tests.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=100000)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    args = parser.parse_args()
    n_resamples = args.resamples
    if n_resamples < 2:
        raise ValueError("At least two bootstrap resamples are required")
    here = Path(__file__).resolve().parent
    figures = (
        here.parents[1] / "papers/wwdc_spectra/reviewer/additional_note_aas/figures"
    )
    figures.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    root = Path(config["output_directory"])
    out = root / "mc_three_seed_summary"
    out.mkdir(exist_ok=True)
    # Rebuild eligibility from catalogues; preserve original inference inputs.
    selection = out / "selection"
    selection.mkdir(exist_ok=True)
    # Validate regenerated inputs before replacing the saved summary selection.
    with tempfile.TemporaryDirectory() as temporary:
        prepared = Path(temporary)
        prepare(config, prepared)
        selected = pd.read_parquet(prepared / "galaxies.parquet")
        correction_input_rows = (
            pd.read_parquet(root / "galaxies.parquet")
            .set_index("sid")
            .loc[selected.sid]
        )
        for column in [
            "colour",
            "magnitude",
            "radius_kpc",
            "log_radius",
            "sigma_colour",
            "sigma_magnitude",
            "sigma_log_radius",
        ]:
            if not np.array_equal(
                selected[column].to_numpy(), correction_input_rows[column].to_numpy()
            ):
                raise ValueError(
                    f"Aperture input {column} changed: recompute corrected nominal values and noise draws before summarising cached MC results"
                )
        for name in ["galaxies.parquet", "selection.json"]:
            shutil.copy2(prepared / name, selection / name)
    selected_ids = selected.sid.to_numpy()
    (selection / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    seeds = [42, 43, 44]
    noise_summaries = []
    values = []
    audits = []
    sigs = []
    controls = []
    for seed in seeds:
        seed_directory = root / f"noise_propagation_seed{seed}_draws128"
        assert (seed_directory / "completed.json").exists()
        sig = json.loads((seed_directory / "run_signature.json").read_text())
        sigs.append(sig)
        nominal_results = np.load(seed_directory / "results.npz")
        draw_results = np.load(seed_directory / "aperture_noise_propagation/draws.npz")
        if seed == 42:
            cache_ids = nominal_results["ids"]
            offsets = nominal_results["offsets"]
        np.testing.assert_array_equal(cache_ids, nominal_results["ids"])
        np.testing.assert_array_equal(offsets, nominal_results["offsets"])
        np.testing.assert_array_equal(cache_ids, draw_results["ids"])
        np.testing.assert_array_equal(cache_ids, selected_ids)
        ids = selected_ids
        np.testing.assert_array_equal(ids, nominal_results["ids"])
        np.testing.assert_array_equal(ids, draw_results["ids"])
        np.testing.assert_array_equal(offsets, draw_results["offsets"])
        assert draw_results["corrected"].shape == (len(ids), 129, 4)
        avg = draw_results["corrected"][:, 1:].mean(
            axis=1
        )  # average a galaxy's corrected change over noise draws
        values.append(avg)
        controls.append(
            (nominal_results["fibre"], nominal_results["corrected_propagated"])
        )
        seed_noise_summary = pd.read_csv(
            seed_directory / "aperture_noise_propagation/summary.csv"
        )  # previous stats produced by propagate_noise.py
        np.testing.assert_array_equal(seed_noise_summary["offset"], offsets)
        if not (
            seed_noise_summary["n"].eq(len(ids)).all()
            and seed_noise_summary["draws"].eq(128).all()
        ):
            raise ValueError(
                f"Noise summary sample size or draw count differs for seed {seed}"
            )
        seed_noise_summary.insert(0, "seed", seed)
        noise_summaries.append(seed_noise_summary)
        for k, delta in enumerate(offsets):
            # check the saved summaries match what we expect
            jump = (
                draw_results["corrected"][:, 0, k]
                - nominal_results["corrected_propagated"][:, k]
            )
            raw = draw_results["fibre"][:, 0, k] - nominal_results["fibre"][:, k]
            for i in np.flatnonzero(abs(jump) > 1e-4):
                audits.append(
                    dict(
                        seed=seed,
                        offset=delta,
                        sid=int(ids[i]),
                        corrected_control_difference=jump[i],
                        fibre_control_difference=raw[i],
                    )
                )
    for sig in sigs:
        assert (
            sig["random_seed"]
            == 42  # note the noise seed is different from the flow model seed
            and sig["draws"] == 128
            and sig["n"] == len(cache_ids)
        )
        assert sig["offsets"] == sigs[0]["offsets"]
    v = np.stack(values, axis=-1)  # galaxies, redshift offsets, seeds
    assert np.isfinite(v).all()
    nominal_corrected_changes = np.stack([c[1] for c in controls], axis=-1)
    nom_boots = np.empty((n_resamples, 4, 3))  # create space for bootstrap samples
    mean = v.mean(axis=0)
    rng = np.random.default_rng(42)
    boots = np.empty((n_resamples, 4, 3))
    for start in range(0, len(boots), 50):
        # bootstrap the galaxy sample. 50 bootstrap samples are computed at a time.
        end = min(start + 50, len(boots))
        ix = rng.integers(
            len(ids), size=(end - start, len(ids))
        )  # select as many galaxy's as the original sample with replacement
        boots[start:end] = v[ix].mean(
            axis=1
        )  # compute mean for batched bootstrap samples of noise-averaged corrected changes
        nom_boots[start:end] = nominal_corrected_changes[ix].mean(
            axis=1
        )  # unperturbed changes mean
    se = boots.std(
        axis=0, ddof=1
    )  # std across all bootstrap means (for a seed and offset)
    # Each offset/seed gets its own interval, with no multiple-test adjustment.
    pointwise_95_half_width = np.quantile(abs(boots - mean), 0.95, axis=0)
    records = []
    plot_records = []
    for s, seed in enumerate(seeds):
        fibre, nominal = controls[s]  # get uncorrected and corrected changes
        for k, delta in enumerate(offsets):
            # go over the offsets
            records.append(
                dict(
                    seed=seed,
                    offset=delta,
                    n=len(ids),
                    mean_fibre=fibre[
                        :, k
                    ].mean(),  # uncorrected mean change for offset k across galaxies
                    nominal_corrected_mean=nominal[
                        :, k
                    ].mean(),  # corrected change for offset k across galaxies
                    noise_averaged_corrected_mean=mean[
                        k, s
                    ],  # get the noise mean calculated earlier
                    nominal_mean_change_reduction=1
                    - abs(nominal[:, k].mean())
                    / abs(
                        fibre[:, k].mean()
                    ),  # Fractional reduction in the magnitude of the unperturbed population
                    # i.e., mean change: 1 - |corrected mean| / |uncorrected mean|.
                    noise_averaged_mean_change_reduction=1
                    - abs(mean[k, s])
                    / abs(
                        fibre[:, k].mean()
                    ),  # Average fractional reduction over the mean 128 noise realisations per galaxy
                    bootstrap_se=se[
                        k, s
                    ],  # bootstrap standard error of noise-averaged population mean
                    pointwise_95_low=mean[k, s] - pointwise_95_half_width[k, s],
                    pointwise_95_high=mean[k, s] + pointwise_95_half_width[k, s],
                )
            )
            for label, x in [
                ("Fibre", fibre[:, k]),
                ("Fixed-neighbour corrected", nominal[:, k]),
            ]:
                plot_records.append(
                    dict(
                        seed=seed,
                        offset=delta,
                        quantity=label,
                        median=np.median(x),
                        p25=np.quantile(x, 0.25),
                        p75=np.quantile(x, 0.75),
                    )
                )  # create record for the IQR plot
    zero_records = []
    # get the zero-redshift counterfactual changes
    for seed in seeds:
        z = np.load(
            root
            / f"noise_propagation_seed{seed}_draws128/zero_offset_aperture_noise/draws.npz"
        )
        np.testing.assert_array_equal(z["ids"], cache_ids)
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["offsets"], [0.0])
        for label, key in [
            ("Fibre", "fibre"),
            ("Fixed-neighbour corrected", "corrected"),
        ]:
            x = z[key][:, 0, 0]
            plot_records.append(
                dict(
                    seed=seed,
                    offset=0.0,
                    quantity=label,
                    median=np.median(x),
                    p25=np.quantile(x, 0.25),
                    p75=np.quantile(x, 0.75),
                )
            )
        zero_records.append(
            dict(
                seed=seed,
                offset=0.0,
                nominal_corrected_mean=z["corrected"][:, 0, 0].mean(),
                noise_averaged_corrected_mean=z["corrected"][:, 1:, 0].mean(),
                nominal_fibre_mean=z["fibre"][:, 0, 0].mean(),
                max_absolute_corrected_draw=np.max(abs(z["corrected"])),
            )
        )
    zero_stats = pd.DataFrame(zero_records)
    zero_stats.to_csv(out / "zero_offset_controls.csv", index=False)
    stats = pd.DataFrame(records)
    stats.to_csv(out / "population_statistics.csv", index=False)
    stats.groupby("offset").nominal_corrected_mean.agg(
        ["mean", "std", "min", "max"]
    ).to_csv(out / "nominal_seed_spread.csv")
    pd.concat(noise_summaries, ignore_index=True).to_csv(
        out / "individual_uncertainties.csv", index=False
    )
    pd.DataFrame(
        audits,
        columns=[
            "seed",
            "offset",
            "sid",
            "corrected_control_difference",
            "fibre_control_difference",
        ],
    ).to_csv(out / "numerical_control_differences.csv", index=False)
    spread = pd.DataFrame(
        dict(
            offset=offsets,
            mean_across_seeds=mean.mean(axis=1),
            seed_sd=mean.std(axis=1, ddof=1),
            seed_min=mean.min(axis=1),
            seed_max=mean.max(axis=1),
        )
    )
    spread.to_csv(out / "seed_spread.csv", index=False)
    pd.DataFrame(plot_records).to_csv(out / "median_iqr.csv", index=False)
    np.savez_compressed(
        out / "bootstrap.npz",
        means=boots,
        nominal_means=nom_boots,
        ids=ids,
        seeds=seeds,
        offsets=offsets,
    )
    save_corrected_mean_bootstrap_tests(out)
    protocol = dict(
        manuscript_statistics="nominal_unadjusted_tests.csv contains separate two-sided p-values against zero and pointwise 95% intervals from the same paired bootstrap; no multiple-comparison adjustment.",
        selection=dict(
            basta_match_required=False,
            cache_galaxies=len(cache_ids),
            analysed_galaxies=len(ids),
            excluded_cached_ids=[],
            requires_exact_galaxy_match=True,
            selection_directory=str(selection),
        ),
        estimand="Mean across galaxies of each galaxy's noise-averaged aperture-corrected paired change. Average over 128 paired MC draws first, then bootstrap galaxies.",
        nominal_statistics="Bootstrap original unperturbed corrected responses. Their pointwise intervals and unadjusted p-values are saved in nominal_unadjusted_tests.csv. Noise-averaged statistics have a different estimand and are a sensitivity check.",
        bootstrap=f"{n_resamples} galaxy resamples; same galaxy indices at every offset and seed. Separate pointwise 95% intervals using the 95th percentile of absolute centred bootstrap means. No simultaneous intervals or adjusted p-values.",
        limitations="Conditional on three fixed trained flows, a shared seed42 encoder, calibration and fixed separate neighbour matches with complete correction coverage at all requested redshifts. No neighbour-selection or calibration systematics are propagated. MC averaging is a noise-sensitivity summary, not an unbiased physical estimator or repeated addition of measurement noise to a bootstrap. Finite MC estimation uncertainty is not separately added. Seed SD is descriptive, based on only three flows. No pooled-seed significance claim.",
        figures="dn4000_four_offset_distributions: nominal measured responses with fixed separate calibration neighbours, points=population medians, bars=IQR. dn4000_mc_nominal_means: nominal corrected means with pointwise intervals from nominal_unadjusted_tests.csv; zero controls have no interval.",
        zero_offset="Measured saved inference round trip; reference and target use the same fixed d1/d2 neighbours at the same redshift, so the correction cancels apart from rounding. Shown as median/IQR in distribution figure and hollow diamond without CI in mean figure. A numerical control, excluded from significance tests and mean-change reduction statistics.",
        numerical_audit="Differences between unperturbed chunk measurements and separately saved nominal measurements exceeding 1e-4 are recorded in numerical_control_differences.csv. Neighbours remain fixed; these numerical discrepancies do not represent neighbour switches or noise draws, and no galaxies are removed by this audit.",
        noise_draw_pairing="All signatures use random seed42 and 128 draws with matching galaxy IDs and offsets.",
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    colors = ["#0072B2", "#D55E00", "#009E73"]
    with plt.style.context(["science", "no-latex"]):
        # IQR plot
        fig, axes = plt.subplots(
            2, 1, figsize=(7, 6), sharex=True, sharey=True, layout="constrained"
        )
        pr = pd.DataFrame(plot_records)
        for ax, label in zip(axes, ["Fibre", "Fixed-neighbour corrected"]):
            for j, seed in enumerate(seeds):
                t = pr[(pr.seed == seed) & (pr.quantity == label)].sort_values("offset")
                ax.errorbar(
                    t.offset
                    + (j - 1) * 0.0015,  # horizontal plotting offset for the seeds
                    t["median"],
                    yerr=[t["median"] - t.p25, t.p75 - t["median"]],
                    fmt="o",
                    capsize=3,
                    color=colors[j],
                    label=f"Seed {seed}",
                )
            ax.axhline(0, color=".4", lw=0.8)
            ax.set_title(
                "Zibetti aperture correction"
                if label == "Fixed-neighbour corrected"
                else label
            )
            ax.set_ylabel(r"$\Delta D_n4000$")
        axes[0].legend(
            ncol=3, frameon=True, edgecolor="black", facecolor="white", framealpha=1
        )
        axes[-1].set_xticks(np.sort(np.r_[offsets, 0.0]))
        axes[-1].set_xlabel(r"$\delta=z^\prime-z_i$", fontsize=14)
        for ext in ["pdf", "png"]:
            fig.savefig(figures / f"dn4000_four_offset_distributions.{ext}", dpi=180)
        plt.close(fig)

        # Manuscript plot: nominal means and their own pointwise intervals.
        nominal_plot_results = pd.read_csv(out / "nominal_unadjusted_tests.csv")
        zero_controls = zero_stats.set_index("seed")
        fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
        for j, (seed, colour) in enumerate(zip(seeds, colors)):
            seed_results = nominal_plot_results[
                nominal_plot_results.seed.eq(seed)
            ].sort_values("offset")
            nominal_means = seed_results["mean"].to_numpy()
            ax.errorbar(
                seed_results.offset + (j - 1) * 0.0008,
                nominal_means,
                yerr=np.stack(
                    [
                        nominal_means - seed_results.pointwise_95_low,
                        seed_results.pointwise_95_high - nominal_means,
                    ]
                ),
                fmt="o",
                color=colour,
                capsize=3,
                label=f"Seed {seed}",
            )
            ax.plot(
                (j - 1) * 0.0008,
                zero_controls.loc[seed, "nominal_corrected_mean"],
                marker="D",
                markerfacecolor="none",
                color=colour,
            )
        ax.axhline(0, color=".4", linewidth=0.8)
        ax.set(
            xticks=np.sort(np.r_[offsets, 0.0]),
            xlabel=r"$\delta=z^\prime-z_i$",
            ylabel=r"Mean aperture-corrected $\Delta D_n4000$",
        )
        ax.xaxis.label.set_fontsize(14)
        ax.legend(
            frameon=True,
            edgecolor="black",
            facecolor="white",
            framealpha=1,
            ncol=3,
        )
        fig.savefig(figures / "dn4000_mc_nominal_means.pdf")
        fig.savefig(figures / "dn4000_mc_nominal_means.png", dpi=160)
        plt.close(fig)
    print(stats.to_string(index=False))
    print(spread.to_string(index=False))
    print("Numerical control differences:", audits)


if __name__ == "__main__":
    main()
