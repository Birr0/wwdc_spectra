"""Generate spectral-noise draws and aperture-correct Dn4000 measurements.

Separate d1/d2 neighbours are selected once at observed redshift. Only d1
uses the reference Dn4000 MC width; d2 uses magnitude and radius errors.
Their identities remain fixed across targets and noise draws, including
zero-displacement controls. Plotting and population bootstrap are separate.
"""

from results.counterfactuals.pipeline import load_inference_results
from .pipeline import load_spender, load_flow
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from wwdc_spectra.data.sdss_retraining import RetrainingSpectra
from .aperture import load_calibration, correct_dn4000, select_neighbours


def atomic_npz(path, **data):
    """Save named arrays to a compressed NPZ file via a temporary file.

    Parameters
    ----------
    path : pathlib.Path
        Destination file
    **data : array-like
        Named arrays to save; each keyword becomes a key in the NPZ file.

    Returns
    -------
    None
        Writes the arrays to disk.
    """
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **data)
    temporary.replace(path)


def widths(a):
    q = np.quantile(a[:, 1:], [0.16, 0.84], axis=1)
    return (q[1] - q[0]) / 2


def finish(out, rows, saved, positions, cfg, seed, offsets, chunk_size):
    """Assemble Dn4000 draws, select fixed neighbours and correct nominal responses.

    Select d1 using unperturbed reconstructed Dn4000, its MC sigma68 and colour;
    select d2 independently using magnitude and log radius with their errors.
    Save both identities for reuse across target redshifts and noise draws.
    Candidates must have their respective term finite at all requested offsets.
    Target MC widths are reported but do not enter neighbour selection.

    Parameters
    ----------
    out : pathlib.Path
        Existing directory containing ``chunk_XXXXXX.npz`` files. Writes
        ``results.npz``, ``summary.csv`` and ``uncertainties.csv``, replacing
        existing outputs with those names.
    rows : pandas.DataFrame
        Galaxy rows in chunk order, including ``sid``, observed redshift
        ``Z`` and the global properties and errors needed by
        ``correct_dn4000()``.
    saved : dict
        Unperturbed inference arrays returned by ``load_inference_results()``.
        Quantity 0 is the uncorrected counterfactual-minus-reconstruction Dn4000 change.
    positions : array-like of int, shape (n_galaxies,)
        Indices into the galaxy axis of ``saved``, aligned with ``rows``.
    cfg : dict
        Configuration containing the CALIFA lookup path ``calibration_fits``.
    seed : int
        Flow seed to select from ``saved['seeds']``; chunks must belong to
        this same flow.
    offsets : array-like of shape (n_targets,)
        Redshift displacements in the order of the chunks' target axis,
        including the zero-displacement control.
    chunk_size : int
        Number of galaxies per saved chunk, except possibly the final chunk.

    Returns
    -------
    None
        Saves nominal fibre/corrected responses, uncertainties,
        population summaries.

    Raises
    ------
    AssertionError
        If chunk IDs differ from the expected rows or any MC width fails
        the positive-width check.
    FileNotFoundError
        If a required chunk or calibration file is missing.
    """
    refs = []
    targets = []
    for start in range(0, len(rows), chunk_size):
        with np.load(out / f"chunk_{start:06d}.npz") as a:
            np.testing.assert_array_equal(
                a["ids"], rows.sid.iloc[start : start + chunk_size]
            )
            refs.append(a["reconstruction"])
            targets.append(a["counterfactual"])
    refs = np.concatenate(refs)
    targets = np.concatenate(targets)
    sigma_ref = widths(refs)
    sigma_cf = widths(targets)
    assert (sigma_ref > 0).all() and (sigma_cf > 0).all()
    s = list(saved["seeds"]).index(seed)
    nonzero = saved["offsets"]
    ref = saved["reconstruction_dn4000"][positions]  # unperturbed Dn4000
    fibre = saved["changes"][
        positions, :, 0, s
    ]  # uncorrected counterfactual - reconstruction changes
    cal = load_calibration(cfg["calibration_fits"])
    z = rows.Z.to_numpy()
    rg = rows.copy()
    rg["sigma_dn4000"] = sigma_ref
    neighbours = select_neighbours(rg, z, ref, cal, offsets=offsets)
    corrected_reconstruction_dn4000 = correct_dn4000(
        rg, z, ref, cal, neighbours=neighbours
    )
    corrected_dn4000_change = np.empty_like(fibre)
    records = []
    uncertainties = []
    for k, delta in enumerate(nonzero):
        j = list(offsets).index(delta)
        target = (
            ref + fibre[:, k]
        )  # add recon Dn4000 to recover the Dn4000 which has been corrected
        corrected_dn4000_change[:, k] = (
            correct_dn4000(rows, z + delta, target, cal, neighbours=neighbours)
            - corrected_reconstruction_dn4000
        )
        for name, values in [
            ("Fibre", fibre[:, k]),
            ("Fixed-neighbour correction", corrected_dn4000_change[:, k]),
        ]:
            lo, median, hi = np.quantile(values, [0.25, 0.5, 0.75])
            records.append(
                dict(
                    quantity=name,
                    offset=delta,
                    seed=seed,
                    n=len(rows),
                    mean=values.mean(),
                    median=median,
                    p25=lo,
                    p75=hi,
                    attenuation=1 - abs(values.mean()) / abs(fibre[:, k].mean()),
                )
            )
        for i, sid in enumerate(rows.sid):
            draws = targets[i, 1:, j]
            half = len(draws) // 2
            uncertainties.append(
                dict(
                    sid=int(sid),
                    offset=delta,
                    sigma_reconstruction=sigma_ref[i],
                    sigma_counterfactual=sigma_cf[i, j],
                    sd=draws.std(ddof=1),
                    sd_first_half=draws[:half].std(ddof=1),
                    sd_second_half=draws[half:].std(ddof=1),
                    paired_sigma=float(
                        np.diff(
                            np.quantile(targets[i, 1:, j] - refs[i, 1:], [0.16, 0.84])
                        )[0]
                        / 2
                    ),
                )
            )
    d = pd.DataFrame(records)
    d.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(uncertainties).to_csv(out / "uncertainties.csv", index=False)
    atomic_npz(
        out / "results.npz",
        ids=rows.sid.to_numpy(),
        neighbours=neighbours,
        correction_method="fixed_separate_neighbours_v1",
        offsets=nonzero,
        fibre=fibre,
        corrected_propagated=corrected_dn4000_change,
        sigma_reference=sigma_ref,
        sigma_targets=sigma_cf,
        all_offsets=offsets,
    )
    print(d.to_string(index=False), flush=True)


def correct_saved_draws(cfg, source, seed, draws, zero_only=False):
    """Propagate the saved Dn4000 measured from the spectral-noise draws
    through the aperture correction.

    Parameters
    ----------
    cfg : dict
        Configuration with the output directory and calibration FITS path.
    source : pathlib.Path
        Run directory containing results.npz and the saved MC chunks.
    seed : int
        Flow seed identifying the saved run.
    draws : int
        Number of noisy realisations (default = 128), excluding the unperturbed, original input.
    zero_only : bool, optional
        Process the zero-displacement control instead of the nonzero offsets.

    Returns
    -------
    None
        Writes draws.npz, summary.csv and protocol.json beneath source, in
        aperture_noise_propagation or zero_offset_aperture_noise.

    Notes
    -----
    finish() selects d1 using the unperturbed observed-redshift reconstructed
    Dn4000 and its MC sigma68, together with colour and its uncertainty.
    It selects d2 separately using magnitude and log radius with their errors.
    Both identities remain fixed across assigned redshifts and noise draws.
    This propagates spectral noise conditional on those matches.
    """
    root = Path(cfg["output_directory"])  # results dir for reconstructions
    signature = json.loads(
        (source / "run_signature.json").read_text()
    )  # config for how seed's noise draws where generated
    assert signature["seed"] == seed and signature["draws"] == draws
    out = source / (
        "zero_offset_aperture_noise" if zero_only else "aperture_noise_propagation"
    )  # different folders for zero-offset and counterfactuals
    out.mkdir(exist_ok=True)
    saved = np.load(
        source / "results.npz"
    )  # load the Dn4000 and selected neighbour correction indicies
    if "neighbours" not in saved:
        raise ValueError(
            "Saved results have no fixed neighbour indices. Run finish() first."
        )
    rows = (
        pd.read_parquet(root / "galaxies.parquet")
        .set_index("sid")
        .loc[saved["ids"]]
        .reset_index()
    )  # get galaxy sample metadata
    cal = load_calibration(cfg["calibration_fits"])  # load CALIFA corrections
    offsets = np.array([0.0]) if zero_only else saved["offsets"]
    all_offsets = saved["all_offsets"]
    chunks = sorted(source.glob("chunk_*.npz"))  # sort reconstructions
    corrected, fibre, ids = [], [], []
    start = 0
    for number, path in enumerate(chunks):
        a = np.load(path)
        n, nd = a["reconstruction"].shape
        assert (
            nd == draws + 1
        )  # check the chunk contains 1 unperturbed reconstruction + 128 noised reconstructions
        g = rows.iloc[start : start + n].reset_index(
            drop=True
        )  # select corresponding galaxy metadata
        np.testing.assert_array_equal(g.sid, a["ids"])  # check ids match
        repeated = g.iloc[np.repeat(np.arange(n), nd)].reset_index(
            drop=True
        )  # repeat metadata to align with loaded reconstructions
        z = repeated.Z.to_numpy()
        neighbours = np.repeat(
            saved["neighbours"][start : start + n], nd, axis=0
        )  # repeat the correction indicies
        ref = correct_dn4000(
            repeated, z, a["reconstruction"].ravel(), cal, neighbours=neighbours
        ).reshape(n, nd)  # correct all seeds for the recon and noise realisations
        changes = np.empty(
            (n, nd, len(offsets))
        )  # allocate arrays for the counterfactual changes
        raw = np.empty_like(changes)
        for k, delta in enumerate(offsets):  # loop over counterfactual shifts
            j = int(
                np.flatnonzero(np.isclose(all_offsets, delta))[0]
            )  # find the position of the shift
            target = a[
                "counterfactual"
            ][
                :, :, j
            ]  # get saved all counterfactuals for each galaxy and their noise draws for a given redshift offset
            cf = correct_dn4000(
                repeated, z + delta, target.ravel(), cal, neighbours=neighbours
            ).reshape(n, nd)  # correct for fibre across all targets
            changes[:, :, k] = (
                cf - ref
            )  # compute change in corrected Dn4000s between the original z and the counterfactual z
            raw[:, :, k] = (
                target - a["reconstruction"]
            )  # compute uncorrected Dn4000 differences
        corrected.append(changes)
        fibre.append(raw)
        ids.extend(a["ids"])
        start += n
        if number % 20 == 0:
            print(f"Processed {start}/{len(rows)} galaxies", flush=True)
    corrected = np.concatenate(corrected)
    fibre = np.concatenate(fibre)
    np.testing.assert_array_equal(ids, saved["ids"])
    assert np.isfinite(corrected).all()
    corrected_changes_mc = corrected[:, 1:]  # exclude unperturbed spectrum from stats
    fibre_changes_mc = fibre[:, 1:]  # exclude unperturbed spectrum from stats
    corrected_change_sigma68 = (
        np.diff(np.quantile(corrected_changes_mc, [0.16, 0.84], axis=1), axis=0)[0] / 2
    )  # get uncertainty in the change of Dn4000 across noise realisations
    fibre_change_sigma68 = (
        np.diff(np.quantile(fibre_changes_mc, [0.16, 0.84], axis=1), axis=0)[0] / 2
    )
    population_mean_changes_mc = corrected_changes_mc.mean(
        axis=0
    )  # population mean change across noise realisations
    nominal_population_mean_change = (
        corrected[:, 0].mean(axis=0)
        if zero_only
        else saved["corrected_propagated"].mean(axis=0)
    )  # unperturbed mean across population
    rec = []
    for k, delta in enumerate(offsets):  # analyse each redshift offset
        lo, hi = np.quantile(
            population_mean_changes_mc[:, k], [0.025, 0.975]
        )  # 95th percentile range
        rec.append(  # summarise each offset
            dict(
                offset=delta,
                n=len(rows),
                draws=corrected_changes_mc.shape[1],
                nominal_corrected_mean=nominal_population_mean_change[k],
                gpu_control_mean=corrected[:, 0, k].mean(),
                median_individual_fibre_sigma68=np.median(fibre_change_sigma68[:, k]),
                median_individual_corrected_sigma68=np.median(
                    corrected_change_sigma68[:, k]
                ),
                corrected_sigma68_p16=np.quantile(corrected_change_sigma68[:, k], 0.16),
                corrected_sigma68_p84=np.quantile(corrected_change_sigma68[:, k], 0.84),
                noise_averaged_population_mean=population_mean_changes_mc[:, k].mean(),
                noise_shift_from_nominal=population_mean_changes_mc[:, k].mean()
                - nominal_population_mean_change[k],
                population_noise_sd=population_mean_changes_mc[:, k].std(ddof=1),
                population_noise_95_low=lo,
                population_noise_95_high=hi,
                control_max_difference=(
                    np.nan
                    if zero_only
                    else np.max(
                        abs(corrected[:, 0, k] - saved["corrected_propagated"][:, k])
                    )
                ),
            )
        )
    table = pd.DataFrame(rec)
    table.to_csv(out / "summary.csv", index=False)
    np.savez_compressed(
        out / "draws.npz",
        ids=ids,
        offsets=offsets,
        neighbours=saved["neighbours"],
        correction_method="fixed_separate_neighbours_v1",
        corrected=corrected,
        fibre=fibre,
        individual_sigma68=corrected_change_sigma68,
        population_means=population_mean_changes_mc,
    )
    protocol = dict(
        method=correct_saved_draws.__doc__,
        galaxies=len(rows),
        draws=corrected_changes_mc.shape[1],
        flow_seed=seed,
        zero_only=zero_only,
        nominal_reference=(
            "Counterfactual minus direct reconstruction, both unperturbed. "
            "Nonzero-offset nominal means come from results.npz; zero-offset "
            "means use the unperturbed saved round trip minus reconstruction."
        ),
        neighbour_selection=(
            "Separate matches at observed redshift: d1 uses unperturbed "
            "reconstructed Dn4000 and reference MC sigma68 plus colour/error; "
            "d2 uses magnitude and log radius with their errors. "
            "Candidates must have their respective correction finite at all requested "
            "redshifts. Target Dn4000 and target MC widths never enter selection."
        ),
        scope=(
            "Measures how spectral noise affects corrected Dn4000 changes for this sample and flow. "
            "Separate d1/d2 neighbours are fixed across redshifts and noise draws. "
            "Population ranges span the 2.5th–97.5th percentiles "
            "of the MC population means. They exclude galaxy-sampling, neighbour-selection, model and calibration uncertainty."
        ),
        source_hash=hashlib.sha256((source / "results.npz").read_bytes()).hexdigest(),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(table.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--flow-seed", type=int, default=42)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument(
        "--chunk-size", type=int, default=16, help="Galaxies per saved chunk"
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument(
        "--limit",
        type=int,
        help="Separate small smoke run; never writes full-run outputs",
    )
    p.add_argument(
        "--assemble-only",
        action="store_true",
        help="Assemble completed chunks and save results without model inference",
    )
    p.add_argument(
        "--correct-draws-only",
        action="store_true",
        help="Correct existing MC draws, including zero displacement, without model inference",
    )
    args = p.parse_args()
    if (
        args.draws < 8
        or args.chunk_size < 1
        or args.batch_size < 1
        or (args.limit is not None and args.limit < 1)
    ):  # check args are valid
        p.error("Use >=8 draws and positive sizes/limit")
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["output_directory"])
    out = root / f"noise_propagation_seed{args.flow_seed}_draws{args.draws}"
    if args.limit is not None:
        out = out.with_name(out.name + f"_smoke{args.limit}_{args.device}")

    if args.correct_draws_only:
        if args.assemble_only:
            p.error("Choose either --correct-draws-only or --assemble-only")
        for zero_only in (False, True):
            correct_saved_draws(cfg, out, args.flow_seed, args.draws, zero_only)
        return
    rows = pd.read_parquet(root / "galaxies.parquet")
    saved = load_inference_results(
        root / "changes.npz"
    )  # unperturbed reconstruction and counterfactual Dn4000 values for
    # check ids and redshifts match
    np.testing.assert_array_equal(rows.sid, saved["ids"])
    np.testing.assert_array_equal(rows.Z, saved["actual_z"])
    if args.limit is not None:
        rows = rows.iloc[: args.limit].copy()
    positions = np.arange(len(rows))
    offsets = np.sort(
        np.r_[saved["offsets"], 0.0]
    )  # join 0.0 to counterfactual offsets

    checkpoint = cfg["flow_checkpoint_template"].format(seed=args.flow_seed)
    if args.flow_seed not in saved["seeds"]:
        p.error("Flow seed absent from saved reference")
    source_paths = [  # for resuming runs
        Path(__file__),
        Path(__file__).with_name("aperture.py"),
        Path(__file__).with_name("manga_dn4000.py"),
        args.config,
        Path(__file__).with_name("pipeline.py"),
        Path(cfg["flow_training_config_template"].format(seed=args.flow_seed)),
        root / "galaxies.parquet",
        root / "changes.npz",
        Path(checkpoint),
        Path(cfg["encoder_checkpoint"]),
        Path(cfg["architecture_checkpoint"]),
        Path(cfg["sample_directory"]) / "samples.parquet",
        Path(cfg["calibration_fits"]),
    ]
    signature = dict(  # config saving for repro
        draws=args.draws,
        seed=args.flow_seed,
        random_seed=args.random_seed,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        device=args.device,
        limit=args.limit,
        n=len(rows),
        offsets=offsets.tolist(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        hashes={
            str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
    )
    if args.assemble_only:  # only compute Dn4000 correction (and MC uncertainties)
        if json.loads((out / "run_signature.json").read_text()) != signature:
            raise ValueError("Saved run settings or source files differ")
        finish(
            out, rows, saved, positions, cfg, args.flow_seed, offsets, args.chunk_size
        )
        for zero_only in (False, True):
            correct_saved_draws(cfg, out, args.flow_seed, args.draws, zero_only)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable here. Run this command in your GPU-enabled terminal. No CPU fallback or full run started."
        )
    out.mkdir(exist_ok=True)
    if (out / "run_signature.json").exists():
        if json.loads((out / "run_signature.json").read_text()) != signature:
            raise ValueError(
                "Resume settings/source mismatch; use original inputs or a separate output directory"
            )
    else:
        (out / "run_signature.json").write_text(json.dumps(signature, indent=2) + "\n")
    torch.set_num_threads(cfg["threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    ds = RetrainingSpectra(cfg["sample_directory"], "volume", "test")
    model, measure = load_spender(cfg, device)
    transport = load_flow(cfg, args.flow_seed, device)

    tick = time.monotonic()
    s = list(saved["seeds"]).index(args.flow_seed)
    repeats = args.draws + 1  # noise draws + original reconstruction
    for start in range(0, len(rows), args.chunk_size):
        part = rows.iloc[start : start + args.chunk_size]
        path = out / f"chunk_{start:06d}.npz"
        if path.exists():
            with np.load(path) as cached:
                np.testing.assert_array_equal(cached["ids"], part.sid)
                assert cached["reconstruction"].shape == (len(part), repeats)
                assert cached["counterfactual"].shape == (
                    len(part),
                    repeats,
                    len(offsets),
                )
                assert (
                    np.isfinite(cached["reconstruction"]).all()
                    and np.isfinite(cached["counterfactual"]).all()
                )
            print(
                f"Resume: {start + len(part)}/{len(rows)} galaxies already saved",
                flush=True,
            )
            continue
        inputs = []
        for row in part.itertuples():
            # Object-specific seed: invariant to interruption and chunk boundaries.
            rng = np.random.default_rng(
                np.random.SeedSequence([args.random_seed, int(row.sid)])
            )  # reproducible noise seed sequence
            flux = np.array(ds.x[row.cache_row], dtype=np.float32)
            w = np.array(ds.w[row.cache_row], dtype=float)  # inv var
            valid = (w > 0) & np.isfinite(w) & np.isfinite(flux)
            sigma = np.zeros_like(w)
            sigma[valid] = 1 / np.sqrt(w[valid])
            draws = np.repeat(flux[None], repeats, axis=0)
            draws[1:] += (rng.standard_normal((args.draws, len(flux))) * sigma).astype(
                np.float32
            )  # create random noise scaled by the error
            assert np.array_equal(
                draws[:, ~valid],
                np.broadcast_to(flux[~valid], (repeats, (~valid).sum())),
            )  # check invalid pixels remain the same
            inputs.append(draws)
        inputs = np.concatenate(inputs)
        z = np.repeat(part.Z.to_numpy(), repeats)
        ref = np.empty(len(inputs))  # reference store
        cf = np.empty((len(inputs), len(offsets)))  # counterfactual store
        with torch.inference_mode():
            for b in range(0, len(inputs), args.batch_size):
                e = min(b + args.batch_size, len(inputs))
                code = model.encode(torch.from_numpy(inputs[b:e]).to(device))["z"]
                ref[b:e] = measure(code)
                base = transport(code, z[b:e], True)
                for j, delta in enumerate(offsets):
                    cf[b:e, j] = measure(transport(base, z[b:e] + delta))
        ref = ref.reshape(len(part), repeats)
        cf = cf.reshape(len(part), repeats, len(offsets))
        assert np.isfinite(ref).all() and np.isfinite(cf).all()
        ref_error = float(
            abs(
                ref[:, 0] - saved["reconstruction_dn4000"][start : start + len(part)]
            ).max()
        )  # check for agreement with saved reconstruction
        target_error = 0.0
        for j, delta in enumerate(offsets):
            # consistency check for the counterfactual generations
            if delta != 0:
                k = list(saved["offsets"]).index(delta)
                expected = (
                    saved["reconstruction_dn4000"][start : start + len(part)]
                    + saved["changes"][start : start + len(part), k, 0, s]
                )
                target_error = max(
                    target_error, float(abs(cf[:, 0, j] - expected).max())
                )
        if max(ref_error, target_error) > 1e-4:
            raise ValueError(f"CPU reference disagreement: {ref_error}, {target_error}")
        atomic_npz(
            path,
            ids=part.sid.to_numpy(),
            reconstruction=ref,
            counterfactual=cf,
            baseline_max_difference=max(ref_error, target_error),
            zero_offset_max_error=float(
                abs(cf[:, :, list(offsets).index(0.0)] - ref).max()
            ),
        )
        print(
            f"{start + len(part)}/{len(rows)} galaxies saved; session elapsed {time.monotonic() - tick:.1f}s",
            flush=True,
        )
    finish(out, rows, saved, positions, cfg, args.flow_seed, offsets, args.chunk_size)
    for zero_only in (False, True):
        correct_saved_draws(cfg, out, args.flow_seed, args.draws, zero_only)
    (out / "completed.json").write_text(
        json.dumps(
            dict(
                n=len(rows),
                draws=args.draws,
                seed=args.flow_seed,
                session_seconds=time.monotonic() - tick,
                scope=(
                    "Conditional independent input-pixel noise; original normalisation/redshift/masks fixed. "
                    "Separate d1/d2 neighbours selected once at observed redshift and fixed across targets/draws. "
                    "Only d1 uses reference reconstructed Dn4000 and its MC sigma68; "
                    "d2 uses magnitude and log radius with their errors. Target widths are diagnostic only. "
                    "No neighbour-selection, calibration, model or systematic uncertainty propagated."
                ),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
