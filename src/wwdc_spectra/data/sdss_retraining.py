"""Volume-limited sample preparation and cached spectra for Spender I retraining."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from astropy.cosmology import FlatLambdaCDM
from datasets import load_from_disk
from spender.data.sdss import SDSS as SpenderSDSS
from torch.utils.data import Dataset

from wwdc_spectra.data.spectrum_preparation import prepare_spectrum

# Retain the old import path for existing analysis scripts.
from wwdc_spectra.file_utils import file_sha256 as file_sha256

SPLITS = ("train", "val", "test")
_RAW = None  # variable to hold dataset inside each worker process


def numeric_ids(series):
    return series.astype(str).str.extract(r"(\d+)")[0].astype("int64")


def _init_worker(raw_path):
    global _RAW
    torch.set_num_threads(1)
    _RAW = load_from_disk(raw_path)


def _prepare_row(record):
    """Prepare one source row and apply the retraining sample-quality cuts."""
    split, row, z, max_mask_ratio = record
    spectrum = _RAW[split][int(row)]["spectrum"]
    flux, weight, norm, _, _ = prepare_spectrum(
        spectrum["flux"],
        spectrum["ivar"],
        spectrum["lambda"],
        spectrum["mask"],
        z,
        SpenderSDSS._wave_obs,
        SpenderSDSS._skyline_mask,
    )

    mask_ratio = float((weight == 0).sum() / len(weight))
    x, w, norm = flux.numpy(), weight.numpy(), float(norm)
    ok = bool(
        np.isfinite(norm)
        and norm > 0
        and mask_ratio <= max_mask_ratio
        and np.isfinite(x).all()
        and np.isfinite(w).all()
    )
    if not ok:
        x[:] = 0
        w[:] = 0
    return x, w, norm, mask_ratio, ok


def select_candidates(
    raw_path,
    crossmatch_dir,
    magnitude_dir,
    clash_csv,
    zmax=0.15,
    apparent_limit=17.77,
    h0=100.0,
    omega_m=0.3,
    z_tolerance=1e-4,
    exclude_mispaired=True,
):
    """Return the proposed candidate selection without preparing or writing spectra."""
    raw = load_from_disk(str(raw_path))
    source_paths = []
    tables = []
    for directory, columns in (
        (crossmatch_dir, ["object_id", "VAC_ID"]),
        (magnitude_dir, ["VAC_ID", "Z", "ABSMAG_r", "KCORRECT_r"]),
    ):
        paths = sorted(Path(directory).glob("*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No cached catalogue files in {directory}")
        tables.append(
            pd.concat(
                [pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True
            )
        )
        source_paths.extend(paths)
    cross, mags = tables
    cross["sid"] = numeric_ids(cross.object_id)
    cross = cross.loc[~cross.sid.duplicated(keep=False)]
    cross = cross.merge(
        mags.rename(columns={"Z": "vac_z"}), on="VAC_ID", validate="many_to_one"
    )
    frames = []
    for split in SPLITS:
        frame = (
            raw[split]
            .select_columns(["object_id", "ra", "dec", "Z", "ZWARNING"])
            .to_pandas()
        )
        frame["source_row"] = np.arange(len(frame))
        frame["split"] = split
        frame["sid"] = numeric_ids(frame.object_id)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    if frame.sid.duplicated().any():
        raise ValueError("Raw spectrum IDs are not unique")
    counts = {"raw": frame.groupby("split").size().to_dict()}
    frame = frame.merge(
        cross[["sid", "VAC_ID", "vac_z", "ABSMAG_r", "KCORRECT_r"]],
        on="sid",
        validate="one_to_one",
    )
    counts["catalogue_match"] = frame.groupby("split").size().to_dict()
    frame = frame.loc[
        (frame.Z > 0)
        & (frame.Z <= zmax)
        & frame.ABSMAG_r.between(-30, -10)
        & ((frame.Z - frame.vac_z).abs() <= z_tolerance)
        & ~frame.ZWARNING.astype(bool)
    ].copy()
    counts["catalogue_quality"] = frame.groupby("split").size().to_dict()
    if exclude_mispaired:
        # Rows the MMU builder read from the wrong plugging (first-MJD clash), as
        # using check_mjd_clashes.py.
        clashes = pd.read_csv(
            clash_csv,
            usecols=["stored_specobjid"],
            dtype={"stored_specobjid": "uint64"},
        )
        listed = np.isin(frame.sid.to_numpy(dtype=np.uint64), clashes.stored_specobjid)
        frame = frame.loc[~listed].copy()
    counts["identity_exclusions"] = frame.groupby("split").size().to_dict()
    shared = frame.groupby("VAC_ID").split.nunique()
    frame = frame.loc[~frame.VAC_ID.isin(shared[shared > 1].index)]
    frame = frame.sort_values("sid").drop_duplicates("VAC_ID")
    counts["catalogue_id_deduplication"] = frame.groupby("split").size().to_dict()
    magnitude_limit = float(
        apparent_limit - FlatLambdaCDM(H0=h0, Om0=omega_m).distmod(zmax).value
    )
    frame["volume"] = frame.ABSMAG_r <= magnitude_limit
    frame = frame.sort_values(["split", "source_row"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No candidate spectra")
    frame["cache_row"] = np.arange(len(frame))
    return raw, frame, counts, source_paths, magnitude_limit


def prepare_samples(
    raw_path,
    crossmatch_dir,
    magnitude_dir,
    clash_csv,
    output_dir,
    zmax=0.15,
    apparent_limit=17.77,
    h0=100.0,
    omega_m=0.3,
    z_tolerance=1e-4,
    max_mask_ratio=0.5,
    workers=4,
    exclude_mispaired=True,
):
    """Prepare only volume-limited spectra, preserving the existing split membership."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    raw, frame, counts, source_paths, magnitude_limit = select_candidates(
        raw_path,
        crossmatch_dir,
        magnitude_dir,
        clash_csv,
        zmax=zmax,
        apparent_limit=apparent_limit,
        h0=h0,
        omega_m=omega_m,
        z_tolerance=z_tolerance,
        exclude_mispaired=exclude_mispaired,
    )
    frame = frame.loc[frame.volume].reset_index(drop=True)
    frame["cache_row"] = np.arange(len(frame))
    counts["volume_candidates"] = frame.groupby("split").size().to_dict()
    for split in SPLITS:
        if not frame.split.eq(split).any():
            raise ValueError(f"Empty volume-limited {split} sample")
    frame.to_parquet(output / "candidates.parquet", index=False)
    shape = (len(frame), len(SpenderSDSS._wave_obs))
    x = np.lib.format.open_memmap(
        output / "flux.npy", mode="w+", dtype="float32", shape=shape
    )
    w = np.lib.format.open_memmap(
        output / "weight.npy", mode="w+", dtype="float32", shape=shape
    )
    records = ((r.split, r.source_row, r.Z, max_mask_ratio) for r in frame.itertuples())
    quality = []
    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=(str(raw_path),)
    ) as pool:
        for i, (flux, weight, norm, mask_ratio, ok) in enumerate(
            pool.map(_prepare_row, records, chunksize=128)
        ):
            x[i], w[i] = flux, weight
            quality.append((norm, mask_ratio, ok))
            if (i + 1) % 10000 == 0:
                print(f"Prepared {i + 1}/{len(frame)} spectra", flush=True)
    x.flush()
    w.flush()
    frame[["norm", "mask_ratio", "spectral_ok"]] = pd.DataFrame(
        quality, index=frame.index
    )
    frame.to_parquet(output / "spectral_quality.parquet", index=False)
    frame = frame.loc[frame.spectral_ok].copy()
    counts["spectral_quality"] = frame.groupby("split").size().to_dict()
    selected = frame.assign(arm="volume").reset_index(drop=True)
    for split in SPLITS:
        if not selected.split.eq(split).any():
            raise ValueError(
                f"Empty volume-limited {split} sample after spectral quality cuts"
            )
    for key in ("sid", "VAC_ID"):
        for a, b in combinations(SPLITS, 2):
            if set(selected.loc[selected.split == a, key]) & set(
                selected.loc[selected.split == b, key]
            ):
                raise ValueError(f"Cross-split overlap in {key}")
    selected.to_parquet(output / "samples.parquet", index=False)
    training_z = selected.loc[selected.split == "train", "Z"].to_numpy(dtype=np.float32)
    mean = float(training_z.mean())
    std = float(training_z.std(ddof=0))
    if (
        not np.isfinite(training_z).all()
        or not np.isfinite(mean)
        or not np.isfinite(std)
        or std <= 0
    ):
        raise ValueError(
            "Training redshifts must be finite and have positive standard deviation"
        )
    sample_hash = file_sha256(output / "samples.parquet")
    audit = {
        "redshift_scaling": {
            "mean": mean,
            "std": std,
            "fit_split": "train",
            "ddof": 0,
            "dtype": "float32",
            "rows": len(training_z),
            "samples_sha256": sample_hash,
        },
        "raw_path": str(Path(raw_path).resolve()),
        "preprocessing": {
            "function": "wwdc_spectra.data.spectrum_preparation.prepare_spectrum",
            "sha256": file_sha256(Path(__file__).with_name("spectrum_preparation.py")),
            "convention": "original SDSS catalogue loader; finite padding retained",
        },
        "raw_fingerprints": {split: raw[split]._fingerprint for split in SPLITS},
        "catalogues": {str(p): file_sha256(p) for p in source_paths},
        "clash_csv_sha256": file_sha256(clash_csv),
        "exclude_mispaired": exclude_mispaired,
        "positional_exclusion": False,
        "cuts": {
            "zmax": zmax,
            "magnitude_limit": magnitude_limit,
            "h0": h0,
            "omega_m": omega_m,
            "z_tolerance": z_tolerance,
            "max_mask_ratio": max_mask_ratio,
        },
        "counts": counts,
        "final_counts": selected.groupby(["arm", "split"])
        .size()
        .unstack()
        .to_dict("index"),
        "samples_sha256": sample_hash,
        "cache_shape": shape,
    }
    # Completion marker: datasets refuse to open a partial preparation.
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


def standardise(x, mean, std):
    """(x - mean) / std. A catalogue ``processing_fn``, used with ``_partial_``."""
    return (x - mean) / std


def load_redshift_standardisation(sample_dir):
    """Return a transform using the saved training-sample redshift statistics.

    Parameters
    ----------
    sample_dir : str or pathlib.Path
        Prepared sample directory containing samples.parquet and audit.json.
        Preparation fits the mean and population standard deviation to the
        final retained training rows, using float32 redshifts.

    Returns
    -------
    functools.partial
        The standardise function with the saved mean and std supplied. All
        splits and inference use these values; this function never refits them.

    Notes
    -----
    The sample fingerprint must match both the audit and the scaler record.
    Older model configurations with explicit mean/std remain supported by
    standardise; do not replace their scalers with newly calculated values.
    """
    root = Path(sample_dir)
    audit = json.loads((root / "audit.json").read_text())
    if "redshift_scaling" not in audit:
        raise ValueError(
            "No saved training redshift statistics. Prepare a new sample directory "
            "for new training; use the saved explicit scaler for an existing model."
        )
    stats = audit["redshift_scaling"]
    sample_hash = file_sha256(root / "samples.parquet")
    if sample_hash != audit["samples_sha256"] or sample_hash != stats["samples_sha256"]:
        raise ValueError("Redshift statistics do not match the prepared sample")
    if (
        stats["fit_split"] != "train"
        or stats["ddof"] != 0
        or stats["dtype"] != "float32"
    ):
        raise ValueError("Expected float32 training redshift statistics with ddof=0")
    mean, std = float(stats["mean"]), float(stats["std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid saved redshift standardisation")
    return partial(standardise, mean=mean, std=std)


class RetrainingSpectra(Dataset):
    """``y`` is the redshift, passed through the catalogue's ``processing_fn`` when
    one is set; ``catalog["Z"]`` always stays raw, as the autoencoder needs it.

    Existing manifests containing historical control rows remain readable: only
    ``arm=volume`` rows are loaded, and the original manifest hash is checked.
    """

    def __init__(self, sample_dir, arm, split, y_catalog=None):
        if arm != "volume":
            raise ValueError("Only the volume-limited sample is supported")
        if split not in SPLITS:
            raise ValueError("Unknown split")
        self.processing_fn = None
        if y_catalog is not None:
            if set(y_catalog["variables"]) != {"Z"} or y_catalog["drop_variables"]:
                msg = "RetrainingSpectra only conditions on Z"
                raise ValueError(msg)
            self.processing_fn = y_catalog["variables"]["Z"]["processing_fn"]
        root = Path(sample_dir)
        audit = json.loads((root / "audit.json").read_text())
        if file_sha256(root / "samples.parquet") != audit["samples_sha256"]:
            raise ValueError("Sample manifest changed after preparation")
        frame = pd.read_parquet(root / "samples.parquet")
        self.rows = frame.loc[(frame.arm == arm) & (frame.split == split)].reset_index(
            drop=True
        )
        if self.rows.empty:
            raise ValueError("Empty sample")
        self.x = np.load(root / "flux.npy", mmap_mode="r")
        self.w = np.load(root / "weight.npy", mmap_mode="r")
        if self.x.shape != tuple(audit["cache_shape"]) or self.w.shape != self.x.shape:
            raise ValueError("Spectral cache shape does not match its manifest")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        z = torch.tensor([row.Z], dtype=torch.float32)
        y = z if self.processing_fn is None else self.processing_fn(z)
        return {
            "X": torch.from_numpy(self.x[int(row.cache_row)].copy()),
            "weight": torch.from_numpy(self.w[int(row.cache_row)].copy()),
            "y": y,
            "catalog": {
                "id": int(row.sid),
                "Z": z[0],
                "ABSMAG_r": float(row.ABSMAG_r),
                "mask_ratio": float(row.mask_ratio),
            },
        }
