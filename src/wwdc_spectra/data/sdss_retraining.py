"""Explicit sample preparation and cached spectra for Spender I retraining.

Preparation is a separate, manually launched Hydra stage. Constructing a training
dataset never downloads, prepares, selects, or changes the sample.
"""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from astropy.cosmology import FlatLambdaCDM
from datasets import load_from_disk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from spender.data.sdss import SDSS as SpenderSDSS
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")
_RAW = None


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def numeric_ids(series):
    return series.astype(str).str.extract(r"(\d+)")[0].astype("int64")


def position_groups(ra, dec, radius_arcsec):
    """Friends-of-friends on the sky: spectra within the radius share a group.

    Stands in for a photometric parent ID. The stored BESTOBJID was rounded through
    float64 (every value is a multiple of 256), which merges unrelated galaxies in a
    field -- median group extent ~470 arcsec -- so it cannot be used as one.
    """
    ra, dec = np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise ValueError("Missing sky coordinates")
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    xyz = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    chord = 2 * np.sin(np.deg2rad(radius_arcsec / 3600) / 2)
    pairs = cKDTree(xyz).query_pairs(chord, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(xyz), len(xyz)))
    return connected_components(graph, directed=False)[1]


def _init_worker(raw_path):
    global _RAW
    torch.set_num_threads(1)
    _RAW = load_from_disk(raw_path)


def _prepare_row(record):
    split, row, z, max_mask_ratio = record
    spectrum = _RAW[split][int(row)]["spectrum"]
    wave = np.asarray(spectrum["lambda"], dtype=np.float64)
    flux = np.asarray(spectrum["flux"], dtype=np.float32)
    ivar = np.asarray(spectrum["ivar"], dtype=np.float32).copy()
    mask = np.asarray(spectrum["mask"], dtype=bool)
    if not (wave.shape == flux.shape == ivar.shape == mask.shape):
        raise ValueError("Spectrum array lengths differ")
    # The Hub catalogue pads each spectrum to a fixed length with lambda = -1,
    # ivar = 0 and the last flux value repeated. Spender reads unpadded FITS, so
    # cut at the first invalid wavelength rather than copy the padding in.
    invalid = ~(wave > 0)
    n = int(invalid.argmax()) if invalid.any() else len(wave)
    if n == 0:
        raise ValueError("Invalid wavelength grid")
    flux, ivar, mask = flux[:n], ivar[:n], mask[:n]
    # As spender.data.sdss.SDSS.prepare_spectrum: bitmask plus tiny ivar, then
    # place the contiguous log-lambda array on the grid from its first bin.
    ivar[mask | (ivar <= 1e-6)] = 0
    grid = SpenderSDSS._wave_obs.numpy()
    start = int(np.around((np.log10(wave[0]) - np.log10(float(grid[0]))) / .0001))
    if start < 0:
        flux, ivar = flux[-start:], ivar[-start:]
        start = 0
    end = min(start + len(flux), len(grid))
    x = np.zeros(len(grid), dtype=np.float32)
    w = np.zeros_like(x)
    x[start:end], w[start:end] = flux[:end - start], ivar[:end - start]
    w[SpenderSDSS._skyline_mask.numpy()] = 0
    valid = np.isfinite(x) & np.isfinite(w) & (w > 0)
    w[~valid] = 0
    rest = grid / (1 + z)
    norm_pixels = valid & (rest > 5300) & (rest < 5850)
    norm = float(torch.median(torch.from_numpy(x[norm_pixels]))) if norm_pixels.any() else 0.
    mask_ratio = float(1 - valid.mean())
    ok = bool(np.isfinite(norm) and norm > 0 and mask_ratio <= max_mask_ratio)
    if ok:
        x = np.where(np.isfinite(x), x / norm, 0).astype(np.float32)
        w *= norm**2
        ok = bool(np.isfinite(x).all() and np.isfinite(w).all())
    if not ok:
        x[:] = 0
        w[:] = 0
    return x, w, norm, mask_ratio, ok


def select_candidates(raw_path, crossmatch_dir, magnitude_dir, clash_csv,
                      zmax=.15, apparent_limit=17.77, h0=100., omega_m=.3,
                      z_tolerance=1e-4, exclude_mispaired=True, match_radius_arcsec=3.):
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
        tables.append(pd.concat([pd.read_parquet(p, columns=columns) for p in paths],
                                ignore_index=True))
        source_paths.extend(paths)
    cross, mags = tables
    cross["sid"] = numeric_ids(cross.object_id)
    cross = cross.loc[~cross.sid.duplicated(keep=False)]
    cross = cross.merge(mags.rename(columns={"Z": "vac_z"}),
                        on="VAC_ID", validate="many_to_one")
    frames = []
    for split in SPLITS:
        frame = raw[split].select_columns(["object_id", "ra", "dec", "Z", "ZWARNING"]).to_pandas()
        frame["source_row"] = np.arange(len(frame))
        frame["split"] = split
        frame["sid"] = numeric_ids(frame.object_id)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    if frame.sid.duplicated().any():
        raise ValueError("Raw spectrum IDs are not unique")
    counts = {"raw": frame.groupby("split").size().to_dict()}
    frame = frame.merge(cross[["sid", "VAC_ID", "vac_z", "ABSMAG_r", "KCORRECT_r"]],
                        on="sid", validate="one_to_one")
    counts["catalogue_match"] = frame.groupby("split").size().to_dict()
    frame = frame.loc[(frame.Z > 0) & (frame.Z <= zmax)
                      & frame.ABSMAG_r.between(-30, -10)
                      & ((frame.Z - frame.vac_z).abs() <= z_tolerance)
                      & ~frame.ZWARNING.astype(bool)].copy()
    counts["catalogue_quality"] = frame.groupby("split").size().to_dict()
    if exclude_mispaired:
        # Rows the MMU builder read from the wrong plugging (first-MJD clash), as
        # replayed from specObj by check_mjd_clashes.py. Exact rows, not whole plates:
        # the first plugging on an affected plate was read correctly. Read as uint64
        # because the list's eBOSS IDs overflow int64.
        clashes = pd.read_csv(clash_csv, usecols=["stored_specobjid"],
                              dtype={"stored_specobjid": "uint64"})
        listed = np.isin(frame.sid.to_numpy(dtype=np.uint64), clashes.stored_specobjid)
        frame = frame.loc[~listed].copy()
    counts["identity_exclusions"] = frame.groupby("split").size().to_dict()
    # VAC_ID catches repeat spectra of one catalogued galaxy; the sky grouping also
    # catches near-coincident spectra matched to different VAC entries. Groups are
    # recomputed after the VAC_ID pass, over the spectra still in play.
    for key in ("VAC_ID", "position_group"):
        if key == "position_group":
            frame["position_group"] = position_groups(frame.ra, frame.dec,
                                                      match_radius_arcsec)
        shared = frame.groupby(key).split.nunique()
        frame = frame.loc[~frame[key].isin(shared[shared > 1].index)]
        frame = frame.sort_values("sid").drop_duplicates(key)
    counts["galaxy_deduplication"] = frame.groupby("split").size().to_dict()
    magnitude_limit = float(apparent_limit - FlatLambdaCDM(H0=h0, Om0=omega_m).distmod(zmax).value)
    frame["volume"] = frame.ABSMAG_r <= magnitude_limit
    frame = frame.sort_values(["split", "source_row"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No candidate spectra")
    frame["cache_row"] = np.arange(len(frame))
    return raw, frame, counts, source_paths, magnitude_limit


def prepare_samples(raw_path, crossmatch_dir, magnitude_dir, clash_csv, output_dir,
                    zmax=.15, apparent_limit=17.77, h0=100., omega_m=.3,
                    z_tolerance=1e-4, max_mask_ratio=.5,
                    workers=4, exclude_mispaired=True, match_radius_arcsec=3.):
    """Prepare only volume-limited spectra, preserving the existing split membership.

    Never overwrite an existing preparation. The ``arm=volume`` label is retained
    for compatibility with saved encoder checkpoint metadata.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    raw, frame, counts, source_paths, magnitude_limit = select_candidates(
        raw_path, crossmatch_dir, magnitude_dir, clash_csv, zmax=zmax,
        apparent_limit=apparent_limit, h0=h0, omega_m=omega_m,
        z_tolerance=z_tolerance, exclude_mispaired=exclude_mispaired,
        match_radius_arcsec=match_radius_arcsec,
    )
    frame = frame.loc[frame.volume].reset_index(drop=True)
    frame["cache_row"] = np.arange(len(frame))
    counts["volume_candidates"] = frame.groupby("split").size().to_dict()
    for split in SPLITS:
        if not frame.split.eq(split).any():
            raise ValueError(f"Empty volume-limited {split} sample")
    frame.to_parquet(output / "candidates.parquet", index=False)
    shape = (len(frame), len(SpenderSDSS._wave_obs))
    x = np.lib.format.open_memmap(output / "flux.npy", mode="w+", dtype="float32", shape=shape)
    w = np.lib.format.open_memmap(output / "weight.npy", mode="w+", dtype="float32", shape=shape)
    records = ((r.split, r.source_row, r.Z, max_mask_ratio) for r in frame.itertuples())
    quality = []
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(raw_path),)) as pool:
        for i, (flux, weight, norm, mask_ratio, ok) in enumerate(
            pool.map(_prepare_row, records, chunksize=128)
        ):
            x[i], w[i] = flux, weight
            quality.append((norm, mask_ratio, ok))
            if (i + 1) % 10000 == 0:
                print(f"Prepared {i + 1}/{len(frame)} spectra", flush=True)
    x.flush()
    w.flush()
    frame[["norm", "mask_ratio", "spectral_ok"]] = pd.DataFrame(quality, index=frame.index)
    frame.to_parquet(output / "spectral_quality.parquet", index=False)
    frame = frame.loc[frame.spectral_ok].copy()
    counts["spectral_quality"] = frame.groupby("split").size().to_dict()
    selected = frame.assign(arm="volume").reset_index(drop=True)
    for split in SPLITS:
        if not selected.split.eq(split).any():
            raise ValueError(f"Empty volume-limited {split} sample after spectral quality cuts")
    for key in ("sid", "VAC_ID", "position_group"):
        for a, b in combinations(SPLITS, 2):
            if set(selected.loc[selected.split == a, key]) & set(selected.loc[selected.split == b, key]):
                raise ValueError(f"Cross-split overlap in {key}")
    selected.to_parquet(output / "samples.parquet", index=False)
    audit = {
        "raw_path": str(Path(raw_path).resolve()),
        "raw_fingerprints": {split: raw[split]._fingerprint for split in SPLITS},
        "catalogues": {str(p): file_sha256(p) for p in source_paths},
        "clash_csv_sha256": file_sha256(clash_csv),
        "exclude_mispaired": exclude_mispaired,
        "match_radius_arcsec": match_radius_arcsec,
        "cuts": {"zmax": zmax, "magnitude_limit": magnitude_limit, "h0": h0,
                 "omega_m": omega_m, "z_tolerance": z_tolerance, "max_mask_ratio": max_mask_ratio},
        "counts": counts,
        "final_counts": selected.groupby(["arm", "split"]).size().unstack().to_dict("index"),
        "samples_sha256": file_sha256(output / "samples.parquet"),
        "cache_shape": shape,
        "caveats": ["Nominal paper magnitude cut; colour-dependent completeness not independently established.",
                    "The volume-limited sample requires NYU crossmatches and spectral quality cuts.",
                    "Galaxies within match_radius_arcsec of each other are treated as one.",
                    "Identity exclusions change the sample relative to the published analysis."],
    }
    # Completion marker: datasets refuse to open a partial preparation.
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


def standardise(x, mean, std):
    """(x - mean) / std. A catalogue ``processing_fn``, used with ``_partial_``."""
    return (x - mean) / std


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
        self.rows = frame.loc[(frame.arm == arm) & (frame.split == split)].reset_index(drop=True)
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
            "catalog": {"id": int(row.sid), "Z": z[0],
                        "ABSMAG_r": float(row.ABSMAG_r), "mask_ratio": float(row.mask_ratio)},
        }
