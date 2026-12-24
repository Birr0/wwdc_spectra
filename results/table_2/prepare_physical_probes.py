"""Prepare catalogue-matched physical-probe inputs from existing embedding splits."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits

SPLITS = ("train", "val", "test")
REPRESENTATIONS = ("orig", "uncond", "cond")
TARGETS = (
    "h_alpha_flux",
    "nii_6584_flux",
    "oiii_5007_flux",
    "h_beta_flux",
    "z",
    "velDisp",
    "lgm_tot_p50",
    "sfr_tot_p50",
)


def sha256(path: Path) -> str:
    """Hash a file in chunks without loading the entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spectrum_ids(values: pd.Series) -> pd.Series:
    """Parse exact spectrum IDs without floating-point conversion.

    Parameters
    ----------
    values : pandas.Series
        Integer or decimal-text IDs, including bytes and stringified bytes.

    Returns
    -------
    pandas.Series
        Non-negative int64 IDs with the original index. Invalid values and
        overflow raise ValueError; floating-point IDs are not accepted.
    """

    def parse(value):
        if isinstance(value, bytes):
            value = value.decode("ascii")
        text = str(value).strip()
        if len(text) >= 3 and text[:2] in ("b'", 'b"') and text[-1] == text[1]:
            text = text[2:-1].strip()
        if not text or not text.isascii() or not text.isdecimal():
            raise ValueError(f"Invalid spectrum ID: {value!r}")
        number = int(text)
        if number > np.iinfo(np.int64).max:
            raise ValueError(f"Spectrum ID exceeds int64: {value!r}")
        return number

    return values.map(parse).astype("int64")


def resolve_catalogue(paths=None, catalogue_home=None):
    """Locate local catalogue parts, fetching the standard DR8 pair if absent.

    Parameters
    ----------
    paths : list of pathlib.Path or None
        Explicit catalogue files. Missing files can be fetched only when
        both standard SDSSspecgalsDR8 files are absent from one folder.
        A partially populated cache raises a clear error.
    catalogue_home : pathlib.Path or None
        Cache directory used when paths are omitted; defaults to
        ``~/astroML_data``. Cannot be combined with explicit paths.

    Returns
    -------
    paths : list of pathlib.Path
        Resolved catalogue paths in the requested order.
    acquisition : dict
        Whether files were local or fetched through AstroML, and which
        missing files were installed. Final file hashes are recorded later.
    """
    names = ("SDSSspecgalsDR8_1.fit.gz", "SDSSspecgalsDR8_2.fit.gz")
    if paths is not None and catalogue_home is not None:
        raise ValueError("Use catalogue paths or catalogue_home, not both")
    if paths is None:
        home = Path(catalogue_home or Path.home() / "astroML_data").expanduser()
        paths = [home / name for name in names]
    else:
        paths = [Path(p).expanduser() for p in paths]
    if not paths:
        raise ValueError("Provide catalogue files or omit paths to use the cache")
    missing = [p for p in paths if not p.is_file()]
    acquisition = {"method": "local", "downloaded_files": []}
    if not missing:
        return paths, acquisition
    if (
        len(paths) != 2
        or {p.name for p in paths} != set(names)
        or len({p.parent.resolve() for p in paths}) != 1
    ):
        raise FileNotFoundError(
            "Missing custom catalogue files; automatic fetching requires the "
            "standard SDSSspecgalsDR8_1.fit.gz and SDSSspecgalsDR8_2.fit.gz pair "
            "in one directory, or --catalogue-home"
        )
    if len(missing) != len(paths):
        raise FileNotFoundError(
            f"Incomplete SDSS DR8 catalogue cache: missing {missing[0]}. "
            "Supply the missing file or choose an empty --catalogue-home "
            "to download both parts. Existing files have not been changed."
        )
    from astroML.datasets import fetch_sdss_specgals

    home = paths[0].parent
    home.mkdir(parents=True, exist_ok=True)
    print(f"Fetching SDSS DR8 catalogue into {home}", flush=True)
    fetch_sdss_specgals(data_home=str(home), download_if_missing=True)
    acquisition = {
        "method": "astroML.datasets.fetch_sdss_specgals",
        "astroML_version": importlib.metadata.version("astroML"),
        "downloaded_files": [str(p.resolve()) for p in missing],
    }
    return paths, acquisition


def read_catalogue(paths: list[Path], targets: list[str]) -> pd.DataFrame:
    """Read local FITS catalogue parts, retaining unique IDs and requested targets.

    Parameters
    ----------
    paths : list of pathlib.Path
        Ordered SDSSspecgals FITS files with a table in extension 1.
    targets : list of str
        Target columns to retain. Redshift ``z`` is deliberately excluded:
        the embedding files supply redshift, not the catalogue.

    Returns
    -------
    pandas.DataFrame
        Unique integer ``sid`` and float target columns. Missing-value flags
        are preserved for per-target filtering by the probe code.
    """
    columns = [target for target in targets if target != "z"]
    parts = []
    for path in paths:
        with fits.open(path) as hdus:
            data = hdus[1].data
            parts.append(
                pd.DataFrame(
                    {
                        "sid": spectrum_ids(pd.Series(data["specObjID"])),
                        **{
                            name: np.asarray(data[name], dtype=float)
                            for name in columns
                        },
                    }
                )
            )
    catalogue = pd.concat(parts, ignore_index=True)
    if catalogue.sid.duplicated().any():
        raise ValueError(
            "Duplicate catalogue spectrum IDs; no first-match selection is allowed"
        )
    return catalogue


def prepare_split(
    paths: list[Path],
    catalogue: pd.DataFrame,
    representations: list[str],
    targets: list[str],
    max_mask_ratio: float,
) -> tuple[pd.DataFrame, dict]:
    """Select and match one existing split without reshuffling or target filtering.

    Parameters
    ----------
    paths : list of pathlib.Path
        Embedding parquet shards in the order to concatenate. Require ``id``,
        ``z`` (or raw catalogue ``Z`` for volume embeddings), ``mask_ratio``,
        and the requested representation columns. If both redshift names exist,
        use ``z`` as in the original embedding format.
    catalogue : pandas.DataFrame
        Catalogue returned by ``read_catalogue``.
    representations, targets : list of str
        Embeddings and physical targets to include in the output.
    max_mask_ratio : float
        Retain rows with ``mask_ratio <= max_mask_ratio``. Missing mask values
        fail this selection. The reviewed analysis uses 0.5.

    Returns
    -------
    frame : pandas.DataFrame
        Matched rows in input order, containing ``sid``, embedding ``z``,
        requested embeddings, and untransformed catalogue targets.
    counts : dict
        Raw, quality-selected, matched, and unmatched row counts.
    """
    frames = []
    for path in paths:
        names = pq.ParquetFile(path).schema_arrow.names
        redshift_column = "z" if "z" in names else "Z"
        if redshift_column not in names:
            raise ValueError(f"Missing raw redshift column z or Z in {path}")
        columns = ["id", redshift_column, "mask_ratio", *representations]
        part = pd.read_parquet(path, columns=columns)
        frames.append(part.rename(columns={redshift_column: "z"}))
    frame = pd.concat(frames, ignore_index=True)
    raw = len(frame)
    frame = frame.loc[frame.mask_ratio <= max_mask_ratio].copy()
    frame["sid"] = spectrum_ids(frame["id"])
    if frame.sid.duplicated().any():
        raise ValueError("Duplicate selected embedding spectrum IDs")
    quality = len(frame)
    frame = frame.merge(
        catalogue, on="sid", how="inner", validate="one_to_one", sort=False
    )
    if frame.empty:
        raise ValueError("No catalogue-matched rows in split")
    output_columns = ["sid", "z", *representations, *[t for t in targets if t != "z"]]
    return frame[output_columns].reset_index(drop=True), {
        "raw": raw,
        "quality": quality,
        "matched": len(frame),
        "unmatched": quality - len(frame),
    }


def join_norm(frame, source):
    """Match by spectrum ID to get the norm (flux values) for each spectrum,
    preserving row order and checking redshift.

    Parameters
    ----------
    frame : pandas.DataFrame
        Existing prepared split with unique integer sid and raw z.
    source : pandas.DataFrame
        Table containing the raw norm along with split-specific unique sid, z_source.

    Returns
    -------
    rows : pandas.DataFrame
      Input rows with the matched ``norm`` column added. Rows whose
      normalisation is missing, non-finite, zero or negative are removed.
      Use these same rows for comparisons with and without flux as an input,
      to ensure both are evaluated on the same galaxies.
    counts : dict
        Numbers of input rows, retained rows and rows removed because their
        normalisation was invalid.
    """
    merged = frame.merge(
        source, on="sid", how="left", validate="one_to_one", sort=False
    )  # join flux and data tables
    if not np.array_equal(merged.sid, frame.sid):
        raise ValueError("Join changed row order")
    if merged.z_source.isna().any():
        raise ValueError("Missing spectrum IDs in normalisation source")
    if not np.allclose(merged.z, merged.z_source, atol=1e-6, rtol=0):
        raise ValueError("Redshift mismatch in normalisation join")
    valid = np.isfinite(merged.norm) & (merged.norm > 0)
    audit = dict(
        input_rows=len(frame),
        retained_rows=int(valid.sum()),
        invalid_normalisation=int((~valid).sum()),
    )
    return merged.loc[valid].drop(columns="z_source").reset_index(drop=True), audit


def normalisation_source(split, volume_samples=None):
    """Load the spectral normalisation factors for the requested data split.

    Parameters
    ----------
    split : str
        Which split to load: ``"train"``, ``"val"``, or ``"test"``.
    volume_samples : pathlib.Path or None, optional
        Path to a sample Parquet file containing ``sid``, ``Z``, ``norm``,
        ``split`` and ``arm``. When supplied, read the stored normalisations
        for the requested split and volume sample. The stored ``arm`` column
        is renamed locally to ``sample_type`` to distinguish the dataset
        selection from regression input combinations.
        Otherwise, load the original SDSS split and obtain its normalisations
        through ``cached_norms``, using the cache directory
        ``DATA_ROOT/sdss/normalisation_cache``.

    Returns
    -------
    source : pandas.DataFrame
        Table with columns ``sid`` (exact integer spectrum ID), ``z_source``
        (redshift recorded in the source dataset), and ``norm`` (spectral
        normalisation factor before log10 transformation). ``join_norm``
        subsequently matches these rows to the prepared split, checks redshift
        agreement and removes rows with invalid normalisation factors.
    metadata : dict
        Information identifying the source: the volume catalogue path and
        file hash, or the original SDSS normalisation-cache path, file hash
        and dataset fingerprint. Saved in the preparation manifest.
    """
    if volume_samples is not None:
        samples = pd.read_parquet(volume_samples).rename(
            columns={"arm": "sample_type"}
        )  # rename column to stop confusion with embedding arm type
        subset = samples.loc[
            (samples.split == split) & (samples.sample_type == "volume")
        ]
        source = subset[["sid", "Z", "norm"]].rename(
            columns={"Z": "z_source"}
        )  # load the norm values
        metadata = {
            "path": str(volume_samples.resolve()),
            "sha256": sha256(volume_samples),
        }
    else:
        # Provide norms for the full SDSS sample if volume-limited is not requested
        import os
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from wwdc_spectra.data.sdss import SDSS
        from wwdc_spectra.data.normalisation import cached_norms

        cache = Path(os.environ["DATA_ROOT"]) / "sdss/normalisation_cache"
        loader = SDSS(split=split)
        norms, cache_path = cached_norms(loader, cache, workers=8)
        source = pd.DataFrame(
            {
                "sid": spectrum_ids(pd.Series(loader.dataset["object_id"])),
                "z_source": loader.dataset["Z"],
                "norm": norms,
            }
        )
        metadata = dict(
            cache=str(cache_path),
            cache_sha256=sha256(Path(cache_path)),
            dataset_fingerprint=loader.dataset._fingerprint,
        )
    source = source.copy()
    source["sid"] = spectrum_ids(source["sid"])
    return source, metadata


def prepare_inputs(
    embedding_root,
    catalogue_paths,
    output,
    *,
    representations,
    targets,
    max_mask_ratio=0.5,
    catalogue_home=None,
    include_flux=False,
    volume_samples=None,
    prepared_root=None,
):
    """Prepare all three splits, record hashes and selection counts.

    Parameters
    ----------
    embedding_root : pathlib.Path
        Directory containing train/, val/, and test/ parquet shards.
    catalogue_paths : list of pathlib.Path or None
        Explicit FITS catalogue parts, or None to use the standard cache.
        Missing standard parts are fetched with fetch_sdss_specgals.
    output : pathlib.Path
        New output directory. Existing directories are never overwritten.
    representations, targets : list of str
        Representation and target columns to export.
    max_mask_ratio : float, optional
        Maximum retained mask ratio, default 0.5.
    catalogue_home : pathlib.Path or None
        Cache directory when catalogue_paths is None; default ~/astroML_data.

    include_flux : bool, optional
        Add raw norm by exact ID and redshift checks. Remove nonpositive or
        non-finite factors from the shared frame for all arms. The fitter
        applies log10 when a +flux arm is requested.
    volume_samples : pathlib.Path or None
        Normalisation source for volume data. Supplying this automatically
        enables normalisation preparation, even if include_flux is False.
        Otherwise use the original SDSS normalisation cache.
    prepared_root : pathlib.Path or None
        Reuse existing prepared splits instead of embedding_root/catalogues.
        Preserves their target columns and split membership.

    Returns
    -------
    dict
        Manifest containing ordered input paths/hashes, source and dependency
        versions, selection rules, row counts, and output hashes. A successful
        run writes this as manifest.json with status ``complete``.
    """
    if not representations or not set(representations) <= set(REPRESENTATIONS):
        raise ValueError("Choose at least one supported representation")
    if not targets or not set(targets) <= set(TARGETS):
        raise ValueError("Choose at least one supported target")
    if len(set(representations)) != len(representations) or len(set(targets)) != len(
        targets
    ):
        raise ValueError("Duplicate representations or targets")
    if not np.isfinite(max_mask_ratio) or not 0 <= max_mask_ratio <= 1:
        raise ValueError("max_mask_ratio must lie between 0 and 1")
    include_flux = include_flux or volume_samples is not None
    if (embedding_root is None) == (prepared_root is None):
        raise ValueError("Provide embedding_root or prepared_root, not both")
    if prepared_root is not None and (
        catalogue_paths is not None or catalogue_home is not None
    ):
        raise ValueError("Prepared inputs cannot be combined with catalogue options")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    if prepared_root is None:
        shards = {
            split: sorted((embedding_root / split).glob("*.parquet"))
            for split in SPLITS
        }
        for split, paths in shards.items():
            if not paths:
                raise ValueError(
                    f"No parquet shards for {split} under {embedding_root}"
                )
        catalogue_paths, acquisition = resolve_catalogue(
            catalogue_paths, catalogue_home
        )
    else:
        shards = {
            split: [prepared_root / f"{split}_prepared.parquet"] for split in SPLITS
        }
        for paths in shards.values():
            if not paths[0].is_file():
                raise FileNotFoundError(paths[0])
        catalogue_paths, acquisition = [], {"method": "existing prepared splits"}

    def record(path):
        return {"path": str(path.resolve()), "sha256": sha256(path)}

    manifest = {
        "status": "running",
        "script": record(Path(__file__)),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("numpy", "pandas", "pyarrow", "astropy")
        },
        "embeddings" if prepared_root is None else "prepared_inputs": {
            s: [record(p) for p in paths] for s, paths in shards.items()
        },
        "catalogue": [record(p) for p in catalogue_paths],
        "catalogue_acquisition": acquisition,
        "representations": representations,
        "targets": targets,
        "max_mask_ratio": max_mask_ratio if prepared_root is None else None,
        "include_flux": include_flux,
        "selection": (
            "mask_ratio <= threshold; one-to-one inner join on exact integer spectrum ID"
            if prepared_root is None
            else "Reuse existing prepared selection"
        ),
        "redshift": "z from embedding shards; catalogue redshift is not imported",
        "split_policy": "Existing train/val/test membership retained; no random splitting",
        "target_policy": "No target filtering or log transform; performed later by target_rows",
        "shard_order": "Lexicographic pathname order, preserving rows within each shard",
        "splits": {},
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "manifest.json"

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    save_manifest()
    try:
        catalogue = (
            read_catalogue(catalogue_paths, targets) if prepared_root is None else None
        )
        seen = set()
        for split, paths in shards.items():
            if prepared_root is None:
                frame, counts = prepare_split(
                    paths, catalogue, representations, targets, max_mask_ratio
                )
            else:
                frame = pd.read_parquet(paths[0])
                frame["sid"] = spectrum_ids(frame["sid"])
                if frame.sid.duplicated().any():
                    raise ValueError("Duplicate prepared spectrum IDs")
                required = {"sid", "z", *representations, *targets}
                if required - set(frame.columns):
                    raise ValueError(
                        f"Missing prepared columns: {sorted(required - set(frame.columns))}"
                    )
                counts = {"input_rows": len(frame)}
            ids = set(frame.sid)
            if seen & ids:
                raise ValueError(
                    f"Spectrum IDs overlap across prepared splits at {split}"
                )
            seen.update(ids)
            if include_flux:
                if "norm" in frame:
                    raise ValueError(
                        "Input already has norm; use the original prepared splits"
                    )
                source, metadata = normalisation_source(split, volume_samples)
                frame, flux_counts = join_norm(frame, source)
                counts["flux_normalisation"] = {**flux_counts, "source": metadata}
                if frame.empty:
                    raise ValueError(f"No valid normalisations in {split}")
            destination = output / f"{split}_prepared.parquet"
            frame.to_parquet(destination, index=False)
            manifest["splits"][split] = {**counts, "output": record(destination)}
            save_manifest()
            print(f"{split}: {counts}", flush=True)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        save_manifest()
    return manifest


def main():
    """Parse explicit source paths and prepare inputs without fitting models."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--embeddings-root", type=Path)
    inputs.add_argument("--prepared", type=Path, help="Reuse existing prepared splits")
    parser.add_argument(
        "--include-flux",
        action="store_true",
        help="Add normalisation and retain the same valid rows for all arms",
    )
    parser.add_argument(
        "--volume-samples",
        type=Path,
        help="Volume normalisation catalogue; automatically includes normalisation",
    )
    catalogue = parser.add_mutually_exclusive_group()
    catalogue.add_argument(
        "--catalogue",
        type=Path,
        nargs="+",
        help="Explicit FITS parts; fetch missing standard DR8 parts",
    )
    catalogue.add_argument(
        "--catalogue-home",
        type=Path,
        help="Standard catalogue cache (default: ~/astroML_data); fetch if missing",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--representations",
        choices=REPRESENTATIONS,
        nargs="+",
        default=list(REPRESENTATIONS),
    )
    parser.add_argument("--targets", choices=TARGETS, nargs="+", default=list(TARGETS))
    parser.add_argument("--max-mask-ratio", type=float, default=0.5)
    args = parser.parse_args()
    prepare_inputs(
        args.embeddings_root,
        args.catalogue,
        args.output,
        representations=args.representations,
        targets=args.targets,
        max_mask_ratio=args.max_mask_ratio,
        catalogue_home=args.catalogue_home,
        include_flux=args.include_flux,
        volume_samples=args.volume_samples,
        prepared_root=args.prepared,
    )


if __name__ == "__main__":
    main()
