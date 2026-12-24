"""Recover exact source-catalogue object IDs without selecting or excluding spectra."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from astropy.io import fits
from datasets import load_from_disk


def exact_id(value):
    """Parse a decimal identifier without ever converting it through floating point.

    Accept integers, byte strings and the byte-string representation used by the
    saved dataset. Missing or zero IDs become None; non-integral values raise.
    """
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        raise ValueError("Floating-point identifiers cannot establish exact identity")
    if isinstance(value, bytes):
        value = value.decode("ascii")
    text = str(value).strip()
    if text.startswith(("b'", 'b"')) and text[-1:] == text[1]:
        text = text[2:-1].strip()
    if text in ("", "None"):
        return None
    if not re.fullmatch(r"\d+", text):
        raise ValueError(f"Invalid decimal identifier: {text!r}")
    number = int(text)
    if not 0 <= number < 2**64:
        raise ValueError("Identifier outside unsigned 64-bit range")
    return str(number) if number else None


def read_split_ids(raw_path):
    """Read exact spectrum IDs and original row/split membership from saved splits."""
    raw = load_from_disk(str(raw_path))
    frames = []
    for split in ("train", "val", "test"):
        rows = raw[split].select_columns(["object_id", "BESTOBJID"]).to_pandas()
        frames.append(
            pd.DataFrame(
                {
                    "split": split,
                    "source_row": np.arange(len(rows)),
                    "specobjid": rows.object_id.map(exact_id),
                    "stored_bestobjid": rows.BESTOBJID.map(exact_id),
                }
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    if frame.specobjid.isna().any() or frame.specobjid.duplicated().any():
        raise ValueError("Saved spectrum IDs must be present and unique")
    return frame


def match_source_ids(rows, catalogue_path, chunk_size=200_000):
    """Left-join exact IDs from specObj; retain every input row and report misses.

    BESTOBJID and FLUXOBJID remain separate catalogue identifiers. Neither is
    replaced by a positional match. Multiple source rows for one requested
    spectrum ID are rejected rather than resolved arbitrarily.
    """
    wanted = set(rows.specobjid)
    matched = []
    with fits.open(catalogue_path, memmap=True) as hdus:
        data = hdus[1].data
        for start in range(0, len(data), chunk_size):
            chunk = data[start : start + chunk_size]
            ids = pd.Series(chunk["SPECOBJID"]).map(exact_id)
            mask = ids.isin(wanted).to_numpy()
            if not mask.any():
                continue
            selected = chunk[mask]
            matched.append(
                pd.DataFrame(
                    {
                        "specobjid": ids[mask].to_numpy(),
                        "source_bestobjid": [
                            exact_id(v) for v in selected["BESTOBJID"]
                        ],
                        "source_fluxobjid": [
                            exact_id(v) for v in selected["FLUXOBJID"]
                        ],
                        "plate": np.asarray(selected["PLATE"], dtype=np.int64),
                        "mjd": np.asarray(selected["MJD"], dtype=np.int64),
                        "fiberid": np.asarray(selected["FIBERID"], dtype=np.int64),
                    }
                )
            )
    if matched:
        source = pd.concat(matched, ignore_index=True)
    else:
        source = pd.DataFrame(
            columns=[
                "specobjid",
                "source_bestobjid",
                "source_fluxobjid",
                "plate",
                "mjd",
                "fiberid",
            ]
        )
    if source.specobjid.duplicated().any():
        raise ValueError(
            "Source catalogue contains multiple rows for a requested spectrum ID"
        )
    return rows.merge(
        source,
        on="specobjid",
        how="left",
        validate="one_to_one",
        sort=False,
        indicator="catalogue_match",
    )


def identity_summary(rows):
    """Count matches and repeated source object IDs; do not turn them into cuts."""
    result = {
        "rows": len(rows),
        "split_counts": rows.groupby("split").size().to_dict(),
        "matched": int(rows.catalogue_match.eq("both").sum()),
        "unmatched": int(rows.catalogue_match.eq("left_only").sum()),
        "exclusions_applied": False,
    }
    for column in ("source_bestobjid", "source_fluxobjid"):
        valid = rows.loc[rows[column].notna()]
        groups = valid.groupby(column).agg(
            rows=("specobjid", "size"), splits=("split", "nunique")
        )
        repeated = groups.loc[groups.rows > 1]
        result[column] = {
            "missing": int(rows[column].isna().sum()),
            "repeated_ids": len(repeated),
            "rows_with_repeated_ids": int(repeated.rows.sum()),
            "ids_spanning_splits": int(repeated.splits.gt(1).sum()),
            "rows_in_ids_spanning_splits": int(
                repeated.loc[repeated.splits.gt(1), "rows"].sum()
            ),
        }
    known = rows.stored_bestobjid.notna() & rows.source_bestobjid.notna()
    result["stored_bestobjid_comparison"] = {
        "comparable_rows": int(known.sum()),
        "exact_matches": int(
            (known & rows.stored_bestobjid.eq(rows.source_bestobjid)).sum()
        ),
    }
    return result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(raw_path, catalogue_path, output):
    """Write a separate identity audit, never changing the saved training sample."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = match_source_ids(read_split_ids(raw_path), catalogue_path)
    summary = identity_summary(rows)
    rows.to_parquet(output / "spectrum_object_ids.parquet", index=False)
    for column in ("source_bestobjid", "source_fluxobjid"):
        repeated = rows[column].notna() & rows[column].duplicated(keep=False)
        rows.loc[repeated].sort_values([column, "split", "source_row"]).to_csv(
            output / f"repeated_{column}.csv", index=False
        )
    summary["source_catalogue"] = str(Path(catalogue_path).resolve())
    summary["source_catalogue_sha256"] = sha256(catalogue_path)
    summary["raw_dataset"] = str(Path(raw_path).resolve())
    summary["mapping_sha256"] = sha256(output / "spectrum_object_ids.parquet")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, required=True)
    parser.add_argument(
        "--catalogue", type=Path, required=True, help="Original SDSS specObj-dr17.fits"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.raw_path, args.catalogue, args.output)


if __name__ == "__main__":
    main()
