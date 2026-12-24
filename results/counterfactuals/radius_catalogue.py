"""Fetch SDSS radius errors for the photometric objects in our DR8 extract."""

import argparse
import io
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

ENDPOINT = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"


def attach_radius_errors(rows, path):
    """Attach measured errors by exact photometric object ID.

    Parameters
    ----------
    rows : pandas.DataFrame
        Galaxy rows with integer ``objID`` and ``petroR50_r`` in arcsec.
    path : str or pathlib.Path
        Supplementary Parquet containing integer ``objID``, ``petroR50_r``
        and ``petroR50Err_r`` (both radius columns in arcsec).

    Returns
    -------
    pandas.DataFrame
        Rows using the downloaded radius and its matching error. The original
        radius is retained as ``petroR50_r_dr8``. ``sigma_log_radius`` is
        sigma_theta / (theta * ln(10)), treating distance as fixed. Invalid
        errors yield NaN here and are explicitly excluded in preparation.

    Raises
    ------
    ValueError
        For missing matches or non-finite/non-positive radii.
    pandas.errors.MergeError
        For duplicate object IDs in either input table.
    """
    errors = pd.read_parquet(path).rename(columns={"petroR50_r": "petroR50_r_dr17"})
    result = rows.merge(
        errors, on="objID", how="left", validate="one_to_one", sort=False
    )
    values = result[["petroR50_r", "petroR50_r_dr17"]].to_numpy()
    valid = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
    if not valid.all():
        raise ValueError(
            f"Missing/invalid radii for objIDs: {result.loc[~valid, 'objID'].tolist()}"
        )
    result = result.rename(
        columns={"petroR50_r": "petroR50_r_dr8", "petroR50_r_dr17": "petroR50_r"}
    )
    good_error = np.isfinite(result.petroR50Err_r) & (result.petroR50Err_r > 0)
    result["sigma_log_radius"] = np.where(
        good_error, result.petroR50Err_r / (result.petroR50_r * np.log(10)), np.nan
    )
    return result


def download_radius_errors(rows, destination):
    """Download DR17 radii/errors by objID, or validate the existing file.

    Parameters
    ----------
    rows : pandas.DataFrame
        Selected galaxies with integer ``objID`` and original ``petroR50_r``.
    destination : pathlib.Path
        Output Parquet path; a companion JSON records queries and provenance.
        Existing files are checked and never overwritten.

    Returns
    -------
    None
        Saves or verifies the catalogue. Invalid errors are retained for the
        explicit exclusion in ``prepare()``; missing IDs raise an error.
    """
    if destination.exists():
        metadata = json.loads(destination.with_suffix(".json").read_text())
        if metadata["release"] != 17:
            raise ValueError("Expected a DR17 radius catalogue")
        attach_radius_errors(rows, destination)
        print(
            f"Existing radius catalogue verified for {len(rows)} spectra: {destination}"
        )
        return
    ids = sorted(rows.objID.unique().tolist())
    batches, queries = [], []
    for start in range(0, len(ids), 100):
        batch = ids[start : start + 100]
        query = (
            "SELECT objID, petroR50_r, petroR50Err_r FROM PhotoObjAll "
            "WHERE objID IN (" + ",".join(str(int(i)) for i in batch) + ")"
        )
        queries.append(query)
        url = (
            ENDPOINT
            + "?"
            + urlencode({"cmd": query, "format": "csv", "searchtool": "SQL"})
        )
        with urlopen(url, timeout=60) as response:
            data = response.read().decode("utf-8-sig")
        table = pd.read_csv(io.StringIO(data), comment="#", dtype={"objID": "int64"})
        required = ["objID", "petroR50_r", "petroR50Err_r"]
        if not set(required).issubset(table.columns) or set(table.objID) != set(batch):
            raise ValueError(
                f"Incomplete or unexpected SDSS response for batch {start // 100}"
            )
        batches.append(table[required])
        print(f"Downloaded {min(start + 100, len(ids))}/{len(ids)} objects", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".pending.parquet")
    pd.concat(batches, ignore_index=True).to_parquet(temporary, index=False)
    attach_radius_errors(rows, temporary)
    temporary.replace(destination)
    destination.with_suffix(".json").write_text(
        json.dumps(
            {
                "endpoint": ENDPOINT,
                "release": 17,
                "units": "arcsec",
                "queries": queries,
                "objects": len(ids),
                "spectra": len(rows),
                "identity": "Exact objID from existing DR8 extract; no new positional or bestObjID match",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Validated radius errors: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    config = json.loads(parser.parse_args().config.read_text())
    from .pipeline import read_columns
    from wwdc_spectra.data.sdss_retraining import RetrainingSpectra

    rows = RetrainingSpectra(
        Path(config["sample_directory"]), "volume", "test"
    ).rows.copy()
    low, high = config["counterfactual_redshift_range"]
    keep = np.logical_and.reduce(
        [(rows.Z + d).between(low, high) for d in config["offsets"]]
    )
    dr8 = pd.concat(
        [
            read_columns(p, ["specObjID", "objID", "petroR50_r"])
            for p in config["dr8_catalogues"]
        ],
        ignore_index=True,
    )
    rows = rows.loc[keep].merge(
        dr8, left_on="sid", right_on="specObjID", validate="one_to_one"
    )
    download_radius_errors(rows, Path(config["radius_error_catalogue"]))


if __name__ == "__main__":
    main()
