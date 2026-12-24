import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from wwdc_spectra.data.audit_sdss_identities import (
    exact_id,
    identity_summary,
    match_source_ids,
)


@pytest.mark.parametrize(
    "value",
    [
        "1237663784202477591",
        b"1237663784202477591",
        "b' 1237663784202477591'",
        1237663784202477591,
        np.uint64(1237663784202477591),
    ],
)
def test_exact_ids_preserve_low_bits(value):
    assert exact_id(value) == "1237663784202477591"


def test_float_ids_are_not_recoverable():
    with pytest.raises(ValueError, match="Floating-point"):
        exact_id(float(1237663784202477591))
    assert exact_id("0") is None
    assert exact_id(None) is None


def catalogue(path, ids):
    columns = [fits.Column(name="SPECOBJID", format="22A", array=ids)]
    for name in ["BESTOBJID", "FLUXOBJID"]:
        columns.append(
            fits.Column(
                name=name, format="19A", array=["1237663784202477591"] * len(ids)
            )
        )
    for name in ["PLATE", "MJD", "FIBERID"]:
        columns.append(fits.Column(name=name, format="J", array=np.arange(len(ids))))
    fits.BinTableHDU.from_columns(columns).writeto(path)


def test_left_join_preserves_rows_order_splits_and_misses(tmp_path):
    path = tmp_path / "specobj.fits"
    catalogue(path, ["23", "17"])
    rows = pd.DataFrame(
        {
            "specobjid": ["17", "999", "23"],
            "split": ["test", "train", "val"],
            "source_row": [5, 7, 9],
            "stored_bestobjid": [None, None, None],
        }
    )
    output = match_source_ids(rows, path, chunk_size=1)
    assert output.specobjid.tolist() == rows.specobjid.tolist()
    assert output.split.tolist() == rows.split.tolist()
    assert output.source_row.tolist() == rows.source_row.tolist()
    assert output.source_bestobjid.iloc[0] == "1237663784202477591"
    assert pd.isna(output.source_bestobjid.iloc[1])
    summary = identity_summary(output)
    assert summary["matched"] == 2 and summary["unmatched"] == 1
    assert summary["exclusions_applied"] is False
    assert summary["source_bestobjid"]["ids_spanning_splits"] == 1


def test_duplicate_source_spectrum_is_rejected(tmp_path):
    path = tmp_path / "specobj.fits"
    catalogue(path, ["17", "17"])
    with pytest.raises(ValueError, match="multiple rows"):
        match_source_ids(pd.DataFrame({"specobjid": ["17"]}), path)
