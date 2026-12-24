"""Check volume identities and splits through the shared preparation code."""

import numpy as np
import pandas as pd
import pytest

from results.table_2.prepare_physical_probes import (
    join_norm,
    normalisation_source,
    prepare_split,
)


@pytest.fixture
def volume_samples(tmp_path):
    path = tmp_path / "samples.parquet"
    pd.DataFrame(
        {
            "sid": [9007199254740993, 9007199254740995],
            "arm": ["volume", "volume"],
            "split": ["val", "train"],
            "Z": [0.1, 0.2],
            "norm": [10.0, 20.0],
        }
    ).to_parquet(path, index=False)
    return path


def test_volume_ids_and_redshift_are_loaded_without_rounding(volume_samples):
    source, _ = normalisation_source("val", volume_samples)
    assert source.sid.tolist() == [9007199254740993]
    assert source.z_source.tolist() == [0.1]
    assert source.norm.tolist() == [10.0]


def test_wrong_split_and_redshift_mismatch_are_rejected(volume_samples):
    frame = pd.DataFrame({"sid": [9007199254740993], "z": [0.1]})
    source, _ = normalisation_source("train", volume_samples)
    with pytest.raises(ValueError, match="Missing spectrum IDs"):
        join_norm(frame, source)
    source, _ = normalisation_source("val", volume_samples)
    matched, _ = join_norm(frame, source)
    assert matched.sid.tolist() == frame.sid.tolist()
    frame.loc[0, "z"] = 0.15
    with pytest.raises(ValueError, match="Redshift mismatch"):
        join_norm(frame, source)


def test_shared_preparation_uses_embedding_redshift_and_rejects_duplicates(tmp_path):
    path = tmp_path / "embeddings.parquet"
    frame = pd.DataFrame(
        {
            "id": ["9007199254740993"],
            "z": [0.1],
            "Z": [99.0],
            "mask_ratio": [0.2],
            "cond": [np.arange(10, dtype=float)],
        }
    )
    catalogue = pd.DataFrame({"sid": [9007199254740993]})
    frame.to_parquet(path, index=False)
    selected, _ = prepare_split([path], catalogue, ["cond"], ["z"], 0.5)
    assert selected.sid.tolist() == [9007199254740993]
    assert selected.z.tolist() == [0.1]
    np.testing.assert_array_equal(selected.cond.iloc[0], np.arange(10))
    pd.concat([frame, frame]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_split([path], catalogue, ["cond"], ["z"], 0.5)


def test_fresh_volume_embedding_redshift_column(tmp_path):
    """Fresh volume shards go directly into shared preparation without an adapter."""
    path = tmp_path / "volume.parquet"
    pd.DataFrame(
        {
            "id": [9007199254740993],
            "Z": [0.1],
            "y": [[-0.5]],
            "mask_ratio": [0.2],
            "cond": [np.arange(10, dtype=float)],
        }
    ).to_parquet(path, index=False)
    catalogue = pd.DataFrame({"sid": [9007199254740993]})
    selected, _ = prepare_split([path], catalogue, ["cond"], ["z"], 0.5)
    assert selected.sid.tolist() == [9007199254740993]
    assert selected.z.tolist() == [0.1]  # Raw Z, never the standardised condition y.
    np.testing.assert_array_equal(selected.cond.iloc[0], np.arange(10))
