import json
import pandas as pd
import pytest
import test_prepare_physical_probes as preparation_tests

prepare = preparation_tests.prepare


def test_combined_and_existing_prepared_routes_agree(tmp_path):
    catalogue, ids = preparation_tests.PreparationTests().make_sources(tmp_path)
    volume = tmp_path / "volume.parquet"
    rows = []
    # Include the second catalogue-matched row in each split; flux removes it.
    for i, split in enumerate(prepare.SPLITS):
        shard = tmp_path / "embeddings" / split / "0.parquet"
        frame = pd.read_parquet(shard)
        frame.loc[1, "mask_ratio"] = 0.2
        frame.to_parquet(shard, index=False)
        rows.extend(
            [
                dict(sid=int(ids[4 * i]), Z=0.1, norm=10.0, split=split, arm="volume"),
                dict(
                    sid=int(ids[4 * i + 1]), Z=0.1, norm=0.0, split=split, arm="volume"
                ),
            ]
        )
    pd.DataFrame(rows).to_parquet(volume, index=False)
    common = dict(representations=["cond"], targets=["lgm_tot_p50", "z"])
    baseline = tmp_path / "baseline"
    prepare.prepare_inputs(tmp_path / "embeddings", [catalogue], baseline, **common)
    combined = tmp_path / "combined"
    result = prepare.prepare_inputs(
        tmp_path / "embeddings", [catalogue], combined, volume_samples=volume, **common
    )
    reused = tmp_path / "reused"
    prepare.prepare_inputs(
        None,
        None,
        reused,
        prepared_root=baseline,
        include_flux=True,
        volume_samples=volume,
        **common,
    )
    assert result["status"] == "complete"
    assert result["include_flux"] is True
    for i, split in enumerate(prepare.SPLITS):
        first = pd.read_parquet(combined / f"{split}_prepared.parquet")
        second = pd.read_parquet(reused / f"{split}_prepared.parquet")
        pd.testing.assert_frame_equal(first, second)
        assert first.sid.tolist() == [ids[4 * i]]
        assert first.norm.tolist() == [10.0]
        assert first.lgm_tot_p50.tolist() == [
            -9999.0
        ]  # Target filtering stays downstream.
        audit = result["splits"][split]["flux_normalisation"]
        assert audit["invalid_normalisation"] == 1
        assert audit["source"]["sha256"] == prepare.sha256(volume)


def test_original_source_joins_through_same_path(tmp_path, monkeypatch):
    catalogue, ids = preparation_tests.PreparationTests().make_sources(tmp_path)
    calls = []

    def original_source(split, volume_samples):
        assert volume_samples is None
        i = prepare.SPLITS.index(split)
        calls.append(split)
        return pd.DataFrame(dict(sid=[ids[4 * i]], z_source=[0.1], norm=[50.0])), {
            "cache": "fixture"
        }

    monkeypatch.setattr(prepare, "normalisation_source", original_source)
    result = prepare.prepare_inputs(
        tmp_path / "embeddings",
        [catalogue],
        tmp_path / "output",
        representations=["cond"],
        targets=["z"],
        include_flux=True,
    )
    assert calls == list(prepare.SPLITS)
    assert result["status"] == "complete"


def test_redshift_mismatch_marks_preparation_failed(tmp_path):
    catalogue, ids = preparation_tests.PreparationTests().make_sources(tmp_path)
    volume = tmp_path / "volume.parquet"
    pd.DataFrame(
        dict(sid=[ids[0]], Z=[0.9], norm=[1.0], split=["train"], arm=["volume"])
    ).to_parquet(volume)
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="Redshift mismatch"):
        prepare.prepare_inputs(
            tmp_path / "embeddings",
            [catalogue],
            out,
            representations=["cond"],
            targets=["z"],
            include_flux=True,
            volume_samples=volume,
        )
    assert json.loads((out / "manifest.json").read_text())["status"] == "failed"
