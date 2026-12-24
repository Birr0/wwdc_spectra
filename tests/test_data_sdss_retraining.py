"""Spectrum placement in the retraining preparation, against spender's own recipe."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from datasets import Dataset, DatasetDict
from spender.data.sdss import SDSS as SpenderSDSS

import wwdc_spectra.data.sdss_retraining as retraining

GRID = SpenderSDSS._wave_obs.numpy()
L = len(GRID)


def _spectrum(start_bin, n_real, n_pad, z_flux=2.0):
    """A spectrum on the spender grid, padded the way the Hub catalogue pads it:
    lambda = -1, ivar = 0, mask set, and the last real flux value repeated."""
    loglam0 = np.log10(GRID[0]) + start_bin * 1e-4
    wave = 10 ** (loglam0 + 1e-4 * np.arange(n_real))
    flux = np.full(n_real, z_flux, dtype=np.float32)
    ivar = np.ones(n_real, dtype=np.float32)
    mask = np.zeros(n_real, dtype=bool)
    return {
        "lambda": np.concatenate([wave, -np.ones(n_pad)]),
        "flux": np.concatenate([flux, np.full(n_pad, flux[-1])]),
        "ivar": np.concatenate([ivar, np.zeros(n_pad, dtype=np.float32)]),
        "mask": np.concatenate([mask, np.ones(n_pad, dtype=bool)]),
    }


@pytest.fixture
def raw(monkeypatch):
    store = {"train": []}
    monkeypatch.setattr(retraining, "_RAW", store)

    def add(spectrum):
        store["train"].append({"spectrum": spectrum})
        return len(store["train"]) - 1

    return add


def _prepare(row, z=0.1):
    return retraining._prepare_row(("train", row, z, 1.0))


def test_padded_spectrum_prepares(raw):
    row = raw(_spectrum(start_bin=22, n_real=3800, n_pad=30))
    _, _, norm, _, ok = _prepare(row)
    assert ok
    assert norm == pytest.approx(2.0)


def test_padding_does_not_reach_the_grid(raw):
    """Upstream reads unpadded FITS, so bins past the real spectrum stay zero."""
    row = raw(_spectrum(start_bin=22, n_real=3800, n_pad=30))
    x, w, *_ = _prepare(row)
    end = 22 + 3800
    assert np.all(x[end:] == 0)
    assert np.all(w[end:] == 0)
    assert np.all(x[:22] == 0)
    assert np.all(x[22:end] == pytest.approx(1.0))


def test_spectrum_starting_before_the_grid_is_trimmed(raw):
    row = raw(_spectrum(start_bin=-5, n_real=3800, n_pad=10))
    x, *_ = _prepare(row)
    assert np.all(x[: 3800 - 5] == pytest.approx(1.0))
    assert np.all(x[3800 - 5 :] == 0)


def test_spectrum_running_past_the_grid_is_clipped(raw):
    row = raw(_spectrum(start_bin=200, n_real=3800, n_pad=0))
    x, *_ = _prepare(row)
    assert np.all(x[:200] == 0)
    assert np.all(x[200:] == pytest.approx(1.0))


def test_tiny_ivar_is_masked_as_upstream(raw):
    spectrum = _spectrum(start_bin=0, n_real=3800, n_pad=0)
    spectrum["ivar"][100] = 1e-7
    row = raw(spectrum)
    _, w, *_ = _prepare(row)
    assert w[100] == 0
    assert w[101] > 0


def test_matches_spender_placement_on_the_unpadded_spectrum(raw):
    """Same grid placement as spender.data.sdss.SDSS.prepare_spectrum."""
    rng = np.random.default_rng(0)
    spectrum = _spectrum(start_bin=37, n_real=3850, n_pad=12)
    n = 3850
    spectrum["flux"][:n] = rng.uniform(1, 3, n).astype(np.float32)
    spectrum["ivar"][:n] = rng.uniform(0.5, 2, n).astype(np.float32)
    row = raw(spectrum)
    x, w, norm, *_ = _prepare(row, z=0.05)

    # spender's recipe, inlined on the unpadded arrays
    loglam = np.log10(spectrum["lambda"][:n])
    loglam_grid0 = torch.log10(SpenderSDSS._wave_obs[0]).item()
    start = int(np.around((loglam[0] - loglam_grid0) / 1e-4))
    spec = torch.zeros(L)
    wt = torch.zeros(L)
    spec[start : start + n] = torch.from_numpy(spectrum["flux"][:n].astype(np.float32))
    wt[start : start + n] = torch.from_numpy(spectrum["ivar"][:n].astype(np.float32))
    wt[SpenderSDSS._skyline_mask] = 0
    rest = SpenderSDSS._wave_obs / 1.05
    sel = (wt > 0) & (rest > 5300) & (rest < 5850)
    ref_norm = torch.median(spec[sel])

    assert norm == pytest.approx(float(ref_norm))
    np.testing.assert_allclose(x, (spec / ref_norm).numpy(), rtol=1e-6)
    np.testing.assert_allclose(w, (wt * ref_norm**2).numpy(), rtol=1e-5)


# --- Galaxy deduplication in select_candidates ---------------------------------

ARCSEC = 1 / 3600
# Stored BESTOBJIDs were rounded through float64, so unrelated galaxies in one
# field share a value. Every spectrum below carries the same one.
ROUNDED_BESTOBJID = "1237668331491950848"
FILLER = 1000
EBOSS_SPECOBJID = "10599222684436158464"


def _catalogue(tmp_path, rows, mispaired=()):
    """A minimal raw catalogue, crossmatch and k-correct VAC on disk.

    ``rows`` are (split, sid, vac_id, ra, dec); all pass the redshift, magnitude
    and quality cuts, and sids are small so no plate is in the clash list.
    """
    # One isolated filler per split: datasets cannot save an empty split.
    rows = [
        *rows,
        *(
            (split, FILLER + i, FILLER + i, 30.0 * i, -40.0)
            for i, split in enumerate(retraining.SPLITS)
        ),
    ]
    raw = {}
    for split in retraining.SPLITS:
        mine = [r for r in rows if r[0] == split]
        raw[split] = Dataset.from_dict(
            {
                "object_id": [f"b'   {r[1]}'" for r in mine],
                "BESTOBJID": [ROUNDED_BESTOBJID] * len(mine),
                "Z": [0.1] * len(mine),
                "ZWARNING": [0] * len(mine),
                "ra": [float(r[3]) for r in mine],
                "dec": [float(r[4]) for r in mine],
            }
        )
    DatasetDict(raw).save_to_disk(tmp_path / "raw")
    (tmp_path / "xm").mkdir()
    pd.DataFrame(
        {"object_id": [str(r[1]) for r in rows], "VAC_ID": [r[2] for r in rows]}
    ).to_parquet(tmp_path / "xm/x.parquet")
    vac = sorted({r[2] for r in rows})
    (tmp_path / "vac").mkdir()
    pd.DataFrame(
        {
            "VAC_ID": vac,
            "Z": [0.1] * len(vac),
            "ABSMAG_r": [-22.0] * len(vac),
            "KCORRECT_r": [0.0] * len(vac),
        }
    ).to_parquet(tmp_path / "vac/v.parquet")
    # The real list also carries eBOSS IDs above the int64 range.
    listed = [*map(str, mispaired), EBOSS_SPECOBJID]
    pd.DataFrame({"plate": [0] * len(listed), "stored_specobjid": listed}).to_csv(
        tmp_path / "clash.csv", index=False
    )
    return (tmp_path / "raw", tmp_path / "xm", tmp_path / "vac", tmp_path / "clash.csv")


def _selected(tmp_path, rows, **kwargs):
    mispaired = kwargs.pop("mispaired", ())
    paths = _catalogue(tmp_path, rows, mispaired)
    _, frame, *_ = retraining.select_candidates(*paths, **kwargs)
    kept = dict(zip(frame.sid, frame.split, strict=True))
    return {sid: split for sid, split in kept.items() if sid < FILLER}


def test_rounded_bestobjid_does_not_merge_distinct_galaxies(tmp_path):
    """Regression: grouping on the rounded BESTOBJID dropped half the sample."""
    rows = [
        ("train", 1, 10, 150.0, 2.0),
        ("test", 2, 20, 150.1, 2.0),
        ("val", 3, 30, 150.0, 2.1),
    ]
    assert _selected(tmp_path, rows) == {1: "train", 2: "test", 3: "val"}


def test_shared_vac_id_across_splits_is_dropped(tmp_path):
    rows = [
        ("train", 1, 10, 150.0, 2.0),
        ("test", 2, 10, 150.0, 2.0),
        ("train", 3, 30, 151.0, 2.0),
    ]
    assert _selected(tmp_path, rows) == {3: "train"}


def test_shared_vac_id_within_a_split_keeps_one(tmp_path):
    rows = [("train", 2, 10, 150.0, 2.0), ("train", 1, 10, 150.0, 2.0)]
    assert _selected(tmp_path, rows) == {1: "train"}


def test_close_pair_with_distinct_vac_ids_across_splits_is_dropped(tmp_path):
    rows = [
        ("train", 1, 10, 150.0, 2.0),
        ("test", 2, 20, 150.0, 2.0 + ARCSEC),
        ("train", 3, 30, 151.0, 2.0),
    ]
    assert _selected(tmp_path, rows) == {3: "train"}


def test_close_pair_within_a_split_keeps_one(tmp_path):
    rows = [("train", 2, 10, 150.0, 2.0), ("train", 1, 20, 150.0, 2.0 + ARCSEC)]
    assert _selected(tmp_path, rows) == {1: "train"}


def test_listed_mispaired_spectrum_is_excluded(tmp_path):
    rows = [("train", 1, 10, 150.0, 2.0), ("train", 2, 20, 151.0, 2.0)]
    assert _selected(tmp_path, rows, mispaired=[1]) == {2: "train"}


def test_unlisted_spectrum_on_an_affected_plate_is_kept(tmp_path):
    """Rows from the plate's first plugging were read correctly; only listed rows go."""
    plate = 1234
    listed, same_plate = (plate << 50) + 1, (plate << 50) + 2
    rows = [("train", listed, 10, 150.0, 2.0), ("val", same_plate, 20, 151.0, 2.0)]
    _, frame, *_ = retraining.select_candidates(
        *_catalogue(tmp_path, rows, mispaired=[listed])
    )
    assert set(frame.sid) & {listed, same_plate} == {same_plate}


def test_mispaired_exclusion_can_be_disabled(tmp_path):
    rows = [("train", 1, 10, 150.0, 2.0)]
    assert _selected(tmp_path, rows, mispaired=[1], exclude_mispaired=False) == {
        1: "train"
    }


def test_position_groups_chain_and_respect_the_radius():
    dec = np.array([0.0, 2.5, 5.0, 60.0]) * ARCSEC
    groups = retraining.position_groups(np.zeros(4), dec, radius_arcsec=3.0)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_position_groups_use_angular_separation_at_high_dec():
    # 0.01 deg of RA at dec 89.9 is ~0.06 arcsec on the sky.
    groups = retraining.position_groups(
        np.array([10.0, 10.01]), np.array([89.9, 89.9]), radius_arcsec=1.0
    )
    assert groups[0] == groups[1]


def test_position_groups_reject_missing_coordinates():
    with pytest.raises(ValueError, match="coordinates"):
        retraining.position_groups(
            np.array([1.0, np.nan]), np.zeros(2), radius_arcsec=3.0
        )


# ---------------------------------------------------------------------------
# RetrainingSpectra: the condition and the catalogue's processing_fn
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_dir(tmp_path):
    """A two-galaxy sample directory with the files RetrainingSpectra checks."""
    rows = pd.DataFrame(
        {
            "sid": [11, 12],
            "Z": [0.08, 0.14],
            "ABSMAG_r": [-21.0, -21.5],
            "mask_ratio": [0.1, 0.2],
            "arm": ["volume", "volume"],
            "split": ["val", "val"],
            "cache_row": [0, 1],
        }
    )
    rows.to_parquet(tmp_path / "samples.parquet", index=False)
    np.save(tmp_path / "flux.npy", np.ones((2, 4), dtype=np.float32))
    np.save(tmp_path / "weight.npy", np.ones((2, 4), dtype=np.float32))
    audit = {
        "samples_sha256": retraining.file_sha256(tmp_path / "samples.parquet"),
        "cache_shape": [2, 4],
    }
    (tmp_path / "audit.json").write_text(json.dumps(audit))
    return tmp_path


def _catalog(fn):
    return {
        "variables": {"Z": {"name": "redshift", "size": 1, "processing_fn": fn}},
        "drop_variables": [],
    }


class TestRetrainingSpectraCondition:
    def test_raw_redshift_by_default(self, sample_dir):
        ds = retraining.RetrainingSpectra(sample_dir, "volume", "val")
        assert ds[1]["y"].item() == pytest.approx(0.14)

    def test_raw_redshift_when_no_processing_fn(self, sample_dir):
        ds = retraining.RetrainingSpectra(
            sample_dir, "volume", "val", y_catalog=_catalog(None)
        )
        assert ds[1]["y"].item() == pytest.approx(0.14)

    def test_processing_fn_applied_to_y_only(self, sample_dir):
        """The flow's condition is transformed; the catalogue keeps the raw
        redshift, which the autoencoder needs for redshifting."""
        ds = retraining.RetrainingSpectra(
            sample_dir, "volume", "val", y_catalog=_catalog(lambda z: 10 * z)
        )
        item = ds[1]
        assert item["y"].item() == pytest.approx(1.4)
        assert item["y"].shape == (1,)
        assert float(item["catalog"]["Z"]) == pytest.approx(0.14)

    def test_rejects_other_conditioning_variables(self, sample_dir):
        catalog = _catalog(None)
        catalog["variables"]["ABSMAG_r"] = {"size": 1, "processing_fn": None}
        with pytest.raises(ValueError, match="only conditions on Z"):
            retraining.RetrainingSpectra(sample_dir, "volume", "val", y_catalog=catalog)


def test_standardise():
    z = torch.tensor([0.05, 0.1135, 0.15])
    torch.testing.assert_close(
        retraining.standardise(z, mean=0.1135, std=0.0278), (z - 0.1135) / 0.0278
    )


def test_prepare_only_volume_rows_with_aligned_spectral_cache(tmp_path, monkeypatch):
    """Omit control candidates without changing split membership or cache alignment."""
    rows = pd.DataFrame({
        'sid': [11, 12, 13, 14, 15],
        'VAC_ID': [11, 12, 13, 14, 15],
        'position_group': [0, 1, 2, 3, 4],
        'split': ['train', 'train', 'val', 'test', 'train'],
        'source_row': [0, 1, 0, 0, 2],
        'Z': [0.10, 0.11, 0.12, 0.13, 0.14],
        'ABSMAG_r': [-22., -19., -22., -22., -22.],
        'volume': [True, False, True, True, True],
        'cache_row': [0, 1, 2, 3, 4],
    })
    from types import SimpleNamespace
    raw = {split: SimpleNamespace(_fingerprint=split) for split in retraining.SPLITS}
    monkeypatch.setattr(retraining, 'select_candidates', lambda *a, **k: (raw, rows, {}, [], -21.))
    monkeypatch.setattr(retraining.SpenderSDSS, '_wave_obs', torch.arange(4))
    processed = []

    def prepare_row(record):
        split, source_row, z, mask_limit = record
        processed.append((split, source_row))
        good = source_row != 2
        return np.full(4, z, dtype=np.float32), np.ones(4, dtype=np.float32), 1., 0.1, good

    class SerialPool:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def map(self, fn, records, **kwargs):
            return map(fn, records)

    monkeypatch.setattr(retraining, '_prepare_row', prepare_row)
    monkeypatch.setattr(retraining, 'ProcessPoolExecutor', SerialPool)
    clashes = tmp_path / 'clashes.csv'
    clashes.write_text('stored_specobjid\n')
    output = tmp_path / 'prepared'
    retraining.prepare_samples('unused', 'unused', 'unused', clashes, output)
    selected = pd.read_parquet(output / 'samples.parquet')
    assert selected.sid.tolist() == [11, 13, 14]
    assert selected.split.tolist() == ['train', 'val', 'test']
    assert selected.arm.eq('volume').all()
    assert ('train', 1) not in processed
    assert len(processed) == 4
    flux = np.load(output / 'flux.npy')
    np.testing.assert_allclose(flux[selected.cache_row, 0], selected.Z)
    audit = json.loads((output / 'audit.json').read_text())
    assert 'sample_seed' not in audit
    assert audit['final_counts'] == {'volume': {'train': 1, 'val': 1, 'test': 1}}
    assert audit['samples_sha256'] == retraining.file_sha256(output / 'samples.parquet')


def test_legacy_manifest_keeps_volume_rows_only(sample_dir):
    """Historical control rows may remain in saved manifests without being loaded."""
    path = sample_dir / 'samples.parquet'
    rows = pd.read_parquet(path)
    pd.concat([rows, rows.assign(arm='flux')], ignore_index=True).to_parquet(path, index=False)
    audit_path = sample_dir / 'audit.json'
    audit = json.loads(audit_path.read_text())
    audit['samples_sha256'] = retraining.file_sha256(path)
    audit_path.write_text(json.dumps(audit))
    dataset = retraining.RetrainingSpectra(sample_dir, 'volume', 'val')
    assert dataset.rows.sid.tolist() == [11, 12]
    with pytest.raises(ValueError, match='Only the volume-limited'):
        retraining.RetrainingSpectra(sample_dir, 'flux', 'val')
