"""Shared SDSS processing and separately applied sample selection."""

import os

os.environ.setdefault("DATA_ROOT", "/tmp/unused-wwdc-test-data")

import numpy as np
import pytest
from spender.data.sdss import SDSS as SpenderSDSS

from wwdc_spectra.data.sdss import SDSS
from wwdc_spectra.data import sdss_retraining as retraining
from wwdc_spectra.data.spectrum_preparation import prepare_spectrum


def spectrum():
    wave = SpenderSDSS._wave_obs.numpy().copy()
    return dict(
        flux=np.full(len(wave), 2.0, dtype=np.float32),
        ivar=np.ones(len(wave), dtype=np.float32),
        wavelengths=wave,
        mask=np.zeros(len(wave), dtype=bool),
    )


def prepare(values):
    flux, weight, norm, rest, _ = prepare_spectrum(
        **values,
        z=0.1,
        wave_obs=SpenderSDSS._wave_obs,
        skyline_mask=SpenderSDSS._skyline_mask,
    )
    return (
        flux.numpy(),
        weight.numpy(),
        float(norm),
        rest.numpy(),
        float((weight == 0).sum() / len(weight)),
    )


def test_shared_processor_and_retraining_agree_with_bad_pixels_and_padding(monkeypatch):
    values = spectrum()
    values["flux"][1800] = np.nan
    values["ivar"][1801] = 1e-7
    values["ivar"][1802] = np.inf
    values["mask"][1803] = True
    values["wavelengths"][-10:] = -1
    values["ivar"][-10:] = 0
    values["mask"][-10:] = True
    shared_outputs = prepare(values)
    raw_values = {
        ("lambda" if key == "wavelengths" else key): value
        for key, value in values.items()
    }
    monkeypatch.setattr(retraining, "_RAW", {"train": [{"spectrum": raw_values}]})
    x, w, norm, _, ok = retraining._prepare_row(("train", 0, 0.1, 1.0))
    assert ok
    np.testing.assert_array_equal(x, shared_outputs[0])
    np.testing.assert_array_equal(w, shared_outputs[1])
    assert norm == shared_outputs[2] == 2.0
    assert np.isfinite(x).all()
    assert (w[[1800, 1802, 1803]] == 0).all()
    assert w[1801] > 0  # The original loader has no tiny-ivar cutoff.


def test_mask_threshold_is_only_applied_by_selection(monkeypatch):
    values = spectrum()
    values["mask"][:1800] = True
    x, _, norm, _, ratio = prepare(values)
    assert norm == 2.0 and np.any(x)
    raw_values = {
        ("lambda" if key == "wavelengths" else key): value
        for key, value in values.items()
    }
    monkeypatch.setattr(retraining, "_RAW", {"train": [{"spectrum": raw_values}]})
    assert retraining._prepare_row(("train", 0, 0.1, ratio))[-1]
    rejected = retraining._prepare_row(("train", 0, 0.1, ratio - 0.001))
    assert not rejected[-1]
    assert not rejected[0].any()


@pytest.mark.parametrize("level", [0.0, -2.0])
def test_nonpositive_normalisation_is_rejected_by_selection(monkeypatch, level):
    values = spectrum()
    values["flux"][:] = level
    assert prepare(values)[2] == level
    raw_values = {
        ("lambda" if key == "wavelengths" else key): value
        for key, value in values.items()
    }
    monkeypatch.setattr(retraining, "_RAW", {"train": [{"spectrum": raw_values}]})
    assert not retraining._prepare_row(("train", 0, 0.1, 1.0))[-1]


def test_inputs_are_not_modified():
    values = spectrum()
    values["mask"][0] = True
    before = {key: value.copy() for key, value in values.items()}
    prepare(values)
    for key in values:
        np.testing.assert_array_equal(values[key], before[key])


def test_original_loader_preserves_catalogue_padding():
    values = spectrum()
    values["wavelengths"][-10:] = -1
    values["ivar"][-10:] = 0
    values["mask"][-10:] = True
    original = SDSS.__new__(SDSS)
    original._wave_obs = SpenderSDSS._wave_obs
    original._skyline_mask = SpenderSDSS._skyline_mask
    flux, weight, norm, _, _ = original.prepare_spectrum(**values, z=0.1)
    assert norm.item() == 2.0
    np.testing.assert_array_equal(flux[-10:].numpy(), np.ones(10))
    np.testing.assert_array_equal(weight[-10:].numpy(), np.zeros(10))
    # Both callers now retain finite padding, following the original loader.
    np.testing.assert_array_equal(prepare(values)[0], flux.numpy())
    np.testing.assert_array_equal(prepare(values)[1], weight.numpy())
