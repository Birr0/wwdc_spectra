"""The randomly initialised Spender I must have the published architecture."""

from pathlib import Path

import numpy as np
import pytest
import spender.model
import spender.util
import torch
from spender.model import SpeculatorActivation

from wwdc_spectra.models.spender_retraining import build_spender_i

PUBLISHED = Path.home() / ".cache/torch/hub/checkpoints/spender.sdss.paperI-08798cbc.pt"


def _reference(tmp_path, speculator=True):
    """A minimal stand-in for the published checkpoint's architecture metadata."""
    state = {
        "decoder.wave_rest": torch.linspace(2000, 10000, 5881),
        "decoder.mlp.0.weight": torch.zeros(64, 10),
    }
    if speculator:
        state["decoder.mlp.1.beta"] = torch.zeros(64)
    path = tmp_path / "reference.pt"
    torch.save({"model": state}, path)
    return path


def _decoder_activations(model):
    # Dropout layers (spender < 0.3) or their Identity placeholders (>= 0.3).
    skip = (torch.nn.Linear, torch.nn.Dropout, torch.nn.Identity)
    return [layer for layer in model.decoder.mlp if not isinstance(layer, skip)]


def test_speculator_decoder_when_the_reference_has_one(tmp_path):
    """Spender I uses spender's default SpeculatorActivation decoder."""
    model = build_spender_i(_reference(tmp_path))
    acts = _decoder_activations(model)
    assert len(acts) == 4
    assert all(isinstance(a, SpeculatorActivation) for a in acts)


def test_rejects_a_leakyrelu_reference(tmp_path):
    """Older spender models without beta/gamma are not Spender I."""
    with pytest.raises(ValueError, match="Spender I"):
        build_spender_i(_reference(tmp_path, speculator=False))


def test_weights_are_random_not_published(tmp_path):
    path = _reference(tmp_path)
    a, b = build_spender_i(path), build_spender_i(path)
    assert not torch.equal(a.decoder.mlp[0].weight, b.decoder.mlp[0].weight)


@pytest.mark.skipif(not PUBLISHED.exists(), reason="published Spender I not cached")
def test_published_weights_fit_the_built_architecture():
    """Every published tensor has a same-named, same-shaped slot in our model.

    Two keys differ by design in the current spender code: the encoder's first MLP
    layer no longer takes z as a 257th input, and the instrument grid is a buffer
    of the instrument, not the checkpoint.
    """
    state = torch.load(PUBLISHED, map_location="cpu", weights_only=True)["model"]
    if isinstance(state, list):
        state = state[0]
    ours = build_spender_i(PUBLISHED).state_dict()
    state = dict(state)
    state["encoder.mlp.0.weight"] = state["encoder.mlp.0.weight"][:, :-1]
    mismatched = {
        k
        for k, v in state.items()
        if k != "encoder.instrument.wave_obs"
        and (k not in ours or ours[k].shape != v.shape)
    }
    missing = {k for k in ours if k not in state and "instrument" not in k}
    assert not mismatched
    assert not missing


# --- Backpropagating through the spender decoder ------------------------------
# spender < 0.3 interpolated with torchinterp1d, whose backward pass could not
# train this model (pmelchior/spender#56). 0.3 ships its own autograd interp1d.


@pytest.fixture
def model(tmp_path):
    torch.manual_seed(0)
    return build_spender_i(_reference(tmp_path))


def test_decoder_uses_spenders_own_interp1d():
    """Guards against falling back to a spender that still uses torchinterp1d."""
    assert spender.model.interp1d is spender.util.interp1d
    assert spender.util.interp1d.__module__ == "spender.util"


def test_interp1d_is_linear_interpolation():
    x = torch.linspace(1.0, 10.0, 10)
    y = torch.rand(2, 10, dtype=torch.float64)
    xnew = torch.linspace(1.5, 9.5, 17)
    expected = torch.stack(
        [torch.from_numpy(np.interp(xnew.numpy(), x.numpy(), row.numpy())) for row in y]
    )
    torch.testing.assert_close(spender.util.interp1d(x, y, xnew), expected)


def test_backward_completes(model):
    """The regression that blocked the first training pilot."""
    n = len(model.encoder.instrument.wave_obs)
    x = torch.rand(2, n) + 0.5
    w = torch.ones(2, n)
    loss = model.loss(x, w, z=torch.tensor([0.05, 0.12]), individual=True).mean()
    loss.backward()
    grad = model.encoder.mlp[0].weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.norm() > 0
