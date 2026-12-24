"""Protect recipe differences while sharing the flow implementation."""

from pathlib import Path

import pytest
import torch
import yaml

from wwdc_spectra.models.model import LightningFlowMatching
from wwdc_spectra.models.retraining_modules import LightningFlowMatching as LegacyFlow


class Encoder(torch.nn.Module):
    def __init__(self, dictionary=False):
        super().__init__()
        self.linear = torch.nn.Linear(10, 10)
        self.dictionary = dictionary

    def encode(self, spectra):
        latent = self.linear(spectra)
        return {"z": latent} if self.dictionary else latent


def settings():
    return dict(
        lr=1e-4,
        batch_size=4,
        code_dim=10,
        hidden_dim=16,
        catalog={"variables": {"Z": {"size": 1}}, "drop_variables": []},
        n_layers=3,
        n_steps=10,
    )


@pytest.mark.parametrize("independent", [False, True])
def test_noise_pairing_and_time_pairing_are_preserved(independent):
    flow = LightningFlowMatching(Encoder(), **settings(), independent_noise=independent)
    positions, times, velocities, prior = flow._training_path(
        torch.zeros(4, 10), torch.zeros(4, 1)
    )
    assert torch.equal(times[:4], times[4:])
    assert torch.equal(positions[:4], positions[4:]) is not independent
    assert torch.equal(velocities[:4], velocities[4:]) is not independent
    assert prior is None


@pytest.mark.parametrize("prior", [False, True])
def test_legacy_volume_target_and_shared_target_have_identical_gradients(prior):
    common = settings() | dict(
        use_conditional_prior=prior, max_beta=0.4 if prior else 0.0
    )
    torch.manual_seed(17)
    legacy = LegacyFlow(Encoder(dictionary=True), **common)
    torch.manual_seed(17)
    shared = LightningFlowMatching(
        Encoder(dictionary=True),
        **common,
        independent_noise=True,
        freeze_encoder=True,
        log_loss_components=True,
    )
    for key, tensor in legacy.state_dict().items():
        assert torch.equal(tensor, shared.state_dict()[key]), key
    batch = {"X": torch.randn(4, 10), "y": torch.randn(4, 1)}
    losses = []
    for flow in (legacy, shared):
        flow.log = lambda *args, **kwargs: None
        if prior:
            flow.get_beta = lambda: 0.4
        torch.manual_seed(29)
        loss = flow.base_step(batch, "train")
        loss.backward()
        losses.append(loss)
        assert not any(
            parameter.requires_grad for parameter in flow.base_model.parameters()
        )
    assert torch.equal(*losses)
    for (name, before), (other, after) in zip(
        legacy.vf.named_parameters(), shared.vf.named_parameters(), strict=True
    ):
        assert name == other
        torch.testing.assert_close(before.grad, after.grad, rtol=0, atol=0)


def test_tuple_and_dictionary_interfaces_do_not_change_shared_noise_recipe():
    torch.manual_seed(17)
    tuples = LightningFlowMatching(Encoder(), **settings())
    torch.manual_seed(17)
    dictionaries = LightningFlowMatching(Encoder(dictionary=True), **settings())
    spectra, condition = torch.randn(4, 10), torch.randn(4, 1)
    losses = []
    for flow, batch in [
        (tuples, (spectra, condition)),
        (dictionaries, {"X": spectra, "y": condition}),
    ]:
        flow.log = lambda *args, **kwargs: None
        torch.manual_seed(29)
        losses.append(flow.base_step(batch, "train"))
    assert torch.equal(*losses)


def test_volume_configuration_explicitly_selects_its_recipe():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "src/conf/experiment/spender_I_retrained_flow/model.yaml").read_text()
    )["lightning_loader"]
    assert config["_target_"] == "wwdc_spectra.models.model.LightningFlowMatching"
    assert config["independent_noise"] is True
    assert config["freeze_encoder"] is True
    assert config["log_loss_components"] is True
    assert config["use_conditional_prior"] is False
    assert config["unconditional_loss_weight"] == 0.5
    assert config["n_layers"] == 3
    assert config["n_steps"] == 10
