"""Spender I reconstruction training and a frozen adapter for the flow models."""

from pathlib import Path

import lightning as L
import torch
from spender import SpectrumAutoencoder
from spender.data.sdss import SDSS
from torch import nn

from wwdc_spectra.data.sdss_retraining import file_sha256


def build_spender_i(
    architecture_checkpoint, *, instrument=None, wave_rest=None, n_latent=10
):
    reference = torch.load(
        architecture_checkpoint, map_location="cpu", weights_only=True
    )
    state = reference["model"]
    if isinstance(state, list):
        state = state[0]
    wave = state["decoder.wave_rest"].clone()
    latent_dim = state["decoder.mlp.0.weight"].shape[1]
    if latent_dim != 10 or len(wave) != 5881:
        raise ValueError("Expected the published 10-dimensional Spender I architecture")
    # Spender I uses SpeculatorActivation, whose learned parameters include beta
    # and gamma. Check that the reference checkpoint contains this as a check.
    if "decoder.mlp.1.beta" not in state:
        raise ValueError("Expected Spender I's SpeculatorActivation decoder")
    return SpectrumAutoencoder(
        SDSS() if instrument is None else instrument,
        wave if wave_rest is None else wave_rest,
        n_latent=n_latent,
        n_hidden=(64, 256, 1024),
        act=None,
    )


class LightningSpenderI(L.LightningModule):
    """Fit both encoder and decoder with the Spender reconstruction objective."""

    def __init__(
        self,
        architecture_checkpoint,
        sample_manifest,
        arm,
        seed,
        lr=1e-3,
        weight_decay=0.0,
    ):
        super().__init__()
        if arm != "volume":
            raise ValueError("Only volume-limited Spender training is supported")
        self.save_hyperparameters()
        self.model = build_spender_i(architecture_checkpoint)
        self.sample_sha256 = file_sha256(sample_manifest)
        self.architecture_sha256 = file_sha256(architecture_checkpoint)

    def _step(self, batch, partition):
        individual = self.model.loss(
            batch["X"],
            batch["weight"],
            z=batch["y"].flatten(),
            individual=True,
        )
        loss = individual.mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite reconstruction loss")
        self.log(
            f"{partition}_loss",
            loss,
            on_step=partition == "train",
            on_epoch=True,
            batch_size=len(individual),
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            f"{partition}_weighted_mse",
            2 * loss,
            on_step=False,
            on_epoch=True,
            batch_size=len(individual),
            sync_dist=True,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.model.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

    def on_save_checkpoint(self, checkpoint):
        checkpoint["sample_sha256"] = self.sample_sha256
        checkpoint["architecture_sha256"] = self.architecture_sha256


class RetrainedSpender(nn.Module):
    """Load the trained volume-limited Spender model and freeze it for flow training.

    Check that the checkpoint records the requested volume-sample label and
    encoder seed, and that its saved hashes match the supplied sample manifest
    and architecture-reference file. Load the trained weights, disable gradients
    and keep the model in evaluation mode, including while the flow is trained.
    """

    def __init__(
        self, checkpoint_path, architecture_checkpoint, sample_manifest, arm, seed
    ):
        super().__init__()
        if arm != "volume":
            raise ValueError("Only volume-limited Spender checkpoints are supported")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        hp = checkpoint["hyper_parameters"]
        if hp["arm"] != arm or hp["seed"] != seed:
            raise ValueError(
                "Encoder checkpoint arm/seed does not match the flow config"
            )
        if checkpoint["sample_sha256"] != file_sha256(sample_manifest):
            raise ValueError("Encoder and flow sample manifests differ")
        if checkpoint["architecture_sha256"] != file_sha256(architecture_checkpoint):
            raise ValueError("Encoder architecture reference changed")
        self.model = build_spender_i(architecture_checkpoint)
        self.model.load_state_dict(
            {
                k.removeprefix("model."): v
                for k, v in checkpoint["state_dict"].items()
                if k.startswith("model.")
            },
            strict=True,
        )
        self.latent_dim = 10
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def encode(self, x):
        return {"z": self.model.encoder(x)}

    @torch.no_grad()
    def decoder(self, z):
        return self.model.decoder(z)
