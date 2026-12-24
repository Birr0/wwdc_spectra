import logging
import os

import hydra
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch import seed_everything
from omegaconf import OmegaConf

from wwdc_spectra.training.modules import track_weights

log = logging.getLogger(__name__)


def run_training(cfg):
    """Fit a configured model using the supplied train/validation/test loaders.

    Record configuration with the Trainer loggers and optionally evaluate the
    requested test checkpoint. Dataset preparation and model losses stay in
    their configured components.
    """
    seed_everything(cfg.seed, workers=True)
    job_id = (
        OmegaConf.select(HydraConfig.get(), "job.id", default="local")
        if HydraConfig.initialized()
        else "local"
    )

    try:
        data = hydra.utils.instantiate(cfg.data.loader)
        data.setup()
        train_dataloader = data.train_dataloader()
        val_dataloader = data.val_dataloader()
        test_dataloader = data.test_dataloader()

        log.info("Data loaders initialized.")
    except Exception as e:
        msg = f"Error in instantiating the data loader: {e}."
        log.error(msg)
        raise Exception(msg) from e

    try:
        if "run_id" in cfg:
            msg = f"Resuming training from run_id: {cfg.run_id}."
            log.info(msg)
            if os.path.exists(f"{cfg.paths.experiment_path}/ckpts/{cfg.run_id}.ckpt"):
                OmegaConf.update(
                    cfg,
                    "lightning_loader.vae_ckpt_path",
                    f"{cfg.paths.experiment_path}/ckpts/{cfg.run_id}.ckpt",
                )
        lightning_loader = hydra.utils.instantiate(cfg.lightning_loader)
        log.info("Lightning loader initialized.")
    except Exception as e:
        msg = f"Error in instantiating the lightning loader: {e}."
        log.error(msg)
        raise Exception(msg) from e

    try:
        if "run_id" in cfg:
            OmegaConf.update(cfg, "logger.wandb.id", f"{cfg.run_id}")
            OmegaConf.update(cfg, "logger.wandb.resume", "must", force_add=True)
        trainer = hydra.utils.instantiate(cfg.trainer)
        log.info("Trainer initialized.")
    except Exception as e:
        msg = f"Error in instantiating the trainer: {e}."
        log.error(msg)
        raise Exception(msg) from e

    try:
        normalisation = {
            split: dataset.normalisation_stats
            for split, dataset in data.datasets.items()
            if hasattr(dataset, "normalisation_stats")
        }
        if normalisation:
            OmegaConf.update(cfg, "normalisation", normalisation, force_add=True)
        # Use the logger instances already attached to Trainer, so configuration
        # and metrics belong to the same W&B run.
        for logger in trainer.loggers:
            logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
        log.info("Training logger hyperparameters recorded.")
    except Exception as e:
        msg = f"Error recording training hyperparameters: {e}."
        log.error(msg)
        raise Exception(msg) from e

    try:
        trainer.fit(
            model=lightning_loader,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
            ckpt_path=cfg.trainer_ckpt_path if cfg.trainer_ckpt_path else None,
        )
        log.info("Model fitting completed.")

    except Exception as e:
        msg = f"Failed to train the model for job: {job_id}. \
         The following is the cause of the error: {e}."
        log.error(msg)
        raise Exception(msg) from e

    try:
        if cfg.get("test_after_fit", True):
            trainer.test(
                model=lightning_loader,
                dataloaders=test_dataloader,
                ckpt_path=cfg.get("test_checkpoint", None),
            )
            log.info("Model testing completed.")
        else:
            log.info("Held-out testing deferred by experiment configuration.")

    except Exception as e:
        msg = f"Failed to test the model for job: {job_id}. \
         The following is the cause of the error: {e}."
        log.error(msg)
        raise Exception(msg) from e

    try:
        metadata_id = (
            job_id
            if OmegaConf.select(cfg, "sample_dir") is not None
            else OmegaConf.select(cfg, "logger.wandb.id", default=job_id)
        )
        track_weights(cfg, metadata_id)
        log.info("Weights tracking on local machine completed.")
    except Exception as e:
        msg = f"Failed to track the weights for job: {job_id}. \
         The following is the cause of the error: {e}."
        log.error(msg)
        raise Exception(msg) from e
    return


@hydra.main(
    version_base=None,
    config_path="../../conf",
    config_name="experiment/spender_I_flow/train",
)
def main(cfg):
    """Run the shared trainer with the original-flow default configuration."""
    return run_training(cfg)


if __name__ == "__main__":
    GlobalHydra.instance().clear()
    main()
