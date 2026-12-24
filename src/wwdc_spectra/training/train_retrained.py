"""Compatibility entry point for volume-limited training configurations."""

import hydra
from hydra.core.global_hydra import GlobalHydra
from wwdc_spectra.training.train import run_training


@hydra.main(
    version_base=None,
    config_path="../../conf",
    config_name="experiment/spender_I_retrain/train",
)
def main(cfg):
    return run_training(cfg)


if __name__ == "__main__":
    GlobalHydra.instance().clear()
    main()
