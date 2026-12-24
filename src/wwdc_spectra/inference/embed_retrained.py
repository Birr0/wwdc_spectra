"""Compatibility entry point for retrained-Spender embedding configurations."""

import hydra
from hydra.core.global_hydra import GlobalHydra

from wwdc_spectra.inference.embed import run_embedding


@hydra.main(
    version_base=None,
    config_path="../../conf",
    config_name="experiment/spender_I_retrained_flow/embed",
)
def main(cfg):
    return run_embedding(cfg, shard_batches=True, require_checkpoint=True)


if __name__ == "__main__":
    GlobalHydra.instance().clear()
    main()
