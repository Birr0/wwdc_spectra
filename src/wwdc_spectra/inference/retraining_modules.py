"""Explicit checkpoint selection for retrained-Spender embedding runs."""

from pathlib import Path


def create_lightning_loader(cfg):
    """Require an explicit checkpoint and return its filename stem for output naming.

    The configuration already contains the checkpoint path. No checkpoint
    discovery or Hydra job ID is needed.
    """
    named = cfg.lightning_loader.get("ckpt_path")
    if not named:
        raise ValueError("Supply an explicit flow_checkpoint path.")
    path = Path(named)
    if not path.is_file():
        raise FileNotFoundError(f"Named checkpoint {named} does not exist.")
    return cfg, path.stem, None
