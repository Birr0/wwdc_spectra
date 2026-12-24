"""Explicit checkpoint selection for retrained-Spender embedding runs."""

from pathlib import Path

from wwdc_spectra.inference.modules import (
    create_lightning_loader as create_job_lightning_loader,
)


def create_lightning_loader(cfg):
    """Use a named checkpoint, or delegate job-based selection to the shared helper.

    A named checkpoint must exist. Its filename stem identifies the embedding
    output directory; no Hydra job ID is needed in this case.
    """
    named = cfg.lightning_loader.get("ckpt_path")
    if named:
        path = Path(named)
        if not path.is_file():
            raise FileNotFoundError(f"Named checkpoint {named} does not exist.")
        return cfg, path.stem, None
    return create_job_lightning_loader(cfg)
