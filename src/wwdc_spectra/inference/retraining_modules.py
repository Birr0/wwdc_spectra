"""Compatibility helper for explicit retrained-flow checkpoints."""

from wwdc_spectra.inference.modules import create_lightning_loader as select_checkpoint


def create_lightning_loader(cfg):
    """Require the path used by retrained-flow configurations, then use shared selection."""
    if not cfg.lightning_loader.get("ckpt_path"):
        raise ValueError("Supply an explicit flow_checkpoint path.")
    return select_checkpoint(cfg)
