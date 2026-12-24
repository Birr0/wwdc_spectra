"""Compatibility import path used by saved retrained-flow configurations."""

from wwdc_spectra.models.retraining_modules import (
    LightningFlowMatching as LightningFlowMatchingBase,
)


class LightningFlowMatching(LightningFlowMatchingBase):
    """Keep the saved Hydra target without changing the flow implementation."""
