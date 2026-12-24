"""Compatibility constructors for saved volume-flow configurations.

The network, loss, optimiser and inference implementation live in model.py.
These wrappers retain the defaults and argument order of older configurations.
New volume training selects the shared class directly with explicit settings.
"""

from wwdc_spectra.models.model import ConditionalPrior as ConditionalPrior
from wwdc_spectra.models.model import LightningFlowMatching as SharedFlow
from wwdc_spectra.models.model import VelocityField as SharedVelocityField


class VelocityField(SharedVelocityField):
    """Preserve the historical optional-prior default for direct imports."""

    def __init__(
        self,
        code_dim,
        hidden_dim,
        conditional_dim,
        n_layers=3,
        use_conditional_prior=True,
    ):
        super().__init__(
            code_dim,
            hidden_dim,
            conditional_dim,
            n_layers,
            use_conditional_prior=use_conditional_prior,
        )


class LightningFlowMatching(SharedFlow):
    """Preserve volume-flow defaults while delegating all calculations."""

    def __init__(
        self,
        base_model,
        lr,
        batch_size,
        code_dim,
        hidden_dim,
        catalog,
        n_steps=20,
        ckpt_path=None,
        method="midpoint",
        base_model_ckpt_path=None,
        beta_start_step=0,
        beta_warmup_steps=10000,
        max_beta=1.0,
        n_layers=2,
        use_conditional_prior=True,
        unconditional_loss_weight=0.5,
    ):
        super().__init__(
            base_model=base_model,
            lr=lr,
            batch_size=batch_size,
            code_dim=code_dim,
            hidden_dim=hidden_dim,
            catalog=catalog,
            n_steps=n_steps,
            ckpt_path=ckpt_path,
            method=method,
            n_layers=n_layers,
            independent_noise=True,
            freeze_encoder=True,
            log_loss_components=True,
            use_conditional_prior=use_conditional_prior,
            unconditional_loss_weight=unconditional_loss_weight,
            base_model_ckpt_path=base_model_ckpt_path,
            beta_start_step=beta_start_step,
            beta_warmup_steps=beta_warmup_steps,
            max_beta=max_beta,
        )
