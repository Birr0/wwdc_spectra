from collections.abc import Mapping
import warnings

import torch
import torch.nn as nn
import lightning as L

from torch import Tensor
from wwdc_spectra.models.modules import get_conditional_len, BaseModel
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.solver import ODESolver
from wwdc_spectra.models.flow_components import (
    AdaLN,
    ConditionEmbedder,
    TimestepEmbedder,
    WrappedModel,
)

from timm.layers import trunc_normal_
from huggingface_hub import PyTorchModelHubMixin


class ConditionalPrior(nn.Module):
    def __init__(self, cond_dim: int, hidden_dim: int, code_dim: int):
        super().__init__()
        # self.code_dim = code_dim
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * code_dim),
        )
        self._init_weights()

    def _init_weights(self):
        final_layer = self.net[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward(self, y: Tensor) -> Tensor:
        # return mu = 0, logvar=0
        mu, logvar = self.net(y).chunk(2, dim=-1)
        return mu, logvar


class VelocityField(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        code_dim,
        hidden_dim,
        conditional_dim,
        n_layers,
        use_conditional_prior=False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.time_dim = 1

        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.input_proj = nn.Linear(code_dim, hidden_dim)

        self.act = nn.SiLU()
        self.ada_lns = nn.ModuleList(
            [AdaLN(hidden_dim, hidden_dim) for _ in range(n_layers)]
        )
        self.linears = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)]
        )
        self.out_proj = nn.Linear(hidden_dim, code_dim)

        self.cond_embed = ConditionEmbedder(conditional_dim, hidden_dim)
        self.null_y = nn.Embedding(
            num_embeddings=1,
            embedding_dim=conditional_dim,
        )
        self.conditional_prior = (
            ConditionalPrior(conditional_dim, hidden_dim, code_dim)
            if use_conditional_prior
            else None
        )

    def forward(self, x_t: Tensor, t: Tensor, y: Tensor):
        t_embed = self.t_embedder(t).flatten(start_dim=1)
        y_embed = self.cond_embed(y)

        x = self.input_proj(x_t)
        c = t_embed + y_embed

        for adaln, lin in zip(self.ada_lns, self.linears):
            identity = x
            modulated, gate = adaln(x, c)  # replace with c here.
            x = self.act(lin(modulated))
            x = identity + gate * x
        return self.out_proj(x)


class LightningFlowMatching(L.LightningModule):
    """Train a conditional flow over a fixed encoder's latent representations.

    Tuple batches and tensor encoder outputs support the original Spender model;
    dictionary batches and ``{"z": latents}`` outputs support retrained Spender.
    ``independent_noise=False`` preserves the flux-limited model's paired noise.
    Volume training explicitly enables independent noise and encoder freezing.
    """

    def __init__(
        self,
        base_model: BaseModel,
        lr,
        batch_size,
        code_dim,
        hidden_dim,
        catalog,
        n_steps=10,
        n_layers=3,
        ckpt_path: str | None = None,
        method="midpoint",
        *,
        independent_noise=False,
        freeze_encoder=False,
        log_loss_components=False,
        use_conditional_prior=False,
        unconditional_loss_weight=0.5,
        base_model_ckpt_path=None,
        beta_start_step=0,
        beta_warmup_steps=10000,
        max_beta=0.0,
    ):
        super().__init__()
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.lr = lr
        self.cond_dim = get_conditional_len(catalog)
        self.drop_variables = catalog["drop_variables"]
        self.n_layers = n_layers
        self.independent_noise = independent_noise
        self.log_loss_components = log_loss_components
        self.use_conditional_prior = use_conditional_prior
        if not 0.0 <= unconditional_loss_weight <= 1.0:
            raise ValueError("unconditional_loss_weight must be in [0, 1]")
        if use_conditional_prior and not independent_noise:
            raise ValueError("A conditional prior requires independent_noise=True")
        self.unconditional_loss_weight = float(unconditional_loss_weight)
        self.beta_start_step = beta_start_step
        self.beta_warmup_steps = beta_warmup_steps
        self.max_beta = max_beta
        if not use_conditional_prior and max_beta != 0.0:
            warnings.warn(
                "max_beta has no effect when use_conditional_prior=False; "
                "the KL term is omitted.",
                UserWarning,
                stacklevel=2,
            )

        self.vf = VelocityField(
            code_dim,
            hidden_dim,
            self.cond_dim,
            n_layers,
            use_conditional_prior=use_conditional_prior,
        )
        self.vf.apply(self._init_weights)
        self.base_model = base_model
        if base_model_ckpt_path:
            state = torch.load(base_model_ckpt_path)["state_dict"]
            self.base_model.load_state_dict(
                {key.replace("vae.", "", 1): value for key, value in state.items()}
            )
        if freeze_encoder:
            self.base_model.eval()
            self.base_model.requires_grad_(False)

        if ckpt_path:
            self.vf_state_dict = torch.load(ckpt_path)["state_dict"]
            self.load_state_dict(self.vf_state_dict, strict=False)
            self.wrapped_vf = WrappedModel(self.vf)
            self.n_steps = n_steps
            self.solver = ODESolver(velocity_model=self.wrapped_vf)
        self.path = AffineProbPath(scheduler=CondOTScheduler())
        self.method = method
        self.step_size = 1.0 / n_steps

    @property
    def T(self):
        return torch.tensor([1.0, 0.0], device=self.device)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            nn.init.constant_(module.bias, 0)

    def configure_optimizers(self):
        return torch.optim.AdamW(list(self.vf.parameters()), lr=self.lr)

    def get_beta(self):
        """Return the optional conditional-prior KL weight at this training step."""
        if self.global_step < self.beta_start_step:
            return 0.0
        elapsed = self.global_step - self.beta_start_step
        if elapsed < self.beta_warmup_steps:
            return self.max_beta * (elapsed / self.beta_warmup_steps)
        return self.max_beta

    def _encode(self, spectra):
        encoded = self.base_model.encode(spectra)
        return encoded["z"] if isinstance(encoded, Mapping) else encoded

    def _training_path(self, latents, condition):
        """Preserve each recipe's noise draws, interpolation and time sampling."""
        batch_size = latents.shape[0]
        prior = None
        if self.independent_noise:
            if self.use_conditional_prior:
                mean, log_variance = self.vf.conditional_prior(condition)
                noise = torch.randn_like(latents)
                conditional_noise = mean + torch.exp(0.5 * log_variance) * noise
                prior = (mean, log_variance)
            else:
                conditional_noise = torch.randn_like(latents)
            unconditional_noise = torch.randn_like(latents)
            targets = torch.cat([latents, latents], dim=0)
            starting_noise = torch.cat([conditional_noise, unconditional_noise], dim=0)
            times = torch.rand(batch_size, device=latents.device).unsqueeze(-1)
            times = torch.cat([times, times], dim=0)
            positions = times * targets + (1 - times) * starting_noise
            velocities = targets - starting_noise
        else:
            starting_noise = torch.randn_like(latents)
            times = torch.rand(batch_size, device=latents.device)
            sample = self.path.sample(t=times, x_0=starting_noise, x_1=latents)
            positions = torch.cat([sample.x_t, sample.x_t], dim=0)
            times = torch.cat([sample.t, sample.t], dim=0)
            velocities = torch.cat([sample.dx_t, sample.dx_t], dim=0)
        return positions, times, velocities, prior

    def base_step(self, batch, partition):
        spectra, condition = (
            (batch["X"], batch["y"]) if isinstance(batch, Mapping) else batch
        )
        latents = self._encode(spectra)
        batch_size = latents.shape[0]
        positions, times, targets, prior = self._training_path(latents, condition)
        null_indices = torch.zeros(
            batch_size, dtype=torch.long, device=condition.device
        )
        null_condition = self.vf.null_y(null_indices)
        conditions = torch.cat([condition, null_condition], dim=0)
        predicted = self.vf(x_t=positions, t=times, y=conditions)
        squared_error = torch.pow(predicted - targets, 2)
        conditional_loss = squared_error[:batch_size].mean()
        unconditional_loss = squared_error[batch_size:].mean()
        weight = self.unconditional_loss_weight
        # Keep the original reduction order as well as the expected objective.
        if not self.independent_noise and weight == 0.5:
            cfm_loss = squared_error.mean()
        else:
            cfm_loss = (1.0 - weight) * conditional_loss + weight * unconditional_loss
        if prior is not None:
            mean, log_variance = prior
            kl_loss = (
                0.5
                * torch.sum(
                    torch.exp(log_variance) + mean**2 - 1 - log_variance, dim=-1
                )
            ).mean()
            beta = self.get_beta()
        else:
            kl_loss = torch.tensor(0.0, device=latents.device)
            beta = 0.0
        loss = cfm_loss + beta * kl_loss if self.independent_noise else cfm_loss
        self.log(f"{partition}_loss", loss)
        if self.log_loss_components:
            self.log(f"{partition}_cfm_loss", cfm_loss)
            self.log(f"{partition}_conditional_cfm_loss", conditional_loss)
            self.log(f"{partition}_unconditional_cfm_loss", unconditional_loss)
            self.log(f"{partition}_kl_loss", kl_loss)
            self.log(f"{partition}_beta", beta)
        return loss

    def on_train_start(self):
        total_params = sum(parameter.numel() for parameter in self.vf.parameters())
        self.log("vf_total_params", total_params)
        print(f"\nModel Parameter Count: {total_params:,}")
        if self.log_loss_components:
            self.log("drop_vars_size", len(self.drop_variables))

    def training_step(self, batch, _batch_idx):
        return self.base_step(batch, "train")

    def validation_step(self, batch, _batch_idx):
        return self.base_step(batch, "val")

    def test_step(self, batch, _batch_idx):
        return self.base_step(batch, "test")

    def predict_step(self, X, y, embed_opt=None):
        if embed_opt is None:
            embed_opt = ["cond"]
        self.eval()
        with torch.no_grad():
            output = {}
            code = self._encode(X)
            if "orig" in embed_opt:
                output["orig"] = code
            for representation, guidance in [("cond", 1.0), ("uncond", 0.0)]:
                if representation in embed_opt:
                    output[representation] = self.solver.sample(
                        x_init=code,
                        step_size=self.step_size,
                        y=y,
                        cfg_scale=guidance,
                        time_grid=self.T,
                        method=self.method,
                    )
        return output


class LightningParamInference(L.LightningModule):
    def __init__(
        self,
        lr,
        batch_size,
        num_params,
        hidden_dim,
        conditional_dim,
        catalog,
        n_steps=10,
        ckpt_path: str = None,
    ):
        super().__init__()

        self.num_params = num_params
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.lr = lr

        # --- Models --- #
        self.vf = VelocityField(num_params, hidden_dim, conditional_dim)
        self.vf.apply(self._init_weights)

        # --- Load Checkpoints --- #
        if ckpt_path:
            self.vf_state_dict = torch.load(ckpt_path)[
                "state_dict"
            ]  # map_location="cpu"
            self.load_state_dict(self.vf_state_dict, strict=False)
            print("✅ Loaded state dict from checkpoint.")
            self.wrapped_vf = WrappedModel(self.vf)
            # ODE solver hparams
            self.n_steps = n_steps
            self.solver = ODESolver(velocity_model=self.wrapped_vf)
            self.wrapped_vf = WrappedModel(self.vf)
        self.path = AffineProbPath(scheduler=CondOTScheduler())

    @property
    def T(self):
        return torch.linspace(1, 0, self.n_steps, device=self.device)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def configure_optimizers(self):
        params = list(self.vf.parameters())

        return torch.optim.AdamW(
            params,
            lr=self.lr,
        )

    def base_step(self, batch, partition):
        y, params, _ = batch
        _batch_size = y.shape[0]

        x_0 = torch.randn_like(params)
        t = torch.rand(params.shape[0], device=params.device)

        # sample probability path
        path_sample = self.path.sample(t=t, x_0=x_0, x_1=params)

        ut = self.vf(x_t=path_sample.x_t, t=t, y=y)
        loss = torch.pow(ut - path_sample.dx_t, 2).mean()

        self.log(f"{partition}_loss", loss)
        return loss

    def training_step(self, batch, _batch_idx):
        return self.base_step(batch, "train")

    def validation_step(self, batch, _batch_idx):
        return self.base_step(batch, "val")

    def test_step(self, batch, _batch_idx):
        return self.base_step(batch, "test")

    def predict_step(self, X, y, embed_opt=["cond"]):
        self.eval()
        with torch.no_grad():
            output = {}
            code = self.base_model.encode(X)
            if "orig" in embed_opt:
                output["orig"] = code

            # could reduce this to a single forward pass.
            if "cond" in embed_opt:
                output["cond"] = self.solver.sample(
                    x_init=code,
                    step_size=None,
                    y=y,
                    cfg_scale=1.0,
                    time_grid=self.T,
                    method="midpoint",
                )

            if "uncond" in embed_opt:
                output["uncond"] = self.solver.sample(
                    x_init=code,
                    step_size=None,
                    y=y,
                    cfg_scale=0.0,
                    time_grid=self.T,
                    method="midpoint",
                )
        return output


# --- Main Test Script ---
if __name__ == "__main__":
    """# 1. Hyperparameters
    CODE_DIM = 10
    HIDDEN_DIM = 128
    BATCH_SIZE = 512
    INPUT_FEATURES = 128
    CATALOG = {
        "catalog_name": "hsc_embeddings",
        "fp": None,
        "join_method": "concat",
        "variables": {
            "m": {
                "name": "mass",
                "size": 1,
                "processing_fn": None
            },
            "sfr": {
                "name": "star formation rate",
                "size": 1,
                "processing_fn": None
            },
            "A_v": {
                "name": "Dust attenuation",
                "size": 1,
                "processing_fn": None
            }
        },
        "drop_variables": []
    } # Mock catalog

    # 2. Setup Data
    # Mock X: (Batch, Features), Mock y: (Batch, Cond_Dim)

    mock_X = torch.randn(BATCH_SIZE, CODE_DIM)
    mock_y = torch.randn(BATCH_SIZE, 1 )# get_conditional_len(CATALOG))
    #mock_X = torch.randn(BATCH_SIZE, 10)


    batch = (mock_X, mock_y)

    print(get_conditional_len(CATALOG))
    print(mock_X.shape, mock_y.shape)

    # 3. Initialize Model
    model =LightningFlowMatching( #LightningParamInference( #LightningFlowMatching( # LightningMeanFlowMatching(
        lr=1e-4,
        num_params=3,
        conditional_dim=10,
        batch_size=BATCH_SIZE,
        hidden_dim=HIDDEN_DIM,
        catalog=CATALOG
    )
    self,
        base_model: BaseModel,
        lr,
        batch_size,
        code_dim,
        hidden_dim,
        catalog,
        n_steps=10,
        ckpt_path: str = None,
        method="midpoint"

    print("🚀 Initializing test run...")

    # 4. Run a Training Step
    try:
        loss = model.training_step(batch, 0)
        print(f"✅ Success! Training step loss: {loss.item():.4f}")
    except Exception as e:
        print(f"❌ Training step failed: {e}")
        import traceback
        traceback.print_exc()
    """

    # --- Mocks for Missing Components ---
    class PyTorchModelHubMixin:
        pass

    class BaseModel(nn.Module):
        def __init__(self, code_dim):
            super().__init__()
            self.code_dim = code_dim

        def encode(self, x):
            # Mock encoder: projects input to code_dim
            return torch.randn(x.size(0), self.code_dim)

    # 1. Hyperparameters
    CODE_DIM = 10
    HIDDEN_DIM = 64
    BATCH_SIZE = 512
    INPUT_FEATURES = 128
    CATALOG = {
        "catalog_name": "hsc_embeddings",
        "fp": None,
        "join_method": "concat",
        "variables": {
            "z": {"name": "z", "size": 1, "processing_fn": None},
        },
        "drop_variables": [],
    }  # Mock catalog

    # 2. Setup Data
    # Mock X: (Batch, Features), Mock y: (Batch, Cond_Dim)
    mock_X = torch.randn(BATCH_SIZE, INPUT_FEATURES)
    mock_y = torch.randn(BATCH_SIZE, get_conditional_len(CATALOG))
    batch = (mock_X, mock_y)

    # 3. Initialize Model
    base_model = BaseModel(code_dim=CODE_DIM)

    model = LightningFlowMatching(  # LightningMeanFlowMatching(
        base_model=base_model,
        lr=1e-4,
        batch_size=BATCH_SIZE,
        code_dim=CODE_DIM,
        hidden_dim=HIDDEN_DIM,
        catalog=CATALOG,
    )

    print("🚀 Initializing test run...")

    # 4. Run a Training Step
    try:
        loss = model.training_step(batch, 0)
        print(f"✅ Success! Training step loss: {loss.item():.4f}")
    except Exception as e:
        print(f"❌ Training step failed: {e}")
        import traceback

        traceback.print_exc()

    # 5. Check VelocityField Output Shape
    # (Testing the forward pass manually)
    z = torch.randn(BATCH_SIZE, CODE_DIM)
    r = torch.rand(BATCH_SIZE, 1)
    t = torch.rand(BATCH_SIZE, 1)
    vf_out = model.vf(z, t, mock_y)

    print(
        f"📊 VelocityField Output Shape: {vf_out.shape} (Expected: [{BATCH_SIZE}, {CODE_DIM}])"
    )
