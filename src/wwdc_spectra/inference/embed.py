"""Shared embedding runner for original and retrained Spender datasets."""

from collections.abc import Mapping
import logging
from pathlib import Path

import hydra
from hydra.core.global_hydra import GlobalHydra
from lightning.pytorch import seed_everything
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from wwdc_spectra.inference.modules import create_lightning_loader

log = logging.getLogger(__name__)


def _columns(model, batch, embed_opt, device="cpu"):
    """Preserve the established output columns for each dataset's batch format."""
    dictionary = isinstance(batch, Mapping)
    if dictionary:
        x, y = batch["X"], batch["y"]
    else:
        x, y, spec_id, obj_id, ra, dec, z, mask_ratio = batch
    with torch.inference_mode():
        predictions = model.predict_step(
            x.to(device), y.to(device), embed_opt=embed_opt
        )
    columns = {key: value.detach().cpu().tolist() for key, value in predictions.items()}
    if dictionary:
        columns["y"] = y.detach().cpu().tolist()
        columns.update({key: value.tolist() for key, value in batch["catalog"].items()})
    else:
        columns["id"] = (
            spec_id.detach().cpu().numpy() if hasattr(spec_id, "detach") else spec_id
        )
        columns["BESTOBJID"] = (
            obj_id.detach().cpu().numpy() if hasattr(obj_id, "detach") else obj_id
        )
        columns["y"] = y.detach().cpu().tolist()
        for key, value in [
            ("z", z),
            ("ra", ra),
            ("dec", dec),
            ("mask_ratio", mask_ratio),
        ]:
            columns[key] = value.detach().cpu().numpy()
    return columns


def run_embedding(cfg, *, shard_batches=False, require_checkpoint=False):
    """Embed supplied splits, preserving their columns and established file layout.

    Original runs write one compressed embeddings.parquet per split. Retrained
    runs use numbered batch shards. Neither path creates or changes data splits.
    ``embedding_device`` selects CPU (default) or CUDA. Only spectrum and
    condition tensors move to that device; catalogue metadata stays on CPU.
    """
    device = torch.device(cfg.get("embedding_device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for embedding but is unavailable")
    if device.type == "cuda":
        # Keep inference in float32 rather than reduced-precision TF32 kernels.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    seed_everything(cfg.seed, workers=True)
    data = hydra.utils.instantiate(cfg.data.loader)
    data.setup()
    methods = {
        "test": data.test_dataloader,
        "train": data.train_dataloader,
        "val": data.val_dataloader,
    }
    if set(cfg.splits) - methods.keys():
        raise ValueError(
            f"Unknown embedding splits: {sorted(set(cfg.splits) - methods.keys())}"
        )
    loaders = {name: methods[name]() for name in cfg.splits}
    if require_checkpoint and not cfg.lightning_loader.get("ckpt_path"):
        raise ValueError("Supply an explicit flow_checkpoint path.")
    cfg, model_id, _ = create_lightning_loader(cfg)
    model = hydra.utils.instantiate(cfg.lightning_loader).to(device).eval()
    log.info("Embedding on %s", device)
    for name in methods:
        if name not in loaders:
            continue
        path = Path(cfg.paths.embed_dir) / str(model_id) / name
        writer = None
        if not shard_batches:
            path.mkdir(parents=True, exist_ok=True)
        try:
            for index, batch in enumerate(loaders[name]):
                if cfg.batch_limit is not None and index >= cfg.batch_limit:
                    break
                table = pa.table(_columns(model, batch, cfg.embed_opt, device))
                if shard_batches:
                    path.mkdir(parents=True, exist_ok=True)
                    pq.write_table(table, path / f"{index}.parquet")
                else:
                    if writer is None:
                        writer = pq.ParquetWriter(
                            path / "embeddings.parquet",
                            table.schema,
                            compression="zstd",
                        )
                    writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        log.info("Finished embedding split %s", name)


@hydra.main(
    version_base=None,
    config_path="../../conf",
    config_name="experiment/spender_I_flow/embed",
)
def main(cfg):
    return run_embedding(cfg)


if __name__ == "__main__":
    GlobalHydra.instance().clear()
    main()
