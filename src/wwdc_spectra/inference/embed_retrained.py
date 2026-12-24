"""Save retrained-Spender flow embeddings and catalogue values as Parquet shards."""

import logging
from pathlib import Path

import hydra
import pyarrow as pa
import pyarrow.parquet as pq
from hydra.core.global_hydra import GlobalHydra
from lightning.pytorch import seed_everything

from wwdc_spectra.inference.retraining_modules import create_lightning_loader

log = logging.getLogger(__name__)


@hydra.main(
    version_base=None,
    config_path="../../conf",
    config_name="experiment/spender_I_retrained_flow/embed",
)
def main(cfg):
    """Embed the requested existing splits using dictionary batches.

    Write one numbered Parquet shard per batch under
    ``embed_dir/checkpoint_stem/split/``. Preserve the condition passed to the
    flow in ``y`` and raw catalogue values, including redshift and spectrum ID.
    ``batch_limit`` optionally restricts the number of batches per split.
    """
    seed_everything(cfg.seed, workers=True)
    data = hydra.utils.instantiate(cfg.data.loader)
    data.setup()
    loader_methods = {
        "test": data.test_dataloader,
        "train": data.train_dataloader,
        "val": data.val_dataloader,
    }
    unknown = set(cfg.splits) - loader_methods.keys()
    if unknown:
        raise ValueError(f"Unknown embedding splits: {sorted(unknown)}")
    # Build the requested loaders before model initialisation, as in the original runner.
    loaders = {name: loader_methods[name]() for name in cfg.splits}
    cfg, model_id, _ = create_lightning_loader(cfg)
    model = hydra.utils.instantiate(cfg.lightning_loader)
    for name in loader_methods:
        if name not in loaders:
            continue
        path = Path(cfg.paths.embed_dir) / model_id / name
        for index, batch in enumerate(loaders[name]):
            if cfg.batch_limit is not None and index >= cfg.batch_limit:
                break
            predictions = model.predict_step(
                batch["X"], batch["y"], embed_opt=cfg.embed_opt
            )
            values = {key: value.tolist() for key, value in predictions.items()}
            values["y"] = batch["y"].tolist()
            values.update(
                {key: value.tolist() for key, value in batch["catalog"].items()}
            )
            path.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(values), path / f"{index}.parquet")
        log.info("Finished embedding split %s", name)
    log.info("Inference complete.")


if __name__ == "__main__":
    GlobalHydra.instance().clear()
    main()
