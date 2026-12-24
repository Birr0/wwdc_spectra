"""Checkpoint selection and Parquet outputs for retrained-Spender embeddings."""

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from wwdc_spectra.inference import embed_retrained, retraining_modules
from wwdc_spectra.models.retrained_spectra import LightningFlowMatching
from wwdc_spectra.models.retraining_modules import LightningFlowMatching as FlowBase


def test_named_checkpoint_needs_no_hydra_job(tmp_path):
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.touch()
    cfg = OmegaConf.create({"lightning_loader": {"ckpt_path": str(checkpoint)}})
    loaded, model_id, job_id = retraining_modules.create_lightning_loader(cfg)
    assert loaded is cfg
    assert model_id == "last"
    assert job_id is None


def test_missing_named_checkpoint_is_not_silently_replaced(tmp_path):
    cfg = OmegaConf.create(
        {"lightning_loader": {"ckpt_path": str(tmp_path / "missing.ckpt")}}
    )
    with pytest.raises(FileNotFoundError, match="Named checkpoint"):
        retraining_modules.create_lightning_loader(cfg)


def test_unnamed_checkpoint_delegates_to_existing_selector(monkeypatch):
    cfg = OmegaConf.create({"lightning_loader": {"ckpt_path": None}})
    calls = []

    def select_job(config):
        calls.append(config)
        return config, "123_0", 123

    monkeypatch.setattr(retraining_modules, "create_job_lightning_loader", select_job)
    assert retraining_modules.create_lightning_loader(cfg) == (cfg, "123_0", 123)
    assert calls == [cfg]


def test_saved_model_target_remains_a_behaviour_free_alias():
    assert LightningFlowMatching.__bases__ == (FlowBase,)
    assert LightningFlowMatching.predict_step is FlowBase.predict_step
    assert LightningFlowMatching.__init__ is FlowBase.__init__


def _batch(start, count):
    raw_z = torch.arange(start, start + count, dtype=torch.float32) / 100 + 0.05
    return {
        "X": torch.arange(start * 2, (start + count) * 2, dtype=torch.float32).reshape(
            count, 2
        ),
        "y": ((raw_z - 0.11) / 0.028).reshape(count, 1),
        "catalog": {
            "id": torch.arange(start, start + count, dtype=torch.int64)
            + 900000000000000000,
            "Z": raw_z,
            "ABSMAG_r": torch.full((count,), -22.0),
            "mask_ratio": torch.full((count,), 0.1),
        },
    }


@pytest.mark.parametrize("splits", [["val"], ["train", "val", "test"]])
@pytest.mark.parametrize("batch_limit", [None, 1])
def test_embedding_preserves_columns_ids_conditions_and_split_selection(
    tmp_path, monkeypatch, splits, batch_limit
):
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.touch()
    batches = {
        name: [_batch(start, 2), _batch(start + 2, 1)]
        for name, start in [("train", 0), ("val", 10), ("test", 20)]
    }
    opened = []

    class Data:
        def setup(self):
            pass

        def train_dataloader(self):
            opened.append("train")
            return batches["train"]

        def val_dataloader(self):
            opened.append("val")
            return batches["val"]

        def test_dataloader(self):
            opened.append("test")
            return batches["test"]

    class Model:
        def predict_step(self, x, y, embed_opt):
            values = {"orig": x, "cond": x + y, "uncond": x - y}
            return {name: values[name] for name in embed_opt}

    def instantiate(config):
        return Data() if config.kind == "data" else Model()

    monkeypatch.setattr(embed_retrained.hydra.utils, "instantiate", instantiate)
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "data": {"loader": {"kind": "data"}},
            "lightning_loader": {"kind": "model", "ckpt_path": str(checkpoint)},
            "splits": splits,
            "embed_opt": ["orig", "cond", "uncond"],
            "batch_limit": batch_limit,
            "paths": {"embed_dir": str(tmp_path / "embeddings")},
        }
    )
    embed_retrained.main.__wrapped__(cfg)
    assert opened == splits
    outputs = tmp_path / "embeddings/last"
    assert {p.name for p in outputs.iterdir()} == set(splits)
    for split in splits:
        count = 2 if batch_limit is None else 1
        assert len(list((outputs / split).glob("*.parquet"))) == count
        for index, batch in enumerate(batches[split][:count]):
            actual = pd.read_parquet(outputs / split / f"{index}.parquet")
            expected = {
                key: value.tolist()
                for key, value in Model()
                .predict_step(batch["X"], batch["y"], cfg.embed_opt)
                .items()
            }
            expected["y"] = batch["y"].tolist()
            expected.update(
                {key: value.tolist() for key, value in batch["catalog"].items()}
            )
            # Arrow list columns are NumPy arrays on read; compare their values.
            assert actual.columns.tolist() == list(expected)
            for key, values in expected.items():
                assert [
                    v.tolist() if hasattr(v, "tolist") else v for v in actual[key]
                ] == values
            assert str(actual.id.dtype) == "int64"
