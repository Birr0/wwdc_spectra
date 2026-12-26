from types import SimpleNamespace

from omegaconf import OmegaConf
import pyarrow.parquet as pq
import torch

from wwdc_spectra.inference import embed
from wwdc_spectra.training import train, train_retrained


def test_shared_trainer_keeps_scalers_logs_all_and_honours_test_selection(
    tmp_path, monkeypatch
):
    split_objects = {s: object() for s in ["train", "val", "test"]}

    class Data:
        datasets = {"train": SimpleNamespace(normalisation_stats={"mean": 4.0})}

        def setup(self):
            pass

        def train_dataloader(self):
            return split_objects["train"]

        def val_dataloader(self):
            return split_objects["val"]

        def test_dataloader(self):
            return split_objects["test"]

    records = []

    class Logger:
        def log_hyperparams(self, values):
            records.append(values)

    class Trainer:
        loggers = [Logger(), Logger()]

        def fit(self, **kwargs):
            self.fit_args = kwargs

        def test(self, **kwargs):
            self.test_args = kwargs

    trainer = Trainer()
    model = object()
    monkeypatch.setattr(
        train.hydra.utils,
        "instantiate",
        lambda c: {"data": Data(), "model": model, "trainer": trainer}[c.kind],
    )
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "data": {"loader": {"kind": "data"}},
            "lightning_loader": {"kind": "model"},
            "trainer": {"kind": "trainer"},
            "trainer_ckpt_path": None,
            "paths": {"ckpt_dir": str(tmp_path)},
            "test_after_fit": False,
        }
    )
    train_retrained.main.__wrapped__(cfg)
    assert trainer.fit_args["train_dataloaders"] is split_objects["train"]
    assert not hasattr(trainer, "test_args")
    assert len(records) == 2 and records[0]["normalisation"]["train"]["mean"] == 4.0
    cfg.test_after_fit = True
    cfg.test_checkpoint = "best"
    train.run_training(cfg)
    assert trainer.test_args["ckpt_path"] == "best"
    assert trainer.test_args["dataloaders"] is split_objects["test"]
    assert (tmp_path / "local.yaml").exists()


def test_original_tuple_embedding_layout_and_types(tmp_path, monkeypatch):
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    y = torch.tensor([[0.1], [0.2]])
    batch = (
        x,
        y,
        torch.tensor([900000000000000001, 900000000000000002]),
        ["photo1", "photo2"],
        torch.tensor([10.0, 20.0]),
        torch.tensor([-1.0, -2.0]),
        torch.tensor([0.05, 0.06]),
        torch.tensor([0.0, 0.1]),
    )

    class Data:
        def setup(self):
            pass

        def train_dataloader(self):
            raise AssertionError("unrequested train")

        def test_dataloader(self):
            raise AssertionError("unrequested test")

        def val_dataloader(self):
            return [batch, batch]

    class Model(torch.nn.Module):
        def predict_step(self, x, y, embed_opt):
            return {"orig": x, "cond": x + y}

    monkeypatch.setattr(
        embed.hydra.utils,
        "instantiate",
        lambda c: Data() if c.kind == "data" else Model(),
    )
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.touch()
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "data": {"loader": {"kind": "data"}},
            "lightning_loader": {"kind": "model", "ckpt_path": str(checkpoint)},
            "splits": ["val"],
            "embed_opt": ["orig", "cond"],
            "batch_limit": None,
            "paths": {"embed_dir": str(tmp_path / "out")},
        }
    )
    embed.run_embedding(cfg)
    path = tmp_path / "out/last/val/embeddings.parquet"
    table = pq.read_table(path)
    assert table.num_rows == 4
    assert table["id"].to_pylist() == [900000000000000001, 900000000000000002] * 2
    assert table["BESTOBJID"].to_pylist() == ["photo1", "photo2"] * 2
    assert table.column_names == [
        "orig",
        "cond",
        "id",
        "BESTOBJID",
        "y",
        "z",
        "ra",
        "dec",
        "mask_ratio",
    ]
    assert str(table.schema.field("z").type) == "float"
    assert len(list(path.parent.glob("*.parquet"))) == 1


def test_embedding_moves_only_model_inputs_to_requested_device():
    class DeviceCheck:
        def predict_step(self, x, y, embed_opt):
            assert x.device.type == y.device.type == "meta"
            return {"orig": torch.ones((2, 1))}

    batch = {
        "X": torch.ones((2, 3)),
        "y": torch.tensor([[0.1], [0.2]]),
        "catalog": {"sid": torch.tensor([11, 12])},
    }
    result = embed._columns(DeviceCheck(), batch, ["orig"], device="meta")
    assert result["sid"] == [11, 12]
    assert result["y"] == batch["y"].tolist()
    assert batch["X"].device.type == batch["y"].device.type == "cpu"
