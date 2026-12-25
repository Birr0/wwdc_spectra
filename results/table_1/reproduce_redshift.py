"""Retrain the six manuscript flows, embed their splits and refit Table 1."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

REPOSITORY = Path(__file__).resolve().parents[2]
MODELS = ("spender_I", "spender_II")
SEEDS = (42, 43, 44)


def common_overrides(model, seed, output, workers):
    """Use the reviewed local training recipe without SLURM job identifiers."""
    run_id = f"{output.name}_{model}_seed{seed}"
    return [
        "hydra.mode=RUN",
        "hydra.verbose=false",
        "hydra/launcher=basic",
        f"hydra.job.id={run_id}",
        f"+seed={seed}",
        f"paths.experiment_path={output / model / f'seed_{seed}'}",
        f"data.loader.num_workers={workers}",
        "model_checkpoint.filename=best",
        f"logger.csv.name={run_id}",
        f"logger.wandb.id={run_id}",
        f"logger.wandb.name={run_id}",
        f"logger.wandb.group={output.name}",
        "logger.wandb.tags=[redshift_reproduction]",
        "+test_after_fit=false",
        "+trainer.enable_progress_bar=false",
    ]


def run_stage(stage, arguments, output, environment):
    """Run an existing entry point and retain its command, log and exit status."""
    command = [sys.executable, *arguments]
    previous = output / "logs" / f"{stage}.json"
    if previous.exists():
        saved = json.loads(previous.read_text())
        if saved["status"] == "complete":
            if saved["command"] != command:
                raise ValueError(f"Completed stage command changed: {stage}")
            print(f"Already complete: {stage}", flush=True)
            return
    log_path = output / "logs" / f"{stage}.log"
    if log_path.exists():
        log_path.rename(
            log_path.with_suffix(
                f".interrupted-{datetime.now(timezone.utc):%Y%m%d%H%M%S}.log"
            )
        )
    record = dict(
        stage=stage,
        command=command,
        status="running",
        started_utc=datetime.now(timezone.utc).isoformat(),
    )
    status = output / "status.json"
    status.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Starting {stage}", flush=True)
    with (output / "logs" / f"{stage}.log").open("x") as log:
        result = subprocess.run(
            command,
            cwd=REPOSITORY,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    record.update(
        status="complete" if result.returncode == 0 else "failed",
        returncode=result.returncode,
        finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    status.write_text(json.dumps(record, indent=2) + "\n")
    (output / "logs" / f"{stage}.json").write_text(json.dumps(record, indent=2) + "\n")
    result.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory; existing directories are never overwritten",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--embedding-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip recorded completed stages in an existing run",
    )
    parser.add_argument("--wandb-project", help="Enable online W&B training logs")
    parser.add_argument("--wandb-entity")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One epoch/two batches per split, seed 42, both models; not paper results",
    )
    args = parser.parse_args()
    data_root, output = args.data_root.resolve(), args.output.resolve()
    if not (data_root / "sdss/sdss_II_catalog/dataset_dict.json").is_file():
        parser.error(
            "Supply the archived sdss/sdss_II_catalog DatasetDict; do not recreate splits"
        )
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    if args.wandb_entity and not args.wandb_project:
        parser.error("wandb-entity requires wandb-project")
    import torch

    if not torch.cuda.is_available():
        parser.error("A CUDA-capable PyTorch installation is required")
    if args.resume and not (output / "manifest.json").is_file():
        parser.error("resume requires an existing run manifest")
    output.mkdir(parents=True, exist_ok=args.resume)
    (output / "logs").mkdir(exist_ok=args.resume)
    env = dict(
        os.environ,
        DATA_ROOT=str(data_root),
        PYTHONPATH=str(REPOSITORY / "src") + os.pathsep + str(REPOSITORY),
        PYTHONDONTWRITEBYTECODE="1",
        MPLCONFIGDIR=str(output / "mpl"),
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from datasets import load_from_disk

    raw = load_from_disk(str(data_root / "sdss/sdss_II_catalog"))
    manifest = dict(
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True
        ).strip(),
        source_changes=subprocess.check_output(
            ["git", "status", "--short"], cwd=REPOSITORY, text=True
        ),
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        dataset={
            split: dict(rows=len(ds), fingerprint=ds._fingerprint)
            for split, ds in raw.items()
        },
        python=sys.version,
        executable=sys.executable,
        gpu=torch.cuda.get_device_name(0),
        versions={
            d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
        },
        protocol="Published frozen Spender I/II; six fresh flows; best validation checkpoints; historical Table 1 probes",
    )
    manifest_path = output / "manifest.json"
    if args.resume:
        original = json.loads(manifest_path.read_text())
        for key in ("dataset", "versions"):
            if original[key] != manifest[key]:
                raise ValueError(f"Resume {key} differs from the original run")
        for key, value in original["arguments"].items():
            if (
                key not in {"resume", "embedding_device"}
                and value != manifest["arguments"][key]
            ):
                raise ValueError(f"Resume argument changed: {key}")
        manifest_path = (
            output / f"resume-{datetime.now(timezone.utc):%Y%m%d%H%M%S}.json"
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    del raw
    for model in MODELS:
        for index, seed in enumerate(SEEDS[:1] if args.smoke else SEEDS):
            overrides = common_overrides(model, seed, output, args.workers)
            logging = (
                [
                    f"logger.wandb.project={args.wandb_project}",
                    "logger.wandb.mode=online",
                ]
                if args.wandb_project
                else ["trainer.logger=[${logger.csv}]", "~logger.wandb"]
            )
            if args.wandb_entity:
                logging.append(f"logger.wandb.entity={args.wandb_entity}")
            elif args.wandb_project:
                logging.append("logger.wandb.entity=null")
            train = [
                "-m",
                "wwdc_spectra.training.train",
                "--config-name",
                f"experiment/{model}_latent_flow/train",
                *overrides,
                *logging,
            ]
            if args.smoke:
                train += [
                    "trainer.max_epochs=1",
                    "+trainer.limit_train_batches=2",
                    "+trainer.limit_val_batches=2",
                    "+trainer.num_sanity_val_steps=0",
                ]
            run_stage(f"train_{model}_{seed}", train, output, env)
            checkpoint = output / model / f"seed_{seed}/ckpts/best.ckpt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            embed = [
                "-m",
                "wwdc_spectra.inference.embed",
                "--config-name",
                f"experiment/{model}_latent_flow/embed",
                *overrides,
                f"lightning_loader.ckpt_path={checkpoint}",
                "+lightning_loader.n_steps=20",
                "splits=[train,val,test]",
                f"+embedding_device={args.embedding_device}",
            ]
            for split in ("train", "val", "test"):
                for key in ("return_id", "return_pos", "return_mask_ratio"):
                    embed.append(f"+data.loader.datasets.{split}.{key}=true")
            if args.smoke:
                embed.append("batch_limit=2")
            run_stage(f"embed_{model}_{seed}", embed, output, env)
            embeddings = output / model / f"seed_{seed}/embeddings/best"
            for method, script in [
                ("linear", "z_linear_prediction.py"),
                ("mlp", "z_mlp_prediction_v2.py"),
            ]:
                for arm in ("orig", "uncond", "cond"):
                    run_stage(
                        f"{method}_{model}_{seed}_{arm}",
                        [
                            str(REPOSITORY / "results/table_1" / script),
                            "--base_model",
                            model,
                            "--idx",
                            str(index),
                            "--embed_type",
                            arm,
                            "--embeddings-root",
                            str(embeddings),
                            "--output-directory",
                            str(output / "scores"),
                        ],
                        output,
                        env,
                    )
    if not args.smoke:
        run_stage(
            "export_table",
            [
                str(REPOSITORY / "results/table_1/export_redshift_table.py"),
                "--results",
                str(output / "scores"),
                "--output",
                str(output / "redshift_prediction.tex"),
            ],
            output,
            env,
        )
    (output / "status.json").write_text(
        json.dumps(dict(status="complete", smoke=args.smoke), indent=2) + "\n"
    )
    print(f"Completed: {output}", flush=True)


if __name__ == "__main__":
    main()
