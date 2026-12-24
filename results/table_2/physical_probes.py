"""Run resumable paired probes on prepared train/validation/test parquet files."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from wwdc_spectra.evaluation.physical_probes import (  # noqa: E402
    ARMS,
    SUPPORTED_ARMS,
    MLP_SEEDS,
    TARGETS,
    run_comparison,
    summarise,
)
import wwdc_spectra.evaluation.physical_probes as implementation  # noqa: E402

FRAMES = None


def atomic_json(path, value):
    """Replace a JSON checkpoint atomically, never exposing a partial file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_frames(paths):
    """Load each prepared split once per worker process."""
    global FRAMES
    FRAMES = [pd.read_parquet(path) for path in paths]


def fit_one(job):
    """Call the fitting code for one target/arm/seed."""
    target, arm, seed, max_iter = job
    start = time.monotonic()
    scores = run_comparison(
        *FRAMES, targets=[target], arms=[arm], seeds=[seed], max_iter=max_iter
    )
    result = scores.iloc[0].to_dict()
    result["fit_seconds"] = time.monotonic() - start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--arms", nargs="+", choices=SUPPORTED_ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(MLP_SEEDS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export-latex", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.max_iter < 1:
        parser.error("workers and max-iter must be positive")
    for values in (args.targets, args.arms, args.seeds):
        if len(values) != len(set(values)):
            parser.error("targets, arms, and seeds must not contain duplicates")
    paths = [args.train.resolve(), args.validation.resolve(), args.test.resolve()]
    config = dict(
        inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        split_paths=dict(zip(("train", "validation", "test"), map(str, paths))),
        implementation_sha256=hashlib.sha256(
            Path(implementation.__file__).read_bytes()
        ).hexdigest(),
        versions={
            p: importlib.metadata.version(p)
            for p in ("numpy", "pandas", "scikit-learn", "scipy")
        },
        targets=args.targets,
        arms=args.arms,
        mlp_seeds=args.seeds,
        flux_predictor="log10 of positive Spender spectral normalisation (norm)",
        hidden_layers=[64, 32],
        max_iter=args.max_iter,
        early_stopping="Supplied validation split; restore best validation R2 epoch",
        patience=20,
        scaling="Features and targets fitted on training split only",
        evaluation="Provided test split; same valid rows across arms per target",
        uncertainty="MLP min/max is training-seed spread, not a confidence interval",
    )
    jobs = [
        (t, a, s, args.max_iter)
        for t in args.targets
        for a in args.arms
        if not (t == "z" and "z" in a.split("+")[1:])
        for s in args.seeds
    ]
    if not jobs:
        parser.error("No applicable fits")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    lock = (args.output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        if any(old.get(key) != value for key, value in config.items()):
            raise ValueError(
                "Resume refused: input hashes, model source, versions or settings changed"
            )
    checkpoints = args.output / "completed"
    checkpoints.mkdir(exist_ok=True)
    records = {}
    pending = []

    def checkpoint(job):
        t, a, s, _ = job
        return checkpoints / f"{t}__{a}__{s}.json"

    for job in jobs:
        path = checkpoint(job)
        if path.exists():
            row = json.loads(path.read_text())
            if (row["target"], row["arm"], row["model_seed"]) != job[:3]:
                raise ValueError(f"Mismatched checkpoint {path}")
            records[job[:3]] = row
        else:
            pending.append(job)
    protocol = dict(
        config,
        status="running",
        total_fits=len(jobs),
        completed_fits=len(records),
        workers=args.workers,
        pid=os.getpid(),
    )
    atomic_json(protocol_path, protocol)
    print(
        f"Starting {len(pending)} pending fits; {len(records)}/{len(jobs)} saved; {args.workers} workers",
        flush=True,
    )

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    pool = None
    try:
        # Run pending fits in parallel and save each completed result.
        if pending:
            pool = ProcessPoolExecutor(
                max_workers=args.workers, initializer=load_frames, initargs=(paths,)
            )
            futures = {pool.submit(fit_one, job): job for job in pending}
            for future in as_completed(futures):
                job = futures[future]
                row = future.result()
                atomic_json(checkpoint(job), row)
                records[job[:3]] = row
                protocol["completed_fits"] = len(records)
                atomic_json(protocol_path, protocol)
                print(
                    f"[{len(records)}/{len(jobs)}] {job[0]} {job[1]} seed={job[2]} "
                    f"linear_R2={row['linear_r2']:.6f} MLP_R2={row['mlp_r2']:.6f} "
                    f"epochs={row['mlp_n_iter']} best={row['mlp_best_epoch']} "
                    f"seconds={row['fit_seconds']:.1f}",
                    flush=True,
                )
            pool.shutdown()
            pool = None
        scores = pd.DataFrame([records[job[:3]] for job in jobs])
        for name, table in (
            ("full_table.csv", scores),
            ("summary.csv", summarise(scores)),
        ):
            temporary = args.output / (name + ".tmp")
            table.to_csv(temporary, index=False)
            temporary.replace(args.output / name)
        protocol["status"] = "complete"
        atomic_json(protocol_path, protocol)
        print("All fits complete; score tables saved.", flush=True)
    except BaseException as exc:
        protocol.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=str(exc),
        )
        atomic_json(protocol_path, protocol)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    if args.export_latex:
        destination = args.output / "latex"
        if destination.exists():
            manifest = json.loads((destination / "manifest.json").read_text())
            for entry in manifest["inputs"]:
                if (
                    hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()
                    != entry["sha256"]
                ):
                    raise ValueError("Existing LaTeX export has different inputs")
            print("Existing LaTeX export matches completed results.", flush=True)
        else:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("export_physical_probes.py")),
                    "--results",
                    str(args.output),
                    "--output",
                    str(destination),
                ],
                check=True,
            )
        print("LaTeX export complete.", flush=True)


if __name__ == "__main__":
    main()
