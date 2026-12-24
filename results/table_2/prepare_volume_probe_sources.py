"""Normalize archived volume probe embeddings for the shared preparation script.

Preserves the archived training/test rows and uses the existing validation split.
Does not train models, join a catalogue, filter targets, or create random splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_physical_probes import sha256, spectrum_ids

ARMS = ("orig", "cond", "uncond")


def canonical_source(frame, *, redshift, identifier):
    """Select canonical source columns while preserving redshift and row order.

    Parameters
    ----------
    frame : pandas.DataFrame
        Archived matched embeddings or raw volume embedding shards.
    redshift, identifier : str
        Explicit source columns; never infer redshift from catalogue columns.

    Returns
    -------
    pandas.DataFrame
        id, z, mask_ratio and the three representations. IDs are parsed
        exactly; vectors are flattened without changing their values.
    """
    ids = spectrum_ids(frame[identifier])
    if ids.duplicated().any():
        raise ValueError("Duplicate source spectrum IDs")
    output = pd.DataFrame(
        {
            "id": ids.astype(str),
            "z": frame[redshift].to_numpy(),
            "mask_ratio": frame.mask_ratio.to_numpy(),
        }
    )
    for arm in ARMS:
        x = np.stack(frame[arm]).reshape(len(frame), -1)
        if x.shape[1] != 10 or not np.isfinite(x).all():
            raise ValueError(f"Invalid volume embeddings: {arm}")
        output[arm] = list(x)
    return output


def check_membership(frame, manifest, split):
    """Verify IDs, split labels, redshifts and mask ratios against the volume manifest."""
    selected = manifest.loc[
        (manifest.arm == "volume") & (manifest.split == split)
    ].set_index("sid")
    ids = spectrum_ids(frame.id)
    if not set(ids) <= set(selected.index):
        raise ValueError(f"Unexpected IDs or wrong split in {split}")
    expected = selected.loc[ids]
    for column, source in (("z", "Z"), ("mask_ratio", "mask_ratio")):
        np.testing.assert_allclose(frame[column], expected[source], rtol=0, atol=1e-7)


def prepare_sources(archive, embedding_root, output):
    """Audit provenance and write train/val/test shards for shared preparation.

    Parameters
    ----------
    archive : pathlib.Path
        Existing volume_physical_probes_5050_results directory containing
        train_embeddings.parquet, test_embeddings.parquet and protocol.json.
    embedding_root : pathlib.Path
        Existing pilot_v2_volume seed-42 volume/last directory. Validation
        and test shards must exist; test shards verify the representation
        agreement between archived and current sources.
    output : pathlib.Path
        Fresh directory for canonical embedding shards and source_audit.json.

    Returns
    -------
    dict
        Source hashes, checkpoint verification, split counts and numerical
        test-embedding agreement. Archived train/test are already quality
        selected and catalogue matched; validation selection occurs later
        in the shared prepare_physical_probes.py pipeline.
    """
    if output.exists():
        raise FileExistsError(output)
    protocol_path = archive / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if (protocol["model"], protocol["encoder_seed"], protocol["flow_seed"]) != (
        "pilot_v2_volume",
        42,
        42,
    ):
        raise ValueError("Expected the volume-trained 50:50 seed-42 model")
    for name, expected in protocol["input_hashes"].items():
        if sha256(Path(name)) != expected:
            raise ValueError(f"Archived checkpoint/manifest hash changed: {name}")
    manifest = pd.read_parquet(protocol["sample_manifest"])
    files = {
        split: sorted((embedding_root / split).glob("*.parquet"))
        for split in ("val", "test")
    }
    if any(not paths for paths in files.values()):
        raise ValueError("Existing validation and test embedding shards are required")
    raw = {
        split: pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        for split, paths in files.items()
    }
    frames = {
        split: canonical_source(
            pd.read_parquet(archive / f"{split}_embeddings.parquet"),
            redshift="z",
            identifier="sid",
        )
        for split in ("train", "test")
    }
    frames["val"] = canonical_source(raw["val"], redshift="Z", identifier="id")
    test_shards = canonical_source(raw["test"], redshift="Z", identifier="id")
    for split, frame in frames.items():
        check_membership(frame, manifest, split)
    check_membership(test_shards, manifest, "test")
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(frames[left].id) & set(frames[right].id):
            raise ValueError(f"Overlap between {left} and {right}")
    for split in ("val", "test"):
        expected_ids = set(
            manifest.loc[(manifest.arm == "volume") & (manifest.split == split), "sid"]
        )
        actual = frames["val"] if split == "val" else test_shards
        if set(spectrum_ids(actual.id)) != expected_ids:
            raise ValueError(f"Incomplete raw {split} split")
    common = test_shards.set_index("id").loc[frames["test"].id]
    agreement = {}
    for arm in ARMS:
        old = np.stack(frames["test"][arm])
        current = np.stack(common[arm])
        np.testing.assert_allclose(old, current, rtol=0, atol=1e-6)
        agreement[arm] = {
            "max_abs": float(abs(old - current).max()),
            "rms": float(np.sqrt(np.mean((old - current) ** 2))),
        }

    def record(path):
        return {"path": str(path.resolve()), "sha256": sha256(path)}

    sources = [
        protocol_path,
        archive / "train_embeddings.parquet",
        archive / "test_embeddings.parquet",
        *files["val"],
        *files["test"],
    ]
    audit = dict(
        model=protocol["model"],
        encoder_seed=42,
        flow_seed=42,
        script=record(Path(__file__)),
        sources=[record(p) for p in sources],
        verified_checkpoint_hashes=protocol["input_hashes"],
        inference=protocol["inference"],
        archived_test_vs_shards=agreement,
        selection="Archived train/test retain prior quality/catalogue selection; raw validation is selected by shared preparation",
        outputs={},
    )
    output.mkdir(parents=True)
    for split in ("train", "val", "test"):
        directory = output / split
        directory.mkdir()
        path = directory / "embeddings.parquet"
        frames[split].to_parquet(path, index=False)
        audit["outputs"][split] = dict(rows=len(frames[split]), **record(path))
        print(split, len(frames[split]), flush=True)
    (output / "source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--embeddings-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare_sources(args.archive, args.embeddings_root, args.output)


if __name__ == "__main__":
    main()
