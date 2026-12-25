"""A resumed reproduction must preserve completed training and reject drift."""

import json
import sys

import pytest

from results.table_1.reproduce_redshift import run_stage


def test_resume_skips_completed_command_and_rejects_changes(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    arguments = ["-m", "training", "seed=42"]
    (logs / "train.json").write_text(
        json.dumps({"status": "complete", "command": [sys.executable, *arguments]})
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Completed training must not run again")

    monkeypatch.setattr("subprocess.run", forbidden)
    run_stage("train", arguments, tmp_path, {})
    with pytest.raises(ValueError, match="Completed stage command changed"):
        run_stage("train", ["-m", "training", "seed=43"], tmp_path, {})
