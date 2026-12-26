"""Prose exports must use saved measurements and record how values were rounded."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "export_tables", ROOT / "results/counterfactuals/export_tables.py"
)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def test_numbers_use_valid_rows_and_record_sources(tmp_path):
    sample = tmp_path / "samples"
    sample.mkdir()
    (sample / "audit.json").write_text(
        json.dumps(
            {"final_counts": {"volume": {"train": 1200, "val": 200, "test": 300}}}
        )
    )
    summary = tmp_path / "mc_three_seed_summary"
    summary.mkdir()
    pd.DataFrame(
        {
            "mean_fibre": [0.1, -0.1],
            "nominal_corrected_mean": [0.02, -0.01],
            "nominal_mean_change_reduction": [0.8, 0.9],
        }
    ).to_csv(summary / "population_statistics.csv", index=False)
    pd.DataFrame(
        {
            "seed": [44, 43],
            "offset": [-0.04, 0.02],
            "bootstrap_resamples": [999, 999],
            "exceedances": [0, 59],
            "unadjusted_p": [0.001, 0.06],
        }
    ).to_csv(summary / "nominal_unadjusted_tests.csv", index=False)
    validation = tmp_path / "observed_dn4000_check"
    validation.mkdir()
    (validation / "metrics.json").write_text(
        json.dumps(
            {
                "n_observed_valid": 3,
                "n_parent": 4,
                "median_bias": 0.02,
                "observed_minimum": 1.1,
                "observed_maximum": 2.1,
                "counterfactual_minimum": 1.2,
                "counterfactual_maximum": 2.0,
            }
        )
    )
    pd.DataFrame(
        {
            "valid_observed": [True, True, True, False],
            "reconstruction_minus_observed": [-0.01, 0.02, 0.06, 99],
        }
    ).to_csv(validation / "per_galaxy.csv", index=False)
    metrics = tmp_path / "metrics.csv"
    pd.DataFrame({"epoch": [0, 1, 2, 2]}).to_csv(metrics, index=False)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"sample_directory": str(sample), "output_directory": str(tmp_path)})
    )
    output = tmp_path / "results_numbers.tex"
    exporter.export_numbers(config, metrics, output)
    audit = json.loads(output.with_suffix(".json").read_text())
    numbers = audit["numbers"]
    assert numbers["EncoderEpochCount"]["latex"] == "3"
    assert numbers["VolumeTrainCount"]["latex"] == "1,200"
    assert numbers["BootstrapMinimumPCount"]["value"] == 1
    assert numbers["BootstrapBelowFivePercentCount"]["value"] == 1
    assert numbers["DnBiasPercentileHigh"]["value"] == pytest.approx(
        np.quantile([-0.01, 0.02, 0.06], 0.84)
    )
    assert len(audit["sources"]["validation_rows"]["sha256"]) == 64
    assert r"\newcommand{\DnMedianBias}{\ResultNumber{+0.0200}}" in output.read_text()
    assert r"\textcolor" not in output.read_text()
    # A stale metrics summary must fail rather than silently export mixed results.
    data = json.loads((validation / "metrics.json").read_text())
    data["median_bias"] = 0.5
    (validation / "metrics.json").write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        exporter.export_numbers(config, metrics, output)
