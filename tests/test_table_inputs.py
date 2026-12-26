"""Generated table files must never overwrite author-owned captions."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    spec = importlib.util.spec_from_file_location("table_export", ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("kind", ["probes", "dn4000"])
def test_caption_wrapper_is_protected(tmp_path, monkeypatch, kind):
    if kind == "probes":
        module = load("results/table_2/export_physical_probes.py")
        monkeypatch.setattr(module, "load_results", lambda _: (pd.DataFrame(), {}))
        filename = "mlp_comparison.tex"
        args = [
            "export",
            "--results",
            str(tmp_path),
            "--output",
            str(tmp_path),
            "--comparison",
        ]
    else:
        module = load("results/counterfactuals/export_tables.py")
        filename = "dn4000_attenuation_summary.tex"
        args = ["export", "--tables-directory", str(tmp_path)]
    wrapper = tmp_path / filename
    content = r"\caption{My exact caption}" + "\n"
    wrapper.write_text(content)
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert wrapper.read_text() == content


def test_count_column_and_review_colour_are_optional():
    module = load("results/table_2/export_physical_probes.py")
    scores = pd.DataFrame(
        {
            "target": ["h_alpha_flux"],
            "arm": ["orig"],
            "linear_r2": [0.5],
            "mlp_r2": [0.6],
            "n_test": [123],
        }
    )
    plain = module.render_comparison_table(scores)
    report = module.render_comparison_table(
        scores, include_counts=True, review_numbers=True
    )
    assert r"$N_{\rm test}$" not in plain
    assert r"$N_{\rm test}$" in report
    assert r"\ResultNumber{123}" in report
    assert r"\ResultNumber{0.6000}" in report
    assert r"\caption" not in report
