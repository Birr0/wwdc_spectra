"""Check the historical redshift table's SD convention and score identity."""

import csv

import pytest

from results.table_1.export_redshift_table import load_summary, render_table


@pytest.fixture
def scores(tmp_path):
    for base in ("spender_I", "spender_II"):
        for method in ("linear", "mlp"):
            directory = tmp_path / f"{method}_predictions_{base}_v2"
            directory.mkdir()
            for arm in ("orig", "uncond", "cond"):
                for index, score in enumerate((0.1, 0.2, 0.3)):
                    with (directory / f"{arm}_{index}.csv").open(
                        "w", newline=""
                    ) as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["dataset_index", "embed_type", "r2"])
                        writer.writerow([index, arm, score])
    return tmp_path


def test_sample_sd_and_caption_free_export(scores):
    summary = load_summary(scores)
    assert len(summary) == 12
    assert summary["spender_I", "linear", "orig"] == pytest.approx((0.2, 0.1))
    table = render_table(summary)
    assert "$0.200 \\pm 0.100$" in table
    assert r"\textbf{0.200} $\pm$ \textbf{0.100}" in table
    assert r"\begin{tabular}" in table
    assert r"\caption" not in table
    assert r"\begin{table}" not in table


@pytest.mark.parametrize(
    "contents",
    [
        "dataset_index,embed_type,r2\n0,cond,0.1\n",
        "dataset_index,embed_type,r2\n1,orig,0.1\n",
        "dataset_index,embed_type,r2\n0,orig,nan\n",
        "dataset_index,embed_type,r2\n0,orig,0.1\n0,orig,0.2\n",
    ],
)
def test_rejects_wrong_or_invalid_score(scores, contents):
    (scores / "linear_predictions_spender_I_v2/orig_0.csv").write_text(contents)
    with pytest.raises(ValueError):
        load_summary(scores)


def test_missing_run_is_not_silently_omitted(scores):
    (scores / "mlp_predictions_spender_II_v2/cond_2.csv").unlink()
    with pytest.raises(FileNotFoundError):
        load_summary(scores)
