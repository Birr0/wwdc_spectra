"""Export manuscript Table 1 from saved redshift-probe scores, without fitting."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

BASE_MODELS = ("spender_I", "spender_II")
METHODS = ("linear", "mlp")
ARMS = ("orig", "uncond", "cond")
RUN_INDICES = (0, 1, 2)


def load_summary(results: Path) -> dict:
    """Read the 36 saved scores and calculate means and sample standard deviations.

    Parameters
    ----------
    results : pathlib.Path
        Directory containing the four ``{method}_predictions_{base_model}_v2``
        folders. Each ``{arm}_{index}.csv`` must contain one finite R² score
        with the matching ``embed_type`` and ``dataset_index``.

    Returns
    -------
    dict
        Maps ``(base_model, method, arm)`` to ``(mean_r2, sample_sd)`` across
        the three embedding/flow runs. Sample SD uses denominator n - 1;
        these are neither bootstrap intervals nor independent MLP seeds.
    """
    summary = {}
    for base_model in BASE_MODELS:
        for method in METHODS:
            directory = results / f"{method}_predictions_{base_model}_v2"
            for arm in ARMS:
                scores = []
                for index in RUN_INDICES:
                    path = directory / f"{arm}_{index}.csv"
                    with path.open(newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    if len(rows) != 1:
                        raise ValueError(f"Expected one score row in {path}")
                    row = rows[0]
                    if row["embed_type"] != arm or int(row["dataset_index"]) != index:
                        raise ValueError(
                            f"Score identity does not match filename: {path}"
                        )
                    score = float(row["r2"])
                    if not math.isfinite(score):
                        raise ValueError(f"Non-finite R² score in {path}")
                    scores.append(score)
                summary[base_model, method, arm] = (mean(scores), stdev(scores))
    return summary


def render_table(summary: dict) -> str:
    """Return the tabular body, retaining the manuscript's three-decimal precision."""
    lines = [
        "% Mean and sample SD across three embedding/flow runs; no new fitting.",
        r"\begin{tabular}{llccc}",
        r"\hline",
        r"\textbf{Base Model} & \textbf{Method} & "
        r"\textbf{Original Latent Variable $R^2$} & "
        r"\textbf{Unconditional Seed $R^2$} & "
        r"\textbf{Conditional Seed $R^2$} \\ \hline",
    ]
    for base_model in BASE_MODELS:
        for method in METHODS:
            label = (
                base_model.replace("spender_", "Spender ") if method == "linear" else ""
            )
            cells = [label, "Linear Regression" if method == "linear" else "MLP"]
            for arm in ARMS:
                average, spread = summary[base_model, method, arm]
                if arm == "cond":
                    cell = (
                        rf"\textbf{{{average:.3f}}} $\pm$ "
                        rf"\textbf{{{spread:.3f}}}"
                    )
                else:
                    cell = rf"${average:.3f} \pm {spread:.3f}$"
                cells.append(cell)
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def main():
    """Write only a generated table body; manuscript captions remain author-owned."""
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=here)
    parser.add_argument(
        "--output", type=Path, default=here / "generated/redshift_prediction.tex"
    )
    args = parser.parse_args()
    table = render_table(load_summary(args.results))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
