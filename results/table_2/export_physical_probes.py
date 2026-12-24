"""Export completed physical-probe results as a LaTeX table."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_LABELS = {
    "h_alpha_flux": r"$\log_{10} F_{\mathrm{H}\alpha}$",
    "nii_6584_flux": r"$\log_{10} F_{[\mathrm{N\,II}]\,6584}$",
    "oiii_5007_flux": r"$\log_{10} F_{[\mathrm{O\,III}]\,5007}$",
    "h_beta_flux": r"$\log_{10} F_{\mathrm{H}\beta}$",
    "z": r"$z$",
    "velDisp": r"$\sigma_\star$",
    "lgm_tot_p50": r"$\log_{10}(M_\star/M_\odot)$",
    "sfr_tot_p50": r"$\log_{10}(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$",
}
ARM_LABELS = {
    "orig": "Original",
    "uncond": "Unconditional",
    "cond": "Conditional",
    "orig+z": r"Original + $z$",
    "cond+z": r"Conditional + $z$",
}

ARM_LABELS.update(
    {
        arm + "+flux": label + r" + $\log_{10} N$"
        for arm, label in list(ARM_LABELS.items())
    }
)


def load_results(results: Path) -> tuple[pd.DataFrame, dict]:
    """Load a completed run and verify its expected target/arm/seed combinations.

    Parameters
    ----------
    results : pathlib.Path
        Runner output directory containing full_table.csv and protocol.json.

    Returns
    -------
    scores : pandas.DataFrame
        Validated per-fit scores. Unknown labels, duplicate or missing fits,
        non-finite metrics, and inconsistent paired counts raise ValueError.
    protocol : dict
        Completed run settings used to establish the expected combinations.
    """
    protocol = json.loads((results / "protocol.json").read_text())
    if protocol.get("status") != "complete":
        raise ValueError("Export requires a complete fit protocol")
    targets, arms, seeds = (protocol[k] for k in ("targets", "arms", "mlp_seeds"))
    for name, values in (("targets", targets), ("arms", arms), ("seeds", seeds)):
        if not values or len(values) != len(set(values)):
            raise ValueError(f"Empty or duplicate {name} in protocol")
    if not set(targets) <= TARGET_LABELS.keys() or not set(arms) <= ARM_LABELS.keys():
        raise ValueError("Unknown target or arm; review its LaTeX label before export")
    scores = pd.read_csv(results / "full_table.csv")
    keys = ["target", "arm", "model_seed"]
    expected = {
        (t, a, s)
        for t, a, s in itertools.product(targets, arms, seeds)
        if not (t == "z" and "z" in a.split("+")[1:])
    }
    if (
        scores.duplicated(keys).any()
        or set(scores[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Missing, duplicate, or unexpected target/arm/seed fits")
    numeric = ["linear_r2", "mlp_r2", "n_train", "n_validation", "n_test"]
    if not np.isfinite(scores[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite score or sample count")
    counts = scores[["n_train", "n_validation", "n_test"]].to_numpy(dtype=float)
    if (counts < 2).any() or (counts != np.floor(counts)).any():
        raise ValueError("Invalid sample counts")
    for _, group in scores.groupby("target"):
        if (group[["n_train", "n_validation", "n_test"]].nunique() != 1).any():
            raise ValueError("Sample counts differ across paired arms or seeds")
    for _, group in scores.groupby(["target", "arm"]):
        if not np.allclose(
            group.linear_r2, group.linear_r2.iloc[0], rtol=0, atol=1e-12
        ):
            raise ValueError("Linear R2 differs across training seeds")
    if not scores.mlp_hit_cap.isin([True, False]).all():
        raise ValueError("Invalid iteration-cap flags")
    return scores, protocol


def render_table(scores: pd.DataFrame, targets: list[str], suffix: str) -> str:
    """Render a complete booktabs table float with deterministic ordering.

    Parameters
    ----------
    scores : pandas.DataFrame
        Validated per-fit test scores from load_results.
    targets : list of str
        Ordered targets to display in this table.
    suffix : str
        Fixed label suffix, flux or physical.

    Returns
    -------
    str
        LaTeX table source with three-decimal R2 values and MLP mean/range.
        Caption states seed count, validation selection, and iteration caps.
    """
    rows = []
    for target in targets:
        if rows:
            rows.append(r"\midrule")
        for arm in ARM_LABELS:
            group = scores.loc[(scores.target == target) & (scores.arm == arm)]
            if group.empty:
                continue
            linear = group.linear_r2.iloc[0]
            mlp = group.mlp_r2
            cells = [
                TARGET_LABELS[target],
                ARM_LABELS[arm],
                str(int(group.n_test.iloc[0])),
                f"${linear:.3f}$",
                f"${mlp.mean():.3f}$ (${mlp.min():.3f}$--${mlp.max():.3f}$)",
            ]
            rows.append(" & ".join(cells) + r" \\")
    subset = scores.loc[scores.target.isin(targets)]
    seeds = sorted(subset.model_seed.unique())
    seed_text = ", ".join(str(int(seed)) for seed in seeds)
    caps = int(subset.mlp_hit_cap.sum())
    caption = (
        r"Physical-property prediction on the held-out test split. "
        r"Linear values are direct test $R^2$, not bootstrap means or intervals. "
        f"MLP values are means over {len(seeds)} training seeds ({seed_text}); "
        r"parentheses give the minimum and maximum, not a confidence interval. "
        r"MLP weights are selected by $R^2$ on the existing validation split. "
        r"Rows for each target are identical across representations and seeds; "
        r"sample sizes can differ between targets. "
        f"{caps} of {len(subset)} MLP fits reached the epoch cap."
    )
    if subset.arm.str.contains("flux", regex=False).any():
        caption += r" $N$ is the positive Spender flux normalisation; its $\log_{10}$ is an additional predictor."
    if suffix == "flux":
        caption += r" Flux targets are restricted to positive values and transformed with $\log_{10}$."
    return (
        "% Generated by export_physical_probes.py; requires booktabs.\n"
        "\\begin{table*}[htbp]\n\\centering\n\\small\n"
        "\\begin{tabular}{llrrl}\n\\toprule\n"
        r"Target & Representation & $N_{\rm test}$ & Linear $R^2$ & MLP $R^2$ (range) \\"
        + "\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
        + f"\\caption{{{caption}}}\n\\label{{tab:physical_probes_{suffix}}}\n\\end{{table*}}\n"
    )


def render_comparison_table(scores: pd.DataFrame) -> str:
    """Render comparison tabular contents, without manuscript captions or colours.

    Use scores validated by load_results so every arm has identical rows
    within each target. MLP cells are means over training seeds.
    """
    arms = ["orig", "uncond", "cond", "orig+z", "cond+z", "orig+z+flux", "cond+z+flux"]
    headings = [
        "Original",
        "Uncond.",
        "Cond.",
        r"Original+$z$",
        r"Cond.+$z$",
        r"\shortstack{Orig.+$z$\\+$\log_{10}N$}",
        r"\shortstack{Cond.+$z$\\+$\log_{10}N$}",
    ]
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}",
        r"\toprule",
        r"Target & Probe & " + " & ".join(headings) + r" \\",
        r"\midrule",
    ]
    compact_labels = {
        "h_alpha_flux": r"$\log F_{\mathrm{H}\alpha}$",
        "nii_6584_flux": r"$\log F_{[\mathrm{N\,II}]}$",
        "oiii_5007_flux": r"$\log F_{[\mathrm{O\,III}]}$",
        "h_beta_flux": r"$\log F_{\mathrm{H}\beta}$",
        "lgm_tot_p50": r"$\log M_\star$",
        "sfr_tot_p50": r"$\log\mathrm{SFR}$",
    }
    for target, label in TARGET_LABELS.items():
        label = compact_labels.get(target, label)
        subset = scores.loc[scores.target.eq(target)]
        if subset.empty:
            continue
        for probe, metric in [("Linear", "linear_r2"), ("MLP", "mlp_r2")]:
            cells = [
                label if probe == "Linear" else "",
                probe,
            ]
            for arm in arms:
                values = subset.loc[subset.arm.eq(arm), metric]
                cells.append(r"\ldots" if values.empty else f"{values.mean():.4f}")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace[3pt]")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    return "\n".join(lines) + "\n"


def export_results(results: Path, output: Path) -> dict:
    """Write LaTeX tables and a recording manifest file without refitting models.

    Parameters
    ----------
    results : pathlib.Path
        Completed physical-probe runner output directory.
    output : pathlib.Path
        New destination directory; existing exports are never overwritten.

    Returns
    -------
    dict
        Input, exporter-source, and rendered-output hashes. Include the .tex
        files in the paper with \\input after loading the booktabs package.
    """
    scores, protocol = load_results(results)
    rendered = {}
    for suffix, is_flux in (("flux", True), ("physical", False)):
        # flux - emission line targets
        # physical - z, velocity dispersion, M*, SFR etc.
        targets = [
            t
            for t in TARGET_LABELS
            if t in set(scores.target) and t.endswith("_flux") == is_flux
        ]
        if targets:
            rendered[f"physical_probes_{suffix}.tex"] = render_table(
                scores, targets, suffix
            )

    def record(path):
        return {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    manifest = {
        "inputs": [
            record(results / name) for name in ("full_table.csv", "protocol.json")
        ],
        "exporter": record(Path(__file__)),
        "targets": protocol["targets"],
        "arms": protocol["arms"],
        "seeds": protocol["mlp_seeds"],
        "statistic": "Direct linear test R2; MLP mean and min/max across training seeds; no bootstrap intervals",
        "outputs": {},
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, text in rendered.items():
        path = output / name
        path.write_text(text)
        manifest["outputs"][name] = record(path)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    """Export saved results to a new directory ready for manuscript inclusion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="Write original-sample tabular contents to OUTPUT/mlp_comparison.tex; use the manuscript tables/generated directory",
    )
    args = parser.parse_args()
    if args.comparison:
        scores, _ = load_results(args.results)
        args.output.mkdir(parents=True, exist_ok=True)
        target = args.output / "mlp_comparison.tex"
        target.write_text(render_comparison_table(scores))
        print(target)
        return
    manifest = export_results(args.results, args.output)
    for name in manifest["outputs"]:
        print(args.output / name)


if __name__ == "__main__":
    main()
