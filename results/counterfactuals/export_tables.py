"""Export Dn4000 tabular contents; captions and review colours belong to the manuscript."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def export_numbers(config_path, encoder_metrics, output):
    """Export prose values as LaTeX commands, with their sources and calculations.

    Parameters
    ----------
    config_path : pathlib.Path
        Counterfactual configuration identifying the analysis and prepared sample.
    encoder_metrics : pathlib.Path
        Lightning metrics CSV for the completed autoencoder training run.
    output : pathlib.Path
        Generated LaTeX file. A sibling JSON file records raw values, rounding,
        calculations and source-file checksums. Neither file contains prose.
    """
    config = json.loads(config_path.read_text())
    root = Path(config["output_directory"])
    paths = {
        "config": config_path,
        "sample_audit": Path(config["sample_directory"]) / "audit.json",
        "encoder_metrics": encoder_metrics,
        "population": root / "mc_three_seed_summary/population_statistics.csv",
        "tests": root / "mc_three_seed_summary/nominal_unadjusted_tests.csv",
        "validation": root / "observed_dn4000_check/metrics.json",
        "validation_rows": root / "observed_dn4000_check/per_galaxy.csv",
    }
    audit = json.loads(paths["sample_audit"].read_text())
    validation = json.loads(paths["validation"].read_text())
    population = pd.read_csv(paths["population"])
    tests = pd.read_csv(paths["tests"])
    rows = pd.read_csv(paths["validation_rows"])
    rows = rows.loc[rows.valid_observed.eq(True)]
    differences = rows.reconstruction_minus_observed.to_numpy()
    if (
        len(rows) != validation["n_observed_valid"]
        or not np.isfinite(differences).all()
    ):
        raise ValueError("Observed-validation rows do not match the saved metrics")
    np.testing.assert_allclose(np.median(differences), validation["median_bias"])
    np.testing.assert_allclose(
        population.nominal_mean_change_reduction,
        1 - abs(population.nominal_corrected_mean) / abs(population.mean_fibre),
    )
    if tests.duplicated(["seed", "offset"]).any():
        raise ValueError("Duplicate seed/offset bootstrap tests")
    np.testing.assert_allclose(
        tests.unadjusted_p, (tests.exceedances + 1) / (tests.bootstrap_resamples + 1)
    )
    records = {}

    def add(name, value, format_spec, source, calculation):
        if not np.isfinite(value):
            raise ValueError(f"Non-finite value for {name}")
        records[name] = {
            "value": float(value),
            "latex": format(value, format_spec),
            "format": format_spec,
            "source": source,
            "calculation": calculation,
        }

    for split, label in [("train", "Train"), ("val", "Validation"), ("test", "Test")]:
        add(
            f"Volume{label}Count",
            audit["final_counts"]["volume"][split],
            ",d",
            "sample_audit",
            f"final_counts.volume.{split}",
        )
    metrics = pd.read_csv(encoder_metrics)
    add(
        "EncoderEpochCount",
        int(metrics.epoch.max()) + 1,
        "d",
        "encoder_metrics",
        "max(epoch) + 1; Lightning epochs are zero-based",
    )
    for name, key, spec in [
        ("DnMedianBias", "median_bias", "+.4f"),
        ("DnObservedMinimum", "observed_minimum", ".3f"),
        ("DnObservedMaximum", "observed_maximum", ".3f"),
        ("DnCounterfactualMinimum", "counterfactual_minimum", ".3f"),
        ("DnCounterfactualMaximum", "counterfactual_maximum", ".3f"),
        ("DnValidationCount", "n_observed_valid", ",d"),
        ("DnParentCount", "n_parent", ",d"),
    ]:
        add(name, validation[key], spec, "validation", key)
    for q, label in [(0.16, "Low"), (0.84, "High")]:
        add(
            f"DnBiasPercentile{label}",
            float(np.quantile(differences, q)),
            "+.4f",
            "validation_rows",
            f"quantile({q}) of reconstruction_minus_observed; valid_observed=True",
        )
    reduction = 100 * population.nominal_mean_change_reduction
    for label, value in [("Minimum", reduction.min()), ("Maximum", reduction.max())]:
        add(
            f"ApertureReduction{label}",
            float(value),
            ".1f",
            "population",
            f"{label.lower()} of 100 * nominal_mean_change_reduction",
        )
    add("BootstrapComparisonCount", len(tests), "d", "tests", "number of rows")
    add(
        "BootstrapMinimumPCount",
        int(tests.exceedances.eq(0).sum()),
        "d",
        "tests",
        "number of rows with exceedances == 0",
    )
    add(
        "BootstrapBelowFivePercentCount",
        int(tests.unadjusted_p.lt(0.05).sum()),
        "d",
        "tests",
        "number of rows with unadjusted_p < 0.05",
    )
    # Named seed/offset values remain available for detailed numerical inspection.
    for name, seed, offset, spec in [
        ("BootstrapSeedFortyFourNegativeFourP", 44, -0.04, ".6f"),
        ("BootstrapSeedFortyThreePositiveTwoP", 43, 0.02, ".4f"),
    ]:
        selected = tests.loc[tests.seed.eq(seed) & np.isclose(tests.offset, offset)]
        if len(selected) != 1:
            raise ValueError(f"Expected one test for seed {seed}, offset {offset}")
        add(
            name,
            float(selected.unadjusted_p.iloc[0]),
            spec,
            "tests",
            f"unadjusted_p where seed={seed}, offset={offset}",
        )
    lines = [
        "% Generated by results/counterfactuals/export_tables.py; do not edit values.",
        "% See results_numbers.json for unrounded values and source calculations.",
        r"\providecommand{\ResultNumber}[1]{#1}",
    ]
    for name, record in records.items():
        lines += [
            f"% {record['source']}: {record['calculation']}",
            "\\newcommand{\\" + name + r"}{\ResultNumber{" + record["latex"] + "}}",
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    sources = {
        key: {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for key, path in paths.items()
    }
    output.with_suffix(".json").write_text(
        json.dumps({"sources": sources, "numbers": records}, indent=2) + "\n"
    )


def render_volume_cut_table(records):
    """Render saved catalogue-cut counts without changing the author's caption."""
    lines = [
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"$z_{\max}$ & $M_{r,\mathrm{lim}}-5\log_{10}h$ & Train & Validation & Test & Total & Quality-passed\\",
        r"\midrule",
    ]
    for row in records:
        if row["total"] != sum(row[k] for k in ("train", "val", "test")):
            raise ValueError("Volume-cut split counts do not sum to the total")
        cells = [f"{row['zmax']:.3f}", f"{row['limit']:.3f}"]
        cells += [f"{row[key]:,}" for key in ("train", "val", "test", "total")]
        cells += [f"{row['quality']:,}" if "quality" in row else r"\ldots"]
        if row["zmax"] == 0.15:
            cells = [r"\textbf{" + value + "}" for value in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=here / "config.json")
    parser.add_argument(
        "--tables-directory", type=Path, help="Generated tabular output directory"
    )
    parser.add_argument(
        "--numbers-output",
        type=Path,
        help="Also export prose-number commands and their source audit",
    )
    parser.add_argument(
        "--encoder-metrics",
        type=Path,
        help="Completed autoencoder metrics CSV, required with --numbers-output",
    )
    parser.add_argument(
        "--table-suffix",
        default="",
        help="Append to table filenames; use _values beside caption wrappers",
    )
    parser.add_argument(
        "--review-numbers",
        action="store_true",
        help="Wrap numerical table cells in the document's ResultNumber command",
    )
    parser.add_argument(
        "--volume-counts",
        type=Path,
        help="Optional JSON of previously calculated volume-cut counts",
    )
    args = parser.parse_args()
    if any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-"
        for c in args.table_suffix
    ):
        parser.error("--table-suffix must contain only letters, underscores or hyphens")

    def number(value):
        return r"\ResultNumber{" + value + "}" if args.review_numbers else value

    if args.numbers_output and not args.encoder_metrics:
        parser.error("--numbers-output requires --encoder-metrics")
    repo = here.parents[1]
    note = repo / "papers/wwdc_spectra/reviewer/additional_note_aas"
    tables = args.tables_directory or note / "tables/generated"
    tables.mkdir(parents=True, exist_ok=True)
    for basename in (
        "dn4000_seed_pvalues",
        "dn4000_attenuation_summary",
        "volume_cut_table",
    ):
        target = tables / f"{basename}{args.table_suffix}.tex"
        if target.exists() and r"\caption" in target.read_text():
            parser.error(
                "Refusing to overwrite a caption wrapper; use --table-suffix _values"
            )
    root = Path(json.loads(args.config.read_text())["output_directory"])
    source = root / "mc_three_seed_summary"

    frame = pd.read_csv(
        source / "population_statistics.csv"
    )  # load population statistics
    selected_ids = pd.read_parquet(source / "selection/galaxies.parquet").sid.to_numpy()
    assert (
        len(frame) == 12 and frame.n.eq(len(selected_ids)).all()
    )  # three seeds x four offsets
    assert not frame.duplicated(["seed", "offset"]).any()

    np.testing.assert_allclose(
        frame.nominal_mean_change_reduction,
        1 - abs(frame.nominal_corrected_mean) / abs(frame.mean_fibre),
    )  # check fractional reduction is correction
    tests = pd.read_csv(source / "nominal_unadjusted_tests.csv")
    assert len(tests) == len(frame)
    expected = frame[["seed", "offset", "nominal_corrected_mean"]].merge(
        tests[["seed", "offset", "mean"]], on=["seed", "offset"], validate="one_to_one"
    )  # first merge to check all is expected
    assert len(expected) == len(frame)
    np.testing.assert_allclose(expected["mean"], expected.nominal_corrected_mean)
    frame = frame.merge(
        tests.drop(columns="mean"), on=["seed", "offset"], validate="one_to_one"
    )  # match frame (population stats) with test (p-values)
    # create latex table for manuscript
    plines = [
        r"% Generated by export_tables.py from saved paired bootstrap resamples.",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrr@{}}",
        r"\toprule",
        r"$\Delta z$ & Seed 42 & Seed 43 & Seed 44 \\",
        r"\midrule",
    ]
    for delta in sorted(tests.offset.unique()):
        # add p-values for each offset
        cells = [f"${delta:+.2f}$"]
        for seed in [42, 43, 44]:
            value = tests.loc[
                tests.seed.eq(seed) & tests.offset.eq(delta), "unadjusted_p"
            ].iloc[0]
            mantissa, exponent = f"{value:.2e}".split("e")
            cells.append("$" + number(f"{mantissa}\\times10^{{{int(exponent)}}}") + "$")
        plines.append(" & ".join(cells) + r" \\")
    plines.extend([r"\bottomrule", r"\end{tabular*}"])
    (tables / f"dn4000_seed_pvalues{args.table_suffix}.tex").write_text(
        "\n".join(plines) + "\n"
    )  # save tex table
    print(tests[["offset", "seed", "unadjusted_p"]].to_string(index=False))

    # Nomial corrected mean changes and reduction from original as a percentage after aperture correction
    lines = [
        r"% Generated by results/counterfactuals/export_tables.py",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Seed 42} & \multicolumn{2}{c}{Seed 43} & \multicolumn{2}{c}{Seed 44} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"$\Delta z$ & Mean & Reduction & Mean & Reduction & Mean & Reduction \\",
        r"\midrule",
    ]
    indexed = frame.set_index(["offset", "seed"])
    zero = pd.read_csv(source / "zero_offset_controls.csv").set_index("seed")
    for delta in sorted(set(frame.offset) | {0.0}):
        cells = [f"${delta:+.2f}$"]
        for seed in [42, 43, 44]:
            if delta == 0:
                mean = zero.loc[seed, "nominal_corrected_mean"]
                reduction = r"---"
            else:
                row = indexed.loc[(delta, seed)]
                mean = row.nominal_corrected_mean
                reduction = (
                    number(f"{100 * row.nominal_mean_change_reduction:.1f}") + r"\%"
                )
            mantissa, exponent = f"{mean:+.2e}".split("e")
            cells.extend(
                [
                    "$" + number(f"{mantissa}\\times10^{{{int(exponent)}}}") + "$",
                    reduction,
                ]
            )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (tables / f"dn4000_attenuation_summary{args.table_suffix}.tex").write_text(
        "\n".join(lines) + "\n"
    )  # save table

    if args.volume_counts:
        records = json.loads(args.volume_counts.read_text())
        (tables / f"volume_cut_table{args.table_suffix}.tex").write_text(
            render_volume_cut_table(records)
        )
    if args.numbers_output:
        export_numbers(args.config, args.encoder_metrics, args.numbers_output)

    print(
        "Saved generated table contents; manuscript captions and colours were not changed."
    )


if __name__ == "__main__":
    main()
