"""Guard fixed manuscript exports against incomplete or misleading tables."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

SCRIPT = (
    Path(__file__).resolve().parents[1] / "results/table_2/export_physical_probes.py"
)
if not SCRIPT.exists():
    SCRIPT = Path(__file__).with_name("export_physical_probes.py")
spec = importlib.util.spec_from_file_location("export_physical_probes", SCRIPT)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class ExportTests(unittest.TestCase):
    def fixture(self, root):
        protocol = dict(
            status="complete",
            targets=["lgm_tot_p50", "h_alpha_flux", "z"],
            arms=["cond", "cond+z"],
            mlp_seeds=[42, 43],
        )
        rows = []
        for target in protocol["targets"]:
            for arm in protocol["arms"]:
                if target == "z" and arm.endswith("+z"):
                    continue
                for seed, score in [(42, 0.2), (43, 0.4)]:
                    rows.append(
                        dict(
                            target=target,
                            arm=arm,
                            model_seed=seed,
                            linear_r2=0.123456,
                            mlp_r2=score,
                            n_train=100,
                            n_validation=20,
                            n_test=30,
                            mlp_hit_cap=(seed == 43),
                        )
                    )
        pd.DataFrame(rows).to_csv(root / "full_table.csv", index=False)
        (root / "protocol.json").write_text(json.dumps(protocol))

    def test_fixed_numbers_labels_and_deterministic_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.fixture(root)
            manifest = exporter.export_results(root, root / "latex")
            text = (root / "latex/physical_probes_physical.tex").read_text()
            self.assertIn("$0.123$", text)
            self.assertIn("$0.300$ ($0.200$--$0.400$)", text)
            self.assertIn("not a confidence interval", text)
            self.assertIn("3 of 6 MLP fits reached", text)
            self.assertIn(r"\label{tab:physical_probes_physical}", text)
            self.assertEqual(len(manifest["outputs"]), 2)
            scores, _ = exporter.load_results(root)
            targets = ["z", "lgm_tot_p50"]
            self.assertEqual(
                exporter.render_table(scores, targets, "physical"),
                exporter.render_table(
                    scores.sample(frac=1, random_state=8), targets, "physical"
                ),
            )
            with self.assertRaises(FileExistsError):
                exporter.export_results(root, root / "latex")

    def test_rejects_running_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.fixture(root)
            p = json.loads((root / "protocol.json").read_text())
            p["status"] = "running"
            (root / "protocol.json").write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError, "complete"):
                exporter.export_results(root, root / "latex")
            self.assertFalse((root / "latex").exists())

    def test_rejects_missing_duplicate_nonfinite_and_unpaired_results(self):
        for case in ("missing", "duplicate", "nonfinite", "counts", "linear"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self.fixture(root)
                d = pd.read_csv(root / "full_table.csv")
                if case == "missing":
                    d = d.iloc[1:]
                if case == "duplicate":
                    d = pd.concat([d, d.iloc[:1]])
                if case == "nonfinite":
                    d.loc[0, "mlp_r2"] = float("inf")
                if case == "counts":
                    d.loc[0, "n_test"] = 29
                if case == "linear":
                    d.loc[0, "linear_r2"] = 0.5
                d.to_csv(root / "full_table.csv", index=False)
                with self.assertRaises(ValueError):
                    exporter.load_results(root)


if __name__ == "__main__":
    unittest.main()
