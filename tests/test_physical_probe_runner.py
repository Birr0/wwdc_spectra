"""Verify checkpoint resume and equivalence to the reviewed fitting function."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Allow this test to be checked before installation.
if not (ROOT / "results/table_2/physical_probes.py").exists():
    ROOT = Path("/home/birr0/Desktop/wwdc_spectra")
sys.path.insert(0, str(ROOT / "src"))
from wwdc_spectra.evaluation.physical_probes import run_comparison


class RunnerTests(unittest.TestCase):
    def test_parallel_equivalence_partial_resume_and_configuration_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(42)
            frames = []
            for i, split in enumerate(("train", "val", "test")):
                x = rng.normal(size=(40, 3))
                frame = pd.DataFrame(
                    dict(
                        sid=np.arange(i * 40, (i + 1) * 40),
                        z=rng.uniform(0.02, 0.2, 40),
                        cond=list(x),
                        lgm_tot_p50=10 + x[:, 0],
                    )
                )
                frame.to_parquet(root / f"{split}.parquet", index=False)
                frames.append(frame)
            cmd = [
                sys.executable,
                str(ROOT / "results/table_2/physical_probes.py"),
                "--train",
                str(root / "train.parquet"),
                "--validation",
                str(root / "val.parquet"),
                "--test",
                str(root / "test.parquet"),
                "--output",
                str(root / "fits"),
                "--targets",
                "lgm_tot_p50",
                "--arms",
                "cond",
                "--seeds",
                "42",
                "43",
                "--workers",
                "2",
                "--max-iter",
                "2",
                "--resume",
            ]
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            subprocess.run(cmd, env=env, check=True, capture_output=True)
            expected = run_comparison(
                *frames,
                targets=["lgm_tot_p50"],
                arms=["cond"],
                seeds=[42, 43],
                max_iter=2,
            )
            actual = pd.read_csv(root / "fits/full_table.csv")
            pd.testing.assert_frame_equal(
                actual[expected.columns], expected, check_dtype=False
            )
            kept = root / "fits/completed/lgm_tot_p50__cond__42.json"
            stamp = kept.stat().st_mtime_ns
            (root / "fits/completed/lgm_tot_p50__cond__43.json").unlink()
            result = subprocess.run(
                cmd, env=env, check=True, capture_output=True, text=True
            )
            self.assertIn("Starting 1 pending fits", result.stdout)
            self.assertEqual(kept.stat().st_mtime_ns, stamp)
            self.assertEqual(
                json.loads((root / "fits/protocol.json").read_text())["completed_fits"],
                2,
            )
            changed = cmd.copy()
            changed[changed.index("--max-iter") + 1] = "3"
            result = subprocess.run(changed, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Resume refused", result.stderr)


if __name__ == "__main__":
    unittest.main()
