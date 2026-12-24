"""Guard volume input normalization and original split membership."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path("/home/birr0/Desktop/wwdc_spectra")
sys.path.insert(0, str(ROOT / "results/table_2"))
SCRIPT = Path(__file__).with_name("prepare_volume_probe_sources.py")
if not SCRIPT.exists():
    SCRIPT = ROOT / "results/table_2/prepare_volume_probe_sources.py"
spec = importlib.util.spec_from_file_location("volume_sources", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class VolumeSourceTests(unittest.TestCase):
    def frame(self):
        x = np.arange(10, dtype=float)[None, :]
        return pd.DataFrame(
            dict(
                id=["9007199254740993"],
                Z=[0.1],
                z=[99.0],
                mask_ratio=[0.2],
                orig=[x],
                cond=[x],
                uncond=[x],
            )
        )

    def test_explicit_embedding_redshift_and_exact_ids(self):
        f = m.canonical_source(self.frame(), redshift="Z", identifier="id")
        self.assertEqual(f.z.tolist(), [0.1])
        self.assertEqual(f.id.tolist(), ["9007199254740993"])
        np.testing.assert_array_equal(f.cond.iloc[0], np.arange(10))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            m.canonical_source(
                pd.concat([self.frame(), self.frame()]), redshift="Z", identifier="id"
            )

    def test_membership_and_values_must_match_original_split(self):
        f = m.canonical_source(self.frame(), redshift="Z", identifier="id")
        manifest = pd.DataFrame(
            dict(
                sid=[9007199254740993],
                arm=["volume"],
                split=["val"],
                Z=[0.1],
                mask_ratio=[0.2],
            )
        )
        m.check_membership(f, manifest, "val")
        with self.assertRaisesRegex(ValueError, "wrong split"):
            m.check_membership(f, manifest, "train")
        f.loc[0, "z"] = 0.15
        with self.assertRaises(AssertionError):
            m.check_membership(f, manifest, "val")


if __name__ == "__main__":
    unittest.main()
