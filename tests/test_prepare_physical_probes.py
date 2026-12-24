"""Check exact IDs, selection, split preservation, and preparation provenance."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.io import fits

SCRIPT = (
    Path(__file__).resolve().parents[1] / "results/table_2/prepare_physical_probes.py"
)
# Tests can also run next to a staged script before installation.
if not SCRIPT.exists():
    SCRIPT = Path(__file__).with_name("prepare_physical_probes.py")
spec = importlib.util.spec_from_file_location("prepare_physical_probes", SCRIPT)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class PreparationTests(unittest.TestCase):
    def test_exact_id_parsing(self):
        number = 9007199254740993
        actual = prepare.spectrum_ids(
            pd.Series([number, str(number), str(number).encode(), f"b'{number}'"])
        )
        self.assertEqual(actual.tolist(), [number] * 4)
        for invalid in [float(number), "prefix123", None, "123.0", str(2**63)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prepare.spectrum_ids(pd.Series([invalid]))

    def fake_fetch(self, data_home, download_if_missing):
        self.assertTrue(download_if_missing)
        for i in (1, 2):
            (Path(data_home) / f"SDSSspecgalsDR8_{i}.fit.gz").write_bytes(
                f"part{i}".encode()
            )

    def test_partial_cache_raises_without_fetching(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            first = home / "SDSSspecgalsDR8_1.fit.gz"
            first.write_bytes(b"existing")
            with patch("astroML.datasets.fetch_sdss_specgals") as fetch:
                with self.assertRaisesRegex(FileNotFoundError, "Incomplete SDSS DR8"):
                    prepare.resolve_catalogue(catalogue_home=home)
            fetch.assert_not_called()
            self.assertEqual(first.read_bytes(), b"existing")
            self.assertEqual(list(home.iterdir()), [first])

    def test_complete_cache_does_not_fetch(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            self.fake_fetch(home, True)
            with patch("astroML.datasets.fetch_sdss_specgals") as fetch:
                _, acquisition = prepare.resolve_catalogue(catalogue_home=home)
            fetch.assert_not_called()
            self.assertEqual(acquisition["method"], "local")

    def test_missing_both_explicit_parts_fetches(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / f"SDSSspecgalsDR8_{i}.fit.gz" for i in (1, 2)]
            with patch(
                "astroML.datasets.fetch_sdss_specgals", side_effect=self.fake_fetch
            ) as fetch:
                actual, acquisition = prepare.resolve_catalogue(paths)
            fetch.assert_called_once_with(data_home=temp, download_if_missing=True)
            self.assertEqual(actual, paths)
            self.assertEqual(len(acquisition["downloaded_files"]), 2)
            self.assertTrue(all(p.is_file() for p in actual))

    def test_missing_custom_catalogue_does_not_fetch(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch("astroML.datasets.fetch_sdss_specgals") as fetch:
                with self.assertRaisesRegex(FileNotFoundError, "custom"):
                    prepare.resolve_catalogue([Path(temp) / "custom.fits"])
            fetch.assert_not_called()

    def test_download_failure_propagates(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch(
                "astroML.datasets.fetch_sdss_specgals", side_effect=OSError("offline")
            ):
                with self.assertRaisesRegex(OSError, "offline"):
                    prepare.resolve_catalogue(catalogue_home=Path(temp))

    def make_sources(self, root):
        base = 9007199254740993
        ids = np.arange(base, base + 12, dtype=np.int64)
        catalogue = root / "catalogue.fits"
        fits.BinTableHDU.from_columns(
            [
                fits.Column(name="specObjID", format="K", array=ids),
                fits.Column(name="lgm_tot_p50", format="D", array=np.full(12, -9999.0)),
                fits.Column(name="z", format="D", array=np.full(12, 99.0)),
            ]
        ).writeto(catalogue)
        for i, split in enumerate(prepare.SPLITS):
            dest = root / "embeddings" / split
            dest.mkdir(parents=True)
            pd.DataFrame(
                {
                    "id": [
                        str(x)
                        for x in [
                            ids[4 * i],
                            ids[4 * i + 1],
                            ids[4 * i + 2],
                            base + 100 + i,
                        ]
                    ],
                    "z": [0.1] * 4,
                    "mask_ratio": [0.5, 0.6, np.nan, 0.1],
                    "cond": [np.array([1.0, 2.0])] * 4,
                }
            ).to_parquet(dest / "0.parquet", index=False)
        return catalogue, ids

    def test_prepare_preserves_splits_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            catalogue, ids = self.make_sources(root)
            output = root / "prepared"
            manifest = prepare.prepare_inputs(
                root / "embeddings",
                [catalogue],
                output,
                representations=["cond"],
                targets=["lgm_tot_p50", "z"],
            )
            self.assertEqual(manifest["status"], "complete")
            for i, split in enumerate(prepare.SPLITS):
                frame = pd.read_parquet(output / f"{split}_prepared.parquet")
                self.assertEqual(frame.sid.tolist(), [ids[4 * i]])
                self.assertEqual(frame.z.tolist(), [0.1])
                self.assertEqual(frame.lgm_tot_p50.tolist(), [-9999.0])
                self.assertEqual(manifest["splits"][split]["quality"], 2)
                self.assertEqual(manifest["splits"][split]["unmatched"], 1)
                self.assertEqual(
                    manifest["splits"][split]["output"]["sha256"],
                    prepare.sha256(output / f"{split}_prepared.parquet"),
                )
            with self.assertRaises(FileExistsError):
                prepare.prepare_inputs(
                    root / "embeddings",
                    [catalogue],
                    output,
                    representations=["cond"],
                    targets=["lgm_tot_p50"],
                )

    def test_overlap_marks_run_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            catalogue, _ = self.make_sources(root)
            source = root / "embeddings/train/0.parquet"
            (root / "embeddings/val/0.parquet").write_bytes(source.read_bytes())
            with self.assertRaisesRegex(ValueError, "overlap"):
                prepare.prepare_inputs(
                    root / "embeddings",
                    [catalogue],
                    root / "out",
                    representations=["cond"],
                    targets=["lgm_tot_p50"],
                )
            self.assertEqual(
                json.loads((root / "out/manifest.json").read_text())["status"], "failed"
            )

    def test_duplicate_catalogue_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            catalogue, _ = self.make_sources(Path(temp))
            with self.assertRaisesRegex(ValueError, "Duplicate catalogue"):
                prepare.read_catalogue([catalogue, catalogue], ["lgm_tot_p50"])


if __name__ == "__main__":
    unittest.main()
