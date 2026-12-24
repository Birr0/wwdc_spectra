"""Guard pairing, redshift leakage, transformations and the reviewed estimator."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from wwdc_spectra.evaluation.physical_probes import (
    validate_frame,
    fit_and_score,
    matrix,
    run_comparison,
    target_rows,
)


class PhysicalProbeTests(unittest.TestCase):
    def frame(self, start=0, n=100):
        rng = np.random.default_rng(start)
        x = rng.normal(size=(n, 3))
        return pd.DataFrame(
            dict(
                sid=np.arange(start, start + n),
                orig=list(x),
                cond=list(x / 2),
                uncond=list(x + 1),
                z=np.linspace(0.05, 0.15, n),
                z_y=np.zeros(n),
                lgm_tot_p50=10 + x[:, 0] + 0.2 * x[:, 1] ** 2,
            )
        )

    def test_filters_and_embedding_redshift(self):
        d = self.frame()
        d["h_alpha_flux"] = 10.0
        d.loc[:4, "h_alpha_flux"] = [0, -1, -9999, np.inf, np.nan]
        rows, y = target_rows(d, "h_alpha_flux")
        self.assertEqual(len(rows), 95)
        np.testing.assert_array_equal(y, np.ones(95))
        np.testing.assert_array_equal(matrix(d, "cond+z")[:, -1], d.z)

    def test_rejects_overlap_and_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            run_comparison(
                self.frame(), self.frame(1000), self.frame(), targets=["lgm_tot_p50"]
            )
        d = self.frame()
        d.loc[1, "sid"] = d.loc[0, "sid"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_frame(d, targets=["lgm_tot_p50"])

    def test_pairing_and_no_redshift_as_its_own_predictor(self):
        train, test = self.frame(), self.frame(1000)
        train.loc[0, "lgm_tot_p50"] = np.nan
        with patch(
            "wwdc_spectra.evaluation.physical_probes.fit_and_score", return_value={}
        ) as fit:
            run_comparison(
                train,
                self.frame(2000),
                test,
                targets=["lgm_tot_p50", "z"],
                seeds=[42],
            )
        calls = fit.call_args_list
        self.assertEqual(len(calls), 8)  # five physical-property + three z arms
        for call in calls[:5]:
            self.assertEqual(len(call.args[0]), 99)
            np.testing.assert_array_equal(call.args[0].sid, np.arange(1, 100))
        self.assertTrue(all("+" not in c.args[7] for c in calls[5:]))

    def test_linear_control_matches_existing_unscaled_ols(self):
        train, test = self.frame(), self.frame(1000)
        tr, yt = target_rows(train, "lgm_tot_p50")
        te, ye = target_rows(test, "lgm_tot_p50")
        va, yv = target_rows(self.frame(2000), "lgm_tot_p50")
        with threadpool_limits(limits=1):
            expected = (
                LinearRegression()
                .fit(matrix(tr, "orig"), yt)
                .score(matrix(te, "orig"), ye)
            )
            actual = fit_and_score(
                tr, va, te, yt, yv, ye, "lgm_tot_p50", "orig", 42, 500
            )
        self.assertAlmostEqual(actual["linear_r2"], expected, places=12)
        self.assertTrue(np.isfinite(actual["mlp_r2"]))

    def test_validation_does_not_change_sample_or_redshift(self):
        frame = self.frame()
        frame["mask_ratio"] = 1.0
        frame["z_x"] = -1.0
        frame.index = np.arange(500, 600)
        before = frame.copy(deep=True)
        validate_frame(frame, targets=["lgm_tot_p50"])
        pd.testing.assert_frame_equal(frame, before)
        with patch(
            "wwdc_spectra.evaluation.physical_probes.fit_and_score", return_value={}
        ) as fit:
            run_comparison(
                frame,
                self.frame(1000),
                self.frame(2000),
                targets=["lgm_tot_p50"],
                seeds=[42],
            )
        self.assertEqual(len(fit.call_args.args[0]), 100)
        np.testing.assert_array_equal(fit.call_args.args[0].z, before.z)

    def test_requires_prepared_columns_and_valid_ids(self):
        for column in ("sid", "z", "orig", "lgm_tot_p50"):
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(ValueError, "Missing"),
            ):
                validate_frame(
                    self.frame().drop(columns=column), targets=["lgm_tot_p50"]
                )
        for ids in (pd.Series([None] * 100), self.frame().sid.astype(str)):
            frame = self.frame().assign(sid=ids)
            with self.assertRaisesRegex(ValueError, "non-null integers"):
                validate_frame(frame, targets=["lgm_tot_p50"])
        with self.assertRaisesRegex(ValueError, "prepared embedding-redshift"):
            validate_frame(self.frame(), targets=["z_x"])

    def test_all_split_pairs_must_be_disjoint(self):
        for frames in (
            (self.frame(), self.frame(), self.frame(1000)),
            (self.frame(), self.frame(1000), self.frame(1000)),
        ):
            with self.assertRaisesRegex(ValueError, "overlap"):
                run_comparison(*frames, targets=["lgm_tot_p50"])

    def test_validation_rows_are_paired_and_filtered(self):
        validation = self.frame(2000)
        validation.loc[0, "lgm_tot_p50"] = np.nan
        with patch(
            "wwdc_spectra.evaluation.physical_probes.fit_and_score", return_value={}
        ) as fit:
            run_comparison(
                self.frame(),
                validation,
                self.frame(1000),
                targets=["lgm_tot_p50"],
                seeds=[42, 43],
            )
        for call in fit.call_args_list:
            np.testing.assert_array_equal(call.args[1].sid, np.arange(2001, 2100))
        self.assertEqual(len(fit.call_args_list), 10)

    def test_external_validation_restores_best_epoch_and_training_only_scalers(self):
        from sklearn.preprocessing import StandardScaler

        tr, yt = target_rows(self.frame(), "lgm_tot_p50")
        va, yv = target_rows(self.frame(2000), "lgm_tot_p50")
        te, ye = target_rows(self.frame(1000), "lgm_tot_p50")
        validation_scores = iter([0.1, 0.9] + [0.2] * 21)
        epoch = 0
        predicted_epochs = []
        with patch("wwdc_spectra.evaluation.physical_probes.MLPRegressor") as cls:
            model = cls.return_value

            def step(x, y):
                nonlocal epoch
                epoch += 1
                np.testing.assert_allclose(
                    x, StandardScaler().fit_transform(matrix(tr, "orig"))
                )
                np.testing.assert_allclose(
                    y, StandardScaler().fit_transform(yt[:, None]).ravel()
                )
                model.coefs_ = [np.array([float(epoch)])]
                model.intercepts_ = [np.zeros(1)]

            def predict(x):
                predicted_epochs.append(model.coefs_[0][0])
                if len(predicted_epochs) <= 23:
                    np.testing.assert_allclose(
                        x,
                        StandardScaler()
                        .fit(matrix(tr, "orig"))
                        .transform(matrix(va, "orig")),
                    )
                return np.zeros(len(x))

            model.partial_fit.side_effect = step
            model.predict.side_effect = predict

            def score(y, pred):
                if (
                    model.partial_fit.call_count == len(predicted_epochs)
                    and len(predicted_epochs) <= 23
                ):
                    np.testing.assert_allclose(
                        y,
                        StandardScaler()
                        .fit(yt[:, None])
                        .transform(yv[:, None])
                        .ravel(),
                    )
                    return next(validation_scores)
                return 0.0

            with patch(
                "wwdc_spectra.evaluation.physical_probes.r2_score", side_effect=score
            ):
                result = fit_and_score(
                    tr, va, te, yt, yv, ye, "lgm_tot_p50", "orig", 42, 100
                )
            self.assertFalse(cls.call_args.kwargs["early_stopping"])
            self.assertEqual(result["mlp_best_epoch"], 2)
            self.assertEqual(result["mlp_n_iter"], 23)
            self.assertFalse(result["mlp_hit_cap"])
            self.assertEqual(predicted_epochs[-1], 2)


if __name__ == "__main__":
    unittest.main()
