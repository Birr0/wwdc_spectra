"""Regression checks for separate, fixed CALIFA correction neighbours."""
import numpy as np
import pandas as pd
import pytest
from results.counterfactuals.aperture import (
    correct_dn4000, select_neighbours,
)


@pytest.fixture
def inputs():
    galaxies = pd.DataFrame(dict(
        colour=[0.], magnitude=[-21.], log_radius=[1.],
        sigma_colour=[.05], sigma_magnitude=[.1],
        sigma_log_radius=[.01], sigma_dn4000=[.01],
    ))
    calibration = dict(
        redshift=np.array([.1, .2]),
        first=np.array([[.1, .6], [.2, .8]]),
        second=np.array([[.3, .7], [.4, .9]]),
        fibre=np.array([[1., 1.], [2., 3.]]),
        colour=np.array([0., 0.]), magnitude=np.array([-19., -21.]),
        log_radius=np.array([0., 1.]),
    )
    return galaxies, calibration


def test_separate_matches_stay_fixed_across_targets_and_draws(inputs):
    g, cal = inputs
    neighbours = select_neighbours(g, .1, [1.], cal)
    np.testing.assert_array_equal(neighbours, [[0, 1]])
    np.testing.assert_allclose(
        correct_dn4000(g, .1, [1.], cal, neighbours=neighbours), [1.5])
    # A new search using target Dn4000 would pick row 1 for d1.
    np.testing.assert_array_equal(select_neighbours(g, .2, [3.], cal), [[1, 1]])
    repeated = g.iloc[[0, 0, 0]]
    fixed = np.repeat(neighbours, 3, axis=0)
    target = np.array([1., 3., 5.])
    corrected = correct_dn4000(repeated, .2, target, cal, neighbours=fixed)
    np.testing.assert_allclose(corrected - target, [.6 + .9] * 3)
    # A zero-displacement correction cancels, including perturbed values.
    at_reference = correct_dn4000(repeated, .1, target, cal, neighbours=fixed)
    np.testing.assert_allclose(at_reference - 1.5, target - 1.)


def test_nearest_redshift_and_reference_only_uncertainties(inputs):
    g, cal = inputs
    neighbours = select_neighbours(g, .1, [1.], cal)
    g['sigma_dn4000'] = np.nan  # Application must not use a target uncertainty.
    np.testing.assert_allclose(
        correct_dn4000(g, .19, [2.], cal, neighbours=neighbours), [3.5])


def test_missing_fixed_correction_raises_instead_of_reselecting(inputs):
    g, cal = inputs
    neighbours = select_neighbours(g, .1, [1.], cal)
    cal['first'][0, 1] = np.nan
    with pytest.raises(ValueError, match='Fixed neighbour correction missing'):
        correct_dn4000(g, .2, [3.], cal, neighbours=neighbours)


def test_candidate_validity_is_separate_for_each_term(inputs):
    g, cal = inputs
    cal['second'][0, 0] = np.nan
    cal['first'][1, 0] = np.nan
    np.testing.assert_array_equal(select_neighbours(g, .1, [1.], cal), [[0, 1]])


@pytest.mark.parametrize('column', [
    'sigma_colour', 'sigma_magnitude', 'sigma_log_radius', 'sigma_dn4000',
])
def test_invalid_matching_uncertainties_fail(inputs, column):
    g, cal = inputs
    g[column] = 0.
    with pytest.raises(ValueError, match='uncertainties positive'):
        select_neighbours(g, .1, [1.], cal)


def test_selection_requires_coverage_at_every_offset(inputs):
    g, cal = inputs
    cal['first'][0, 1] = np.nan
    # d1's observed-redshift favourite is unavailable at the target.
    neighbours = select_neighbours(g, .1, [1.], cal, offsets=[0., .1])
    np.testing.assert_array_equal(neighbours, [[1, 1]])
    np.testing.assert_allclose(
        correct_dn4000(g, .2, [3.], cal, neighbours=neighbours), [4.7])


def test_coverage_is_specific_to_each_term(inputs):
    g, cal = inputs
    cal['second'][0, 1] = np.nan
    cal['first'][1, 1] = np.nan
    np.testing.assert_array_equal(
        select_neighbours(g, .1, [1.], cal, offsets=[.1]), [[0, 1]])


def test_no_fully_covered_candidate_fails_during_selection(inputs):
    g, cal = inputs
    cal['first'][:, 1] = np.nan
    with pytest.raises(ValueError, match='full correction coverage'):
        select_neighbours(g, .1, [1.], cal, offsets=[.1])
