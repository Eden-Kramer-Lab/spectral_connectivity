import contextlib
import re
import subprocess
import sys
import warnings

import numpy as np
import pytest

from spectral_connectivity.connectivity import Connectivity
from spectral_connectivity.statistics import (
    Benjamini_Hochberg_procedure,
    Bonferroni_correction,
    adjust_for_multiple_comparisons,
    coherence_bias,
    coherence_fisher_z_transform,
    coherence_rate_adjustment,
    coherence_significance_p_value,
    get_normal_distribution_p_values,
    jackknife_confidence_interval,
    power_bias,
    power_confidence_intervals,
    power_fisher_z_transform,
    power_variance,
)
from spectral_connectivity.transforms import Multitaper
from tests._deprecation_helpers import warns_once_at_the_call
from tests._monte_carlo import replicate_mean_and_limit

# Two-sided 95% critical values: the standard normal, norm.ppf(0.975), and
# Student t with n - 1 degrees of freedom for n = 3, 4, and 5 leave-one-out
# replicates, t.ppf(0.975, df), to double precision (computed with mpmath).
_Z_975 = 1.959963984540054
_T_975_DF2 = 4.302652729749464
_T_975_DF3 = 3.1824463052837096
_T_975_DF4 = 2.7764451051977944
# SciPy's t.ppf differs from the exact quantile by up to ~1e-11 relative before
# SciPy 1.16 (the version installed with Python 3.10). Bounds that scale with a
# t quantile are compared at this tolerance, which still separates t from the
# normal quantile by orders of magnitude.
_T_QUANTILE_RTOL = 1e-9


@pytest.mark.parametrize("correction", [Benjamini_Hochberg_procedure, Bonferroni_correction])
@pytest.mark.parametrize("bad_alpha", [0, 1, -0.1, np.nan, np.inf, True, "0.05"])
def test_multiple_comparison_corrections_validate_alpha(correction, bad_alpha):
    with pytest.raises(ValueError, match="alpha must be a finite number"):
        correction(np.array([0.01, 0.2]), alpha=bad_alpha)


def test_bonferroni_handles_empty_and_nonfinite_families():
    assert Bonferroni_correction(np.array([])).shape == (0,)
    result = Bonferroni_correction(np.array([0.01, np.nan, np.inf]), alpha=0.05)
    np.testing.assert_array_equal(result, [True, False, False])


def test_bonferroni_warns_when_whole_family_undefined():
    """A fully non-finite Bonferroni family warns, matching Benjamini-Hochberg.

    Both corrections exclude undefined tests; the all-undefined case must be
    equally loud, or "nothing significant" hides that nothing was testable.
    """
    with pytest.warns(UserWarning, match="every p-value is non-finite"):
        result = Bonferroni_correction(np.array([np.nan, np.inf]), alpha=0.05)
    assert not result.any()
    # A finite value in the family must NOT warn; an empty family must NOT warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Bonferroni_correction(np.array([0.01, np.nan]), alpha=0.05)
        Bonferroni_correction(np.array([]), alpha=0.05)


def test_adjust_for_multiple_comparisons_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unknown multiple-comparisons method"):
        adjust_for_multiple_comparisons(np.array([0.1]), method="not-a-method")


_MULTIPLE_COMPARISONS = {
    "Benjamini_Hochberg_procedure": Benjamini_Hochberg_procedure,
    "Bonferroni_correction": Bonferroni_correction,
}


@pytest.fixture
def p_value_grid():
    """P-values shaped (3, 4, 5): small values that some families keep, with
    undefined (NaN) tests scattered through them."""
    rng = np.random.default_rng(140)
    p_values = rng.uniform(0, 1, (3, 4, 5)) ** 3
    p_values[rng.uniform(size=p_values.shape) < 0.1] = np.nan
    return p_values


@pytest.mark.parametrize("method", list(_MULTIPLE_COMPARISONS))
@pytest.mark.parametrize("axis", [0, -1, (1, 2), (2, 0), (0, 1, 2)], ids=str)
def test_adjust_for_multiple_comparisons_corrects_each_family_on_its_own(
    p_value_grid, method, axis
):
    """With ``axis``, the tests along those axes form one family: each slice
    along the other axes gets the one-family correction of its own values."""
    result = adjust_for_multiple_comparisons(p_value_grid, alpha=0.1, method=method, axis=axis)
    family_axes = tuple(np.atleast_1d(axis) % p_value_grid.ndim)
    other_axes = [dim for dim in range(p_value_grid.ndim) if dim not in family_axes]
    expected = np.zeros(p_value_grid.shape, dtype=bool)
    for index in np.ndindex(*(p_value_grid.shape[dim] for dim in other_axes)):
        selection = [slice(None)] * p_value_grid.ndim
        for dim, position in zip(other_axes, index, strict=True):
            selection[dim] = position
        family = p_value_grid[tuple(selection)]
        # The one-family correction pools the family's axes, so the order in
        # which ``axis`` lists them cannot matter.
        expected[tuple(selection)] = _MULTIPLE_COMPARISONS[method](family, alpha=0.1)
    assert result.shape == p_value_grid.shape
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("method", list(_MULTIPLE_COMPARISONS))
def test_adjust_for_multiple_comparisons_without_axis_pools_every_test(p_value_grid, method):
    """``axis=None`` is one family of every p-value, which differs from a
    family per slice on this grid."""
    pooled = adjust_for_multiple_comparisons(p_value_grid, alpha=0.1, method=method)
    np.testing.assert_array_equal(
        pooled, _MULTIPLE_COMPARISONS[method](p_value_grid.ravel(), alpha=0.1).reshape(3, 4, 5)
    )
    per_row = adjust_for_multiple_comparisons(p_value_grid, alpha=0.1, method=method, axis=-1)
    assert not np.array_equal(pooled, per_row)


def test_adjust_for_multiple_comparisons_warns_once_for_undefined_families():
    """Families with no finite p-value are all-False and reported in one
    warning at the caller that counts them, however many there are; the other
    families are corrected as usual."""
    p_values = np.full((6, 2), np.nan)
    p_values[0] = [0.001, 0.5]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = adjust_for_multiple_comparisons(p_values, axis=-1)
    assert len(record) == 1
    assert "5 of 6 families (the slices along axis=-1) have no finite p-value" in str(
        record[0].message
    )
    assert record[0].filename == __file__
    expected = np.zeros((6, 2), dtype=bool)
    expected[0, 0] = True
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("method", list(_MULTIPLE_COMPARISONS))
def test_undefined_family_warning_points_at_the_caller(method):
    """Called directly or through adjust_for_multiple_comparisons, the warning
    for a family with no finite p-value names the caller's line."""
    p_values = np.array([np.nan, np.inf])
    for call in (
        lambda: _MULTIPLE_COMPARISONS[method](p_values),
        lambda: adjust_for_multiple_comparisons(p_values, method=method),
    ):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            call()
        assert [w.filename for w in record] == [__file__]


@pytest.mark.parametrize(
    ("axis", "error", "match"),
    [
        (2, ValueError, "axis 2 is out of bounds for p_values with 2 dimension"),
        (-3, ValueError, "axis -3 is out of bounds"),
        ((0, -2), ValueError, "names the same axis more than once"),
        (True, TypeError, "axis must be an int, a tuple of ints, or None"),
        (1.0, TypeError, "axis must be an int, a tuple of ints, or None"),
        ([0], TypeError, "axis must be an int, a tuple of ints, or None"),
    ],
    ids=str,
)
def test_adjust_for_multiple_comparisons_rejects_an_invalid_axis(axis, error, match):
    with pytest.raises(error, match=match):
        adjust_for_multiple_comparisons(np.full((2, 3), 0.01), axis=axis)


def test_adjust_for_multiple_comparisons_validates_alpha_with_no_family():
    """An array with no families still has its significance level checked."""
    with pytest.raises(ValueError, match="alpha must be a finite number"):
        adjust_for_multiple_comparisons(np.zeros((0, 3)), alpha=2, axis=-1)


@pytest.mark.parametrize(("shape", "axis"), [((0, 3), -1), ((3, 0), -1), ((0, 3), 0)], ids=str)
def test_adjust_for_multiple_comparisons_handles_empty_families(shape, axis):
    """No families, or families of no tests, give an all-False mask of the
    input's shape without a warning, as the pooled path does."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = adjust_for_multiple_comparisons(np.zeros(shape), axis=axis)
        pooled = adjust_for_multiple_comparisons(np.zeros(shape))
    assert result.shape == pooled.shape == shape
    assert not result.any()


def test_get_normal_distribution_p_values():
    # approximate 97.5 percentile of the standard normal distribution
    zscore = 1.95996
    assert np.allclose(get_normal_distribution_p_values(zscore), 0.025)


def test_fisher_z_transform_two_sample_matches_analytic():
    """Two-sample statistic for unequal coherences and unequal sample sizes.

    z = ((atanh|C1| - b1) - (atanh|C2| - b2)) / sqrt(b1 + b2), with the
    documented bias b = 1 / (2 * n_obs - 2) (Bokil et al. 2007).
    """
    coherency1 = np.array([0.6 * np.exp(0.3j), 0.2 * np.exp(-2.0j)])
    coherency2 = np.array([0.3 * np.exp(-1.0j), 0.7 * np.exp(1.5j)])
    n_obs1, n_obs2 = 20, 50
    bias1 = 1 / (2 * n_obs1 - 2)
    bias2 = 1 / (2 * n_obs2 - 2)
    expected = (
        (np.arctanh(np.abs(coherency1)) - bias1) - (np.arctanh(np.abs(coherency2)) - bias2)
    ) / np.sqrt(bias1 + bias2)

    z = coherence_fisher_z_transform(coherency1, n_obs1, coherency2=coherency2, n_obs2=n_obs2)
    np.testing.assert_allclose(z, expected, rtol=1e-12)
    # Swapping the samples negates the statistic.
    swapped = coherence_fisher_z_transform(
        coherency2, n_obs2, coherency2=coherency1, n_obs2=n_obs1
    )
    np.testing.assert_allclose(swapped, -expected, rtol=1e-12)
    # Identical samples give zero difference.
    np.testing.assert_allclose(
        coherence_fisher_z_transform(coherency1, n_obs1, coherency2=coherency1, n_obs2=n_obs1),
        0.0,
        atol=1e-12,
    )


def _coherent_gaussian_coefficients(rng, coherence, n_replicates, n_trials, n_tapers=1):
    """Complex Gaussian pairs with a known coherency, one replicate per time window.

    x = z1 and y = coherence * z1 + sqrt(1 - coherence**2) * z2 for independent
    standard complex normal z1 and z2, so the coherency of x with y is
    ``coherence`` and its magnitude squared is ``coherence**2``. Shape
    (n_replicates, n_trials, n_tapers, 1, 2): the default expectation averages
    trials and tapers, so each time window is one independent dataset of
    n_trials * n_tapers observations.
    """
    shape = (n_replicates, n_trials, n_tapers, 1)

    def standard_complex_normal():
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)

    first = standard_complex_normal()
    second = coherence * first + np.sqrt(1 - coherence**2) * standard_complex_normal()
    return np.stack([first, second], axis=-1)


def _sample_coherence_density(squared_coherence, n_observations, true_squared_coherence):
    """Density of the magnitude-squared sample coherence of ``n_observations``
    complex Gaussian pairs with the given true value."""
    from scipy.special import hyp2f1

    return (
        (n_observations - 1)
        * (1 - true_squared_coherence) ** n_observations
        * (1 - squared_coherence) ** (n_observations - 2)
        * hyp2f1(n_observations, n_observations, 1, true_squared_coherence * squared_coherence)
    )


def _exact_two_sample_z_distribution(true_coherence, n_observations):
    """Mean, variance and two-sided 5% rejection rate of the two-sample statistic
    ``(atanh|C1| - b1 - atanh|C2| + b2) / sqrt(b1 + b2)``, ``b = 1 / (2 n - 2)``,
    for two independent samples of equal true coherence, by quadrature of the
    density of each sample coherence."""
    from scipy.integrate import quad

    def integral(function, n, upper=1.0):
        return quad(
            lambda u: function(u) * _sample_coherence_density(u, n, true_coherence**2),
            0,
            upper,
            epsabs=1e-13,
            epsrel=1e-13,
            limit=400,
        )[0]

    def transformed(u):
        return np.arctanh(np.sqrt(u))

    bias = [1 / (2 * n - 2) for n in n_observations]
    scale = np.sqrt(sum(bias))
    means, variances = [], []
    for n in n_observations:
        np.testing.assert_allclose(integral(lambda u: 1.0, n), 1, rtol=0, atol=1e-10)
        means.append(integral(transformed, n))
        variances.append(integral(lambda u: transformed(u) ** 2, n) - means[-1] ** 2)
    mean = ((means[0] - bias[0]) - (means[1] - bias[1])) / scale
    variance = sum(variances) / scale**2

    def second_is_below(value):
        """P(atanh|C2| <= value)."""
        return (
            integral(lambda u: 1.0, n_observations[1], np.tanh(value) ** 2)
            if value > 0
            else 0.0
        )

    def rejected_given_first(u):
        centre = transformed(u) - bias[0] + bias[1]
        return (
            second_is_below(centre - _Z_975 * scale)
            + 1
            - second_is_below(centre + _Z_975 * scale)
        )

    return mean, variance, integral(rejected_given_first, n_observations[0])


def test_two_sample_coherence_z_statistic_is_standard_normal_for_equal_high_coherence():
    """Two samples with the same high true coherence give z close to N(0, 1),
    and the statistic has the mean, variance and 5% rejection rate that its
    formula implies.

    For n complex Gaussian observations and a high coherence, atanh of the
    sample coherence magnitude has mean atanh|C| + 1 / (2 n - 2) and variance
    1 / (2 n - 2) to a good approximation (Enochson & Goodman 1965). The
    density of the sample coherence gives the mean, variance and rejection
    rate of the statistic with that correction exactly, so two things are
    asserted without mixing them. The exact values, which do not involve the
    package, are close to those of N(0, 1) at a
    coherence of 0.9 with 10 and 20 observations (within 0.002, 0.002 and 0.1
    percentage points; they are 0.0007, 0.0003 and 0.05 points away). And the
    statistic computed from simulated data has those exact values, within
    five Monte Carlo standard errors and no further allowance, which is
    precise enough to tell 1 / (2 n - 2) from its neighbours: 1 / (2 n - 1) in
    its place changes the variance by 4.6%, against a limit of 2.2%.

    The statistic is not calibrated at low coherence, which is not tested
    here. The observations are spread over trials and tapers, so the count to
    pass is ``n_observations`` (trials x tapers).
    """
    rng = np.random.default_rng(20261124)
    coherence, n_replicates = 0.9, 100_000
    first = Connectivity(
        _coherent_gaussian_coefficients(rng, coherence, n_replicates, n_trials=5, n_tapers=2)
    )
    second = Connectivity(
        _coherent_gaussian_coefficients(rng, coherence, n_replicates, n_trials=4, n_tapers=5)
    )
    assert (first.n_observations, second.n_observations) == (10, 20)

    z = coherence_fisher_z_transform(
        first.coherency()[:, 0, 0, 1],
        first.n_observations,
        second.coherency()[:, 0, 0, 1],
        second.n_observations,
    )
    rejection_rate = np.mean(np.abs(z) > _Z_975)

    mean, variance, rejection = _exact_two_sample_z_distribution(coherence, (10, 20))
    assert abs(mean) < 0.002
    assert abs(variance - 1) < 0.002
    assert abs(rejection - 0.05) < 0.001
    assert abs(z.mean() - mean) < 5 * np.sqrt(variance / n_replicates)
    assert abs(z.var(ddof=1) - variance) < 5 * variance * np.sqrt(2 / (n_replicates - 1))
    assert abs(rejection_rate - rejection) < 5 * np.sqrt(
        rejection * (1 - rejection) / n_replicates
    )


@pytest.mark.parametrize(
    ("p_values", "expected_is_significant"),
    [
        (np.ones((10, 2)), np.zeros((10, 2), dtype=bool)),
        (np.zeros((10, 2)), np.ones((10, 2), dtype=bool)),
        (np.array([0.03, 0.01, 0.04, 0.06]), np.array([False, True, False, False])),
        (np.array([0.03, 0.01, 0.04, 0.05]), np.ones((4,))),
    ],
)
def test_Benjamini_Hochberg_procedure(p_values, expected_is_significant):
    alpha = 0.05
    assert np.allclose(Benjamini_Hochberg_procedure(p_values, alpha), expected_is_significant)


def test_Benjamini_Hochberg_excludes_nan_from_family():
    """Undefined (NaN) tests must not count toward the FDR family.

    A NaN p-value marks an undefined test (e.g. a coherence pair with a
    dead/zero-power channel). It must be returned as not-significant and must
    not tighten the threshold for the valid tests: the decision for the finite
    p-values is identical whether or not NaN padding is present.
    """
    alpha = 0.05
    valid = np.array([0.001, 0.02, 0.04, 0.3])
    padded = np.array([0.001, 0.02, 0.04, 0.3, np.nan, np.nan])

    result_valid = Benjamini_Hochberg_procedure(valid, alpha)
    result_padded = Benjamini_Hochberg_procedure(padded, alpha)

    # NaN entries are never significant.
    assert not result_padded[4:].any()
    # The finite entries are unaffected by the presence of NaN.
    assert np.array_equal(result_padded[:4], result_valid)
    # All-NaN input yields all-False (no valid tests), same input shape, and
    # warns because the whole family is undefined (see the dedicated test below).
    with pytest.warns(UserWarning, match="every p-value is non-finite"):
        all_nan = Benjamini_Hochberg_procedure(np.full((2, 3), np.nan), alpha)
    assert all_nan.shape == (2, 3)
    assert not all_nan.any()


def test_Benjamini_Hochberg_warns_when_whole_family_undefined():
    """An all-non-finite family returns all-False but must warn, not fail silently.

    Otherwise "nothing significant" is indistinguishable from a valid family
    with no true effects, when in fact every test was undefined (e.g. every
    tested pair involves a dead/zero-power channel).
    """
    with pytest.warns(UserWarning, match="every p-value is non-finite"):
        result = Benjamini_Hochberg_procedure(np.array([np.nan, np.inf]), alpha=0.05)
    assert not result.any()
    # A family with at least one finite p-value must NOT warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Benjamini_Hochberg_procedure(np.array([0.01, np.nan]), alpha=0.05)
    # An empty family is not "undefined"; it must not warn either.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = Benjamini_Hochberg_procedure(np.array([]), alpha=0.05)
    assert empty.shape == (0,)


@pytest.mark.parametrize(
    ("p_values", "n_outside"),
    [([0.1, 1.5, -0.2, 0.3], 2), ([0.1, 1.5, 0.2], 1)],
    ids=["above_and_below", "above_only"],
)
def test_Benjamini_Hochberg_out_of_range_error_names_values(p_values, n_outside):
    """A finite p-value outside [0, 1] raises, named by this function's param.

    The delegated SciPy error refers to its own parameter ``ps``; the message is
    restated in terms of ``p_values``, reports how many values are out of range,
    and keeps a domain hint so a caller who passed, e.g., coherence magnitudes is
    pointed at the real fix.
    """
    with pytest.raises(ValueError, match=r"p_values must all be in \[0, 1\]") as excinfo:
        Benjamini_Hochberg_procedure(np.array(p_values), alpha=0.05)
    message = str(excinfo.value)
    assert f"{n_outside} value(s) outside" in message
    assert "coherence_significance_p_value" in message  # keeps the domain hint


def test_Benjamini_Hochberg_missing_scipy_raises_clear_error(monkeypatch):
    """A SciPy too old for false_discovery_control must fail with a named error.

    The project requires scipy>=1.11, but an environment can resolve an older
    SciPy; without the guard the call raises a bare AttributeError. Simulate the
    missing attribute and require an actionable RuntimeError instead.
    """
    import scipy.stats

    monkeypatch.delattr(scipy.stats, "false_discovery_control", raising=False)
    with pytest.raises(RuntimeError, match=r"scipy>=1\.11"):
        Benjamini_Hochberg_procedure(np.array([0.01, 0.2, 0.5]), alpha=0.05)


@pytest.mark.parametrize(
    ("p_values", "expected_is_significant"),
    [
        (np.ones((10, 2)), np.zeros((10, 2), dtype=bool)),
        (np.zeros((10, 2)), np.ones((10, 2), dtype=bool)),
        (np.array([0.03, 0.01, 0.04, 0.06]), np.array([False, True, False, False])),
        (np.array([0.03, 0.01, 0.04, 0.05]), np.array([False, True, False, False])),
    ],
)
def test_Bonferroni_correction(p_values, expected_is_significant):
    alpha = 0.05
    assert np.allclose(Bonferroni_correction(p_values, alpha), expected_is_significant)


def test_coherence_bias():
    n_observations = 10
    expected_bias = 1.0 / 18
    assert coherence_bias(n_observations) == expected_bias


def test_coherence_fisher_z_transform_one_sample_is_finite():
    """One-sample test against zero (n_obs2=0) must not produce NaN."""
    rng = np.random.default_rng(0)
    coherency = 0.4 * np.exp(1j * rng.uniform(0, 2 * np.pi, size=8))
    z = coherence_fisher_z_transform(coherency, n_obs1=50)
    assert np.all(np.isfinite(z))
    # Higher coherence -> larger positive z-score against the null of zero.
    high = coherence_fisher_z_transform(np.array([0.8 + 0j]), 50)[0]
    low = coherence_fisher_z_transform(np.array([0.1 + 0j]), 50)[0]
    assert high > low


def test_coherence_fisher_z_transform_accepts_scalar_coherency():
    """A Python or 0-d complex scalar must work and return a 0-d result.

    ``np.abs`` of a scalar is a NumPy scalar, and clipping it by item
    assignment raised ``TypeError: 'numpy.float64' object does not support
    item assignment``.
    """
    expected = coherence_fisher_z_transform(np.array([0.5 + 0.2j]), 20)[0]
    for scalar in (0.5 + 0.2j, np.array(0.5 + 0.2j), np.complex128(0.5 + 0.2j)):
        result = coherence_fisher_z_transform(scalar, 20)
        assert np.shape(result) == ()
        assert result == pytest.approx(expected)
    # A saturated scalar is clipped like an array element, not an error.
    assert np.isfinite(coherence_fisher_z_transform(1.0 + 0j, 20))
    # A scalar second sample broadcasts against an array first sample.
    two_sample = coherence_fisher_z_transform(
        np.array([0.5 + 0.2j, 0.3j]), 20, coherency2=0.4 + 0j, n_obs2=30
    )
    assert two_sample.shape == (2,)


def test_coherence_fisher_z_transform_one_sample_matches_analytic():
    """One-sample statistic is (arctanh|C| - bias) / sqrt(bias)."""
    coh = np.array([0.5 + 0j])
    n_obs = 20
    bias = coherence_bias(n_obs)
    expected = (np.arctanh(0.5) - bias) / np.sqrt(bias)
    assert np.allclose(coherence_fisher_z_transform(coh, n_obs), expected)


def test_coherence_significance_p_value_is_well_calibrated():
    """Under the null (zero true coherence) the test rejects at ~the nominal rate.

    The Fisher one-sample transform is badly miscalibrated at the zero boundary
    (rejects ~16-22% at a nominal 5%); the exact Beta(1, n-1) null must be close
    to nominal.
    """
    rng = np.random.default_rng(0)
    alpha = 0.05
    n_rep = 200_000
    for n_obs in (5, 20, 50):
        # Two independent complex-Gaussian signals -> true coherence is zero.
        x = rng.standard_normal((n_rep, n_obs)) + 1j * rng.standard_normal((n_rep, n_obs))
        y = rng.standard_normal((n_rep, n_obs)) + 1j * rng.standard_normal((n_rep, n_obs))
        cross = (x * np.conj(y)).mean(axis=1)
        coherency = cross / np.sqrt(
            (np.abs(x) ** 2).mean(axis=1) * (np.abs(y) ** 2).mean(axis=1)
        )
        rejection_rate = np.mean(coherence_significance_p_value(coherency, n_obs) <= alpha)
        assert np.isclose(rejection_rate, alpha, atol=0.01)


def _rate_and_limit(hits, expected_rate):
    """Observed rate of ``hits`` and five standard errors of it under ``expected_rate``."""
    return hits.mean(), 5 * np.sqrt(expected_rate * (1 - expected_rate) / hits.size)


def test_coherence_significance_p_value_is_calibrated_for_real_valued_coefficients():
    """At a real signal's 0 Hz and Nyquist bins the coefficients are real, and
    the squared coherence of five real observations follows Beta(1/2, 2), not
    Beta(1, 4). The complex null rejected 10% of independent pairs there at a
    nominal 5%."""
    import scipy.stats

    rng = np.random.default_rng(20261121)
    alpha, n_obs, n_rep = 0.05, 5, 200_000
    x = rng.standard_normal((n_rep, n_obs))
    y = rng.standard_normal((n_rep, n_obs))
    coherency = (x * y).mean(axis=1) / np.sqrt((x**2).mean(axis=1) * (y**2).mean(axis=1))

    real_null = coherence_significance_p_value(coherency, n_obs, real_valued=True) <= alpha
    complex_null = coherence_significance_p_value(coherency, n_obs) <= alpha

    rate, limit = _rate_and_limit(real_null, alpha)
    assert abs(rate - alpha) < limit
    # The complex null rejects when (1 - c)**4 <= alpha, which under the real
    # null Beta(1/2, 2) has probability 0.102: about twice the level.
    complex_rate_exact = scipy.stats.beta.sf(
        1 - alpha ** (1 / (n_obs - 1)), 0.5, (n_obs - 1) / 2
    )
    complex_rate, complex_limit = _rate_and_limit(complex_null, complex_rate_exact)
    assert abs(complex_rate - complex_rate_exact) < complex_limit
    assert complex_rate_exact - alpha > 10 * limit
    # A mask applies the real null only where it is set.
    mixed = coherence_significance_p_value(
        coherency[:4], n_obs, real_valued=np.array([True, False, True, False])
    )
    np.testing.assert_array_equal(
        mixed,
        np.where(
            [True, False, True, False],
            coherence_significance_p_value(coherency[:4], n_obs, real_valued=True),
            coherence_significance_p_value(coherency[:4], n_obs),
        ),
    )


def test_log_power_statistics_hold_at_real_valued_bins():
    """At a real-valued bin the mean of five squared real Gaussians is
    chi-squared with 5 degrees of freedom over 5, so the log power's bias and
    variance are digamma and trigamma at 5/2, and the one-sample z of
    ``power_fisher_z_transform`` against the true power is standard normal.
    With the complex terms its variance is 2.2 instead of 1."""
    rng = np.random.default_rng(20261123)
    n_observations, true_power, n_rep = 5, 2.0, 200_000
    estimates = true_power * (rng.standard_normal((n_rep, n_observations)) ** 2).mean(axis=1)
    log_ratio = np.log(estimates / true_power)

    bias = power_bias(n_observations, real_valued=True)
    variance = power_variance(n_observations, real_valued=True)
    z = power_fisher_z_transform(estimates, n_observations, true_power, real_valued=True)
    complex_z = power_fisher_z_transform(estimates, n_observations, true_power)

    mean_log_ratio, mean_limit = replicate_mean_and_limit(log_ratio)
    assert abs(mean_log_ratio - bias) < mean_limit
    # Variance of a sample variance: 5 SE from the fourth central moment.
    centered = log_ratio - log_ratio.mean()
    variance_limit = 5 * np.sqrt((np.mean(centered**4) - log_ratio.var() ** 2) / n_rep)
    assert abs(log_ratio.var() - variance) < variance_limit
    assert abs(z.mean()) < 5 / np.sqrt(n_rep)
    assert abs(z.var() - 1) < variance_limit / variance
    assert complex_z.var() - 1 > 0.5
    # A mask gives the real terms where it is set and the complex ones elsewhere.
    mask = np.array([True, False])
    np.testing.assert_array_equal(
        power_bias(n_observations, real_valued=mask),
        [bias, power_bias(n_observations)],
    )
    np.testing.assert_array_equal(
        power_variance(n_observations, real_valued=mask),
        [variance, power_variance(n_observations)],
    )


@pytest.mark.parametrize(
    ("real_valued", "error", "match"),
    [
        ("yes", TypeError, "boolean"),
        (np.array([1, 0]), TypeError, "boolean"),
        (np.array([True, False, True]), ValueError, "does not broadcast"),
    ],
    ids=["string", "integer_mask", "wrong_shape"],
)
def test_real_valued_must_be_a_boolean_mask_that_fits_the_estimates(real_valued, error, match):
    """A truthy non-boolean would be read as "all real", and a misaligned mask
    failed inside NumPy without naming the argument."""
    estimates = np.array([0.5, 0.5])
    calls = [
        lambda: coherence_significance_p_value(estimates, 5, real_valued=real_valued),
        lambda: power_confidence_intervals(5, estimates, 0.95, real_valued=real_valued),
        lambda: power_fisher_z_transform(estimates, 5, real_valued=real_valued),
    ]
    for call in calls:
        with pytest.raises(error, match=match):
            call()


def test_power_confidence_intervals_cover_real_valued_bins():
    """A real coefficient's squared magnitude is chi-squared with one degree
    of freedom, so the mean of five has n, not 2 n, degrees of freedom; the
    2 n interval covered 83% at a nominal 95%."""
    rng = np.random.default_rng(20261122)
    n_observations, true_power = 5, 2.0
    estimates = true_power * (rng.standard_normal((200_000, n_observations)) ** 2).mean(axis=1)

    lower, upper = power_confidence_intervals(
        n_observations, estimates, confidence_level=0.95, real_valued=True
    )
    complex_lower, complex_upper = power_confidence_intervals(
        n_observations, estimates, confidence_level=0.95
    )

    rate, limit = _rate_and_limit((lower <= true_power) & (true_power <= upper), 0.95)
    assert abs(rate - 0.95) < limit
    complex_coverage = np.mean((complex_lower <= true_power) & (true_power <= complex_upper))
    assert 0.95 - complex_coverage > 20 * limit


def test_coherence_significance_p_value_matches_beta_null():
    """p-value equals (1 - |C|^2)^(n-1)."""
    coherency = np.array([0.0 + 0j, 0.3 + 0.1j, 0.9 + 0j])
    n_obs = 12
    expected = (1 - np.clip(np.abs(coherency) ** 2, 0, 1)) ** (n_obs - 1)
    assert np.allclose(coherence_significance_p_value(coherency, n_obs), expected)
    # Zero coherence -> p-value of 1 (never significant); high coherence -> small p.
    assert coherence_significance_p_value(np.array([0.0 + 0j]), n_obs)[0] == 1.0
    assert coherence_significance_p_value(np.array([0.95 + 0j]), n_obs)[0] < 0.05


def test_coherence_rate_adjustment_valid_inputs():
    """A rate decrease with 1/f power gives finite, in-range adjustment factors."""
    freqs = np.linspace(1, 100, 50)
    power_spec = 1 / (1 + freqs**2)
    adjustment = coherence_rate_adjustment(15.0, 10.0, power_spec, is_one_sided=False)
    assert np.all(np.isfinite(adjustment))
    assert np.all((adjustment > 0) & (adjustment <= 1))


def test_coherence_rate_adjustment_warns_when_undefined():
    """A large rate increase drives the argument negative -> NaN with a warning."""
    freqs = np.linspace(1, 100, 50)
    power_spec = 1 / (1 + freqs**2)
    with pytest.warns(UserWarning, match="undefined"):
        adjustment = coherence_rate_adjustment(10.0, 15.0, power_spec, is_one_sided=False)
    assert np.any(np.isnan(adjustment))


def test_coherence_rate_adjustment_rejects_zero_rate():
    with pytest.raises(ValueError, match="firing_rate_condition1 must be a finite"):
        coherence_rate_adjustment(0.0, 10.0, np.array([1.0, 2.0]))


def test_coherence_rate_adjustment_zero_power_is_nan_without_runtime_warning():
    """A zero spike-power bin must return NaN (not 0) and emit no RuntimeWarning.

    The division and sqrt run under a scoped errstate; only the documented
    UserWarning is raised, and the undefined bin is NaN, not a silent 0.
    """
    power_spec = np.array([1.0, 0.0, 2.0])  # bin 1 has zero spike power
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no leaked divide warning
        with pytest.warns(UserWarning, match="undefined"):
            adjustment = coherence_rate_adjustment(15.0, 10.0, power_spec, is_one_sided=False)
    assert np.isnan(adjustment[1])
    assert np.all(np.isfinite(adjustment[[0, 2]]))


def test_coherence_rate_adjustment_nonpositive_argument_is_nan():
    """A non-positive argument (argument <= 0) returns NaN, not inf/0."""
    # Choose spike power so that 1 + adjusted_rate / power == 0 for one bin.
    # adjusted_rate is negative for a rate increase; pick power = -adjusted_rate.
    dt = 1.0
    rate1, rate2, noise = 10.0, 15.0, 0.0
    ratio = rate2 / rate1
    adjusted = ((1 / ratio - 1) * rate1 + noise / ratio**2) * dt**2
    # First bin -> argument == 0 (undefined); second bin large enough that
    # argument = 1 + adjusted/power > 0 (adjusted is negative for a rate rise).
    power_spec = np.array([-adjusted, 100.0])
    with pytest.warns(UserWarning, match="undefined"):
        adjustment = coherence_rate_adjustment(
            rate1,
            rate2,
            power_spec,
            dt=dt,
            homogeneous_poisson_noise=noise,
            is_one_sided=False,
        )
    assert np.isnan(adjustment[0])
    assert np.isfinite(adjustment[1])


def _noted_if_noise(added_poisson_rate):
    """The notice that a non-zero noise rate gets about the 3.0 meaning of the
    second rate, expected exactly when that rate is non-zero."""
    if added_poisson_rate:
        return pytest.warns(UserWarning, match="firing_rate_condition2 includes")
    return contextlib.nullcontext()


@pytest.mark.parametrize("is_one_sided", [True, False], ids=["one_sided", "two_sided"])
@pytest.mark.parametrize("dt", [1.0, 0.002])
@pytest.mark.parametrize("added_poisson_rate", [0.0, 6.0])
def test_coherence_rate_adjustment_is_the_coherence_ratio_of_a_thinned_point_process(
    added_poisson_rate, dt, is_one_sided
):
    """The factor equals thinned / full spike-field coherence, from the spectra.

    A doubly stochastic Poisson process with intensity lambda(t) (mean ``rate``,
    spectrum ``S_lambda``) counted in bins of width ``dt`` has the two-sided
    spectral density ``dt**2 * (rate + S_lambda)`` and the cross-spectrum
    ``dt * S_lambda_field`` with a field. Keeping each spike with probability
    ``alpha`` gives intensity ``alpha * lambda(t)``, and independent Poisson
    spikes at rate ``beta`` add ``dt**2 * beta`` to the spike spectrum and
    nothing to the cross-spectrum. Both coherence magnitudes therefore follow
    from the spectra alone, without the function's expression: inverting the
    rate ratio, dropping ``dt**2``, or dropping the added-spike term each
    changes the ratio.

    The second rate passed is the second condition's mean rate, kept and
    added spikes together: ``alpha * rate + beta``. The spike spectrum is
    passed either as that two-sided density or as the one-sided density of an
    interior frequency bin, which is twice it.
    """
    frequencies = np.linspace(1.0, 100.0, 50)
    rate, alpha = 15.0, 0.4
    intensity_spectrum = 40.0 / (1 + ((frequencies - 30.0) / 10.0) ** 2)
    field_spectrum = 2.0 + 300.0 / (1 + ((frequencies - 25.0) / 15.0) ** 2)
    intensity_field_coherency = 0.9 * np.exp(-frequencies / 80.0 + 0.02j * frequencies)
    intensity_field_cross_spectrum = intensity_field_coherency * np.sqrt(
        intensity_spectrum * field_spectrum
    )

    def spectra(kept_fraction, added_rate):
        """Spike spectrum and spike-field coherence magnitude of the binned counts."""
        spike_spectrum = dt**2 * (
            kept_fraction * rate + kept_fraction**2 * intensity_spectrum + added_rate
        )
        cross_spectrum = dt * kept_fraction * intensity_field_cross_spectrum
        coherence = np.abs(cross_spectrum) / np.sqrt(spike_spectrum * field_spectrum)
        return spike_spectrum, coherence

    spike_spectrum, coherence = spectra(1.0, 0.0)
    _, thinned_coherence = spectra(alpha, added_poisson_rate)

    with _noted_if_noise(added_poisson_rate):
        factor = coherence_rate_adjustment(
            rate,
            alpha * rate + added_poisson_rate,
            2 * spike_spectrum if is_one_sided else spike_spectrum,
            homogeneous_poisson_noise=added_poisson_rate,
            dt=dt,
            is_one_sided=is_one_sided,
        )

    np.testing.assert_allclose(factor, thinned_coherence / coherence, rtol=1e-12)
    # The ratio is far from 1 and varies with frequency, so it is a real check.
    assert factor.max() < 0.9
    assert factor.max() - factor.min() > 0.1


def test_power_bias_and_variance_match_log_chi2_moments():
    """Multitaper power S_hat/S ~ chi2_nu / nu with nu = 2 * n_obs.

    bias = E[log(S_hat/S)], variance = Var[log(S_hat/S)], checked by
    simulation against the closed-form digamma/trigamma expressions.
    """
    rng = np.random.default_rng(1)
    for n_obs in (5, 25, 100):
        nu = 2 * n_obs
        log_samples = np.log(rng.chisquare(nu, size=1_000_000) / nu)
        assert np.allclose(power_bias(n_obs), log_samples.mean(), atol=2e-3)
        assert np.allclose(power_variance(n_obs), log_samples.var(), rtol=5e-2)


def test_power_confidence_intervals_coverage():
    """A nominal 95% CI must actually cover the true power ~95% of the time."""
    rng = np.random.default_rng(2)
    n_observations = 8
    nu = 2 * n_observations
    true_power = 3.0
    estimates = true_power * rng.chisquare(nu, size=200_000) / nu
    lower, upper = power_confidence_intervals(n_observations, estimates, confidence_level=0.95)
    coverage = np.mean((lower <= true_power) & (true_power <= upper))
    assert np.isclose(coverage, 0.95, atol=0.01)


def test_power_confidence_intervals_count_every_averaged_observation():
    """Degrees of freedom are 2 * (tapers x trials), not 2 * tapers alone.

    The count is the number of independent observations averaged into the
    estimate: 5 tapers x 5 trials is 25 observations and a chi-square with 50
    degrees of freedom. Following a "number of tapers" reading with a
    multi-trial average gives ~100% coverage instead of 95%, so the parameter
    is named ``n_observations`` and its doc says so.
    """
    import scipy.stats

    n_observations = 25
    lower, upper = power_confidence_intervals(n_observations, power=2.0, confidence_level=0.95)
    dof = 2 * n_observations
    assert lower == pytest.approx(dof / scipy.stats.chi2.ppf(0.975, dof) * 2.0)
    assert upper == pytest.approx(dof / scipy.stats.chi2.ppf(0.025, dof) * 2.0)
    doc = power_confidence_intervals.__doc__ or ""
    assert "trials" in doc
    assert "n_observations" in doc


def test_power_confidence_intervals_n_tapers_is_a_deprecated_alias():
    power = np.array([0.5, 1.0, 2.0])
    canonical = power_confidence_intervals(
        n_observations=25, power=power, confidence_level=0.99
    )
    deprecated, _ = warns_once_at_the_call(
        lambda: power_confidence_intervals(n_tapers=25, power=power, confidence_level=0.99),
        "n_observations",
    )
    np.testing.assert_array_equal(deprecated, canonical)


def test_power_confidence_intervals_rejects_both_count_spellings():
    with pytest.raises(ValueError, match=r"n_observations.*n_tapers"):
        power_confidence_intervals(25, n_tapers=25)
    with pytest.raises(ValueError, match=r"n_observations.*n_tapers"):
        power_confidence_intervals(n_observations=25, n_tapers=25)


def test_power_confidence_intervals_requires_the_count():
    with pytest.raises(TypeError, match="n_observations"):
        power_confidence_intervals()


def test_power_fisher_z_transform_one_sample_is_finite():
    """One-sample power test against a positive baseline must be finite."""
    z = power_fisher_z_transform(np.array([0.5, 1.0, 2.0]), n_obs1=50, spectrum2=1.0)
    assert np.all(np.isfinite(z))


def test_power_fisher_z_transform_one_sample_matches_analytic():
    """One-sample statistic is (log(spectrum1) - bias1 - log(baseline)) / sqrt(var1).

    bias = digamma(n) - log(n) and variance = trigamma(n) (log of a
    chi2_{2n} / 2n variable). A baseline other than 1 is used so that
    ``log(baseline)`` is not identically zero.
    """
    from scipy.special import polygamma, psi

    spectrum1 = np.array([0.5, 2.0, 6.0])
    baseline = 2.5
    n_obs = 30
    bias = psi(n_obs) - np.log(n_obs)
    variance = polygamma(1, n_obs)
    expected = (np.log(spectrum1) - bias - np.log(baseline)) / np.sqrt(variance)
    result = power_fisher_z_transform(spectrum1, n_obs1=n_obs, spectrum2=baseline)
    np.testing.assert_allclose(result, expected, rtol=1e-12)
    # Power above the baseline gives a positive z-score, below gives negative.
    assert result[2] > 0 > result[1]


def test_power_fisher_z_transform_two_sample_matches_analytic():
    """Two-sample statistic subtracts both biases and pools both variances.

    z = ((log S1 - b1) - (log S2 - b2)) / sqrt(v1 + v2) with
    b = digamma(n) - log(n) and v = trigamma(n) for each sample.
    """
    from scipy.special import polygamma, psi

    spectrum1 = np.array([0.5, 2.0, 6.0])
    spectrum2 = np.array([1.5, 1.0, 3.0])
    n_obs1, n_obs2 = 30, 8
    bias1, bias2 = psi(n_obs1) - np.log(n_obs1), psi(n_obs2) - np.log(n_obs2)
    variance1, variance2 = polygamma(1, n_obs1), polygamma(1, n_obs2)
    expected = ((np.log(spectrum1) - bias1) - (np.log(spectrum2) - bias2)) / np.sqrt(
        variance1 + variance2
    )
    result = power_fisher_z_transform(spectrum1, n_obs1, spectrum2, n_obs2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_power_fisher_z_transform_rejects_nonpositive_power():
    """Non-positive power would give silent -inf/nan; must raise instead."""
    with pytest.raises(ValueError, match="spectrum1 must be finite and strictly positive"):
        power_fisher_z_transform(np.array([1.0, 0.0]), n_obs1=30, spectrum2=1.0)
    with pytest.raises(ValueError, match="spectrum2 must be finite and strictly positive"):
        power_fisher_z_transform(np.array([1.0, 2.0]), n_obs1=30, spectrum2=0.0)


@pytest.mark.parametrize("bad_level", [0.3, 1.0, 1.5, -0.1, 95])
def test_power_confidence_intervals_rejects_out_of_range_confidence_level(bad_level):
    """The level must be in [0.5, 1.0). The message has the shape of
    jackknife's for the same argument: the range, the value given, and what
    a level is, with the same example."""
    with pytest.raises(ValueError, match=r"at least 0\.5 and less than 1") as error:
        power_confidence_intervals(n_observations=5, power=1.0, confidence_level=bad_level)
    assert str(error.value) == (
        f"confidence_level must be at least 0.5 and less than 1, got {bad_level!r}. "
        "It is the probability mass inside the interval, e.g. 0.95 for a 95% interval."
    )


def test_power_confidence_intervals_ci_is_a_deprecated_alias():
    """``ci`` is ``confidence_level``, the name ``jackknife`` and
    ``jackknife_confidence_interval`` use."""
    power = np.array([0.5, 1.0, 2.0])
    canonical = power_confidence_intervals(25, power, confidence_level=0.9)
    deprecated, message = warns_once_at_the_call(
        lambda: power_confidence_intervals(25, power, ci=0.9), "confidence_level"
    )
    np.testing.assert_array_equal(deprecated, canonical)
    assert "power_confidence_intervals(ci=...)" in message
    # A positional level is the same argument under either name and does not warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        positional = power_confidence_intervals(25, power, 0.9)
    np.testing.assert_array_equal(positional, canonical)


def test_power_confidence_intervals_rejects_both_level_spellings():
    with pytest.raises(ValueError, match=r"confidence_level.*ci"):
        power_confidence_intervals(25, 1.0, 0.9, ci=0.9)
    with pytest.raises(ValueError, match=r"confidence_level.*ci"):
        power_confidence_intervals(25, confidence_level=0.9, ci=0.9)
    # A level equal to the default is still a level the caller gave.
    with pytest.raises(ValueError, match=r"confidence_level.*ci"):
        power_confidence_intervals(25, confidence_level=0.95, ci=0.9)


def test_power_confidence_intervals_signature_shows_the_default_level():
    """``help()`` shows the default the docstring states, 0.95, not ``None``."""
    import inspect

    default = (
        inspect.signature(power_confidence_intervals).parameters["confidence_level"].default
    )
    assert repr(default) == "0.95"
    lower, upper = power_confidence_intervals(25, 2.0)
    assert (lower, upper) == power_confidence_intervals(25, 2.0, confidence_level=0.95)


def test_a_rejected_ci_call_does_not_warn_and_names_ci():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(
            ValueError, match=r"^ci must be at least 0\.5 and less than 1, got 1\.5\."
        ):
            power_confidence_intervals(5, ci=1.5)


def test_all_lists_the_public_names_the_module_defines():
    """``__all__`` names every public function and class defined in the
    module, and its correction mapping, but none of its imports (``np``,
    ``scipy``, ``cast``), so ``dir()``-style listings and ``import *`` show
    the API only."""
    import spectral_connectivity.statistics as statistics

    defined = {
        name
        for name, value in vars(statistics).items()
        if not name.startswith("_")
        and getattr(value, "__module__", None) == statistics.__name__
    }
    assert sorted(statistics.__all__) == sorted([*defined, "MULTIPLE_COMPARISONS"])
    namespace: dict[str, object] = {}
    exec("from spectral_connectivity.statistics import *", namespace)
    assert {"np", "scipy", "cast", "dataclass"}.isdisjoint(namespace)


def test_import_does_not_change_numpy_error_state():
    """Importing the package must not globally suppress NumPy warnings.

    A module-level ``np.seterr`` would leak into all caller code, silently
    turning invalid-operation warnings into NaNs process-wide.
    """
    code = (
        "import numpy as np; before = np.geterr()['invalid'];"
        "import spectral_connectivity;"
        "print(before, np.geterr()['invalid'])"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).split()
    assert out == ["warn", "warn"]


def test_get_normal_distribution_p_values_survival_precision():
    """Far-tail p-values use the survival function, not 1 - cdf.

    ``1 - norm.cdf(8.3)`` underflows to exactly 0; ``norm.sf`` keeps precision.
    """
    p = get_normal_distribution_p_values(8.3)
    assert p > 0
    assert np.allclose(p, 5.2055697448902465e-17, rtol=1e-6)


@pytest.mark.parametrize("added_poisson_rate", [0.0, 20.0])
@pytest.mark.parametrize("is_one_sided", [True, False], ids=["power", "two_sided_power"])
def test_coherence_rate_adjustment_predicts_the_coherence_of_a_thinned_spike_train(
    is_one_sided, added_poisson_rate
):
    """Thin a simulated spike train that is coupled to a field, and the
    spike-field coherence falls by the factor the function gives for the full
    train's power spectrum: ``Connectivity.power()`` as it is returned, or the
    two-sided density with ``is_one_sided=False``.

    Spikes are Poisson counts in bins of ``1 / sampling_frequency`` whose rate
    follows a 40 Hz oscillation shared with the field. Each is kept with
    probability 0.25, and independent Poisson spikes are added in half the
    cases, so the second condition's rate is ``0.25 * rate`` plus theirs.

    The limit is five standard errors of the ratio of the two coherence
    magnitudes, each with the large-sample standard error
    ``(1 - C**2) / sqrt(2 n)`` for ``n`` observations and taken as
    independent, which overstates the error of their ratio. Read as the wrong
    kind of density, the spectrum moves the factor by 0.11 to 0.13 without added
    spikes.
    """
    rng = np.random.default_rng(20261127)
    sampling_frequency, rate, kept_fraction = 500.0, 100.0, 0.25
    dt = 1 / sampling_frequency
    time = np.arange(250)[:, np.newaxis] * dt  # (n_time, 1)
    oscillation = np.cos(2 * np.pi * 40 * time + rng.uniform(0, 2 * np.pi, (1, 2000)))
    field = oscillation + 0.5 * rng.standard_normal(oscillation.shape)
    spikes = rng.poisson(rate * (1 + 0.9 * oscillation) * dt)
    second_condition = rng.binomial(spikes, kept_fraction) + rng.poisson(
        added_poisson_rate * dt, spikes.shape
    )
    connectivity = Connectivity.from_transform(
        Multitaper(
            np.stack([field, spikes, second_condition], axis=-1).astype(float),
            sampling_frequency=sampling_frequency,
        )
    )
    at_40_hz = np.argmin(np.abs(connectivity.frequencies - 40))
    coherence = np.abs(connectivity.coherency()[0, at_40_hz])  # (signal, signal)
    full, second = coherence[0, 1], coherence[0, 2]

    with _noted_if_noise(added_poisson_rate):
        factor = coherence_rate_adjustment(
            rate,
            kept_fraction * rate + added_poisson_rate,
            connectivity.power(one_sided=is_one_sided)[0, [at_40_hz], 1],
            homogeneous_poisson_noise=added_poisson_rate,
            dt=dt,
            is_one_sided=is_one_sided,
        )[0]

    n_observations = connectivity.n_observations
    relative_standard_error = np.hypot(
        (1 - full**2) / full, (1 - second**2) / second
    ) / np.sqrt(2 * n_observations)
    limit = 5 * relative_standard_error * second / full
    assert abs(second / full - factor) < limit
    # Premise: the limit is small against the effect of the spectrum's convention.
    assert limit < 0.05


@pytest.mark.parametrize("not_a_flag", [0, 1, "False"])
def test_coherence_rate_adjustment_one_sided_flag_must_be_a_bool(not_a_flag):
    with pytest.raises(TypeError, match="is_one_sided must be a bool"):
        coherence_rate_adjustment(15.0, 10.0, np.array([1.0, 2.0]), is_one_sided=not_a_flag)


def test_coherence_rate_adjustment_notes_the_meaning_of_the_second_rate_with_noise():
    """With added Poisson spikes, firing_rate_condition2 means the measured rate,
    added spikes included, where 2.x needed the rate of the kept spikes only.
    A 2.x call passing that rate still runs, so every call with a non-zero
    noise rate says what the argument means, once, at the caller's line. A
    call without added spikes, whose meaning did not change, is silent."""
    spectrum = np.array([4.0, 6.0, 9.0])
    with pytest.warns(UserWarning, match="firing_rate_condition2 includes") as record:
        coherence_rate_adjustment(
            15.0, 12.0, spectrum, homogeneous_poisson_noise=3.0, is_one_sided=False
        )
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "add the noise rate" in str(record[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        coherence_rate_adjustment(15.0, 12.0, spectrum, is_one_sided=False)


def test_coherence_rate_adjustment_says_so_when_it_assumes_a_one_sided_spectrum():
    """Not told which kind of density it was given, the function takes it as
    one-sided, as ``Connectivity.power()`` returns it, and says that it did and
    how to state it. Told either way, it is silent. A 2.x call, which names no
    kind, therefore cannot change its result without a message."""
    spectrum = np.array([4.0, 6.0, 9.0])
    with pytest.warns(UserWarning, match=r"is_one_sided=True.*is_one_sided=False") as record:
        assumed = coherence_rate_adjustment(15.0, 10.0, spectrum)
    assert len(record) == 1
    assert record[0].filename == __file__

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one_sided = coherence_rate_adjustment(15.0, 10.0, spectrum, is_one_sided=True)
        two_sided = coherence_rate_adjustment(15.0, 10.0, spectrum, is_one_sided=False)
    np.testing.assert_array_equal(assumed, one_sided)
    assert np.all(one_sided < two_sided)


@pytest.mark.parametrize("noise", [10.0, 12.0, -1.0, np.nan, np.inf])
def test_coherence_rate_adjustment_rejects_noise_outside_the_second_rate(noise):
    """The added Poisson spikes are part of the second condition's rate, so
    their rate lies between 0 and that rate, which leaves spikes to keep."""
    with pytest.raises(ValueError, match="homogeneous_poisson_noise must be"):
        coherence_rate_adjustment(
            15.0, 10.0, np.array([1.0, 2.0]), homogeneous_poisson_noise=noise
        )


def test_coherence_rate_adjustment_rejects_zero_second_rate():
    """firing_rate_condition2 <= 0 must raise, not ZeroDivisionError."""
    with pytest.raises(ValueError, match="firing_rate_condition2 must be a finite"):
        coherence_rate_adjustment(10.0, 0.0, np.array([1.0, 2.0]))


def test_coherence_rate_adjustment_negative_power_is_masked():
    """Non-positive spike power is invalid and must be returned as NaN."""
    power_spec = np.array([1.0, -2.0, 3.0])  # bin 1 has invalid negative power
    with pytest.warns(UserWarning, match="non-positive spike power"):
        adjustment = coherence_rate_adjustment(12.0, 10.0, power_spec, is_one_sided=False)
    assert np.isnan(adjustment[1])
    assert np.all(np.isfinite(adjustment[[0, 2]]))


@pytest.mark.parametrize("bad_n_obs", [0, 1])
def test_coherence_significance_p_value_rejects_small_n_observations(bad_n_obs):
    """n_observations < 2 would give values outside [0, 1]; must raise."""
    with pytest.raises(
        ValueError,
        match=r"n_observations must be a finite integer >= 2, got .*needs at least 2",
    ):
        coherence_significance_p_value(np.array([0.5 + 0j]), bad_n_obs)


@pytest.mark.parametrize(
    ("function", "minimum", "bad_n_obs"),
    [
        (coherence_bias, 2, 0),
        (coherence_bias, 2, 1),
        (coherence_bias, 2, 2.5),
        (power_bias, 1, 0),
        (power_bias, 1, np.nan),
        (power_variance, 1, 0),
        (power_variance, 1, -3),
    ],
)
def test_bias_and_variance_helpers_reject_invalid_n_observations(function, minimum, bad_n_obs):
    """coherence_bias(0) returned -0.5 and power_bias(0) and power_variance(0)
    the digamma and trigamma poles; like coherence_significance_p_value, they
    raise for a count the formula cannot use and say what to pass."""
    with pytest.raises(
        ValueError,
        match=rf"(?s)n_observations must be a finite integer >= {minimum}, got .*"
        r"Connectivity\.n_observations",
    ):
        function(bad_n_obs)
    # In an array the offending entry is named; an entry from 0 up to the
    # minimum is a bin with too few observations, NaN there instead
    # (test_every_count_argument_is_nan_where_an_array_count_is_too_few).
    if not 0 <= bad_n_obs < minimum:
        with pytest.raises(ValueError, match=rf"got {bad_n_obs!r}"):
            function(np.array([10, bad_n_obs]))


def test_bias_and_variance_helpers_accept_arrays_of_counts():
    """One count per estimate, as before validation was added."""
    counts = np.array([4, 10])
    np.testing.assert_allclose(coherence_bias(counts), 1 / (2 * counts - 2))
    mask = np.array([True, False])
    np.testing.assert_allclose(
        power_bias(counts, real_valued=mask),
        [power_bias(4, real_valued=True), power_bias(10)],
    )
    np.testing.assert_allclose(
        power_variance(counts, real_valued=mask),
        [power_variance(4, real_valued=True), power_variance(10)],
    )


@pytest.mark.parametrize(
    ("function", "kwargs"),
    [
        (coherence_bias, {}),
        (power_bias, {}),
        (power_bias, {"real_valued": True}),
        (power_variance, {}),
        (power_variance, {"real_valued": True}),
    ],
)
def test_array_counts_broadcast_against_a_scalar_real_valued(function, kwargs):
    """An array of counts with a scalar real_valued gives each count's scalar
    result; power_bias and power_variance raised converting the array to a
    float."""
    counts = np.array([[4, 10], [25, 2]])
    expected = [[function(int(count), **kwargs) for count in row] for row in counts]
    result = function(counts, **kwargs)
    assert np.shape(result) == counts.shape
    np.testing.assert_allclose(result, expected, rtol=1e-15)


@pytest.mark.parametrize("function", [coherence_bias, power_bias, power_variance])
def test_a_list_of_counts_is_read_like_the_array(function):
    """A list passed validation but then failed in the arithmetic
    ("unsupported operand type(s) for -: 'list' and 'int'")."""
    np.testing.assert_array_equal(function([3, 4]), function(np.array([3, 4])))


def test_pole_is_named_only_for_a_count_at_a_pole():
    with pytest.raises(ValueError, match="poles at 0"):
        power_bias(0)
    with pytest.raises(ValueError, match=r"got 2\.5") as fractional:
        power_bias(2.5)
    assert "pole" not in str(fractional.value)
    with pytest.raises(ValueError, match="undefined below 2 observations"):
        coherence_bias(1)


@pytest.mark.parametrize("function", [coherence_bias, power_bias, power_variance])
@pytest.mark.parametrize("not_a_count", ["10", None, True, np.array([True, False])])
def test_bias_and_variance_helpers_reject_non_numeric_counts(function, not_a_count):
    """A string, None, or a boolean is not a count: TypeError, not a NumPy
    ufunc error, a division by zero (coherence_bias(True)), or True read as 1."""
    with pytest.raises(TypeError, match="n_observations must be a number"):
        function(not_a_count)


@pytest.mark.parametrize("bad_rate", [np.inf, np.nan])
def test_coherence_rate_adjustment_rejects_nonfinite_rate(bad_rate):
    """A non-finite firing rate must raise, not pass and hit ZeroDivisionError."""
    with pytest.raises(ValueError, match="firing_rate_condition1 must be a finite"):
        coherence_rate_adjustment(bad_rate, 10.0, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="firing_rate_condition2 must be a finite"):
        coherence_rate_adjustment(10.0, bad_rate, np.array([1.0, 2.0]))


@pytest.mark.parametrize("bad_n_obs", [np.nan, np.inf, 2.5])
def test_coherence_significance_p_value_rejects_nonfinite_or_noninteger(bad_n_obs):
    """Non-finite or non-integer observation counts must raise, not give NaN."""
    with pytest.raises(ValueError, match="finite integer >= 2"):
        coherence_significance_p_value(np.array([0.5 + 0j]), bad_n_obs)


@pytest.mark.parametrize("bad_n_obs", [np.nan, np.inf, 2.5])
def test_power_fisher_z_transform_rejects_nonfinite_or_noninteger_counts(bad_n_obs):
    with pytest.raises(ValueError, match="n_obs1 must be a finite integer"):
        power_fisher_z_transform(np.array([1.0]), n_obs1=bad_n_obs, spectrum2=1.0)


@pytest.mark.parametrize("bad_spectrum", [np.nan, np.inf])
def test_power_fisher_z_transform_rejects_nonfinite_spectrum(bad_spectrum):
    with pytest.raises(ValueError, match="spectrum1 must be finite"):
        power_fisher_z_transform(np.array([1.0, bad_spectrum]), n_obs1=50, spectrum2=1.0)


@pytest.mark.parametrize("bad_count", [0, -3, np.nan, np.inf, 2.5])
def test_power_confidence_intervals_rejects_invalid_n_observations(bad_count):
    with pytest.raises(ValueError, match="n_observations must be a finite integer >= 1"):
        power_confidence_intervals(n_observations=bad_count, power=1.0, confidence_level=0.95)


@pytest.mark.parametrize("bad_n_obs1", [1, 0, np.nan, np.inf, 2.5])
def test_coherence_fisher_z_transform_rejects_invalid_n_obs1(bad_n_obs1):
    """n_obs1 must be a finite integer >= 2 (n_obs=1 hit ZeroDivisionError)."""
    with pytest.raises(ValueError, match="n_obs1 must be a finite integer >= 2"):
        coherence_fisher_z_transform(np.array([0.5 + 0j]), n_obs1=bad_n_obs1)


@pytest.mark.parametrize("bad_n_obs2", [1, -2, np.nan, 3.5])
def test_coherence_fisher_z_transform_rejects_invalid_n_obs2(bad_n_obs2):
    """n_obs2 must be a finite integer >= 2, or 0 for a one-sample test."""
    with pytest.raises(ValueError, match="n_obs2 must be a finite integer"):
        coherence_fisher_z_transform(
            np.array([0.5 + 0j]),
            n_obs1=10,
            coherency2=np.array([0.3 + 0j]),
            n_obs2=bad_n_obs2,
        )


_COHERENCY = np.array([0.5 + 0.1j, 0.3 + 0j])
_SPECTRUM = np.array([1.5, 0.7])
# Every count argument of the statistics helpers: (call, its name, the fewest
# observations it takes, and whether 0 means "no second sample").
_COUNT_ARGUMENTS = {
    "coherence_bias": (coherence_bias, "n_observations", 2, False),
    "power_bias": (power_bias, "n_observations", 1, False),
    "power_variance": (power_variance, "n_observations", 1, False),
    "coherence_significance_p_value": (
        lambda n: coherence_significance_p_value(_COHERENCY, n),
        "n_observations",
        2,
        False,
    ),
    "power_confidence_intervals": (
        lambda n: power_confidence_intervals(n, _SPECTRUM),
        "n_observations",
        1,
        False,
    ),
    "coherence_fisher_z_transform-n_obs1": (
        lambda n: coherence_fisher_z_transform(_COHERENCY, n),
        "n_obs1",
        2,
        False,
    ),
    "coherence_fisher_z_transform-n_obs2": (
        lambda n: coherence_fisher_z_transform(_COHERENCY, 10, _COHERENCY / 2, n),
        "n_obs2",
        2,
        True,
    ),
    "power_fisher_z_transform-n_obs1": (
        lambda n: power_fisher_z_transform(_SPECTRUM, n),
        "n_obs1",
        1,
        False,
    ),
    "power_fisher_z_transform-n_obs2": (
        lambda n: power_fisher_z_transform(_SPECTRUM, 10, _SPECTRUM / 2, n),
        "n_obs2",
        1,
        True,
    ),
}


@pytest.mark.parametrize(
    ("call", "name", "minimum", "zero_ok"),
    _COUNT_ARGUMENTS.values(),
    ids=list(_COUNT_ARGUMENTS),
)
@pytest.mark.parametrize("bad_count", [2.5, np.nan, np.inf, -1, "below"])
def test_every_count_argument_rejects_a_bad_count_alike(
    call, name, minimum, zero_ok, bad_count
):
    """The same bad count gets the same message from every helper, naming the
    argument and the counts it takes."""
    if bad_count == "below":
        bad_count = minimum - 1
        if zero_ok and bad_count == 0:
            pytest.skip("every count from 0 up is valid; -1 is tested")
    accepted = f">= {minimum}, or 0 for a one-sample test" if zero_ok else f">= {minimum}"
    with pytest.raises(
        ValueError,
        match="^"
        + re.escape(f"{name} must be a finite integer {accepted}, got {bad_count!r}.")
        # coherence_significance_p_value also names n_valid_observations.
        + r".*Connectivity\.n_observations\b",
    ):
        call(bad_count)


@pytest.mark.parametrize(
    ("call", "name", "minimum", "zero_ok"),
    _COUNT_ARGUMENTS.values(),
    ids=list(_COUNT_ARGUMENTS),
)
@pytest.mark.parametrize("not_a_count", ["10", None, True])
def test_every_count_argument_rejects_a_non_number_alike(
    call, name, minimum, zero_ok, not_a_count
):
    """A string, None, or a boolean is not a count, for every helper:
    power_confidence_intervals(True) read True as 1 observation."""
    del minimum, zero_ok
    if not_a_count is None and call is _COUNT_ARGUMENTS["power_confidence_intervals"][0]:
        pytest.skip("None is its default, read as the missing required count")
    with pytest.raises(TypeError, match=f"^{name} must be a number"):
        call(not_a_count)


@pytest.mark.parametrize(
    ("function", "first", "second"),
    [
        (coherence_fisher_z_transform, _COHERENCY, _COHERENCY / 2),
        (power_fisher_z_transform, _SPECTRUM, _SPECTRUM / 2),
    ],
)
def test_fisher_z_transforms_take_one_second_count_per_estimate(function, first, second):
    """An array n_obs2 is read entry by entry, 0 meaning no second sample there,
    as the scalar calls read it."""
    result = function(first, np.array([10, 12]), second, np.array([0, 20]))
    expected = [
        function(first[0], 10, second[0], 0),
        function(first[1], 12, second[1], 20),
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-14)


@pytest.mark.parametrize("real_valued", [False, np.array([False, True])])
def test_coherence_significance_p_value_takes_one_count_per_estimate(real_valued):
    """An array of counts is read entry by entry, in the complex and the real
    null alike, as the scalar calls read it."""
    counts = np.array([5, 9])
    result = coherence_significance_p_value(_COHERENCY, counts, real_valued=real_valued)
    is_real = np.broadcast_to(real_valued, counts.shape)
    expected = [
        coherence_significance_p_value(_COHERENCY[index], counts[index], real_valued=real)
        for index, real in enumerate(is_real)
    ]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("real_valued", [False, True])
def test_coherence_significance_p_value_is_nan_where_an_array_count_is_below_two(real_valued):
    """A bin keeping 0 or 1 observations has no test: NaN there, as in the
    measures, and the other bins are tested as on their own. One count below 2
    still raises (test_coherence_significance_p_value_rejects_small_n_observations)."""
    coherency = np.array([0.6, 1.0, np.nan + 0j, 0.6])
    counts = np.array([5, 1, 0, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = coherence_significance_p_value(coherency, counts, real_valued=real_valued)
    assert np.isnan(result[[1, 2]]).all()
    for index in (0, 3):
        assert result[index] == coherence_significance_p_value(
            coherency[index], counts[index], real_valued=real_valued
        )


# (count argument, a count below its minimum) for every count argument that
# has one: n_obs2 of power_fisher_z_transform takes every count from 0 up.
_TOO_FEW_COUNTS = [
    pytest.param(key, too_few, id=f"{key}-{too_few}")
    for key, (_, _, minimum, zero_ok) in _COUNT_ARGUMENTS.items()
    for too_few in range(int(zero_ok), minimum)
]


@pytest.mark.parametrize(("key", "too_few"), _TOO_FEW_COUNTS)
def test_every_count_argument_is_nan_where_an_array_count_is_too_few(key, too_few):
    """One rule for every count argument: an entry of an array of counts below
    the minimum (a bin that keeps too few observations) is NaN, and the other
    entries are as the scalar count gives them. A single count below the
    minimum still raises (test_every_count_argument_rejects_a_bad_count_alike)."""
    call = _COUNT_ARGUMENTS[key][0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = np.asarray(call(np.array([10, too_few])))
    # The bias and variance helpers give one value for a scalar count.
    expected = np.broadcast_to(call(10), result.shape)
    assert np.isnan(result[..., 1]).all()
    np.testing.assert_array_equal(result[..., 0], expected[..., 0])


def test_statistics_take_n_valid_observations_where_a_window_keeps_too_few():
    """The counts from Connectivity.n_valid_observations go to every statistics
    function: the windows keeping too few observations are NaN, even where
    their power is NaN, and the others match the scalar call with their count."""
    rng = np.random.default_rng(1)
    artifacts = np.zeros((1000, 3), dtype=bool)
    artifacts[250:260] = True  # window 1 keeps no trial
    artifacts[600:610, :2] = True  # window 2 keeps one
    with pytest.warns(UserWarning, match="with no trial"):
        multitaper = Multitaper(
            rng.standard_normal((1000, 3, 2)),
            sampling_frequency=500,
            time_window_duration=0.5,
            time_halfbandwidth_product=1,
            artifact_samples=artifacts,
        )
    connectivity = Connectivity.from_transform(multitaper)
    counts = connectivity.n_valid_observations  # (n_time_windows, n_frequencies)
    assert counts[:, 0].tolist() == [3, 0, 1, 3]  # 3 trials x 1 taper
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the single-observation warning
        coherency = connectivity.coherency()[..., 0, 1]
    power = connectivity.power(one_sided=True)[..., 0]
    calls = {
        "coherence_significance_p_value": (
            2,
            lambda n, c, _: coherence_significance_p_value(c, n),
        ),
        "coherence_fisher_z_transform": (
            2,
            lambda n, c, _: coherence_fisher_z_transform(c, n, c / 2, n),
        ),
        "coherence_bias": (2, lambda n, c, _: coherence_bias(n)),
        "power_bias": (1, lambda n, c, _: power_bias(n)),
        "power_variance": (1, lambda n, c, _: power_variance(n)),
        "power_confidence_intervals": (
            1,
            lambda n, c, p: power_confidence_intervals(n, p)[0],
        ),
        "power_fisher_z_transform": (1, lambda n, c, p: power_fisher_z_transform(p, n)),
    }
    kept = (0, 3)
    for name, (minimum, call) in calls.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = np.asarray(call(counts, coherency, power))
        np.testing.assert_array_equal(np.isnan(result), counts < minimum, err_msg=name)
        for window in kept:
            expected = call(3, coherency[window], power[window])
            # Within rounding: an array count is a NumPy integer, a scalar a
            # Python int, and the powers they raise to can differ in the last bit.
            np.testing.assert_allclose(result[window], expected, rtol=1e-14, err_msg=name)


def test_coherence_significance_p_value_rejects_counts_that_do_not_broadcast():
    with pytest.raises(ValueError, match=r"n_observations has shape \(3,\)"):
        coherence_significance_p_value(_COHERENCY, np.array([5, 6, 7]))


@pytest.mark.parametrize("bad_power", [-1.0, np.nan, np.inf])
def test_power_confidence_intervals_rejects_invalid_power(bad_power):
    """Negative or non-finite power must raise, not return reversed/NaN bounds."""
    with pytest.raises(ValueError, match="power must be finite and non-negative"):
        power_confidence_intervals(n_observations=5, power=bad_power, confidence_level=0.95)


def test_jackknife_confidence_interval_matches_mean_example():
    """Identity transform: estimate +/- t_{n-1} * jackknife SE.

    Replicates [2.5, 2.0, 1.5] have mean 2 and jackknife variance
    (n - 1) / n * sum((r - mean)**2) = 2/3 * 0.5 = 1/3, so with the Student t
    critical value on 2 degrees of freedom the 95% interval is
    2 -/+ 4.302653 * sqrt(1/3) = [-0.4841, 4.4841].
    """
    result = jackknife_confidence_interval(
        np.array(2.0), np.array([2.5, 2.0, 1.5]), confidence_level=0.95
    )

    assert result.estimate == pytest.approx(2.0)
    assert result.bias_corrected == pytest.approx(2.0)
    assert result.standard_error == pytest.approx(np.sqrt(1 / 3))
    half_width = _T_975_DF2 * np.sqrt(1 / 3)
    np.testing.assert_allclose(
        result.confidence_interval,
        (2.0 - half_width, 2.0 + half_width),
        rtol=_T_QUANTILE_RTOL,
    )
    np.testing.assert_allclose(result.confidence_interval, (-0.4841, 4.4841), atol=1e-4)


def test_jackknife_interval_uses_student_t_not_normal_critical_value():
    """The half-width is t_{n-1} * SE, which is wider than z * SE at small n.

    With n leave-one-out replicates the jackknife variance has n - 1 degrees
    of freedom (Thomson & Chave 1991; Efron & Tibshirani 1993); the normal
    quantile under-covers (about 0.88 instead of 0.95 at n = 5).
    """
    replicates = np.array([1.0, 1.4, 0.7, 1.2, 0.9])
    n = replicates.size
    standard_error = np.sqrt((n - 1) / n * np.sum((replicates - replicates.mean()) ** 2))
    result = jackknife_confidence_interval(np.array(1.05), replicates, confidence_level=0.95)

    lower, upper = result.confidence_interval
    half_width = (upper - lower) / 2
    np.testing.assert_allclose(half_width, _T_975_DF4 * standard_error, rtol=_T_QUANTILE_RTOL)
    # The normal critical value would give a visibly narrower interval.
    assert half_width > 1.3 * _Z_975 * standard_error


@pytest.mark.slow
def test_jackknife_interval_coverage_for_gaussian_mean():
    """A nominal 95% jackknife interval for a plain mean covers ~95% of the time.

    For the sample mean the jackknife SE equals s / sqrt(n) exactly, so with a
    Student t critical value the coverage is exactly nominal; the normal
    quantile would give ~0.91 at n = 8.
    """
    rng = np.random.default_rng(7)
    n_repetitions, n = 1000, 8
    samples = rng.standard_normal((n_repetitions, n))
    estimate = samples.mean(axis=1)
    # Leave-one-out means, stacked on the first axis: shape (n, n_repetitions).
    replicates = (samples.sum(axis=1)[None, :] - samples.T) / (n - 1)
    result = jackknife_confidence_interval(estimate, replicates, confidence_level=0.95)

    lower, upper = result.confidence_interval
    coverage = np.mean((lower <= 0.0) & (upper >= 0.0))
    assert 0.92 <= coverage <= 0.98


def test_jackknife_interval_covers_a_known_magnitude_squared_coherence():
    """A nominal 95% interval contains the true coherence in about 95% of datasets.

    Each time window is one dataset of 8 complex Gaussian observations with a
    true coherence magnitude of 0.6; ``Connectivity.jackknife`` leaves out one
    trial at a time within every window, so one call gives every dataset's
    interval. This is an end-to-end statement about the default interval of a
    real measure, not a guard on its arithmetic, which the exact jackknife
    tests cover: the interval is formed on the atanh(sqrt(.)) scale with a
    Student t critical value on 7 degrees of freedom, and a normal critical
    value would cover under 91%.

    The target is the true magnitude-squared coherence, 0.36, not the mean of
    its estimate. The estimate is biased upward by 0.056, a third of its
    standard deviation, and the interval is not corrected for it, so its
    coverage is somewhat under the nominal level (94.6%).
    """
    rng = np.random.default_rng(20261125)
    coherence, n_observations, n_replicates = 0.6, 8, 160_000
    connectivity = Connectivity(
        _coherent_gaussian_coefficients(rng, coherence, n_replicates, n_trials=n_observations)
    )

    result = connectivity.jackknife(
        "magnitude_squared_coherence", leave_out="observation", confidence_level=0.95
    )

    lower = result.confidence_interval[0][:, 0, 0, 1]
    upper = result.confidence_interval[1][:, 0, 0, 1]
    coverage = np.mean((lower <= coherence**2) & (coherence**2 <= upper))
    # 5 Monte Carlo standard errors of a proportion near 0.95, plus 0.75
    # percentage points for the bias of the estimate and for the jackknife and
    # Student t approximations.
    limit = 5 * np.sqrt(0.95 * 0.05 / n_replicates) + 0.0075
    assert result.transformation == "fisher_squared"
    assert result.n_replicates == n_observations
    assert abs(coverage - 0.95) < limit


def test_jackknife_log_and_circular_transforms_return_original_scale():
    replicates = np.array([1.8, 2.0, 2.2])
    log_result = jackknife_confidence_interval(
        np.array(2.0),
        replicates,
        transformation="log",
    )
    assert log_result.transformation == "log"
    # The interval is formed on log scale and exponentiated back, so it is
    # asymmetric about the estimate (unlike the identity interval).
    log_replicates = np.log(replicates)
    n = replicates.size
    log_standard_error = np.sqrt(
        (n - 1) / n * np.sum((log_replicates - log_replicates.mean()) ** 2)
    )
    expected_interval = np.exp(
        np.log(2.0) + np.array([-1, 1]) * _T_975_DF2 * log_standard_error
    )
    np.testing.assert_allclose(
        log_result.confidence_interval, expected_interval, rtol=_T_QUANTILE_RTOL
    )
    np.testing.assert_allclose(
        log_result.bias_corrected,
        np.exp(n * np.log(2.0) - (n - 1) * log_replicates.mean()),
        rtol=1e-12,
    )
    # Delta-method standard error back on the original scale: estimate * log SE.
    np.testing.assert_allclose(log_result.standard_error, 2.0 * log_standard_error, rtol=1e-12)

    phases = np.array([np.pi - 0.1, -np.pi + 0.1, np.pi - 0.05])
    circular = jackknife_confidence_interval(
        np.array(np.pi), phases, transformation="circular"
    )
    assert abs(circular.bias_corrected) > 3.0


def test_jackknife_circular_interval_wider_than_the_circle_warns():
    """A circular half-width >= pi is the whole circle, not a narrow interval.

    The circular SE is a linear SE of the unwrapped replicates and is
    unbounded; wrapping bounds that are more than 2*pi apart would report a
    whole-circle interval as e.g. (-1.65, 1.65). Such bins must be pinned to
    (-pi, pi) with a warning, while resolved bins keep their wrapped bounds.
    """
    wide = np.array([-2.0, 0.0, 2.0, -2.5, 2.5])
    tight = np.array([0.9, 1.0, 1.1, 0.95, 1.05])
    with pytest.warns(UserWarning, match="whole circle") as record:
        result = jackknife_confidence_interval(
            np.array([0.0, 1.0]), np.stack([wide, tight], axis=1), transformation="circular"
        )
    assert len(record) == 1
    assert "1 value(s)" in str(record[0].message)
    lower, upper = result.confidence_interval
    # The unbounded standard error is still reported (sqrt(4/5 * 20.5) = 4.05).
    np.testing.assert_allclose(result.standard_error[0], np.sqrt(0.8 * 20.5), rtol=1e-12)
    assert (lower[0], upper[0]) == (-np.pi, np.pi)
    # The resolved bin is untouched: a wrapped interval bracketing the estimate.
    assert -np.pi < lower[1] < 1.0 < upper[1] <= np.pi
    n = tight.size
    tight_half_width = _T_975_DF4 * np.sqrt((n - 1) / n * np.sum((tight - tight.mean()) ** 2))
    np.testing.assert_allclose(
        (lower[1], upper[1]),
        (1.0 - tight_half_width, 1.0 + tight_half_width),
        rtol=_T_QUANTILE_RTOL,
    )
    # A scalar estimate takes the same path.
    with pytest.warns(UserWarning, match="whole circle"):
        scalar = jackknife_confidence_interval(np.array(0.0), wide, transformation="circular")
    assert scalar.confidence_interval == (-np.pi, np.pi)


def test_jackknife_circular_interval_crossing_pi_has_lower_above_upper():
    """Bounds are wrapped to (-pi, pi]; lower > upper marks a crossing of +/-pi.

    Estimate 3.0 with replicates near +/-pi: the replicate at -3.1 is unwrapped
    to 3.183 before the SE is formed, and the upper bound 3.0 + half-width
    exceeds pi so it wraps negative. The interval is [lower, pi] U (-pi, upper].
    """
    replicates = np.array([3.1, 2.9, -3.1, 3.0])
    estimate = 3.0
    unwrapped = estimate + np.angle(np.exp(1j * (replicates - estimate)))
    n = replicates.size
    half_width = _T_975_DF3 * np.sqrt(
        (n - 1) / n * np.sum((unwrapped - unwrapped.mean()) ** 2)
    )
    assert half_width < np.pi  # a resolved interval, so no warning is expected

    result = jackknife_confidence_interval(
        np.array(estimate), replicates, transformation="circular"
    )

    lower, upper = result.confidence_interval
    assert lower > upper
    np.testing.assert_allclose(lower, estimate - half_width, rtol=_T_QUANTILE_RTOL)
    np.testing.assert_allclose(upper, estimate + half_width - 2 * np.pi, rtol=_T_QUANTILE_RTOL)
    # The estimate lies in the [lower, pi] arm of the wrapped interval.
    assert lower <= estimate <= np.pi


def test_jackknife_fisher_squared_matches_atanh_of_magnitude():
    # fisher_squared applies the atanh(sqrt(.)) variance-stabilizing transform
    # for magnitude-squared coherence. Its confidence interval must equal the
    # squared plain-fisher interval computed on the unsquared magnitude.
    magnitude_estimate = 0.6
    magnitude_replicates = np.array([0.55, 0.6, 0.65])
    squared = jackknife_confidence_interval(
        np.array(magnitude_estimate**2),
        np.array(magnitude_replicates**2),
        transformation="fisher_squared",
    )
    magnitude = jackknife_confidence_interval(
        np.array(magnitude_estimate),
        magnitude_replicates,
        transformation="fisher",
    )
    assert squared.transformation == "fisher_squared"
    # Bounds and interval map through the square of the magnitude interval.
    np.testing.assert_allclose(
        squared.confidence_interval[0], magnitude.confidence_interval[0] ** 2
    )
    np.testing.assert_allclose(
        squared.confidence_interval[1], magnitude.confidence_interval[1] ** 2
    )
    # The interval stays ordered and brackets the estimate.
    assert squared.confidence_interval[0] <= magnitude_estimate**2
    assert squared.confidence_interval[1] >= magnitude_estimate**2


def test_jackknife_fisher_squared_interval_is_monotonic_near_zero():
    # Small estimate with wide spread: the lower atanh bound maps below zero, and
    # squaring must not fold it back above the estimate.
    result = jackknife_confidence_interval(
        np.array(0.01),
        np.array([0.0, 0.02, 0.05]),
        transformation="fisher_squared",
    )
    assert result.confidence_interval[0] <= 0.01
    assert result.confidence_interval[1] >= 0.01
    assert result.confidence_interval[0] >= 0.0


def test_jackknife_log_warns_on_non_positive_values():
    with pytest.warns(UserWarning, match="non-positive"):
        jackknife_confidence_interval(
            np.array(1.0),
            np.array([1.0, -0.5, 2.0]),
            transformation="log",
        )


def test_jackknife_fisher_warns_at_saturated_coherence():
    with pytest.warns(UserWarning, match="saturated coherence"):
        jackknife_confidence_interval(
            np.array(1.0),
            np.array([0.99, 1.0, 0.995]),
            transformation="fisher",
        )


@pytest.mark.parametrize(
    ("transformation", "saturated"),
    [("fisher", np.nextafter(1.0, 0.0)), ("fisher_squared", np.nextafter(1.0, 0.0) ** 2)],
)
def test_jackknife_fisher_counts_values_an_ulp_below_one_as_saturated(
    transformation, saturated
):
    """A saturated estimate often lands a few ulp below 1; the atanh clip pins
    it all the same, so the warning must count it, not only exact 1s."""
    with pytest.warns(UserWarning, match=r"1 value\(s\) sit at saturated coherence"):
        jackknife_confidence_interval(
            np.array([saturated, 0.5]),
            np.array([[saturated, 0.4], [saturated, 0.5], [saturated, 0.6]]),
            transformation=transformation,
        )


def test_jackknife_rejects_unknown_transformation():
    with pytest.raises(ValueError, match="transformation must be"):
        jackknife_confidence_interval(
            np.array(1.0), np.array([1.0, 2.0]), transformation="bogus"
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_tapers": 0}, "n_observations must be a finite integer >= 1"),
        ({"n_tapers": 5, "confidence_level": 1.5}, "confidence_level must be"),
        ({"n_tapers": 5, "power": -1.0}, "power must be finite"),
    ],
)
def test_a_rejected_n_tapers_call_does_not_warn(kwargs, match):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(ValueError, match=match):
            power_confidence_intervals(**kwargs)
