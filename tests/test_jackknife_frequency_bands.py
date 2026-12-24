"""``Connectivity.jackknife(frequency_bands=...)`` and ``JackknifeResult.replicates``.

A band statistic's interval is the jackknife of band-reduced replicates, each
recomputed without one whole trial. Leaving out one taper at a time is refused
for bands: the tapers' coefficients are correlated across nearby frequencies,
so its interval is too narrow (the Monte Carlo test below measures how much).
"""

import re
import warnings
from contextlib import nullcontext

import numpy as np
import pytest
import scipy.stats
import xarray as xr

from spectral_connectivity import (
    Connectivity,
    MorletWavelet,
    Multitaper,
    ShortTimeFourierTransform,
    Welch,
    connectivity_to_xarray,
    frequency_band_reduce,
    list_measures,
    multitaper_connectivity,
)
from spectral_connectivity._frequency_bands import (
    _band_integration_weights,
    _possible_nyquist_frequencies,
)
from spectral_connectivity.connectivity import _select_measure_frequencies
from spectral_connectivity.simulate import simulate_lagged_broadband, simulate_MVAR
from spectral_connectivity.statistics import JackknifeResult, jackknife_confidence_interval
from tests._artifact_helpers import quietly
from tests._backend_helpers import to_host
from tests._expected_spectrum import (
    _expected_multitaper_cross_spectrum,
    _expected_tapered_cross_spectrum,
)
from tests._monte_carlo import replicate_mean_and_limit
from tests._spectral_transforms import PrecomputedTransform
from tests._var_oracle import (
    _coherency,
    _dense_stable_var,
    _fourier_coefficients_with_cross_spectrum,
)

_SAMPLING_FREQUENCY = 200
# 100-sample windows: 2 Hz bins. The "alpha" edges fall between bins, so its
# integral weighs two partial cells.
_BANDS = {"theta": (4, 8), "alpha": (8.3, 12.7), "beta": (13, 30)}
_N_TRIALS = 5
# Artifacts drop trial 1 from window 1 and trial 3 from window 0.
_ARTIFACTS = ((130, 1, 0), (20, 3, 1))
_TRANSFORMATIONS = {
    "magnitude_squared_coherence": "fisher_squared",
    "coherence_phase": "circular",
    "power": "log",
}
_DIMS = {measure.name: measure.dims for measure in list_measures()}

# A bivariate VAR(2): signal 0 oscillates and drives signal 1. Across the bands
# below the coherence of the expected spectrum varies from 0.47 to 0.56 and from
# 0.40 to 0.12, and power varies too.
_VAR_COEFFICIENTS = np.array([[[0.9, 0.0], [0.5, 0.6]], [[-0.5, 0.0], [0.0, -0.2]]])
_VAR_NOISE_COVARIANCE = np.eye(2)


@pytest.fixture(scope="module")
def time_series():
    """``(400, 5, 2)``: four 100-sample windows of five coupled trials."""
    rng = np.random.default_rng(20261127)
    signals = rng.standard_normal((400, _N_TRIALS, 2))
    signals[..., 1] += 0.6 * np.roll(signals[..., 0], 2, axis=0)
    return signals


def _with_artifacts(time_series):
    masked = time_series.copy()
    for sample, trial, signal in _ARTIFACTS:
        masked[sample, trial, signal] = np.nan
    return masked


def _connectivity(time_series, expectation_type="trials_tapers", **multitaper_kwargs):
    """A Multitaper of ``time_series`` (3 tapers; artifacts dropped, which
    warns) and its Connectivity."""
    multitaper = quietly(
        Multitaper,
        time_series,
        sampling_frequency=_SAMPLING_FREQUENCY,
        n_time_samples_per_window=100,
        time_halfbandwidth_product=2,
        artifact_samples="nonfinite" if np.isnan(time_series).any() else None,
        **multitaper_kwargs,
    )
    return multitaper, Connectivity.from_transform(
        multitaper, expectation_type=expectation_type
    )


def _assert_same_interval(result, expected, rtol=0.0, atol=0.0):
    """``result`` and ``expected`` have the same bias-corrected estimate,
    standard error and bounds (exactly, by default)."""
    for name in ("bias_corrected", "standard_error"):
        np.testing.assert_allclose(
            getattr(result, name),
            getattr(expected, name),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=name,
        )
    for bound, expected_bound in zip(
        result.confidence_interval, expected.confidence_interval, strict=True
    ):
        np.testing.assert_allclose(bound, expected_bound, rtol=rtol, atol=atol, equal_nan=True)


def _datasets_as_windows(
    n_time,
    n_trials,
    n_datasets,
    random_state,
    coefficients=_VAR_COEFFICIENTS,
    noise_covariance=_VAR_NOISE_COVARIANCE,
    n_burnin_samples=200,
):
    """``(n_datasets * n_time, n_trials, n_signals)`` independent segments of a
    VAR: each window of ``n_time`` samples is one dataset of ``n_trials`` trials."""
    segments = simulate_MVAR(
        coefficients,
        noise_covariance=noise_covariance,
        n_time_samples=n_time,
        n_trials=n_datasets * n_trials,
        n_burnin_samples=n_burnin_samples,
        random_state=random_state,
    )
    return _segments_as_windows(segments, n_trials)


def _segments_as_windows(segments, n_trials):
    """``(n_time, n_datasets * n_trials, n_signals)`` segments with each dataset
    of ``n_trials`` trials as one window of ``n_time`` samples."""
    n_time, n_segments, n_signals = segments.shape
    return (
        segments.reshape(n_time, n_segments // n_trials, n_trials, n_signals)
        .transpose(1, 0, 2, 3)
        .reshape(-1, n_trials, n_signals)
    )


def _coverage(bounds, target):
    """The share of datasets whose ``(lower, upper)`` holds ``target``, and five
    standard errors of it."""
    lower, upper = bounds
    return replicate_mean_and_limit(((lower <= target) & (target <= upper)).astype(float))


def _bounds_by_center(result, element):
    """``{interval_center: (lower, upper)}`` of ``element`` of the measure (its
    band and signals) in every dataset, from the kept replicates of one jackknife."""
    return {
        center: jackknife_confidence_interval(
            result.estimate[(slice(None), *element)],
            result.replicates[(slice(None), slice(None), *element)],
            transformation=result.transformation,
            interval_center=center,
        ).confidence_interval
        for center in ("estimate", "bias_corrected")
    }


def _magnitude_squared_coherence(spectrum):
    """Of the cross-spectral matrices ``(..., 2, 2)``, between the two signals."""
    return np.abs(_coherency(spectrum)[..., 0, 1]) ** 2


def _band_reduced(connectivity, method, frequency_reduction):
    """``method`` of ``connectivity`` reduced to ``_BANDS`` by the public
    ``frequency_band_reduce``, as an array ``(n_time, n_bands, ...)``."""
    labeled = xr.DataArray(
        getattr(connectivity, method)(),
        dims=_DIMS[method],
        coords={"frequency": connectivity.frequencies},
        attrs={"measure": method, "nyquist_frequency": _SAMPLING_FREQUENCY / 2},
    )
    return frequency_band_reduce(
        labeled, _BANDS, frequency_reduction=frequency_reduction
    ).values


def _refuse_computing(monkeypatch, method):
    """Make ``Connectivity.<method>`` fail if a check lets it be computed."""

    def not_computed(self, *args, **kwargs):
        msg = "the measure was computed before the refusal"
        raise AssertionError(msg)

    if hasattr(Connectivity, method):
        monkeypatch.setattr(Connectivity, method, not_computed)


def _without_trial(time_series, trial):
    return _connectivity(np.delete(time_series, trial, axis=1))[1]


@pytest.mark.parametrize("artifacts", [False, True], ids=["unweighted", "artifacts"])
@pytest.mark.parametrize(
    ("method", "frequency_reduction"),
    [
        ("magnitude_squared_coherence", "mean"),
        ("coherence_phase", "mean"),
        ("power", "mean"),
        ("power", "integral"),
    ],
)
def test_band_jackknife_is_the_jackknife_of_band_reduced_trial_replicates(
    time_series, artifacts, method, frequency_reduction
):
    """Each replicate is the measure recomputed from the data without one
    trial, then reduced to the bands by ``frequency_band_reduce``; the interval
    is ``jackknife_confidence_interval`` of those replicates. Where artifacts
    drop a trial from a window, that window's interval is the jackknife of the
    trials it keeps: the replicate leaving out a trial it never had is the
    estimate there, and ``replicate_is_valid`` marks it as not counting."""
    data = _with_artifacts(time_series) if artifacts else time_series
    multitaper, connectivity = _connectivity(data)

    result = connectivity.jackknife(
        method,
        leave_out="trial",
        frequency_bands=_BANDS,
        frequency_reduction=frequency_reduction,
        keep_replicates=True,
    )

    estimate = _band_reduced(connectivity, method, frequency_reduction)
    replicates = np.stack(
        [
            _band_reduced(_without_trial(data, trial), method, frequency_reduction)
            for trial in range(_N_TRIALS)
        ]
    )
    valid_windows = to_host(multitaper.valid_windows)  # (n_time, n_trials)
    assert result.estimate.shape == estimate.shape == (4, 3, *estimate.shape[2:])
    assert result.transformation == _TRANSFORMATIONS[method]
    np.testing.assert_allclose(result.estimate, estimate, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(result.replicates, replicates, rtol=1e-12, equal_nan=True)
    if artifacts:
        np.testing.assert_array_equal(
            result.replicate_is_valid,
            valid_windows.T.reshape(_N_TRIALS, 4, *(1,) * (estimate.ndim - 1)),
        )
    else:
        assert result.replicate_is_valid is None
    for window, kept in enumerate(valid_windows):
        expected = jackknife_confidence_interval(
            estimate[window],
            replicates[kept, window],
            transformation=_TRANSFORMATIONS[method],
        )
        counts = np.broadcast_to(result.n_replicates, result.estimate.shape)
        assert np.all(counts[window] == kept.sum())
        window_interval = JackknifeResult(
            estimate=result.estimate[window],
            bias_corrected=result.bias_corrected[window],
            standard_error=result.standard_error[window],
            confidence_interval=tuple(bound[window] for bound in result.confidence_interval),
            n_replicates=counts[window],
            transformation=result.transformation,
            interval_center=result.interval_center,
            confidence_level=result.confidence_level,
        )
        _assert_same_interval(window_interval, expected, rtol=1e-11, atol=1e-14)
    if artifacts:
        # Trial 1 is not in window 1: leaving it out changes nothing there.
        assert not result.replicate_is_valid[1, 1].any()
        np.testing.assert_allclose(
            result.replicates[1, 1], result.estimate[1], rtol=1e-12, equal_nan=True
        )
        # A replicate is NaN only where the measure is.
        np.testing.assert_array_equal(np.isnan(result.replicates), np.isnan(replicates))


def test_replicates_are_the_measure_without_each_trial_or_observation(time_series):
    """``replicates`` is the measure of the coefficients without one unit:
    with ``leave_out="observation"``, observation ``k`` of ``trials_tapers`` is
    taper ``k % n_tapers`` of trial ``k // n_tapers``; with ``"trial"``, every
    taper of one trial."""
    multitaper, connectivity = _connectivity(time_series)
    coefficients = to_host(multitaper.fft())
    n_time, n_trials, n_tapers = coefficients.shape[:3]
    # One trial-taper observation per "trial", trial-major.
    observations = coefficients.reshape(
        n_time, n_trials * n_tapers, 1, *coefficients.shape[3:]
    )

    by_observation = connectivity.jackknife(
        "power", leave_out="observation", keep_replicates=True
    )
    by_trial = connectivity.jackknife("power", leave_out="trial", keep_replicates=True)

    expected_by_observation = [
        Connectivity(
            np.delete(observations, k, axis=1), frequencies=multitaper.frequencies
        ).power()
        for k in range(n_trials * n_tapers)
    ]
    expected_by_trial = [
        Connectivity(
            np.delete(coefficients, trial, axis=1), frequencies=multitaper.frequencies
        ).power()
        for trial in range(n_trials)
    ]
    np.testing.assert_allclose(
        by_observation.replicates, np.stack(expected_by_observation), rtol=1e-12
    )
    np.testing.assert_allclose(by_trial.replicates, np.stack(expected_by_trial), rtol=1e-12)
    # With expectation_type="trials" the observations are the trials.
    by_trials_expectation = _connectivity(time_series, expectation_type="trials")[1].jackknife(
        "power", leave_out="observation", keep_replicates=True
    )
    np.testing.assert_allclose(
        by_trials_expectation.replicates,
        np.stack(
            [
                Connectivity(
                    np.delete(coefficients, trial, axis=1),
                    frequencies=multitaper.frequencies,
                    expectation_type="trials",
                ).power()
                for trial in range(n_trials)
            ]
        ),
        rtol=1e-12,
    )
    # On the scale of the estimate, and the interval is theirs.
    assert by_trial.replicates.shape == (n_trials, *by_trial.estimate.shape)
    np.testing.assert_array_equal(
        by_trial.standard_error,
        jackknife_confidence_interval(
            by_trial.estimate, by_trial.replicates, transformation="log"
        ).standard_error,
    )


def test_replicates_give_an_interval_for_a_custom_statistic(time_series):
    """A statistic of the measure the interval does not cover, here the
    difference between two bands' mean coherence, gets an interval from the
    trial replicates: that is the jackknife of the statistic computed from
    the data without each trial."""
    _, connectivity = _connectivity(time_series)
    result = connectivity.jackknife(
        "magnitude_squared_coherence",
        leave_out="trial",
        frequency_bands=_BANDS,
        keep_replicates=True,
    )

    difference = jackknife_confidence_interval(
        result.estimate[:, 2] - result.estimate[:, 0],
        result.replicates[:, :, 2] - result.replicates[:, :, 0],
    )

    replicates = np.stack(
        [
            _band_reduced(
                _without_trial(time_series, trial), "magnitude_squared_coherence", "mean"
            )
            for trial in range(_N_TRIALS)
        ]
    )
    differences = replicates[:, :, 2] - replicates[:, :, 0]
    np.testing.assert_allclose(
        difference.standard_error,
        np.sqrt((_N_TRIALS - 1) * differences.var(axis=0)),
        rtol=1e-10,
        atol=1e-14,
        equal_nan=True,
    )


def test_leave_out_has_no_default(time_series):
    """The two units give intervals of different things, so the caller says
    which."""
    _, connectivity = _connectivity(time_series)
    with pytest.raises(TypeError, match=r"missing 1 required .*'leave_out'"):
        connectivity.jackknife("magnitude_squared_coherence")


def test_replicates_are_kept_only_when_asked_for(time_series):
    """``replicates`` is None by default; asking for it changes nothing else.
    The result records the bands, in the order of its band axis, and
    ``leave_out`` as it was passed."""
    _, connectivity = _connectivity(time_series)
    kwargs = {"leave_out": "trial", "frequency_bands": _BANDS}
    default = connectivity.jackknife("magnitude_squared_coherence", **kwargs)
    kept = connectivity.jackknife(
        "magnitude_squared_coherence", keep_replicates=True, **kwargs
    )

    assert default.replicates is None
    assert kept.replicates.shape == (_N_TRIALS, *kept.estimate.shape)
    for name in ("estimate", "bias_corrected", "standard_error"):
        np.testing.assert_array_equal(getattr(default, name), getattr(kept, name))
    assert default.frequency_bands == _BANDS
    assert list(default.frequency_bands) == ["theta", "alpha", "beta"]
    assert default.frequency_reduction == "mean"
    assert default.leave_out == "trial"
    integral = connectivity.jackknife(
        "power", frequency_reduction="integral", one_sided=True, **kwargs
    )
    assert integral.frequency_reduction == "integral"
    unbanded = connectivity.jackknife("power", leave_out="observation")
    assert (unbanded.frequency_bands, unbanded.frequency_reduction) == (None, None)
    assert unbanded.leave_out == "observation"
    for value in ("yes", 1):
        with pytest.raises(TypeError, match="keep_replicates must be a bool") as error:
            connectivity.jackknife("power", leave_out="observation", keep_replicates=value)
        assert "spectrum" not in str(error.value)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"frequency_reduction": "bogus"}, "must be 'mean' or 'integral'"),
        (
            {"frequency_reduction": "bogus", "frequency_bands": _BANDS},
            "must be 'mean' or 'integral'",
        ),
        ({"frequency_reduction": "integral"}, "but frequency_bands is None"),
    ],
    ids=["unknown", "unknown with bands", "integral without bands"],
)
def test_frequency_reduction_is_checked_before_computing(
    time_series, monkeypatch, kwargs, message
):
    """An unknown reduction is refused with or without bands, and an integral
    without bands to integrate over, before the measure is computed."""
    _, connectivity = _connectivity(time_series)
    _refuse_computing(monkeypatch, "power")
    with pytest.raises(ValueError, match=message):
        connectivity.jackknife("power", leave_out="trial", **kwargs)


@pytest.mark.parametrize("transformation", ["circular", "fisher"])
def test_public_interval_warnings_point_at_the_caller(transformation):
    """The whole-circle and saturated-coherence warnings of
    jackknife_confidence_interval are attributed to the caller's line, through
    the interval core."""
    estimate = np.array([0.0, 1.0])
    replicates = np.array([[3.0, 1.0], [-3.0, 1.0], [2.9, 1.0]])
    with pytest.warns(UserWarning, match="Jackknife circular|Fisher jackknife") as caught:
        jackknife_confidence_interval(estimate, replicates, transformation=transformation)
    assert {record.filename for record in caught} == {__file__}


def test_two_replicates_keep_elements_in_which_both_count():
    """With 2 replicates given, the too-few threshold is 2, not 3: an element
    in which both count keeps its interval, one in which a single replicate
    counts is NaN with a warning."""
    estimate = np.array([0.5, 0.5])
    replicates = np.array([[0.4, 0.4], [0.6, 0.6]])
    replicate_is_valid = np.array([[True, True], [True, False]])
    with pytest.warns(
        UserWarning,
        match="1 of 2 elements have fewer than 2 replicates that replicate_is_valid counts",
    ):
        result = jackknife_confidence_interval(
            estimate, replicates, replicate_is_valid=replicate_is_valid
        )
    np.testing.assert_array_equal(result.n_replicates, [2, 0])
    assert np.isfinite(result.standard_error[0])
    assert np.isnan(result.standard_error[1])
    plain = jackknife_confidence_interval(estimate[:1], replicates[:, :1])
    np.testing.assert_array_equal(result.standard_error[:1], plain.standard_error)


def test_jackknife_result_is_built_by_keyword_and_compares_by_identity():
    """Fields are keyword-only, the ones only some results have default to
    None, and results of the same arrays are different objects: comparing
    their fields would raise, as an array has no single truth value."""
    estimate = np.ones(3)
    fields = {
        "estimate": estimate,
        "bias_corrected": estimate,
        "standard_error": estimate,
        "confidence_interval": (estimate, estimate),
        "n_replicates": 5,
        "transformation": "identity",
        "interval_center": "estimate",
        "confidence_level": 0.95,
    }
    result = JackknifeResult(**fields)
    with pytest.raises(TypeError, match="positional argument"):
        JackknifeResult(*fields.values())
    same_fields = JackknifeResult(**{**fields, "estimate": estimate.copy()})
    assert result == result
    assert result != same_fields
    assert len({result, same_fields}) == 2
    assert (
        result.replicates,
        result.frequency_bands,
        result.frequency_reduction,
        result.leave_out,
        result.replicate_is_valid,
        result.leave_out_unit,
    ) == (None,) * 6
    replicates = np.ones((5, 3))
    direct = jackknife_confidence_interval(estimate, replicates)
    assert direct.replicates is replicates
    assert (
        direct.frequency_bands,
        direct.frequency_reduction,
        direct.leave_out,
        direct.replicate_is_valid,
        direct.leave_out_unit,
    ) == (None,) * 5
    assert direct.interval_center == "estimate"
    replicate_is_valid = np.ones((5, 3), dtype=bool)
    masked = jackknife_confidence_interval(
        estimate, replicates, replicate_is_valid=replicate_is_valid
    )
    assert masked.replicate_is_valid is replicate_is_valid


@pytest.mark.parametrize("frequency_bands", [None, _BANDS], ids=["frequencies", "bands"])
@pytest.mark.parametrize("leave_out", ["observation", "trial"])
@pytest.mark.parametrize("interval_center", ["estimate", "bias_corrected"])
def test_replicates_passed_back_reproduce_the_interval_with_artifacts(
    time_series, leave_out, frequency_bands, interval_center
):
    """The estimate, replicates and ``replicate_is_valid`` of a jackknife with
    artifacts give back its interval, window by window: the mask keeps the
    replicates of units a window never had out of its interval. Without the
    mask every replicate counts everywhere, which is another interval in the
    window with the gap. The level is the result's too: the function's default,
    0.95, gives another interval."""
    data = time_series.copy()
    data[110:118, 2, 0] = np.nan  # a gap in trial 2, window 1
    # Bands leave out tapers only with one taper per trial.
    one_taper = frequency_bands is not None and leave_out == "observation"
    _, connectivity = _connectivity(data, **({"n_tapers": 1} if one_taper else {}))
    result = quietly(
        connectivity.jackknife,
        "magnitude_squared_coherence",
        leave_out=leave_out,
        frequency_bands=frequency_bands,
        keep_replicates=True,
        confidence_level=0.8,
        interval_center=interval_center,
    )
    assert result.interval_center == interval_center
    assert result.confidence_level == 0.8
    assert not result.replicate_is_valid.all()
    np.testing.assert_array_equal(
        np.isnan(result.replicates).any(axis=0), np.isnan(result.estimate)
    )

    passed_back = jackknife_confidence_interval(
        result.estimate,
        result.replicates,
        transformation=result.transformation,
        interval_center=result.interval_center,
        confidence_level=result.confidence_level,
        replicate_is_valid=result.replicate_is_valid,
    )

    _assert_same_interval(passed_back, result)
    assert passed_back.confidence_level == 0.8
    np.testing.assert_array_equal(passed_back.n_replicates, result.n_replicates)
    at_default_level = jackknife_confidence_interval(
        result.estimate,
        result.replicates,
        transformation=result.transformation,
        interval_center=result.interval_center,
        replicate_is_valid=result.replicate_is_valid,
    )
    assert at_default_level.confidence_level == 0.95
    upper, default_upper = (
        interval.confidence_interval[1] for interval in (result, at_default_level)
    )
    interval_exists = result.standard_error > 0
    assert interval_exists.any()
    assert (default_upper[interval_exists] > upper[interval_exists]).all()
    unmasked = jackknife_confidence_interval(
        result.estimate, result.replicates, transformation=result.transformation
    )
    defined = ~np.isnan(result.standard_error[1])  # the window with the gap
    assert not np.isclose(
        unmasked.standard_error[1][defined], result.standard_error[1][defined], rtol=1e-3
    ).any()
    np.testing.assert_array_equal(unmasked.standard_error[0], result.standard_error[0])


def test_a_replicate_the_measure_leaves_undefined_makes_the_interval_nan():
    """Where the measure is NaN without a unit the bin has (here coherence,
    when the only trial in which signal 1 has power is left out), the interval
    is NaN, from the jackknife, which warns, and from its replicates passed
    back: the measure depends on that unit most, so an interval of the other
    replicates would be too narrow."""
    rng = np.random.default_rng(0)
    shape = (1, 5, 1, 8, 2)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    coefficients[:, 1:, :, :, 1] = 0  # signal 1 has power in trial 0 only
    with (
        pytest.warns(UserWarning, match="near-.zero power"),
        pytest.warns(UserWarning, match="without one of the trials") as caught,
    ):
        result = Connectivity(coefficients).jackknife(
            "magnitude_squared_coherence", leave_out="trial", keep_replicates=True
        )
    # Every element of signal 1's: its diagonal and both orders of the pair.
    n_undefined = np.count_nonzero(
        np.isfinite(result.estimate) & np.isnan(result.standard_error)
    )
    (undefined,) = [w for w in caught if "without one of the trials" in str(w.message)]
    assert n_undefined > 0
    assert f"{n_undefined} of {result.estimate.size} intervals" in str(undefined.message)
    assert undefined.filename == __file__
    element = (0, 1, 0, 1)
    assert np.isnan(result.replicates[(0, *element)])
    assert np.isnan(result.standard_error[element])

    assert result.replicate_is_valid is None
    passed_back = jackknife_confidence_interval(
        result.estimate, result.replicates, transformation=result.transformation
    )

    assert passed_back.n_replicates == 5
    assert np.isnan(passed_back.standard_error[element])
    for bound in passed_back.confidence_interval:
        assert np.isnan(bound[element])
    _assert_same_interval(passed_back, result)


def test_a_nan_replicate_is_not_an_interval_of_the_others():
    """An estimate of 0.20 whose replicates are NaN once and 0.25 otherwise:
    the interval is NaN, not the zero-width one of the four equal values."""
    result = jackknife_confidence_interval(
        np.array(0.20),
        np.array([np.nan, 0.25, 0.25, 0.25, 0.25]),
        transformation="fisher_squared",
    )
    assert result.n_replicates == 5
    assert np.isnan(result.standard_error)
    assert all(np.isnan(bound) for bound in result.confidence_interval)


def test_replicates_that_do_not_count_are_left_out_element_by_element():
    """Each element's interval is that of the replicates ``replicate_is_valid``
    counts in it, whatever the others hold; one left with fewer than 3 is NaN,
    with a warning, and one with none is NaN."""
    rng = np.random.default_rng(3)
    replicates = rng.uniform(0.2, 0.8, (6, 4))
    estimate = replicates.mean(axis=0)
    replicate_is_valid = np.ones(replicates.shape, dtype=bool)
    replicate_is_valid[[0, 3], 1] = False  # 4 left
    replicate_is_valid[:4, 2] = False  # 2 left
    replicate_is_valid[:, 3] = False  # none left
    replicates[0, 1] = np.nan  # ignored: it does not count

    with pytest.warns(
        UserWarning,
        match="1 of 4 elements have fewer than 3 replicates that replicate_is_valid counts",
    ):
        result = jackknife_confidence_interval(
            estimate, replicates, transformation="log", replicate_is_valid=replicate_is_valid
        )

    for element, kept in ((0, slice(None)), (1, [1, 2, 4, 5])):
        expected = jackknife_confidence_interval(
            estimate[element : element + 1],
            replicates[kept, element : element + 1],
            transformation="log",
        )
        np.testing.assert_allclose(
            result.standard_error[element], expected.standard_error[0], rtol=1e-14
        )
        np.testing.assert_allclose(
            result.confidence_interval[0][element],
            expected.confidence_interval[0][0],
            rtol=1e-14,
        )
    assert result.n_replicates.tolist() == [6, 4, 0, 0]
    assert np.isnan(result.standard_error[2:]).all()
    assert np.isnan(result.confidence_interval[1][2:]).all()


_TAPER_UNITS = [
    pytest.param("trials_tapers", _N_TRIALS, id="trials_tapers"),
    pytest.param("tapers", _N_TRIALS, id="tapers"),
    pytest.param("trials_tapers", 2, id="trials_tapers-2_trials"),
    pytest.param("tapers", 2, id="tapers-2_trials"),
]


@pytest.mark.parametrize(("expectation_type", "n_trials"), _TAPER_UNITS)
def test_bands_refuse_leaving_out_tapers(time_series, monkeypatch, expectation_type, n_trials):
    """Leaving out one taper at a time is refused for bands, before any measure
    is computed. The message gives the reason, points to the Notes for the
    measured coverage, and gives the fix: leave out whole trials if there are 3, and otherwise that these
    data have no valid band jackknife."""
    _, connectivity = _connectivity(time_series[:, :n_trials], expectation_type)

    _refuse_computing(monkeypatch, "magnitude_squared_coherence")
    with pytest.raises(ValueError, match=r"^jackknife\(frequency_bands=\.\.\.\)") as error:
        connectivity.jackknife(
            "magnitude_squared_coherence", leave_out="observation", frequency_bands=_BANDS
        )

    message = str(error.value)
    assert "cannot leave out one taper at a time" in message
    assert "correlated with the other tapers' across the frequencies being combined" in message
    assert "see the Notes of Connectivity.jackknife" in message
    assert f"these data have {n_trials}" in message
    if n_trials < 3:
        assert "has no valid jackknife with fewer than 3 trials" in message
        assert "do not average those intervals or their replicates over a band" in message
    else:
        assert "Pass leave_out='trial'" in message or "pass leave_out='trial'" in message
        assert "at least 3 trials" in message
        assert ("per-trial band intervals have no valid jackknife" in message) == (
            expectation_type == "tapers"
        )


def test_two_trials_have_no_band_jackknife(time_series):
    """With 2 trials, leaving out trials is refused for bands with advice that
    does not point back to leaving out tapers."""
    _, connectivity = _connectivity(time_series[:, :2])
    with pytest.raises(ValueError, match="requires at least 3 trials") as error:
        connectivity.jackknife(
            "magnitude_squared_coherence", leave_out="trial", frequency_bands=_BANDS
        )
    assert "has no valid jackknife with fewer than 3 trials" in str(error.value)
    assert "Pass leave_out='observation'" not in str(error.value)
    # Welch segments may be left out one at a time instead.
    welch = Connectivity.from_transform(
        Welch(time_series[:, :2], sampling_frequency=_SAMPLING_FREQUENCY, segment_duration=0.5)
    )
    with pytest.raises(ValueError, match="requires at least 3 trials") as error:
        welch.jackknife(
            "magnitude_squared_coherence", leave_out="trial", frequency_bands=_BANDS
        )
    assert "Pass leave_out='observation' to leave out one segment" in str(error.value)


@pytest.mark.parametrize(
    ("method", "frequency_bands", "frequency_reduction", "match"),
    [
        ("magnitude_squared_coherenc", _BANDS, "mean", "is not a connectivity measure"),
        ("phase_slope_index", _BANDS, "mean", "once per band with frequency_range"),
        ("group_delay", _BANDS, "mean", "does not resample group_delay"),
        ("magnitude_squared_coherence", _BANDS, "integral", "defined only for power"),
        (
            "magnitude_squared_coherence",
            {"x": (4.1, 4.2)},
            "mean",
            "contains no frequency bin",
        ),
    ],
    ids=["misspelled", "phase_slope_index", "group_delay", "integral", "empty_band"],
)
def test_the_method_and_bands_are_checked_before_the_taper_refusal(
    time_series, monkeypatch, method, frequency_bands, frequency_reduction, match
):
    """A request that fails for its method or bands says so, rather than
    giving the taper refusal (``leave_out="observation"``), whose advice would
    not help; nothing is computed first."""
    _, connectivity = _connectivity(time_series)
    _refuse_computing(monkeypatch, method)
    with pytest.raises(ValueError, match=match):
        connectivity.jackknife(
            method,
            leave_out="observation",
            frequency_bands=frequency_bands,
            frequency_reduction=frequency_reduction,
        )


@pytest.mark.parametrize("one_sided", [False, np.False_])
def test_a_two_sided_band_integral_is_refused(time_series, one_sided):
    """Integrating power(one_sided=False) would give half the band power."""
    _, connectivity = _connectivity(time_series)
    kwargs = {
        "leave_out": "trial",
        "frequency_bands": _BANDS,
        "frequency_reduction": "integral",
    }
    with pytest.raises(ValueError, match="Pass one_sided=True"):
        connectivity.jackknife("power", one_sided=one_sided, **kwargs)
    np.testing.assert_array_equal(
        connectivity.jackknife("power", one_sided=True, **kwargs).estimate,
        _band_reduced(connectivity, "power", "integral"),
    )


@pytest.mark.parametrize("artifacts", [False, True], ids=["unweighted", "artifacts"])
@pytest.mark.parametrize("independent", [True, False])
@pytest.mark.parametrize(
    ("expectation_type", "n_tapers"), [("trials", 3), ("trials_tapers", 1)]
)
def test_an_observation_that_is_a_whole_trial_is_left_out_as_one(
    time_series, artifacts, independent, expectation_type, n_tapers
):
    """With an expectation over trials only, or one taper per trial, each
    observation is a whole trial: ``leave_out="observation"`` is the jackknife
    of ``"trial"``, also for bands, whatever the independence flag (which is
    about the parts of a trial) and where artifacts drop trials."""
    multitaper, _ = _connectivity(
        _with_artifacts(time_series) if artifacts else time_series, n_tapers=n_tapers
    )
    connectivity = Connectivity(
        multitaper.fft(),
        frequencies=multitaper.frequencies,
        expectation_type=expectation_type,
        observation_weights=multitaper.observation_weights,
        observations_are_independent=independent,
    )
    by_observation, by_trial = (
        connectivity.jackknife(
            "magnitude_squared_coherence",
            leave_out=leave_out,
            frequency_bands=_BANDS,
            keep_replicates=True,
        )
        for leave_out in ("observation", "trial")
    )
    assert by_observation.leave_out_unit == "trial"
    assert (by_trial.replicate_is_valid is not None) == artifacts
    assert by_trial.replicates.shape[0] == _N_TRIALS
    np.testing.assert_array_equal(by_observation.replicates, by_trial.replicates)
    _assert_same_interval(by_observation, by_trial)
    if artifacts:
        np.testing.assert_array_equal(
            by_observation.replicate_is_valid, by_trial.replicate_is_valid
        )


def _band_reduce_error(connectivity, frequency_bands, frequency_reduction, method):
    """The message ``frequency_band_reduce`` raises for the request."""
    labeled = xr.DataArray(
        np.zeros((1, connectivity.frequencies.size, 2, 2)),
        dims=("time", "frequency", "source", "target"),
        coords={"frequency": connectivity.frequencies},
        attrs={"measure": method},
    )
    with pytest.raises(ValueError, match=r".") as error:
        frequency_band_reduce(
            labeled, frequency_bands, frequency_reduction=frequency_reduction
        )
    return str(error.value)


@pytest.mark.parametrize(
    ("frequency_bands", "frequency_reduction", "method"),
    [
        ({"gamma": (150, 160)}, "mean", "magnitude_squared_coherence"),
        ({"reversed": (12, 8)}, "mean", "magnitude_squared_coherence"),
        ({}, "mean", "magnitude_squared_coherence"),
        ({1: (4, 8)}, "mean", "magnitude_squared_coherence"),
        (_BANDS, "median", "magnitude_squared_coherence"),
        (_BANDS, "integral", "magnitude_squared_coherence"),
    ],
    ids=["no_bin", "reversed", "empty", "unnamed", "median", "integral_of_coherence"],
)
def test_invalid_band_requests_raise_the_band_reduction_errors(
    time_series, monkeypatch, frequency_bands, frequency_reduction, method
):
    """A band request ``frequency_band_reduce`` refuses is refused with its
    message, before any measure is computed."""
    _, connectivity = _connectivity(time_series)
    expected = _band_reduce_error(connectivity, frequency_bands, frequency_reduction, method)

    _refuse_computing(monkeypatch, method)
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
        connectivity.jackknife(
            method,
            leave_out="trial",
            frequency_bands=frequency_bands,
            frequency_reduction=frequency_reduction,
        )


@pytest.mark.parametrize("segment_overlap", [0.0, 0.5])
def test_welch_segments_are_left_out_one_at_a_time_for_bands(time_series, segment_overlap):
    """Welch's observations are segments of each trial in time, which it
    records, so a band jackknife may leave out one segment at a time: each
    replicate is the band-reduced measure without one trial-segment."""
    welch = Welch(
        time_series,
        sampling_frequency=_SAMPLING_FREQUENCY,
        n_time_samples_per_segment=100,
        segment_overlap=segment_overlap,
    )
    connectivity = Connectivity.from_transform(welch)
    assert connectivity.observations_are_time_segments

    result = connectivity.jackknife(
        "magnitude_squared_coherence",
        leave_out="observation",
        frequency_bands=_BANDS,
        keep_replicates=True,
    )

    coefficients = to_host(welch.fft())  # (1, n_trials, n_segments, n_fft, n_signals)
    observations = coefficients.reshape(1, -1, 1, *coefficients.shape[3:])
    replicates = np.stack(
        [
            _band_reduced(
                Connectivity(
                    np.delete(observations, k, axis=1), frequencies=welch.frequencies
                ),
                "magnitude_squared_coherence",
                "mean",
            )
            for k in range(observations.shape[1])
        ]
    )
    expected = jackknife_confidence_interval(
        _band_reduced(connectivity, "magnitude_squared_coherence", "mean"),
        replicates,
        transformation="fisher_squared",
    )
    assert result.n_replicates == observations.shape[1] == _N_TRIALS * welch.n_segments
    np.testing.assert_allclose(result.replicates, replicates, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        result.standard_error, expected.standard_error, rtol=1e-11, equal_nan=True
    )


def test_coefficients_passed_directly_are_taken_as_tapers_unless_stated(time_series):
    """Coefficients passed directly are taken as tapers, and the refusal says
    how to state that they are segments; stated, they are left out one at a
    time as from the transform."""
    welch = Welch(time_series, sampling_frequency=_SAMPLING_FREQUENCY, segment_duration=0.5)
    coefficients = to_host(welch.fft())
    direct = Connectivity(coefficients, frequencies=welch.frequencies)
    assert not direct.observations_are_time_segments
    with pytest.raises(ValueError, match="cannot leave out one taper at a time") as error:
        direct.jackknife(
            "magnitude_squared_coherence", leave_out="observation", frequency_bands=_BANDS
        )
    assert "Connectivity.from_transform(Welch(...))" in str(error.value)
    assert "observations_are_time_segments=True" in str(error.value)

    stated = Connectivity(
        coefficients, frequencies=welch.frequencies, observations_are_time_segments=True
    )
    np.testing.assert_array_equal(
        stated.jackknife(
            "magnitude_squared_coherence", leave_out="observation", frequency_bands=_BANDS
        ).standard_error,
        Connectivity.from_transform(welch)
        .jackknife(
            "magnitude_squared_coherence", leave_out="observation", frequency_bands=_BANDS
        )
        .standard_error,
    )


class _DatasetsAsTimeWindows(PrecomputedTransform):
    """Welch coefficients of independent datasets, one per time window.

    ``Welch`` has one time bin, so its trials (here, the datasets) are moved to
    the time axis; the segments stay on the taper axis and are recorded as
    segments, as ``Welch`` records them.
    """

    observations_are_time_segments = True

    def __init__(self, welch):
        coefficients = np.swapaxes(to_host(welch.fft()), 0, 1)
        super().__init__(coefficients, welch.frequencies, np.arange(len(coefficients)))
        self.observations_are_independent = welch.observations_are_independent


@pytest.mark.parametrize(
    ("segment_overlap", "allowance"),
    # Measured 94.5-94.8% with disjoint segments and 92.2-93.8% at half
    # overlap (seeds 1-3), where neighbouring segments are slightly
    # correlated and the interval a little narrow.
    [(0.0, 0.01), (0.5, 0.02)],
)
def test_welch_segment_band_intervals_cover(segment_overlap, allowance):
    """Leaving out one Welch segment at a time, the 95% interval for the
    band-mean magnitude-squared coherence covers the band mean of the
    expected spectrum of a segment in about 95% of 2000 datasets of 512
    samples (8 disjoint or 15 half-overlapping 64-sample segments)."""
    n_datasets, n_time, n_segment_samples = 2000, 512, 64
    time_series = simulate_MVAR(
        _VAR_COEFFICIENTS,
        noise_covariance=_VAR_NOISE_COVARIANCE,
        n_time_samples=n_time,
        n_trials=n_datasets,
        n_burnin_samples=200,
        random_state=1,
    )  # (n_time, n_datasets, 2)
    welch = Welch(
        time_series,
        sampling_frequency=n_segment_samples,  # 1 Hz bins
        n_time_samples_per_segment=n_segment_samples,
        segment_overlap=segment_overlap,
    )
    connectivity = Connectivity.from_transform(_DatasetsAsTimeWindows(welch))
    frequencies = connectivity.frequencies
    # Coherence is scale-free, so the Hann window's scaling does not matter.
    expected = _expected_tapered_cross_spectrum(
        _VAR_COEFFICIENTS,
        _VAR_NOISE_COVARIANCE,
        to_host(welch._stft._tapers_for_fft()),
        n_segment_samples,
        welch.detrend_type,
    )[: frequencies.size]
    coherence = _magnitude_squared_coherence(expected)
    in_band = (frequencies >= 4) & (frequencies <= 10)

    result = connectivity.jackknife(
        "magnitude_squared_coherence",
        leave_out="observation",
        frequency_bands={"low": (4, 10)},
    )

    target = coherence[in_band].mean()
    coverage, limit = _coverage(
        (bound[:, 0, 0, 1] for bound in result.confidence_interval), target
    )
    assert result.n_replicates == welch.n_segments
    assert abs(coverage - 0.95) <= limit + allowance, coverage


def test_delay_bands_are_bands_of_its_frequency_range():
    """``delay`` is frequency-resolved over the bins of its ``frequency_range``,
    which the bands select from, as in the wrappers: the band jackknife's
    estimate is the wrapper's band value, and each replicate the band value of
    the data without one trial."""
    signals = simulate_lagged_broadband((0, 3), (0.5, 0.5), 500, 6, random_state=0)
    bands = {"low": (10, 20), "high": (30, 40)}
    kwargs = {"frequency_range": (5, 50)}

    def connectivity(data):
        return Connectivity.from_transform(Multitaper(data, sampling_frequency=500))

    result = connectivity(signals).jackknife(
        "delay", leave_out="trial", frequency_bands=bands, keep_replicates=True, **kwargs
    )

    labeled = multitaper_connectivity(
        signals, sampling_frequency=500, method="delay", frequency_bands=bands, **kwargs
    )
    np.testing.assert_allclose(
        result.estimate,
        labeled.transpose("time", "band", ...).values,
        rtol=1e-12,
        equal_nan=True,
    )
    assert np.isfinite(result.estimate[0, :, 3, 0, 1]).all()  # the zero-wrap candidate
    # The deprecated keyword selects the bins strictly inside its bounds.
    with pytest.warns(DeprecationWarning, match="frequencies_of_interest"):
        deprecated = connectivity(signals).jackknife(
            "delay",
            leave_out="trial",
            frequency_bands=bands,
            frequencies_of_interest=(4.5, 50.5),
        )
    _assert_same_interval(deprecated, result)

    def band_values(data):
        full = connectivity(data)
        selection = _select_measure_frequencies(full.frequencies, (5, 50), None)
        return frequency_band_reduce(
            xr.DataArray(
                full.delay(**kwargs),
                dims=("time", "frequency", "candidate", "source", "target"),
                coords={"frequency": full.frequencies[selection.mask]},
                attrs={"measure": "delay"},
            ),
            bands,
        ).values

    np.testing.assert_allclose(
        result.replicates,
        np.stack([band_values(np.delete(signals, k, axis=1)) for k in range(6)]),
        rtol=1e-12,
        equal_nan=True,
    )


def test_an_exact_spectrum_is_refused_first():
    """The exact-spectrum refusal comes before the band checks."""
    connectivity = Connectivity.from_var(
        np.array([[[0.5, 0.0], [0.3, 0.4]]]), sampling_frequency=100
    )
    with pytest.raises(ValueError, match=r"^jackknife is not defined"):
        connectivity.jackknife(
            "magnitude_squared_coherence", leave_out="trial", frequency_bands=_BANDS
        )


def test_band_intervals_cover_with_trials_and_not_with_tapers():
    """Leaving out trials, the 95% intervals for band-mean magnitude-squared
    coherence and (on the log scale) band-mean power cover the band means of
    the spectrum the estimate averages to in about 95% of datasets; leaving
    out tapers, computed by hand from per-frequency replicates since
    ``frequency_bands`` refuses it, they cover far less.

    Each of 3000 time windows is one dataset of 4 trials of 64 samples (5
    tapers, NW = 3): independent VAR segments, so one call gives every
    dataset's interval. The target is the band mean of the measure of the
    exact expected multitaper cross-spectrum (``tests/_expected_spectrum.py``),
    so the window's and tapers' bias is not counted as error. Each band is 7
    bins (7 Hz) wide, a little more than the tapers' 6 Hz bandwidth.
    """
    n_time, n_trials = 64, 4
    time_series = _datasets_as_windows(
        n_time, n_trials, n_datasets=3000, random_state=20261127
    )
    multitaper = Multitaper(
        time_series,
        sampling_frequency=n_time,
        n_time_samples_per_window=n_time,
        time_halfbandwidth_product=3,
    )
    connectivity = Connectivity.from_transform(multitaper)
    assert multitaper.n_tapers == 5

    # 1 Hz bins, so each band holds the 7 bins from low to high.
    bands = {"low": (4, 10), "high": (13, 19)}
    frequencies = connectivity.frequencies
    in_band = [(frequencies >= low) & (frequencies <= high) for low, high in bands.values()]
    expected = _expected_multitaper_cross_spectrum(
        multitaper, _VAR_COEFFICIENTS, _VAR_NOISE_COVARIANCE
    )[: frequencies.size]
    true_coherence = _magnitude_squared_coherence(expected)
    # One-sided density: the bins are interior, so doubled.
    true_power = 2 * expected[:, 0, 0].real

    def band_means(values, axis):
        return np.stack(
            [np.compress(mask, values, axis=axis).mean(axis) for mask in in_band], axis=axis
        )

    nominal = 0.95
    for method, truth, element in (
        ("magnitude_squared_coherence", true_coherence, (0, 1)),
        ("power", true_power, (0,)),
    ):
        target = np.array([truth[mask].mean() for mask in in_band])
        by_trial = connectivity.jackknife(method, leave_out="trial", frequency_bands=bands)
        # By hand: band-reduce the per-frequency leave-one-taper-out replicates.
        by_taper = connectivity.jackknife(
            method, leave_out="observation", keep_replicates=True
        )
        taper_interval = jackknife_confidence_interval(
            band_means(by_taper.estimate, axis=1),
            band_means(by_taper.replicates, axis=2),
            transformation=by_trial.transformation,
        )
        assert by_taper.n_replicates == n_trials * 5
        for band, name in enumerate(bands):
            covered = {}
            for units, interval in (("trial", by_trial), ("taper", taper_interval)):
                covered[units] = _coverage(
                    (
                        bound[:, band][(..., *element)]
                        for bound in interval.confidence_interval
                    ),
                    target[band],
                )
            coverage, limit = covered["trial"]
            # Beyond sampling error: the jackknife and Student t approximations,
            # and at weak coherence the estimate's upward bias (13% in the high
            # band). Measured 94.5-95.3% over both measures and bands here, and
            # 93.1-95.7% in runs with other seeds, bands, window lengths
            # (64-128 samples), trial counts (4-8), and NW = 4.
            allowance = 0.01
            assert abs(coverage - nominal) <= limit + allowance, (method, name, coverage)
            # The guarded defect: leaving out tapers covers 74.6-79.1% here
            # (70-83% in those runs), 4 to 5 limits below nominal.
            taper_coverage, taper_limit = covered["taper"]
            assert nominal - taper_coverage > 3 * taper_limit + allowance, (
                method,
                name,
                taper_coverage,
            )


# Oracles written from the definitions, not from the package's helpers: a mean
# over the bins in [low, high] (edges included), a circular mean as the angle
# of the mean unit phasor, and the integral of one-sided power as that of the
# two-sided piecewise-constant density over [low, high] and [-high, -low].
# Each replicate is recomputed from the time series without the trial.

_ORACLE_N_WINDOWS = 3


def _oracle_data(n_fft, seed=7, anti_phase=False):
    """``(3 * n_fft, 5, 2)``: three windows of five coupled trials."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((_ORACLE_N_WINDOWS * n_fft, _N_TRIALS, 2))
    if anti_phase:
        # Phase near +/-pi everywhere: a linear mean would land near 0.
        x[..., 1] = -x[..., 0] + 0.4 * x[..., 1]
    else:
        x[..., 1] += 0.6 * np.roll(x[..., 0], 2, axis=0)
    return x


def _oracle_connectivity(x, n_fft, expectation_type="trials_tapers", **mt_kwargs):
    """A Multitaper of ``x`` in windows of ``n_fft`` samples, on 1 Hz bins."""
    mt = quietly(
        Multitaper,
        x,
        sampling_frequency=n_fft,  # 1 Hz bins
        n_time_samples_per_window=n_fft,
        n_fft_samples=n_fft,
        time_halfbandwidth_product=2,
        **mt_kwargs,
    )
    return mt, Connectivity.from_transform(mt, expectation_type=expectation_type)


def _brute_mean(values, frequencies, low, high, axis, circular=False):
    """Mean (or circular mean) of ``values`` over the bins in ``[low, high]``."""
    mask = (frequencies >= low - 1e-9) & (frequencies <= high + 1e-9)
    selected = np.compress(mask, values, axis=axis)
    if circular:
        return np.angle(np.mean(np.exp(1j * selected), axis=axis))
    return np.mean(selected, axis=axis)


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def _brute_integral(power, n_fft, low, high, axis):
    """Integral over the band of the two-sided density behind one-sided ``power``.

    ``power`` is one-sided on bins 0..n_fft//2 (1 Hz apart): interior bins
    hold twice the two-sided density, DC and (even n_fft) Nyquist hold it
    once. Each two-sided bin owns a 1 Hz cell; the Nyquist cell wraps around
    to -Nyquist.
    """
    low = max(low, 0.0)
    nyquist_bin = n_fft // 2 if n_fft % 2 == 0 else None
    weights = np.zeros(n_fft // 2 + 1)
    for k in range(n_fft):
        f = k if k <= n_fft // 2 else k - n_fft
        # The Nyquist cell wraps around to -Nyquist.
        cells = [(f - 0.5, f), (-f, -f + 0.5)] if k == nyquist_bin else [(f - 0.5, f + 0.5)]
        covered = sum(
            _overlap(c0, c1, low, high) + _overlap(c0, c1, -high, -low) for c0, c1 in cells
        )
        density_scale = 1.0 if k == 0 or k == nyquist_bin else 0.5
        weights[abs(f)] += density_scale * covered
    return np.tensordot(np.moveaxis(power, axis, -1), weights, axes=([-1], [0]))


def _bands_for(n_fft):
    top = n_fft // 2
    return {
        "dc": (0, 2.5),
        "edges_between_bins": (3.3, 7.6),
        "single_bin": (10, 10),
        "overlap_a": (8, 14),
        "overlap_b": (12, 20),
        "top": (top - 4, top),
        "everything": (0, top),
    }


def _reduce_all(values, frequencies, bands, reduction, axis, n_fft, circular=False):
    """Every band of ``bands`` by the oracles, on a band axis at ``axis``."""
    reduced = []
    for low, high in bands.values():
        if reduction == "integral":
            reduced.append(_brute_integral(values, n_fft, low, high, axis))
        else:
            reduced.append(_brute_mean(values, frequencies, low, high, axis, circular))
    return np.stack(reduced, axis=axis)


def _oracle_band_values(
    x,
    method,
    bands,
    reduction="mean",
    *,
    n_fft=64,
    axis=1,
    circular=False,
    build=None,
    method_kwargs=None,
):
    """The oracles' band values of ``method`` for ``x`` and for ``x`` without
    each trial: ``(estimate, replicates)``, the replicates stacked first.

    ``build`` makes the Connectivity of a time series (the oracle Multitaper
    on ``n_fft``-sample windows by default).
    """
    build = build or (lambda data: _oracle_connectivity(data, n_fft)[1])

    def band_values(data):
        connectivity = build(data)
        values = getattr(connectivity, method)(**(method_kwargs or {}))
        return _reduce_all(
            values, connectivity.frequencies, bands, reduction, axis, n_fft, circular
        )

    return band_values(x), np.stack(
        [band_values(np.delete(x, k, axis=1)) for k in range(x.shape[1])]
    )


@pytest.mark.parametrize("n_fft", [64, 63], ids=["even_fft", "odd_fft"])
@pytest.mark.parametrize("reduction", ["integral", "mean"])
def test_power_band_jackknife_matches_brute_force_on_deleted_trials(n_fft, reduction):
    """Band means and integrals of power, with edges between bins, a one-bin
    and a zero-width band, overlapping bands, and the DC and Nyquist bins
    (folded as a one-sided density), on even and odd FFT lengths."""
    x = _oracle_data(n_fft)
    _, connectivity = _oracle_connectivity(x, n_fft)
    bands = _bands_for(n_fft)

    with warnings.catch_warnings():
        # The zero-width band (10, 10) integrates to 0, which has no log.
        warnings.filterwarnings("ignore", "Jackknife log transform", UserWarning)
        result = connectivity.jackknife(
            "power",
            leave_out="trial",
            frequency_bands=bands,
            frequency_reduction=reduction,
            one_sided=True,
            keep_replicates=True,
        )

    estimate, replicates = _oracle_band_values(
        x, "power", bands, reduction, n_fft=n_fft, method_kwargs={"one_sided": True}
    )
    assert result.estimate.shape == (_ORACLE_N_WINDOWS, len(bands), 2)
    np.testing.assert_allclose(result.estimate, estimate, rtol=1e-12)
    np.testing.assert_allclose(result.replicates, replicates, rtol=1e-12)
    if reduction == "integral" and n_fft % 2 == 0:
        # Parseval: the whole grid integrates to the sum of the two-sided
        # density over every FFT bin (power(one_sided=False) holds its
        # non-negative half; each interior bin has a mirror image).
        half = connectivity.power(one_sided=False)
        two_sided_total = 2 * half.sum(axis=1) - half[:, 0] - half[:, -1]
        np.testing.assert_allclose(result.estimate[:, -1], two_sided_total, rtol=1e-12)


def test_circular_band_mean_of_phase_near_pi_with_trials_expectation():
    """``expectation_type="trials"`` keeps the taper axis, so the frequency
    axis is third; leaving out an observation is leaving out a trial. The
    phase sits near +/-pi, where a linear mean would be near 0."""
    n_fft = 64
    x = _oracle_data(n_fft, anti_phase=True)
    _, connectivity = _oracle_connectivity(x, n_fft, expectation_type="trials")
    bands = _bands_for(n_fft)

    result = connectivity.jackknife(
        "coherence_phase", leave_out="observation", frequency_bands=bands, keep_replicates=True
    )

    estimate, replicates = _oracle_band_values(
        x,
        "coherence_phase",
        bands,
        axis=2,
        circular=True,
        build=lambda data: _oracle_connectivity(data, n_fft, expectation_type="trials")[1],
    )
    assert result.estimate.shape[:3] == (_ORACLE_N_WINDOWS, 3, len(bands))  # 3 tapers kept
    assert result.transformation == "circular"
    off_diagonal = (..., 0, 1)
    assert np.all(np.abs(result.estimate[off_diagonal]) > 2.5)  # near +/-pi
    np.testing.assert_allclose(
        np.exp(1j * result.estimate[off_diagonal]),
        np.exp(1j * estimate[off_diagonal]),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.exp(1j * result.replicates[off_diagonal]),
        np.exp(1j * replicates[off_diagonal]),
        atol=1e-12,
    )


def test_directed_band_jackknife_matches_deleted_trials():
    n_fft = 64
    x = _oracle_data(n_fft)
    _, connectivity = _oracle_connectivity(x, n_fft)
    bands = {"low": (2, 9), "mid": (9, 20)}
    method = "pairwise_spectral_granger_prediction"

    result = connectivity.jackknife(
        method, leave_out="trial", frequency_bands=bands, keep_replicates=True
    )

    estimate, replicates = _oracle_band_values(x, method, bands)
    np.testing.assert_allclose(result.estimate, estimate, rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(result.replicates, replicates, rtol=1e-9, equal_nan=True)
    # 0 -> 1 is driven in this simulation; its band estimate is positive.
    assert np.all(result.estimate[:, :, 0, 1] > 0)


def test_missing_data_tapers_replicates_use_the_kept_tapers_weights():
    """Under ``missing_data_tapers`` a trial window with an artifact keeps only
    its concentrated tapers (others weight 0). Each trial replicate is the
    measure of the same masked data without that trial."""
    n_fft = 64
    x = _oracle_data(n_fft)
    x[70:74, 1, 0] = np.nan  # trial 1, window 1
    x[5:8, 3, 1] = np.nan  # trial 3, window 0
    kwargs = {"artifact_samples": "nonfinite", "artifact_handling": "missing_data_tapers"}
    mt, connectivity = _oracle_connectivity(x, n_fft, **kwargs)
    assert (to_host(mt.observation_weights) == 0).any()  # some tapers are dropped
    bands = {"a": (3, 9), "b": (10, 25)}

    for method, reduction in (("magnitude_squared_coherence", "mean"), ("power", "integral")):
        result = connectivity.jackknife(
            method,
            leave_out="trial",
            frequency_bands=bands,
            frequency_reduction=reduction,
            keep_replicates=True,
        )
        _, replicates = _oracle_band_values(
            x,
            method,
            bands,
            reduction,
            build=lambda data: _oracle_connectivity(data, n_fft, **kwargs)[1],
        )
        np.testing.assert_allclose(result.replicates, replicates, rtol=1e-10, equal_nan=True)
        # MSC's diagonal is NaN by policy; the rest has an interval.
        assert np.isfinite(
            result.standard_error[..., 0, 1] if method != "power" else result.standard_error
        ).all()


def test_a_trial_dropped_from_every_window_gives_no_replicate():
    """``replicates`` omits a unit the weights drop from every bin; the
    others are the measure without each remaining trial."""
    n_fft = 64
    x = _oracle_data(n_fft)
    for window in range(_ORACLE_N_WINDOWS):
        x[window * n_fft + 3, 2, 0] = np.nan  # trial 2 dropped everywhere
    mt_kwargs = {"artifact_samples": "nonfinite"}
    _, connectivity = _oracle_connectivity(x, n_fft, **mt_kwargs)
    bands = {"a": (3, 9), "b": (10, 25)}

    result = connectivity.jackknife(
        "magnitude_squared_coherence",
        leave_out="trial",
        frequency_bands=bands,
        keep_replicates=True,
    )

    _, replicates = _oracle_band_values(
        np.delete(x, 2, axis=1), "magnitude_squared_coherence", bands
    )
    assert result.replicates.shape[0] == _N_TRIALS - 1
    assert np.all(np.asarray(result.n_replicates) == _N_TRIALS - 1)
    np.testing.assert_allclose(result.replicates, replicates, rtol=1e-11, equal_nan=True)


# --- Monte Carlo: band power integral (log) and circular band phase --------------


@pytest.fixture(scope="module")
def monte_carlo_connectivity():
    """3000 datasets of 6 trials x 64 samples, one per time window."""
    n_time = 64
    time_series = _datasets_as_windows(
        n_time, n_trials=6, n_datasets=3000, random_state=20261128
    )
    multitaper = Multitaper(
        time_series,
        sampling_frequency=n_time,
        n_time_samples_per_window=n_time,
        time_halfbandwidth_product=3,
    )
    return multitaper, Connectivity.from_transform(multitaper)


def test_band_power_integral_interval_covers_the_expected_band_power(monte_carlo_connectivity):
    """95% log-scale intervals for band power (an integral with fractional
    edge cells) cover the integral of the expected multitaper spectrum."""
    multitaper, connectivity = monte_carlo_connectivity
    bands = {"low": (3.5, 10.5), "high": (12.25, 19.75)}
    frequencies = connectivity.frequencies
    expected = _expected_multitaper_cross_spectrum(
        multitaper, _VAR_COEFFICIENTS, _VAR_NOISE_COVARIANCE
    )
    true_power = 2 * expected[: frequencies.size, 0, 0].real  # interior bins
    n_fft = 2 * (frequencies.size - 1)
    result = connectivity.jackknife(
        "power", leave_out="trial", frequency_bands=bands, frequency_reduction="integral"
    )
    nominal = 0.95
    for band, (low, high) in enumerate(bands.values()):
        target = _brute_integral(true_power[np.newaxis], n_fft, low, high, axis=1)[0]
        coverage, limit = _coverage(
            (bound[:, band, 0] for bound in result.confidence_interval), target
        )
        # Beyond sampling error, the jackknife and Student t approximations
        # with 6 trials: measured 93.7-95.3% over both bands and seeds
        # 20261128 and 1-3.
        allowance = 0.01
        assert abs(coverage - nominal) <= limit + allowance, (band, coverage, limit)


def test_circular_band_phase_interval_covers_the_expected_band_phase(monte_carlo_connectivity):
    """95% circular intervals of the band-mean coherence phase cover the
    circular band mean of the expected spectrum's phase where coherence is
    strong."""
    multitaper, connectivity = monte_carlo_connectivity
    bands = {"low": (4, 10)}
    frequencies = connectivity.frequencies
    expected = _expected_multitaper_cross_spectrum(
        multitaper, _VAR_COEFFICIENTS, _VAR_NOISE_COVARIANCE
    )[: frequencies.size]
    phase = np.angle(expected[:, 0, 1])
    in_band = (frequencies >= 4) & (frequencies <= 10)
    target = np.angle(np.mean(np.exp(1j * phase[in_band])))
    result = connectivity.jackknife(
        "coherence_phase", leave_out="trial", frequency_bands=bands
    )
    lower, upper = (bound[:, 0, 0, 1] for bound in result.confidence_interval)
    # The interval [lower, upper] on the circle (lower > upper wraps).
    covered = np.where(
        lower <= upper,
        (lower <= target) & (target <= upper),
        (target >= lower) | (target <= upper),
    ).astype(float)
    coverage, limit = replicate_mean_and_limit(covered)
    # Measured 94.6-94.9% over seeds 20261128 and 1-3.
    allowance = 0.01
    assert abs(coverage - 0.95) <= limit + allowance, (coverage, limit)


@pytest.mark.parametrize(("lag", "warns"), [(0.02, False), (0.06, True)])
def test_a_band_whose_phase_turns_a_full_cycle_warns(lag, warns):
    """A lag of 60 ms turns the coherence phase 1.3 cycles from 20 to 40 Hz.
    The circular mean is then opposite to the phase at the band's center, with
    a narrow interval, so the jackknife warns; a lag of 20 ms turns it less
    than half a cycle, and the two agree."""
    rng = np.random.default_rng(16)
    frequencies = np.arange(1.0, 51.0)
    shape = (1, 12, 5, 50, 2)
    first, noise = rng.standard_normal((2, *shape)) @ [1, 1j]
    second = np.exp(2j * np.pi * frequencies * lag) * first + 0.5 * noise
    connectivity = Connectivity(
        np.stack([first, second], axis=-1), frequencies=frequencies, is_one_sided=True
    )
    # Two band values, (0, 1) and (1, 0), of the narrow band's and the wide
    # one's eight; the diagonal has no phase to spread.
    expectation = (
        pytest.warns(UserWarning, match=r"in 2 of 8 band values .* spread around")
        if warns
        else nullcontext()
    )
    with expectation:
        result = connectivity.jackknife(
            "coherence_phase",
            leave_out="trial",
            frequency_bands={"narrow": (28, 32), "wide": (20, 40)},
        )
    narrow, wide = result.estimate[0, :, 0, 1]
    lower, upper = (bound[0, 1, 0, 1] for bound in result.confidence_interval)
    assert (upper - lower) % (2 * np.pi) < 0.5
    distance = np.abs(np.angle(np.exp(1j * (wide - narrow))))
    assert distance > 3.0 if warns else distance < 0.1


def test_unresolved_band_phases_give_only_the_whole_circle_warning():
    """The phases of incoherent signals are spread around the circle too, but
    the interval already says so."""
    rng = np.random.default_rng(17)
    connectivity = Connectivity(
        rng.standard_normal((1, 4, 5, 50, 2, 2)) @ [1, 1j],
        frequencies=np.arange(1.0, 51.0),
        is_one_sided=True,
    )
    with pytest.warns(UserWarning, match="covers the whole circle") as record:
        connectivity.jackknife(
            "coherence_phase", leave_out="trial", frequency_bands={"wide": (1, 50)}
        )
    assert len(record) == 1


def test_a_band_with_an_edge_invalid_bin_is_nan_in_every_replicate():
    """``MorletWavelet(edge_mode="nan")`` leaves the low frequencies of the
    first and last time bins without support: a band containing any such bin
    is NaN there in the estimate and in every replicate (no NaN-skipping),
    and a band with full support has an interval."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((600, _N_TRIALS, 2))
    x[..., 1] += 0.6 * np.roll(x[..., 0], 2, axis=0)
    frequencies = np.arange(4.0, 40.0, 2.0)
    kwargs = {
        "sampling_frequency": 200.0,
        "frequencies": frequencies,
        "edge_mode": "nan",
        "decimation": 50,
    }
    connectivity = Connectivity.from_transform(MorletWavelet(x, **kwargs))
    bands = {"low": (4, 12), "high": (20, 38)}

    # A time bin without support keeps no trial: it is NaN, without a warning.
    result = connectivity.jackknife(
        "magnitude_squared_coherence",
        leave_out="observation",
        frequency_bands=bands,
        keep_replicates=True,
    )

    estimate, replicates = _oracle_band_values(
        x,
        "magnitude_squared_coherence",
        bands,
        n_fft=None,
        build=lambda data: Connectivity.from_transform(MorletWavelet(data, **kwargs)),
    )
    off_diagonal = (..., 0, 1)
    # Some, not all, (time, band) cells are NaN.
    assert 0 < np.isnan(estimate[off_diagonal]).sum() < estimate[off_diagonal].size
    np.testing.assert_array_equal(
        np.isnan(result.estimate[off_diagonal]), np.isnan(estimate[off_diagonal])
    )
    np.testing.assert_allclose(result.estimate, estimate, rtol=1e-11, equal_nan=True)
    np.testing.assert_allclose(result.replicates, replicates, rtol=1e-11, equal_nan=True)
    finite = ~np.isnan(estimate[off_diagonal])
    assert np.isfinite(result.standard_error[off_diagonal][finite]).all()


# --- The bias-corrected interval center ------------------------------------


_EPS = np.finfo(float).eps
_FORWARD = {
    "identity": lambda value: value,
    "log": np.log,
    "fisher": lambda value: np.arctanh(np.clip(value, -1 + _EPS, 1 - _EPS)),
    "fisher_squared": lambda value: np.arctanh(np.clip(np.sqrt(value), 0, 1 - _EPS)),
}
_INVERSE = {
    "identity": lambda value: value,
    "log": np.exp,
    "fisher": np.tanh,
    "fisher_squared": lambda value: np.clip(np.tanh(value), 0, 1) ** 2,
    "circular": lambda value: np.angle(np.exp(1j * value)),
}


@pytest.mark.parametrize("transformation", list(_INVERSE))
def test_bias_corrected_bounds_by_hand_for_every_transformation(transformation):
    """Through the public function, for every transformation (with a circular
    interval crossing +/-pi): the bounds are the back-transform of the
    bias-corrected center plus and minus the half-width, unclipped."""
    rng = np.random.default_rng(0)
    estimate = rng.uniform(0.05, 0.9, size=(8, 5))
    replicates = np.clip(estimate + 0.15 * rng.standard_normal((9, 8, 5)), 0.001, 0.999)
    if transformation == "circular":
        estimate = rng.uniform(-np.pi, np.pi, size=(8, 5))
        replicates = estimate + 0.2 * rng.standard_normal((9, 8, 5))
        estimate[0, 0] = 3.1
        replicates[:, 0, 0] = 3.1 + 0.3 * rng.standard_normal(9)
        transformed_estimate = estimate
        transformed = estimate + np.angle(np.exp(1j * (replicates - estimate)))
    else:
        transformed_estimate = _FORWARD[transformation](estimate)
        transformed = _FORWARD[transformation](replicates)
    n = replicates.shape[0]
    mean = transformed.mean(axis=0)
    center = n * transformed_estimate - (n - 1) * mean
    half_width = scipy.stats.t.ppf(0.975, df=n - 1) * np.sqrt(
        (n - 1) / n * ((transformed - mean) ** 2).sum(axis=0)
    )

    result = jackknife_confidence_interval(
        estimate, replicates, transformation=transformation, interval_center="bias_corrected"
    )

    assert result.interval_center == "bias_corrected"
    for bound, expected in zip(
        result.confidence_interval,
        (
            _INVERSE[transformation](center - half_width),
            _INVERSE[transformation](center + half_width),
        ),
        strict=True,
    ):
        np.testing.assert_allclose(bound, expected, rtol=1e-12, atol=1e-15)
    default = jackknife_confidence_interval(
        estimate, replicates, transformation=transformation
    )
    np.testing.assert_array_equal(result.standard_error, default.standard_error)
    np.testing.assert_array_equal(result.bias_corrected, default.bias_corrected)


@pytest.mark.parametrize("method", ["imaginary_coherence", "phase_locking_value"])
def test_a_magnitudes_bias_corrected_interval_is_never_inverted(method):
    """A bias-corrected center more than a half-width below 0 left the upper
    bound below the lower one clamped at 0; both bounds are clamped (5
    uncoupled trials of a seed with such an interval for both measures)."""
    signals = np.random.default_rng(3).standard_normal((100, 5, 2))
    _, connectivity = _connectivity(signals)
    with pytest.warns(UserWarning, match="lie wholly outside"):
        result = connectivity.jackknife(
            method,
            leave_out="trial",
            interval_center="bias_corrected",
            keep_replicates=True,
        )
    lower, upper = (bound[..., 0, 1] for bound in result.confidence_interval)
    unclamped = jackknife_confidence_interval(
        result.estimate[..., 0, 1],
        result.replicates[..., 0, 1],
        transformation="fisher",
        interval_center="bias_corrected",
    )
    assert (unclamped.confidence_interval[1] < 0).any()
    assert np.all(lower >= 0)
    assert np.all(upper >= lower)


def test_a_bias_corrected_interval_stays_in_the_measures_range():
    """For uncoupled signals the bias-corrected band Granger interval can lie
    wholly below 0 (seed 27, the low band); clipped into Granger's range
    [0, inf) it collapses to [0, 0], and nowhere does a bound leave it. The
    public function, which knows no measure, does not clip."""
    signals = np.random.default_rng(27).standard_normal((256, 10, 2))
    connectivity = Connectivity.from_transform(
        Multitaper(
            signals,
            sampling_frequency=1.0,
            n_time_samples_per_window=256,
            time_halfbandwidth_product=3,
        )
    )
    request = {
        "leave_out": "trial",
        "frequency_bands": {"low": (0.05, 0.15), "mid": (0.2, 0.3)},
        "keep_replicates": True,
    }
    with pytest.warns(UserWarning, match="lie wholly outside") as caught:
        result = connectivity.jackknife(
            "pairwise_spectral_granger_prediction",
            interval_center="bias_corrected",
            **request,
        )
    lower, upper = result.confidence_interval
    off_diagonal = ~np.eye(2, dtype=bool)
    assert np.all(lower[..., off_diagonal] >= 0)
    assert np.all(upper[..., off_diagonal] >= lower[..., off_diagonal])
    assert (lower[0, 0, 0, 1], upper[0, 0, 0, 1]) == (0.0, 0.0)
    unclipped = jackknife_confidence_interval(
        result.estimate,
        result.replicates,
        transformation=result.transformation,
        interval_center="bias_corrected",
    )
    assert unclipped.confidence_interval[1][0, 0, 0, 1] < 0
    # The warning counts the intervals that collapsed and says what to use.
    n_collapsed = int(np.count_nonzero(unclipped.confidence_interval[1] < 0))
    (collapsed,) = [w for w in caught if "lie wholly outside" in str(w.message)]
    message = str(collapsed.message)
    assert n_collapsed >= 1
    assert f"{n_collapsed} of {lower.size} bias-corrected intervals" in message
    assert "surrogate_test" in message
    assert collapsed.filename == __file__
    # The default center's interval contains the estimate: nothing collapses.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*lie wholly outside")
        connectivity.jackknife("pairwise_spectral_granger_prediction", **request)
    np.testing.assert_array_equal(
        np.clip(unclipped.confidence_interval[0], 0, np.inf)[..., off_diagonal],
        lower[..., off_diagonal],
    )


@pytest.mark.parametrize("method", ["magnitude_squared_coherence", "partial_coherence"])
def test_collapsed_intervals_of_squared_coherence_are_counted(method):
    """Their back-transform clamps the bounds at 0 itself, so an interval wholly
    below 0 arrives as [0, 0]: the count is taken here from the replicates, on
    the scale of atanh(sqrt(.))."""
    signals = np.random.default_rng(0).standard_normal((512, 8, 3))
    _, connectivity = _connectivity(signals)
    request = {"leave_out": "trial", "keep_replicates": True}
    with pytest.warns(UserWarning, match="lie wholly outside") as caught:
        result = connectivity.jackknife(method, interval_center="bias_corrected", **request)
    n = len(result.replicates)
    estimate = np.arctanh(np.sqrt(result.estimate[..., ~np.eye(3, dtype=bool)]))
    replicates = np.arctanh(np.sqrt(result.replicates[..., ~np.eye(3, dtype=bool)]))
    center = n * estimate - (n - 1) * replicates.mean(axis=0)
    standard_error = np.sqrt((n - 1) * replicates.var(axis=0))
    below = center + scipy.stats.t.ppf(0.975, n - 1) * standard_error < 0
    assert below.any()
    assert not below.all()
    (collapsed,) = [w for w in caught if "lie wholly outside" in str(w.message)]
    assert f"{below.sum()} of {result.estimate.size} bias-corrected" in str(collapsed.message)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*lie wholly outside")
        connectivity.jackknife(method, **request)


def test_an_unknown_interval_center_is_refused(time_series):
    _, connectivity = _connectivity(time_series)
    with pytest.raises(
        ValueError, match="interval_center must be 'estimate' or 'bias_corrected'"
    ):
        connectivity.jackknife("power", leave_out="observation", interval_center="median")
    with pytest.raises(ValueError, match="interval_center must be"):
        jackknife_confidence_interval(np.ones(2), np.ones((3, 2)), interval_center="median")


def test_bias_corrected_center_covers_a_biased_band_partial_coherence():
    """A band-mean partial coherence is biased upward by more than its spread,
    since averaging over the band's bins shrinks the spread but not the bias:
    the interval centered on the estimate covers the band mean of the expected
    spectrum's partial coherence far less than 95%, and the one centered on
    the bias-corrected estimate nearly 95%.

    A dense 4-signal VAR, 1500 datasets of 5 trials of 256 samples (NW = 3, 25
    observations) on the time-window axis; the pair with the weakest partial
    coherence in the band (0.027), where the bias is largest relative to the
    spread. Measured over seeds 1-5: 70.3-72.8% centered on the estimate,
    91.1-92.6% on the bias-corrected estimate.
    """
    coefficients, noise_covariance = _dense_stable_var(
        n_signals=4, n_lags=3, spectral_radius=0.95, seed=3
    )
    n_time, n_trials, n_datasets = 256, 5, 1500
    multitaper = Multitaper(
        _datasets_as_windows(
            n_time, n_trials, n_datasets, 1, coefficients, noise_covariance, 300
        ),
        sampling_frequency=1.0,
        n_time_samples_per_window=n_time,
        time_halfbandwidth_product=3,
    )
    connectivity = Connectivity.from_transform(multitaper)
    band = (0.10, 0.20)
    frequencies = connectivity.frequencies
    in_band = (frequencies >= band[0]) & (frequencies <= band[1])
    exact = Connectivity(
        _fourier_coefficients_with_cross_spectrum(
            _expected_multitaper_cross_spectrum(multitaper, coefficients, noise_covariance),
            conjugate_symmetric=True,
        )
    )
    truth = exact.partial_coherence()[0][in_band].mean(axis=0)
    source, target = 1, 3
    assert truth[source, target] == truth[np.triu_indices(4, 1)].min()

    result = connectivity.jackknife(
        "partial_coherence",
        leave_out="trial",
        frequency_bands={"band": band},
        keep_replicates=True,
    )

    coverage = {
        center: _coverage(bounds, truth[source, target])
        for center, bounds in _bounds_by_center(result, (0, source, target)).items()
    }
    estimate_coverage, estimate_limit = coverage["estimate"]
    corrected, corrected_limit = coverage["bias_corrected"]
    # 22-25 points below nominal, more than 3 of its limits (5.7-5.9 points).
    assert 0.95 - estimate_coverage > 3 * estimate_limit, coverage
    # The jackknife removes the bias only to first order, which with 5 trials
    # leaves 2.4-3.9 points of undercoverage: an allowance of 4 points below
    # nominal, none above.
    assert 0.95 - 0.04 - corrected_limit <= corrected <= 0.95 + corrected_limit, coverage


def test_trial_band_mean_coherence_under_covers_at_weak_coherence():
    """With 5 trials and a band-mean coherence of 0.073 the estimate's upward
    bias makes the trial interval cover only about 87%; centering it on the
    bias-corrected estimate brings it to about 92%, and a moderate band of the
    same call covers about 94% either way.

    3000 datasets of 5 trials of 256 samples (NW = 3) on the time-window axis.
    Measured over seeds 11 and 1-4: weak band 86.6-88.0% (estimate) and
    91.6-93.1% (bias-corrected), moderate band 93.3-94.7% and 93.8-95.4%.
    """
    multitaper = Multitaper(
        _datasets_as_windows(256, 5, n_datasets=3000, random_state=11),
        sampling_frequency=1.0,
        n_time_samples_per_window=256,
        time_halfbandwidth_product=3,
    )
    connectivity = Connectivity.from_transform(multitaper)
    frequencies = connectivity.frequencies
    true_coherence = _magnitude_squared_coherence(
        _expected_multitaper_cross_spectrum(
            multitaper, _VAR_COEFFICIENTS, _VAR_NOISE_COVARIANCE
        )[: frequencies.size]
    )
    bands = {"weak": (0.30, 0.40), "moderate": (0.15, 0.25)}
    result = connectivity.jackknife(
        "magnitude_squared_coherence",
        leave_out="trial",
        frequency_bands=bands,
        keep_replicates=True,
    )
    coverage = {}
    for index, (name, (low, high)) in enumerate(bands.items()):
        target = true_coherence[(frequencies >= low) & (frequencies <= high)].mean()
        for center, bounds in _bounds_by_center(result, (index, 0, 1)).items():
            coverage[name, center] = _coverage(bounds, target)
    weak, weak_limit = coverage["weak", "estimate"]
    # Measured 7.0-8.4 points below nominal over seeds 11 and 1-4, 4.0-5.4
    # beyond its limit: a margin of 3 points beyond the limit.
    assert 0.95 - weak > weak_limit + 0.03, coverage
    for key, allowance in (
        (("weak", "bias_corrected"), 0.015),
        (("moderate", "estimate"), 0.01),
        (("moderate", "bias_corrected"), 0.01),
    ):
        value, limit = coverage[key]
        assert abs(value - 0.95) <= limit + allowance, (key, coverage)


# --- Figures the Notes cite --------------------------------------------------


def _white_pair(rng, shape, coherence):
    """Complex-Gaussian coefficients ``(*shape, 2)`` of unit power, independent
    over ``shape``, of the given magnitude-squared coherence."""
    first, independent = rng.standard_normal((2, *shape, 2)) @ [1, 1j] / np.sqrt(2)
    second = np.sqrt(coherence) * first + np.sqrt(1 - coherence) * independent
    return np.stack([first, second], axis=-1)


def test_band_mean_coherence_covers_less_the_more_bins_unless_bias_corrected():
    """Averaging a band shrinks the spread of a coherence estimate but not its
    bias, so at a magnitude-squared coherence of 0.07 and 5 trials of 5 tapers
    the default 95% interval of a band mean misses more often the more
    independent bins the band has, and the bias-corrected one does not. 2000
    datasets on the time axis."""
    n_bins, coherence = 60, 0.07
    connectivity = Connectivity(
        _white_pair(np.random.default_rng(18), (2000, 5, 5, n_bins), coherence),
        frequencies=np.arange(1.0, n_bins + 1),
        is_one_sided=True,
    )
    result = connectivity.jackknife(
        "magnitude_squared_coherence",
        leave_out="trial",
        frequency_bands={"few": (1, 6), "many": (1, n_bins)},
        keep_replicates=True,
    )
    coverage = {
        (name, center): _coverage(bounds, coherence)
        for band, name in enumerate(result.frequency_bands)
        for center, bounds in _bounds_by_center(result, (band, 0, 1)).items()
    }
    few, few_limit = coverage["few", "estimate"]
    many, many_limit = coverage["many", "estimate"]
    assert few - many > 3 * (few_limit + many_limit), coverage
    assert many < 0.6, coverage
    # The jackknife removes most of the bias, not all of it.
    allowance = 0.03
    for name in ("few", "many"):
        corrected, limit = coverage[name, "bias_corrected"]
        assert abs(corrected - 0.95) <= limit + allowance, coverage


def test_power_intervals_are_too_narrow_when_trials_differ_strongly_in_amplitude():
    """With trial amplitudes drawn from a lognormal distribution (a standard
    deviation of 1 in the log amplitude), 95% intervals for band power leaving
    out trials cover 73-82%, no better with 20 trials than with 5 or with the
    bias-corrected center, and nearly every miss lies below the value."""
    rng = np.random.default_rng(19)
    for n_trials in (5, 20):
        shape = (2000, n_trials, 5, 8)
        # The mean square of these amplitudes, and so the expected power, is 1.
        amplitude = np.exp(rng.normal(-1.0, 1.0, (2000, n_trials, 1, 1, 1)))
        connectivity = Connectivity(
            amplitude * _white_pair(rng, shape, 0.0),
            frequencies=np.arange(1.0, 9.0),
            is_one_sided=True,
        )
        result = connectivity.jackknife(
            "power",
            leave_out="trial",
            frequency_bands={"band": (1, 8)},
            keep_replicates=True,
        )
        for center, (lower, upper) in _bounds_by_center(result, (0, 0)).items():
            coverage, limit = _coverage((lower, upper), 1.0)
            assert 0.7 - limit <= coverage <= 0.82 + limit, (n_trials, center, coverage)
            assert np.mean(upper < 1.0) > 10 * np.mean(lower > 1.0)


@pytest.mark.parametrize("time_halfbandwidth_product", [3, 4])
def test_different_tapers_are_correlated_a_few_bins_apart(time_halfbandwidth_product):
    """For white noise the correlation of tapers j and k's coefficients at
    frequencies d bins apart is |sum_t h_j(t) h_k(t) exp(-2 pi i d t / N)| for
    unit-energy tapers: 0 at d = 0 (orthogonal tapers) but, for d of 1 to 3
    bins, up to 0.4-0.6 over pairs of different tapers (median 0.2-0.4), as
    the jackknife Notes say (measured: 0.42-0.59, median 0.25-0.39)."""
    multitaper = Multitaper(
        np.zeros((256, 1, 1)),
        sampling_frequency=1.0,
        time_halfbandwidth_product=time_halfbandwidth_product,
    )
    tapers = to_host(multitaper.tapers).T  # (n_tapers, n_time)
    tapers = tapers / np.linalg.norm(tapers, axis=1, keepdims=True)
    different = ~np.eye(len(tapers), dtype=bool)
    time = np.arange(tapers.shape[1])
    np.testing.assert_allclose(
        (tapers @ tapers.T)[different], 0, atol=1e-10
    )  # uncorrelated at one frequency
    for offset in (1, 2, 3):
        shifted = tapers * np.exp(-2j * np.pi * offset * time / tapers.shape[1])
        correlation = np.abs(shifted @ tapers.T)[different]
        assert 0.4 <= correlation.max() <= 0.6, (offset, correlation.max())
        assert 0.2 <= np.median(correlation) <= 0.4, (offset, np.median(correlation))


@pytest.mark.parametrize(
    ("frequency_range", "lag"),
    [((0.08, 0.13), 2), ((0.01, 0.1), 10)],
    ids=["narrow", "wide"],
)
def test_phase_slope_index_intervals_cover_leaving_out_trials(frequency_range, lag):
    """``phase_slope_index`` combines the bins of its ``frequency_range``
    inside its own fit. Leaving out trials, its 95% interval covers the value
    of the expected spectrum in about 95% of 1000 datasets of 5 trials of 256
    samples (NW = 3), over a narrow range and a wide one, for white signals of
    magnitude-squared coherence 0.25 one of which lags the other."""
    n_time, n_trials, n_datasets = 256, 5, 1000
    signals = simulate_lagged_broadband(
        (0, lag), (0, np.sqrt(3)), n_time, n_datasets * n_trials, random_state=20261224
    )
    connectivity = Connectivity.from_transform(
        Multitaper(
            _segments_as_windows(signals, n_trials),
            sampling_frequency=1.0,
            n_time_samples_per_window=n_time,
            time_halfbandwidth_product=3,
        )
    )
    result = connectivity.jackknife(
        "phase_slope_index", leave_out="trial", frequency_range=frequency_range
    )
    # The bias of the index is far below its spread, so the mean estimate
    # stands for its expected value.
    target = result.estimate[:, 0, 1].mean()
    assert target > 0
    coverage, limit = _coverage(
        (bound[:, 0, 1] for bound in result.confidence_interval), target
    )
    # Slightly conservative: measured 94-98% over eleven designs.
    assert -limit <= coverage - 0.95 <= limit + 0.02, coverage


def test_phase_slope_index_refuses_leaving_out_tapers_when_trials_can_be(
    time_series, monkeypatch
):
    """Tapers of one window are correlated across the frequencies the index
    combines, so its interval can be too narrow (82-86% coverage of wide
    ranges in simulation): with 3 or more trials, leaving out one taper at a
    time is refused before anything is computed. It is allowed where there is
    no trial to leave out instead, and for Welch segments."""
    kwargs = {"leave_out": "observation", "frequency_range": (4, 30)}
    for few_trials in (
        _connectivity(time_series[:, :2])[1],
        _connectivity(time_series, expectation_type="tapers")[1],
    ):
        assert few_trials.jackknife("phase_slope_index", **kwargs).leave_out_unit == "taper"
    welch = Connectivity.from_transform(
        Welch(time_series, sampling_frequency=_SAMPLING_FREQUENCY, segment_duration=0.5)
    )
    assert welch.jackknife("phase_slope_index", **kwargs).leave_out_unit == "segment"

    _, connectivity = _connectivity(time_series)
    _refuse_computing(monkeypatch, "phase_slope_index")
    with pytest.raises(
        ValueError,
        match=r"jackknife\('phase_slope_index'\) cannot leave out one taper.*"
        r"Pass leave_out='trial'.*these data have 5",
    ):
        connectivity.jackknife("phase_slope_index", **kwargs)

    # Correlated observations: do not advise a transform refused just above.
    correlated = Connectivity(
        connectivity.fourier_coefficients, observations_are_independent=False
    )
    with pytest.raises(ValueError, match="pass leave_out='trial'") as refusal:
        correlated.jackknife("phase_slope_index", **kwargs)
    assert "Multitaper" not in str(refusal.value)

    # group_delay reduces frequency too, but leaving out trials is no remedy.
    with pytest.raises(TypeError, match="tuple-valued measure 'group_delay'"):
        connectivity.jackknife("group_delay", **kwargs)


# --- The band estimate is the labeled band value -----------------------------

_TRANSFORM_BANDS = {"theta": (4, 8), "alpha": (8.3, 12.7), "beta": (13, 30), "top": (80, 100)}


def _transforms(x):
    return {
        "multitaper": Multitaper(
            x,
            sampling_frequency=200,
            n_time_samples_per_window=100,
            time_halfbandwidth_product=2,
        ),
        "multitaper_odd": Multitaper(
            x,
            sampling_frequency=200,
            n_time_samples_per_window=99,
            time_halfbandwidth_product=2,
        ),
        "welch": Welch(x, sampling_frequency=200, segment_duration=0.25, segment_overlap=0.0),
        "stft": ShortTimeFourierTransform(x, sampling_frequency=200, time_window_duration=0.5),
        "morlet": MorletWavelet(
            x[:200], sampling_frequency=200, frequencies=np.arange(6, 99, 2.0)
        ),
    }


@pytest.mark.parametrize("name", ["multitaper", "multitaper_odd", "welch", "stft", "morlet"])
@pytest.mark.parametrize(
    ("method", "reduction", "kwargs"),
    [
        ("power", "integral", {"one_sided": True}),
        ("magnitude_squared_coherence", "mean", {}),
        ("coherence_phase", "mean", {}),
        ("delay", "mean", {"frequency_range": (5, 40)}),
    ],
)
def test_band_estimate_is_the_labeled_band_value_for_every_transform(
    time_series, name, method, reduction, kwargs
):
    """``jackknife(frequency_bands=...).estimate`` is what
    ``connectivity_to_xarray(transform, frequency_bands=...)`` returns, for
    each transform: two-sided even and odd FFT lengths, Welch, STFT, and the
    one-sided Morlet."""
    transform = quietly(lambda: _transforms(time_series)[name])
    bands = _TRANSFORM_BANDS if method != "delay" else {"a": (5, 12), "b": (12.5, 40)}
    leave_out = "observation" if name == "welch" else "trial"
    # The whole-circle warnings of phase intervals.
    result = quietly(
        Connectivity.from_transform(transform).jackknife,
        method,
        leave_out=leave_out,
        frequency_bands=bands,
        frequency_reduction=reduction,
        **kwargs,
    )
    wrapper_kwargs = (
        {"connectivity_kwargs": {"one_sided": kwargs["one_sided"]}}
        if "one_sided" in kwargs
        else kwargs
    )
    labeled = quietly(
        connectivity_to_xarray,
        transform,
        method,
        frequency_bands=bands,
        frequency_reduction=reduction,
        **wrapper_kwargs,
    )
    np.testing.assert_array_equal(result.estimate, labeled.values)


# --- Replicates, the units they leave out, and which of them count ---------


def test_replicates_give_a_statistic_across_windows_with_different_trials():
    """A different trial has zero weight in each of two windows. The difference
    between the windows changes when either is left out, so its interval is
    the jackknife over all five trials, as from the data with each trial
    deleted; a replicate is not NaN where its window lacks the trial."""
    rng = np.random.default_rng(1)
    shape = (2, 5, 1, 16, 1)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weights = np.ones(shape)
    weights[0, 0] = 0.0  # trial 0 is not in window 0
    weights[1, 1] = 0.0  # trial 1 is not in window 1

    def difference(power):
        return power[0] - power[1]

    connectivity = Connectivity(coefficients, observation_weights=weights)
    result = quietly(
        connectivity.jackknife,
        "power",
        leave_out="trial",
        keep_replicates=True,
        one_sided=True,
    )
    np.testing.assert_array_equal(
        result.replicate_is_valid[:, :, 0, 0],
        [[False, True], [True, False], [True, True], [True, True], [True, True]],
    )
    assert np.isfinite(result.replicates).all()

    from_replicates = jackknife_confidence_interval(
        difference(result.estimate), np.stack([difference(r) for r in result.replicates])
    )

    deleted = np.stack(
        [
            difference(
                quietly(
                    Connectivity(
                        np.delete(coefficients, trial, axis=1),
                        observation_weights=np.delete(weights, trial, axis=1),
                    ).power,
                    one_sided=True,
                )
            )
            for trial in range(5)
        ]
    )
    standard_error = np.sqrt(4 / 5 * np.sum((deleted - deleted.mean(axis=0)) ** 2, axis=0))
    assert from_replicates.n_replicates == 5
    np.testing.assert_allclose(from_replicates.standard_error, standard_error, rtol=1e-10)
    # Three of the five replicates, as NaN in the others left, are not enough.
    three = np.sqrt(2 / 3 * np.sum((deleted[2:] - deleted[2:].mean(axis=0)) ** 2, axis=0))
    assert not np.isclose(three, standard_error, rtol=0.05).any()


def test_a_statistic_of_two_windows_counts_the_trials_either_window_has():
    """Three trials are in a third window only. Neither of the two windows a
    difference is taken between has them, so leaving one out does not change
    the difference: the replicates that count are those of the trials either
    window has, the elementwise OR of the windows' masks, and the interval is
    that of the data without the three trials. Counting every replicate
    instead gives eight where five trials contribute, and a narrower
    interval."""
    rng = np.random.default_rng(2)
    shape = (3, 8, 1, 16, 1)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weights = np.ones(shape)
    weights[:2, 5:] = 0.0  # trials 5, 6 and 7 are in window 2 only
    weights[0, 0] = 0.0  # trial 0 is not in window 0

    def difference(power):
        return power[0] - power[1]

    def jackknife(trials):
        return quietly(
            Connectivity(
                coefficients[:, trials], observation_weights=weights[:, trials]
            ).jackknife,
            "power",
            leave_out="trial",
            keep_replicates=True,
            one_sided=True,
        )

    result = jackknife(slice(None))
    either_window = result.replicate_is_valid[:, 0] | result.replicate_is_valid[:, 1]
    np.testing.assert_array_equal(either_window[:, 0, 0], [True] * 5 + [False] * 3)
    replicates = np.stack([difference(r) for r in result.replicates])
    of_either = jackknife_confidence_interval(
        difference(result.estimate), replicates, replicate_is_valid=either_window
    )

    contributing = jackknife(slice(5))
    expected = jackknife_confidence_interval(
        difference(contributing.estimate),
        np.stack([difference(r) for r in contributing.replicates]),
    )
    np.testing.assert_array_equal(of_either.n_replicates, 5)
    _assert_same_interval(of_either, expected, rtol=1e-10)

    of_all = jackknife_confidence_interval(difference(result.estimate), replicates)
    assert of_all.n_replicates == 8
    width, expected_width = (
        r.confidence_interval[1] - r.confidence_interval[0] for r in (of_all, expected)
    )
    assert (width < expected_width).all()


def test_a_replicate_that_does_not_count_is_not_warned_about():
    """The log scale warns about non-positive values that reach the interval;
    one in a replicate that does not count does not reach it."""
    estimate = np.array([1.0])
    replicates = np.array([[1.1], [0.9], [1.2], [-5.0]])
    replicate_is_valid = np.array([[True], [True], [True], [False]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = jackknife_confidence_interval(
            estimate, replicates, transformation="log", replicate_is_valid=replicate_is_valid
        )
        expected = jackknife_confidence_interval(
            estimate, replicates[:3], transformation="log"
        )
    np.testing.assert_array_equal(result.standard_error, expected.standard_error)
    with pytest.warns(UserWarning, match="1 non-positive value"):
        jackknife_confidence_interval(estimate, replicates, transformation="log")


@pytest.mark.parametrize(
    ("replicate_is_valid", "error", "message"),
    [
        (np.ones((5, 3)), TypeError, "must be a boolean array, got dtype float64"),
        (np.ones((4, 3), dtype=bool), ValueError, r"got shape \(4, 3\)"),
        (np.ones((2, 5, 3), dtype=bool), ValueError, r"got shape \(2, 5, 3\)"),
    ],
)
def test_replicate_is_valid_is_checked(replicate_is_valid, error, message):
    with pytest.raises(error, match=message):
        jackknife_confidence_interval(
            np.ones(3), np.ones((5, 3)), replicate_is_valid=replicate_is_valid
        )


def test_replicate_is_valid_broadcasts_against_the_replicates():
    """One mark per replicate and bin, as the jackknife's own mask has."""
    rng = np.random.default_rng(5)
    replicates = rng.uniform(0.2, 0.8, (6, 2, 3))
    estimate = replicates.mean(axis=0)
    replicate_is_valid = np.ones((6, 2, 1), dtype=bool)
    replicate_is_valid[0, 1] = False
    result = jackknife_confidence_interval(
        estimate, replicates, replicate_is_valid=replicate_is_valid
    )
    np.testing.assert_array_equal(result.n_replicates, [[6], [5]])
    np.testing.assert_array_equal(
        result.standard_error[1],
        jackknife_confidence_interval(estimate[1], replicates[1:, 1]).standard_error,
    )


@pytest.mark.parametrize("shape", [(5,), (1, 5), (5, 5, 1)], ids=str)
def test_a_mask_without_every_axis_of_the_replicates_is_refused(shape):
    """With as many elements as replicates, a mask of one entry per replicate
    broadcasts as one entry per element: it marked an element as having no
    replicate, instead of the replicate as not counting."""
    replicates = np.random.default_rng(11).standard_normal((5, 5))
    counts = np.array([True, True, True, True, False])
    estimate = replicates.mean(axis=0)
    with pytest.raises(ValueError, match=r"one entry per replicate, .* shape \(5, 1\)"):
        jackknife_confidence_interval(
            estimate, replicates, replicate_is_valid=np.resize(counts, shape)
        )
    # As the message says to pass it.
    result = jackknife_confidence_interval(
        estimate, replicates, replicate_is_valid=counts[:, np.newaxis]
    )
    np.testing.assert_array_equal(result.n_replicates, [4])
    np.testing.assert_allclose(
        result.standard_error,
        jackknife_confidence_interval(estimate, replicates[:4]).standard_error,
        rtol=1e-12,
    )


def test_the_too_few_warning_counts_elements_not_entries_of_the_mask():
    """A mask of one entry per replicate stands for every element."""
    replicates = np.random.default_rng(12).standard_normal((6, 4, 3))
    counted = np.array([True, True, False, False, False, False])[:, None, None]
    with pytest.warns(UserWarning, match="12 of 12 elements have fewer than 3 replicates"):
        result = jackknife_confidence_interval(
            replicates.mean(axis=0), replicates, replicate_is_valid=counted
        )
    assert np.isnan(result.confidence_interval).all()


def test_the_result_records_the_unit_each_replicate_left_out(time_series):
    """``leave_out`` is the keyword; ``leave_out_unit`` says whether a
    replicate left out a whole trial, a taper, or a segment in time."""
    multitaper, tapers = _connectivity(time_series)
    assert multitaper.n_tapers > 1
    units = {
        "tapers": tapers.jackknife("power", leave_out="observation", one_sided=True),
        "trials": tapers.jackknife("power", leave_out="trial", one_sided=True),
        "one taper per trial": _connectivity(time_series, n_tapers=1)[1].jackknife(
            "power", leave_out="observation", one_sided=True
        ),
        "trials expectation": _connectivity(time_series, expectation_type="trials")[
            1
        ].jackknife("power", leave_out="observation", one_sided=True),
        "taper expectation": _connectivity(time_series, expectation_type="tapers")[
            1
        ].jackknife("power", leave_out="observation", one_sided=True),
        "segments": Connectivity.from_transform(
            Welch(time_series, sampling_frequency=_SAMPLING_FREQUENCY, segment_duration=0.5)
        ).jackknife("power", leave_out="observation", one_sided=True),
    }
    assert {
        name: (result.leave_out, result.leave_out_unit) for name, result in units.items()
    } == {
        "tapers": ("observation", "taper"),
        "trials": ("trial", "trial"),
        "one taper per trial": ("observation", "trial"),
        "trials expectation": ("observation", "trial"),
        "taper expectation": ("observation", "taper"),
        "segments": ("observation", "segment"),
    }


# --- Measures of a subclass --------------------------------------------------


class _WithOwnMeasures(Connectivity):
    """A subclass with measures the registry does not know."""

    def phase_of_my_own(self):
        return self.coherence_phase()

    def mean_coherence_over_frequency(self):
        return self.magnitude_squared_coherence().mean(axis=1)


@pytest.fixture(scope="module")
def anti_phase_connectivity():
    """Two signals in anti-phase: their coherence phase is near +/-pi, where an
    arithmetic mean of phases is near 0."""
    rng = np.random.default_rng(6)
    signals = rng.standard_normal((400, 6, 2))
    signals[..., 1] = -signals[..., 0] + 0.3 * rng.standard_normal((400, 6))
    return _WithOwnMeasures.from_transform(
        Multitaper(
            signals, sampling_frequency=_SAMPLING_FREQUENCY, time_halfbandwidth_product=2
        )
    )


def test_a_circular_transformation_makes_the_band_mean_circular(anti_phase_connectivity):
    """``transformation="circular"`` says the values are angles, so the band
    mean of a phase the registry does not know is circular, as
    ``coherence_phase``'s is; without it the mean is arithmetic."""
    bands = {"wide": (10, 60)}
    kwargs = {"leave_out": "trial", "frequency_bands": bands}
    known = anti_phase_connectivity.jackknife("coherence_phase", **kwargs)
    own = anti_phase_connectivity.jackknife(
        "phase_of_my_own", transformation="circular", **kwargs
    )
    phases = anti_phase_connectivity.coherence_phase()[0, :, 0, 1]
    in_band = (anti_phase_connectivity.frequencies >= 10) & (
        anti_phase_connectivity.frequencies <= 60
    )
    # The phases straddle +/-pi, so their arithmetic mean is far from pi.
    assert (phases[in_band] > 3).any()
    assert (phases[in_band] < -3).any()
    assert abs(known.estimate[0, 0, 0, 1]) > 3
    for name in ("estimate", "standard_error"):
        np.testing.assert_array_equal(getattr(own, name), getattr(known, name))
    # No range is known for it, so its bias-corrected bounds are not clipped.
    corrected = quietly(
        anti_phase_connectivity.jackknife,
        "phase_of_my_own",
        interval_center="bias_corrected",
        **kwargs,
    )
    lower, upper = (bound[0, 0, 0, 1] for bound in corrected.confidence_interval)
    np.testing.assert_allclose((lower + upper) / 2, corrected.bias_corrected[0, 0, 0, 1])
    arithmetic = quietly(anti_phase_connectivity.jackknife, "phase_of_my_own", **kwargs)
    np.testing.assert_allclose(
        arithmetic.estimate[0, 0, 0, 1], phases[in_band].mean(), rtol=1e-12
    )
    assert abs(arithmetic.estimate[0, 0, 0, 1]) < 2


def test_a_measure_without_a_frequency_axis_is_refused_for_bands(anti_phase_connectivity):
    """A subclass's measure with fewer axes than the frequency axis's position
    gets the refusal that names its shape."""
    with pytest.raises(
        ValueError,
        match=r"cannot reduce 'mean_coherence_over_frequency' to frequency_bands: its "
        r"result, of shape \(1, 2, 2\), has no axis of its 201 frequencies at position 1",
    ):
        anti_phase_connectivity.jackknife(
            "mean_coherence_over_frequency", leave_out="trial", frequency_bands=_BANDS
        )
    scalar = type(
        "_Scalar",
        (Connectivity,),
        {"one_number_per_window": lambda self: self.power(one_sided=True).mean(axis=(1, 2))},
    )
    rng = np.random.default_rng(7)
    shape = (1, 5, 1, 16, 2)
    with pytest.raises(ValueError, match=r"of shape \(1,\), has no axis of its 9 frequencies"):
        scalar(rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).jackknife(
            "one_number_per_window",
            leave_out="observation",
            frequency_bands={"low": (0.05, 0.2)},
        )


# --- delay, one-sided coefficients, reassigned coefficients ------------------


def test_bands_of_delay_with_frequency_resolution_are_refused(monkeypatch):
    """With ``frequency_resolution`` delay leaves the bins between the ones it
    keeps NaN, so every band of more than one bin would be NaN: the jackknife refuses, before delay
    is computed. The wrappers do not refuse: they return those bands with
    the request's other measures, which are as they would be alone."""
    signals = simulate_lagged_broadband((0, 3), (0, 0), 500, 6, random_state=0)
    bands = {"low": (10, 20), "high": (30, 40)}
    connectivity = Connectivity.from_transform(Multitaper(signals, sampling_frequency=500))
    # What is refused: every band of the thinned delay is NaN.
    thinned = xr.DataArray(
        connectivity.delay(frequency_range=(5, 50), frequency_resolution=4),
        dims=("time", "frequency", "candidate", "source", "target"),
        coords={
            "frequency": connectivity.frequencies[
                (connectivity.frequencies >= 5) & (connectivity.frequencies <= 50)
            ]
        },
        attrs={"measure": "delay"},
    )
    assert np.isfinite(thinned).any()
    assert np.isnan(frequency_band_reduce(thinned, bands)).all()

    request = {
        "sampling_frequency": 500,
        "frequency_range": (5, 50),
        "connectivity_kwargs": {"frequency_resolution": 4},
    }
    labeled = multitaper_connectivity(
        signals, method=["delay", "phase_slope_index"], frequency_bands=bands, **request
    )
    assert np.isnan(labeled["delay"]).all()
    # Bands leave phase_slope_index as computed over the range.
    phase_slope = multitaper_connectivity(signals, method="phase_slope_index", **request)
    assert np.isfinite(phase_slope).any()
    np.testing.assert_array_equal(labeled["phase_slope_index"].values, phase_slope.values)

    _refuse_computing(monkeypatch, "delay")
    with pytest.raises(
        ValueError,
        match="frequency_bands cannot reduce delay computed with frequency_resolution=4",
    ) as error:
        connectivity.jackknife(
            "delay",
            leave_out="trial",
            frequency_bands=bands,
            frequency_range=(5, 50),
            frequency_resolution=4,
        )
    assert "Omit frequency_resolution" in str(error.value)


@pytest.mark.parametrize("frequency_resolution", [1.0, 0.25])
def test_bands_of_delay_are_reduced_when_its_resolution_keeps_every_bin(
    frequency_resolution,
):
    """A ``frequency_resolution`` no wider than the bin spacing (1 Hz here)
    keeps every bin, so delay is what it is without it and its bands are
    reduced; only a wider one, which leaves bins NaN, is refused."""
    signals = simulate_lagged_broadband((0, 3), (0, 0), 500, 6, random_state=0)
    connectivity = Connectivity.from_transform(Multitaper(signals, sampling_frequency=500))
    assert connectivity.frequencies[1] - connectivity.frequencies[0] == 1.0
    request = {
        "leave_out": "trial",
        "frequency_bands": {"low": (10, 20), "high": (30, 40)},
        "frequency_range": (5, 50),
    }
    np.testing.assert_array_equal(
        connectivity.delay(frequency_range=(5, 50), frequency_resolution=frequency_resolution),
        connectivity.delay(frequency_range=(5, 50)),
    )
    expected = quietly(connectivity.jackknife, "delay", **request)
    result = quietly(
        connectivity.jackknife, "delay", frequency_resolution=frequency_resolution, **request
    )
    assert np.isfinite(result.estimate).any()
    _assert_same_interval(result, expected)
    with pytest.raises(ValueError, match=r"frequency_resolution=1\.5 on bins 1\.0 apart"):
        connectivity.jackknife("delay", frequency_resolution=1.5, **request)


def _real_signal_coefficients(n_samples, sampling_frequency=None, signals=None):
    """Two-sided FFT coefficients of real noise and the same as one-sided
    coefficients scaled to the same power, with their grids at 1 Hz spacing
    unless a ``sampling_frequency`` is given."""
    if sampling_frequency is None:
        sampling_frequency = n_samples
    if signals is None:
        signals = np.random.default_rng(8).standard_normal((6, n_samples))
    two_sided = np.fft.fft(signals, axis=-1)
    one_sided = np.fft.rfft(signals, axis=-1)
    # Doubled in power, but for 0 Hz and (an even length's) Nyquist bin.
    last_interior = one_sided.shape[-1] - (1 if n_samples % 2 == 0 else 0)
    one_sided[:, 1:last_interior] *= np.sqrt(2)

    def shaped(coefficients):
        return coefficients[np.newaxis, :, np.newaxis, :, np.newaxis]

    return (
        Connectivity(
            shaped(two_sided), frequencies=np.fft.fftfreq(n_samples, 1 / sampling_frequency)
        ),
        Connectivity(
            shaped(one_sided),
            frequencies=np.fft.rfftfreq(n_samples, 1 / sampling_frequency),
            is_one_sided=True,
        ),
    )


def test_a_band_ending_on_the_last_cell_s_edge_to_rounding_is_integrated():
    """The last cell starts at the midpoint of the last two bins. The same edge
    written as the last bin less half a spacing can round one unit in the last
    place above it (6 samples at 250 Hz); that band takes none of the cell
    and is integrated, not refused."""
    two_sided, one_sided = _real_signal_coefficients(6, sampling_frequency=250)
    grid = one_sided.frequencies
    edge = float(grid[-1]) - 250 / 6 / 2
    assert edge > float(grid[-2] + grid[-1]) / 2
    kwargs = {
        "leave_out": "trial",
        "frequency_bands": {"below": (float(grid[1]), edge)},
        "frequency_reduction": "integral",
        "one_sided": True,
    }
    np.testing.assert_allclose(
        one_sided.jackknife("power", **kwargs).estimate,
        two_sided.jackknife("power", **kwargs).estimate,
        rtol=1e-12,
    )


@pytest.mark.parametrize("n_samples", [9, 10], ids=["odd", "even"])
def test_band_power_of_one_sided_coefficients_is_that_of_the_two_sided(n_samples):
    """The same data as two-sided and as one-sided coefficients have the same
    band power in bands that end at or below the lower edge of the last bin's
    cell, for an odd length (the last bin is 4 Hz, Nyquist 4.5 Hz) and for an
    even one (the last bin is Nyquist)."""
    two_sided, one_sided = _real_signal_coefficients(n_samples)
    np.testing.assert_allclose(
        one_sided.power(one_sided=True), two_sided.power(one_sided=True), rtol=1e-12
    )
    edge = float(two_sided.frequencies[-1]) - 0.5
    kwargs = {
        "leave_out": "trial",
        "frequency_bands": {"low": (0, 2), "up to the last cell": (1.25, edge)},
        "frequency_reduction": "integral",
        "one_sided": True,
    }
    from_two_sided = two_sided.jackknife("power", **kwargs)
    from_one_sided = one_sided.jackknife("power", **kwargs)
    assert np.all(from_two_sided.estimate > 0)
    _assert_same_interval(from_one_sided, from_two_sided, rtol=1e-10)


def _impulse_coefficients(n_samples):
    """:func:`_real_signal_coefficients` of impulses at the first sample, whose
    coefficients are real at every frequency."""
    signals = np.zeros((5, n_samples))
    signals[:, 0] = np.arange(1.0, 6.0)
    two_sided, one_sided = _real_signal_coefficients(n_samples, signals=signals)
    assert not to_host(one_sided.fourier_coefficients).imag.any()
    return two_sided, one_sided


@pytest.mark.parametrize("n_samples", [9, 10], ids=["odd", "even"])
@pytest.mark.parametrize(
    "coefficients",
    [_real_signal_coefficients, _impulse_coefficients],
    ids=["noise", "impulses"],
)
@pytest.mark.parametrize(
    "band",
    [(-0.5, 0.0), (-0.25, 0.0), (-0.5, 0.49), (0.0, 9.0), (-1.0, -0.49)],
    ids=["half", "part", "nearly whole", "above", "edge"],
)
def test_band_power_in_part_of_the_last_cell_of_one_sided_coefficients_is_refused(
    monkeypatch, n_samples, coefficients, band
):
    """One-sided coefficients do not record their FFT length, and only an even
    length has a Nyquist bin, whose cell the integral folds: a band that
    takes part of the last bin's cell, and not all of it, holds a different
    power for an even length and for an odd one. Nothing in the coefficients
    says which. (The last bin of a real signal is real at Nyquist, but that of
    nine-sample impulses is real too, at 4 Hz below a Nyquist of 4.5 Hz.) The
    band is refused, before power is computed; two-sided coefficients give
    their length, and their band holds half the last bin's cell for an odd
    length and the whole folded cell for an even one."""
    two_sided, one_sided = coefficients(n_samples)
    last = float(two_sided.frequencies[-1])
    kwargs = {
        "leave_out": "trial",
        "frequency_bands": {"low": (0, 2), "top": (last + band[0], last + band[1])},
        "frequency_reduction": "integral",
        "one_sided": True,
    }
    if band == (-0.5, 0.0):
        density = two_sided.power(one_sided=True)[0, -1, 0]
        np.testing.assert_allclose(
            two_sided.jackknife("power", **kwargs).estimate[0, 1, 0],
            density * (0.5 if n_samples % 2 else 1.0),
            rtol=1e-12,
        )
    _refuse_computing(monkeypatch, "power")
    with pytest.raises(
        ValueError,
        match=rf"band 'top': .*from {last - 0.5!r} to {last + 0.5!r}.*one-sided coefficients record no Nyquist.*two-sided",
    ):
        one_sided.jackknife("power", **kwargs)


@pytest.mark.parametrize("n_samples", [9, 10], ids=["odd", "even"])
def test_band_power_holding_the_whole_last_cell_needs_no_fft_length(n_samples):
    """An even length's folded half cell and an odd length's whole one hold the
    same power, so a band that takes all of the cell is integrated to what the
    two-sided coefficients give, however far above the grid it ends."""
    two_sided, one_sided = _real_signal_coefficients(n_samples)
    last = float(two_sided.frequencies[-1])
    kwargs = {
        "leave_out": "trial",
        "frequency_bands": {
            "cell": (last - 0.5, last + 0.5),
            "top": (2, 1000),
            "all": (0, np.float32(1e9)),
        },
        "frequency_reduction": "integral",
        "one_sided": True,
    }
    _assert_same_interval(
        one_sided.jackknife("power", **kwargs),
        two_sided.jackknife("power", **kwargs),
        rtol=1e-10,
    )


def _one_sided_band_power(connectivity, band):
    return connectivity.jackknife(
        "power",
        one_sided=True,
        leave_out="trial",
        frequency_bands={"top": band},
        frequency_reduction="integral",
    ).estimate[:, 0]


def test_bands_reach_the_last_of_log_spaced_one_sided_frequencies():
    """No FFT has such bins, so none is a Nyquist bin: each holds its cell up
    to the band's bounds, the last one half a cell."""
    rng = np.random.default_rng(6)
    frequencies = np.geomspace(2, 100, 20)
    connectivity = Connectivity(
        rng.standard_normal((1, 6, 3, 20, 2, 2)) @ [1, 1j],
        frequencies=frequencies,
        is_one_sided=True,
    )
    edges = np.concatenate((frequencies[:1], (frequencies[1:] + frequencies[:-1]) / 2, [100]))
    widths = np.diff(np.clip(edges, 30, 100))
    np.testing.assert_allclose(
        _one_sided_band_power(connectivity, (30, 100)),
        np.einsum("f,tfs->ts", widths, connectivity.power(one_sided=True)),
        rtol=1e-12,
    )


def _keeping_bins(one_sided, kept):
    """A Connectivity of ``one_sided``'s bins where ``kept`` is True."""
    return Connectivity(
        to_host(one_sided.fourier_coefficients)[..., kept, :],
        frequencies=to_host(one_sided.frequencies)[kept],
        is_one_sided=True,
    )


def test_an_fft_with_bins_removed_still_has_an_unknown_last_cell():
    """Bins removed around line noise leave an uneven grid whose last bin can
    still be the Nyquist bin."""
    _, one_sided = _real_signal_coefficients(40)
    connectivity = _keeping_bins(
        one_sided, ~np.isin(to_host(one_sided.frequencies), [6.0, 13.0])
    )
    with pytest.raises(ValueError, match="band 'top'"):
        _one_sided_band_power(connectivity, (18, 20))
    np.testing.assert_allclose(
        _one_sided_band_power(connectivity, (15, 19)),
        _one_sided_band_power(one_sided, (15, 19)),
        rtol=1e-12,
    )


@pytest.mark.parametrize("n_samples", [9, 10], ids=["odd", "even"])
def test_all_of_a_last_cell_beside_a_removed_bin_still_needs_the_fft_length(n_samples):
    """With the bin before the last one removed, the last cell is wider below
    the last bin than the Nyquist frequency can be above it. All of the cell
    then holds 2 bins' power for an even length (it is folded) and 1.5 for an
    odd one, so the band is refused, and the message offers no band that takes
    all of it.

    Regression: only cutting the cell was refused, and the band was integrated
    as if the cell reached a whole bin above the last one.
    """
    _, one_sided = _real_signal_coefficients(n_samples)
    frequencies = to_host(one_sided.frequencies)
    connectivity = _keeping_bins(
        one_sided, np.arange(len(frequencies)) != len(frequencies) - 2
    )
    last = float(frequencies[-1])
    with pytest.raises(ValueError, match="band 'top'") as error:
        _one_sided_band_power(connectivity, (0, last + 9))
    assert f"{last!r} for an even FFT length and {last + 0.5!r} for an odd" in str(error.value)
    assert "or all of it" not in str(error.value)


@pytest.mark.parametrize(
    ("frequencies", "expected"),
    [
        (np.fft.rfftfreq(3000, 1 / 1000).astype(np.float32), True),
        (np.round(np.fft.rfftfreq(300, 1 / 100), 2), True),
        # Steps of 0.9 and 1 (rounded from 0.977): the smallest is not typical.
        (np.round(np.fft.rfftfreq(1024, 1 / 1000), 1), True),
        (np.delete(np.fft.rfftfreq(3000, 1 / 1000), np.s_[170:190]), True),
        (np.arange(4.5, 40.0, 2.0), True),
        (np.array([10.0, 12.0]), True),
        (np.geomspace(2, 100, 20), False),
        (np.geomspace(4, 32, 13), False),
        (np.array([4.0, 6.0, 10.0, 13.0, 20.0]), False),
    ],
)
def test_which_grids_may_hold_an_fft_s_bins(frequencies, expected):
    """Evenly spaced, or so with bins missing, up to the rounding of the
    stored values; not log-spaced or arbitrary."""
    assert (_possible_nyquist_frequencies(frequencies) is not None) is expected


def test_a_band_on_the_last_cell_s_edge_is_integrated_when_rounded_to_float32():
    """The edge is as rounded as the grid's values or the band's bounds are."""
    rng = np.random.default_rng(8)
    frequencies = np.fft.rfftfreq(3000, 1 / 1000)
    coefficients = rng.standard_normal((1, 4, 1, 1501, 1, 2)) @ [1, 1j]
    edge = 500 - 1 / 6
    double, single_grid, single_bound = (
        _one_sided_band_power(
            Connectivity(coefficients, frequencies=grid, is_one_sided=True), (400, high)
        )
        for grid, high in (
            (frequencies, edge),
            (frequencies.astype(np.float32), edge),
            (frequencies, np.float32(edge)),
        )
    )
    np.testing.assert_allclose(single_grid, double, rtol=1e-4)
    np.testing.assert_allclose(single_bound, double, rtol=1e-4)


def test_a_one_sided_transform_s_recorded_rate_places_the_nyquist_bin(time_series):
    """``MorletWavelet`` is one-sided and records its sampling rate, so its
    last frequency is known not to be the Nyquist bin and a band reaching it
    is integrated, as the wrapper integrates it. The same coefficients passed
    directly record no rate, and the band is refused."""
    frequencies = np.arange(10.0, 41.0, 2.0)
    morlet = MorletWavelet(
        time_series[:200, :, :1],
        sampling_frequency=_SAMPLING_FREQUENCY,
        frequencies=frequencies,
    )
    kwargs = {
        "leave_out": "trial",
        "frequency_bands": {"top": (30, 40)},
        "frequency_reduction": "integral",
        "one_sided": True,
    }
    connectivity = Connectivity.from_transform(morlet)
    labeled = quietly(
        connectivity_to_xarray,
        morlet,
        "power",
        frequency_bands=kwargs["frequency_bands"],
        frequency_reduction="integral",
    )
    result = quietly(connectivity.jackknife, "power", **kwargs)
    np.testing.assert_array_equal(result.estimate, labeled.values)

    direct = Connectivity(
        to_host(morlet.fft()), frequencies=frequencies, time=morlet.time, is_one_sided=True
    )
    with pytest.raises(
        ValueError, match=r"band 'top': .*one-sided coefficients record no Nyquist"
    ):
        direct.jackknife("power", **kwargs)


@pytest.mark.parametrize(
    ("nyquist_frequency", "last_weight"),
    [(4.5, 1.5), (4.0, 2.0), (10.0, 2.0)],
    ids=["odd length", "even length", "cropped"],
)
def test_the_last_cell_ends_at_the_nyquist_frequency(nyquist_frequency, last_weight):
    """With the bin before the last one removed (3 Hz, as for line noise), half
    the last spacing would take the last cell past the Nyquist frequency.

    The bins are 0, 1, 2 and 4 Hz. The cells of the first three end at 3 Hz,
    and that of 0 Hz counts twice, as does a Nyquist bin's.

    Regression: for an odd length (Nyquist 4.5 Hz) a flat density of 1
    integrated to 5.5 instead of 5.
    """
    weights = _band_integration_weights(
        np.array([0.0, 1.0, 2.0, 4.0]), 0.0, 6.0, nyquist_frequency
    )
    np.testing.assert_allclose(weights, [1.0, 1.0, 1.5, last_weight], rtol=1e-12)


def test_band_means_of_one_sided_coefficients_reach_the_last_bin():
    """Only an integral depends on the last bin's cell: a band mean of
    one-sided coefficients includes the last bin as any other."""
    two_sided, one_sided = _real_signal_coefficients(9)
    kwargs = {"leave_out": "trial", "frequency_bands": {"top": (3, 4)}, "one_sided": True}
    np.testing.assert_allclose(
        one_sided.jackknife("power", **kwargs).estimate,
        two_sided.jackknife("power", **kwargs).estimate,
        rtol=1e-12,
    )


def test_band_power_takes_power_s_default_when_one_sided_is_none(time_series):
    """``one_sided=None`` is ``power``'s default, the one-sided density, so the
    band integral accepts it as it accepts leaving it out."""
    _, connectivity = _connectivity(time_series)
    kwargs = {
        "leave_out": "trial",
        "frequency_bands": _BANDS,
        "frequency_reduction": "integral",
    }
    explicit = connectivity.jackknife("power", one_sided=True, **kwargs)
    with pytest.warns(Warning, match="one-sided power spectral density"):
        default = connectivity.jackknife("power", one_sided=None, **kwargs)
    np.testing.assert_array_equal(default.estimate, explicit.estimate)
    np.testing.assert_array_equal(default.standard_error, explicit.standard_error)


def test_reassigned_coefficients_are_not_taken_as_segments(time_series):
    """Coefficients assigned to a Connectivity built from Welch are not known
    to be segments, whatever their shape: as many tapers of one window as there
    were segments have the segments' shape. The flag is reset, with a warning,
    and a band jackknife refuses to leave out one of them at a time, until a
    new Connectivity states that they are segments."""
    welch = Welch(time_series, sampling_frequency=_SAMPLING_FREQUENCY, segment_duration=0.5)
    segments = to_host(welch.fft())  # (1, 5, 7, 100, 2)
    tapers = to_host(
        Multitaper(
            time_series[:100],
            sampling_frequency=_SAMPLING_FREQUENCY,
            time_halfbandwidth_product=4,
            n_tapers=segments.shape[2],
        ).fft()
    )
    assert tapers.shape == segments.shape
    reset = "reset observations_are_time_segments to False"

    for assigned in (tapers, segments[:, ::-1], segments[:, :4], segments[:, :, :3]):
        connectivity = Connectivity.from_transform(welch)
        with pytest.warns(UserWarning, match=reset):
            connectivity.fourier_coefficients = assigned
        assert not connectivity.observations_are_time_segments
        with pytest.raises(ValueError, match="cannot leave out one taper at a time"):
            connectivity.jackknife(
                "magnitude_squared_coherence", leave_out="observation", frequency_bands=_BANDS
            )
    # Once reset, a further assignment has nothing to say.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        connectivity.fourier_coefficients = assigned

    stated = Connectivity(
        segments[:, ::-1], frequencies=welch.frequencies, observations_are_time_segments=True
    )
    assert (
        stated.jackknife(
            "magnitude_squared_coherence", leave_out="observation", frequency_bands=_BANDS
        ).leave_out_unit
        == "segment"
    )

    connectivity = Connectivity.from_transform(welch)
    longer = to_host(
        Multitaper(
            time_series, sampling_frequency=_SAMPLING_FREQUENCY, time_halfbandwidth_product=2
        ).fft()
    )
    with pytest.warns(
        UserWarning,
        match="changed the FFT/time geometry.*observations_are_time_segments were reset",
    ):
        connectivity.fourier_coefficients = longer
    assert not connectivity.observations_are_time_segments


def _delayed_signals(seed, n_trials=5):
    """Signal 1 is signal 0 delayed by 3 samples, plus as much noise."""
    rng = np.random.default_rng(seed)
    leader = rng.standard_normal((1003, n_trials))
    noise = rng.standard_normal((1000, n_trials))
    return np.stack([leader[3:], leader[:-3] + noise], axis=-1)


def test_a_delay_band_that_a_replicate_loses_warns_and_the_advice_works():
    """``delay`` keeps each pair's longest run of significant bins, which can
    be shorter without a trial: a band the estimate has is then NaN in a
    replicate, and so is its interval. (Three of these 20 datasets.)"""
    request = {
        "leave_out": "trial",
        "frequency_range": (5, 50),
        "frequency_bands": {"beta": (13, 30)},
    }
    n_undefined = 0
    for seed in range(20):
        connectivity = Connectivity.from_transform(
            Multitaper(_delayed_signals(seed), sampling_frequency=500)
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = connectivity.jackknife("delay", **request)
        undefined = np.isfinite(result.estimate) & np.isnan(result.standard_error)
        assert bool(caught) == bool(undefined.any())
        if undefined.any():
            n_undefined += 1
            (warning,) = caught
            assert f"{undefined.sum()} of {undefined.size} intervals" in str(warning.message)
            assert "Raise significance_threshold" in str(warning.message)
            advised = connectivity.jackknife("delay", significance_threshold=0.2, **request)
            assert np.isfinite(advised.standard_error[np.isfinite(result.estimate)]).all()
    assert n_undefined >= 1


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_diagonal_of_one_is_not_a_collapsed_interval(dtype):
    """Pairwise phase consistency is 1 on the diagonal to rounding, on either
    side of its range's upper end; only the pairs' intervals can collapse."""
    for seed in range(5):
        signals = np.random.default_rng(seed).standard_normal((500, 8, 3))
        multitaper = Multitaper(signals, sampling_frequency=500)
        connectivity = Connectivity.from_transform(multitaper, dtype=dtype)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*lie wholly outside")
            result = connectivity.jackknife(
                "pairwise_phase_consistency",
                leave_out="trial",
                frequency_bands={"theta": (4, 8), "alpha": (8, 12), "beta": (13, 30)},
                interval_center="bias_corrected",
            )
        lower, upper = result.confidence_interval
        assert np.all((lower < upper)[..., ~np.eye(3, dtype=bool)])


def test_the_result_s_bands_are_a_copy(time_series):
    """The recorded bounds name the band axis whatever becomes of the request."""
    _, connectivity = _connectivity(time_series)
    bounds = [10.0, 20.0]
    result = connectivity.jackknife(
        "power", leave_out="trial", frequency_bands={"band": bounds}
    )
    bounds[0] = 15.0
    assert result.frequency_bands == {"band": (10.0, 20.0)}


def test_the_recorded_confidence_level_reproduces_a_float32_one(time_series):
    _, connectivity = _connectivity(time_series)
    result = connectivity.jackknife(
        "power",
        leave_out="trial",
        confidence_level=np.float32(0.95),
        keep_replicates=True,
    )
    passed_back = jackknife_confidence_interval(
        result.estimate,
        result.replicates,
        transformation=result.transformation,
        confidence_level=result.confidence_level,
    )
    _assert_same_interval(passed_back, result)


def test_no_refusal_of_a_band_jackknife_advises_another_refused_call(time_series):
    """Each refusal's text offers leaving out a taper, or a Multitaper
    transform, only where a band statistic allows it."""
    bands = {"frequency_bands": {"band": (0.1, 0.3)}}

    def refusal(connectivity, **request):
        with pytest.raises(ValueError, match="trial") as raised:
            connectivity.jackknife("magnitude_squared_coherence", **request)
        return str(raised.value)

    # Leaving out one taper is an alternative without bands only ...
    _, by_trial = _connectivity(time_series, expectation_type="tapers")
    alternative = "or pass leave_out='observation' to leave out one taper"
    assert alternative in refusal(by_trial, leave_out="trial")
    assert alternative not in refusal(by_trial, leave_out="trial", **bands)
    # ... and leaving out one segment with them too.
    segments = Connectivity.from_transform(
        Welch(time_series, sampling_frequency=1.0, n_time_samples_per_segment=16),
        expectation_type="tapers",
    )
    request = {"leave_out": "trial", **bands}
    assert "leave_out='observation' to leave out one segment" in refusal(segments, **request)
    # Neither where the observations are correlated or fewer than 3.
    overlapping = Connectivity.from_transform(
        Welch(
            time_series,
            sampling_frequency=1.0,
            n_time_samples_per_segment=16,
            segment_overlap=0.75,
        ),
        expectation_type="tapers",
    )
    two_tapers = Connectivity(
        by_trial.fourier_coefficients[:, :, :2], expectation_type="tapers"
    )
    for connectivity in (overlapping, two_tapers):
        assert "leave_out='observation'" not in refusal(connectivity, leave_out="trial")
    # Correlated observations: a Multitaper transform's tapers are refused.
    correlated = Connectivity(
        by_trial.fourier_coefficients, observations_are_independent=False
    )
    assert "a Multitaper transform" in refusal(correlated, leave_out="observation")
    assert "a Multitaper transform" not in refusal(
        correlated, leave_out="observation", **bands
    )
    # One trial: each frequency has a jackknife with 3 tapers, none with 2.
    each_frequency = "jackknife each frequency (leave_out='observation'"
    for n_tapers, advised in ((3, True), (2, False)):
        single = Connectivity(by_trial.fourier_coefficients[:, :1, :n_tapers])
        for leave_out in ("observation", "trial"):
            message = refusal(single, leave_out=leave_out, **bands)
            assert (each_frequency in message) == advised


def test_overlapping_segments_are_refused_as_the_advice_says(time_series):
    """The refusal says how to state segments of coefficients passed directly,
    and that heavily overlapping ones are correlated: leaving those out one at
    a time is then refused, and leaving out trials is not."""
    welch = Welch(
        time_series,
        sampling_frequency=1.0,
        n_time_samples_per_segment=16,
        segment_overlap=0.75,
    )
    coefficients = welch.fft()
    bands = {"frequency_bands": {"band": (0.1, 0.3)}}
    with pytest.raises(ValueError, match="observations_are_independent=False too"):
        Connectivity(coefficients).jackknife("power", leave_out="observation", **bands)
    stated = Connectivity(
        coefficients,
        observations_are_time_segments=True,
        observations_are_independent=False,
    )
    with pytest.raises(ValueError, match="observations are correlated"):
        stated.jackknife("power", leave_out="observation", **bands)
    result = stated.jackknife("power", leave_out="trial", **bands)
    assert np.isfinite(result.standard_error).all()


def test_a_band_interval_is_no_test_of_zero_coherence():
    """For independent white noise the interval of an 18-bin band mean contains
    0 in few datasets, and that of a 40-bin one in fewer, with either center
    far below 95% (400 datasets as time windows; 6% and 0%, and 64% and 38%
    bias-corrected)."""
    n_time, n_datasets = 500, 400
    signals = np.random.default_rng(10).standard_normal((n_time * n_datasets, 10, 2))
    connectivity = Connectivity.from_transform(
        Multitaper(
            signals,
            sampling_frequency=500,
            n_time_samples_per_window=n_time,
            time_halfbandwidth_product=3,
        )
    )
    result = connectivity.jackknife(
        "magnitude_squared_coherence",
        leave_out="trial",
        frequency_bands={"18 bins": (13, 30), "40 bins": (60, 99)},
        keep_replicates=True,
    )
    contains_zero = {
        center: np.mean(
            jackknife_confidence_interval(
                result.estimate[..., 0, 1],
                result.replicates[..., 0, 1],
                transformation=result.transformation,
                interval_center=center,
            ).confidence_interval[0]
            <= 1e-12,
            axis=0,
        )
        for center in ("estimate", "bias_corrected")
    }
    # Five standard errors of a proportion over 400 datasets.
    np.testing.assert_allclose(contains_zero["estimate"], [0.06, 0.0], atol=0.06)
    np.testing.assert_allclose(contains_zero["bias_corrected"], [0.64, 0.38], atol=0.125)


def test_an_unknown_transformation_is_refused(time_series, monkeypatch):
    """Before anything is computed, and not taken for the circular one."""
    _, connectivity = _connectivity(time_series)
    _refuse_computing(monkeypatch, "power")
    with pytest.raises(ValueError, match=r"transformation must be .* got 'fishr'"):
        connectivity.jackknife("power", leave_out="trial", transformation="fishr")


def test_bias_corrected_bounds_stay_below_the_measures_upper_end():
    """A strong lagged coupling (directed transfer function near 1): bounds above
    1 are clipped to it, and intervals wholly above it are counted."""
    signals = np.random.default_rng(3).standard_normal((400, 5, 2))
    signals[2:, :, 1] += 3 * signals[:-2, :, 0]
    connectivity = Connectivity.from_transform(
        Multitaper(signals, sampling_frequency=200, time_halfbandwidth_product=2)
    )
    with pytest.warns(UserWarning, match="lie wholly outside") as caught:
        result = connectivity.jackknife(
            "directed_transfer_function",
            leave_out="trial",
            interval_center="bias_corrected",
            keep_replicates=True,
        )
    lower, upper = jackknife_confidence_interval(
        result.estimate, result.replicates, interval_center="bias_corrected"
    ).confidence_interval
    assert np.nanmax(upper) > 1
    np.testing.assert_array_equal(result.confidence_interval[0], np.clip(lower, 0, 1))
    np.testing.assert_array_equal(result.confidence_interval[1], np.clip(upper, 0, 1))
    n_above, n_below = np.count_nonzero(lower > 1), np.count_nonzero(upper < 0)
    assert n_above > 0
    (collapsed,) = [w for w in caught if "lie wholly outside" in str(w.message)]
    assert f"jackknife: {n_above + n_below} of" in str(collapsed.message)


def test_the_jackknifes_own_warnings_point_at_the_caller():
    """The log scale's (a window of zeros) and that of too few trials (a
    window that keeps two of five)."""
    rng = np.random.default_rng(3)
    shape = (2, 5, 1, 8, 1)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    coefficients[0] = 0
    weights = np.ones(shape)
    weights[1, 2:] = 0
    connectivity = Connectivity(coefficients, observation_weights=weights, is_one_sided=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        connectivity.jackknife("power", leave_out="trial")
    for message in ("log transform", "fewer than 3 trials in"):
        (warning,) = [w for w in caught if message in str(w.message)]
        assert warning.filename == __file__


def test_a_bin_with_too_few_trials_gets_one_warning():
    """Pairwise phase consistency is NaN for a single trial, so the replicates
    of a window that keeps two are: that the window keeps too few says it."""
    rng = np.random.default_rng(4)
    shape = (2, 5, 1, 8, 2)
    weights = np.ones((*shape[:-1], 1))
    weights[1, 2:] = 0
    connectivity = Connectivity(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        observation_weights=weights,
        is_one_sided=False,
    )
    with pytest.warns(UserWarning, match="fewer than 3 trials in"):
        result = connectivity.jackknife(
            "pairwise_phase_consistency", leave_out="trial", keep_replicates=True
        )
    assert np.isfinite(result.estimate[1, 1:, 0, 1]).all()
    assert np.isnan(result.replicates[:2, 1, 1:, 0, 1]).all()


def test_each_trials_segments_are_left_out_on_their_own():
    """With ``expectation_type="tapers"`` a trial's interval is the one of the
    trial alone."""
    signals = np.random.default_rng(3).standard_normal((800, 2, 2))
    signals[..., 1] += 0.6 * signals[..., 0]

    def band_jackknife(data, expectation_type):
        welch = Welch(data, sampling_frequency=200, segment_duration=0.5)
        return Connectivity.from_transform(welch, expectation_type=expectation_type).jackknife(
            "magnitude_squared_coherence",
            leave_out="observation",
            frequency_bands={"low": (4, 8), "high": (10, 30)},
        )

    result = band_jackknife(signals, "tapers")
    assert result.leave_out_unit == "segment"
    for trial in range(2):
        alone = band_jackknife(signals[:, [trial]], "trials_tapers")
        np.testing.assert_allclose(
            result.standard_error[:, trial], alone.standard_error, rtol=1e-10, atol=1e-14
        )
