import re
import tracemalloc
import warnings
from contextlib import nullcontext

import numpy as np
import pytest
import scipy.fft
import xarray as xr
from nitime.algorithms.spectral import dpss_windows as nitime_dpss_windows

from spectral_connectivity import _backend
from spectral_connectivity.connectivity import Connectivity
from spectral_connectivity.transforms import (
    MorletWavelet,
    Multitaper,
    ShortTimeFourierTransform,
    Welch,
    _get_low_bias_tapers,
    _multitaper_fft,
    _sliding_window,
    dpss_windows,
    suggest_parameters,
)
from spectral_connectivity.wrapper import multitaper_connectivity
from tests._backend_helpers import ON_GPU, to_device, to_host, xp


def _short_smoothing_window():
    """Expect the guidance warning for a Morlet smoothing window under 4 sigma_t.

    Several tests below exercise smoothing mechanics (shapes, masks, weights)
    with deliberately short windows; the warning is intended for them.
    """
    return pytest.warns(UserWarning, match="shorter than 4 wavelet standard deviations")


def test_transform_is_one_sided_flags():
    """Every transform exposes an explicit is_one_sided layout flag.

    The transform-neutral constructor consults this attribute when it is
    present, so the base Multitaper should declare its layout rather than rely
    solely on the backward-compatible ``getattr(..., False)`` fallback.
    """
    assert Multitaper.is_one_sided is False
    assert ShortTimeFourierTransform.is_one_sided is False
    assert Welch.is_one_sided is False
    assert MorletWavelet.is_one_sided is True

    time_series = np.ones((16, 1, 1))
    assert Multitaper(sampling_frequency=1000, time_series=time_series).is_one_sided is False


def test_dpss_and_stft_observations_are_independent():
    """Orthogonal DPSS tapers and one Hann taper per window give observations
    Connectivity may count as independent (jackknife, debiased measures,
    coherence significance)."""
    data = np.zeros((256, 2, 2))
    assert Multitaper(data, sampling_frequency=64).observations_are_independent is True
    stft = ShortTimeFourierTransform(data, sampling_frequency=64, n_time_samples_per_window=32)
    assert stft.observations_are_independent is True


def test_stft_describes_itself_as_a_hann_stft():
    """repr and summarize_parameters name the Hann STFT, its window and step,
    and its equivalent noise bandwidth, not inherited Multitaper settings."""
    stft = ShortTimeFourierTransform(
        np.zeros((1000, 2, 3)),
        sampling_frequency=100,
        time_window_duration=0.5,
        time_window_step=0.25,
    )
    description = repr(stft)
    assert description.startswith("ShortTimeFourierTransform(")
    assert "time_window_duration=0.5" in description
    assert "time_window_step=0.25" in description
    assert "hann" in description

    summary = stft.summarize_parameters()
    assert summary.startswith("Short-Time Fourier Transform Configuration")
    assert "Window:" in summary
    assert "Hann" in summary
    assert "Equivalent noise bandwidth: 3.0 Hz" in summary  # 1.5 / 0.5 s
    assert "Window step:      0.250 s (50% overlap)" in summary
    for multitaper_only in ("Multitaper", "halfbandwidth", "tapers", "Frequency resolution"):
        assert multitaper_only not in description + summary, multitaper_only


def test_welch_exposes_its_resolved_settings_read_only():
    """Welch reports the settings it computes with: the segment length rounded
    to whole samples, the realized step, and its FFT options; none can be
    reassigned out of step with the computation."""
    welch = Welch(
        np.zeros((1000, 2, 2)),
        sampling_frequency=100,
        segment_duration=0.123,  # 12.3 samples -> 12
        segment_overlap=0.3,  # realized step round(12 * 0.7) = 8 samples
        detrend_type="linear",
        start_time=2.0,
        n_fft_samples=16,
        fft_workers=1,
    )
    assert welch.n_time_samples_per_segment == 12
    assert welch.segment_duration == pytest.approx(0.12)
    assert welch.segment_overlap == 0.3  # the requested fraction
    assert welch.n_time_samples_per_step == 8
    assert welch.sampling_frequency == 100.0
    assert welch.detrend_type == "linear"
    assert float(welch.start_time) == 2.0
    assert welch.n_fft_samples == 16
    assert welch.fft_workers == 1
    for name in (
        "sampling_frequency",
        "segment_duration",
        "segment_overlap",
        "n_time_samples_per_segment",
        "n_time_samples_per_step",
        "detrend_type",
        "start_time",
        "n_fft_samples",
        "fft_workers",
    ):
        with pytest.raises(AttributeError):
            setattr(welch, name, 1)


@pytest.mark.parametrize(
    ("segment_overlap", "expected"),
    [(0.0, True), (0.25, True), (0.5, True), (0.75, False), (0.9, False)],
)
def test_welch_observations_are_independent_up_to_half_overlap(segment_overlap, expected):
    """Hann segments overlapping by at most 50% are treated as approximately
    independent (Welch 1967; Percival & Walden 1993, sec. 6.17); beyond that
    the extra segments are strongly correlated."""
    transform = Welch(
        np.zeros((256, 1, 2)),
        sampling_frequency=64,
        n_time_samples_per_segment=32,
        segment_overlap=segment_overlap,
    )
    assert transform.observations_are_independent is expected


def test_morlet_observations_are_independent_only_for_one_sample_neighborhoods():
    """Neighboring wavelet coefficients inside a smoothing window are strongly
    autocorrelated, so only a one-sample neighborhood (no smoothing, or a
    one-sample window that merely decimates) yields independent observations."""
    data = np.zeros((512, 2, 2))
    frequencies = [8.0, 16.0, 32.0]
    assert (
        MorletWavelet(
            data, 128, frequencies=frequencies, n_cycles=3
        ).observations_are_independent
        is True
    )
    # 64-fold decimation gives a 2 Hz output rate, so a 0.5 s window is one sample.
    one_sample = MorletWavelet(
        data,
        128,
        frequencies=frequencies,
        n_cycles=3,
        decimation=64,
        smoothing_time=0.5,
        smoothing_step=1.0,
    )
    assert one_sample._smoothing_samples * one_sample.n_smoothing_frequencies == 1
    assert one_sample.observations_are_independent is True
    time_smoothed = MorletWavelet(
        data, 128, frequencies=frequencies, n_cycles=3, smoothing_time=0.5
    )
    assert time_smoothed.observations_are_independent is False
    frequency_smoothed = MorletWavelet(
        data, 128, frequencies=frequencies, n_cycles=3, n_smoothing_frequencies=3
    )
    assert frequency_smoothed.observations_are_independent is False


@pytest.mark.parametrize(
    ("n_time_samples_per_step", "expected"),
    [(32, True), (16, True), (15, False), (1, False)],
)
def test_multitaper_and_stft_time_bins_are_independent_up_to_half_overlap(
    n_time_samples_per_step, expected
):
    """Windows overlapping by at most half are counted as independent time
    bins, the threshold Welch uses for its segments; more overlap correlates
    neighboring windows."""
    data = np.zeros((256, 1, 2))
    multitaper = Multitaper(
        data,
        sampling_frequency=64,
        n_time_samples_per_window=32,
        n_time_samples_per_step=n_time_samples_per_step,
    )
    assert multitaper.time_bins_are_independent is expected
    stft = ShortTimeFourierTransform(
        data,
        sampling_frequency=64,
        n_time_samples_per_window=32,
        n_time_samples_per_step=n_time_samples_per_step,
    )
    assert stft.time_bins_are_independent is expected


@pytest.mark.parametrize(
    ("n_time_samples_per_step", "expected"), [(32, True), (16, False), (31, False)]
)
def test_multitaper_and_stft_time_bins_are_disjoint_only_without_overlap(
    n_time_samples_per_step, expected
):
    """Windows are disjoint only when the step is at least the window length:
    even half overlap, which still counts as independent, shares samples."""
    data = np.zeros((256, 1, 2))
    for transform_class in (Multitaper, ShortTimeFourierTransform):
        transform = transform_class(
            data,
            sampling_frequency=64,
            n_time_samples_per_window=32,
            n_time_samples_per_step=n_time_samples_per_step,
        )
        assert transform.time_bins_are_disjoint is expected


def test_multitaper_single_window_time_bins_are_independent():
    assert Multitaper(np.zeros((256, 1, 2)), sampling_frequency=64).time_bins_are_independent


def test_morlet_time_bins_are_independent_only_four_sigma_apart():
    """Adjacent wavelet coefficients are autocorrelated over a few envelope
    standard deviations sigma_t = n_cycles / (2 pi f), so unsmoothed samples
    are independent time bins only when decimated to >= 4 sigma_t apart."""
    data = np.zeros((1024, 1, 2))
    frequencies = [8.0, 16.0]
    # Widest wavelet: sigma_t = 3 / (2 pi 8) ~ 0.06 s, so 4 sigma_t ~ 0.24 s.
    assert (
        MorletWavelet(data, 128, frequencies=frequencies, n_cycles=3).time_bins_are_independent
        is False
    )
    # 16-fold decimation at 128 Hz spaces the samples 0.125 s apart (< 4 sigma_t).
    assert (
        MorletWavelet(
            data, 128, frequencies=frequencies, n_cycles=3, decimation=16
        ).time_bins_are_independent
        is False
    )
    # 32-fold decimation spaces them 0.25 s apart (>= 4 sigma_t).
    assert MorletWavelet(
        data, 128, frequencies=frequencies, n_cycles=3, decimation=32
    ).time_bins_are_independent


@pytest.mark.parametrize(
    ("test_array", "window_size", "step_size", "axis", "expected_array"),
    [
        (np.arange(1, 6), 3, 1, -1, np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5]])),
        (np.arange(1, 6), 3, 2, -1, np.array([[1, 2, 3], [3, 4, 5]])),
        (
            np.arange(0, 6).reshape((2, 3)),
            2,
            1,
            0,
            np.array([[[0, 3], [1, 4], [2, 5]]]),
        ),
        # Negative axis on a 2-D array: windows run along the last axis and the
        # window dimension is appended, so a negative index must be normalized
        # before the step is applied.
        (
            np.arange(0, 6).reshape((2, 3)),
            2,
            1,
            -1,
            np.array([[[0, 1], [1, 2]], [[3, 4], [4, 5]]]),
        ),
        # Step larger than one along a non-default axis.
        (
            np.arange(0, 10),
            3,
            4,
            0,
            np.array([[0, 1, 2], [4, 5, 6]]),
        ),
    ],
)
def test__sliding_window(test_array, window_size, step_size, axis, expected_array):
    assert np.allclose(
        _sliding_window(test_array, window_size=window_size, step_size=step_size, axis=axis),
        expected_array,
    )


@pytest.mark.parametrize("axis", [2, 3, -3, -4])
def test__sliding_window_rejects_out_of_range_axis(axis):
    """An out-of-range axis must raise, not wrap onto a real dimension.

    ``axis % data.ndim`` would silently window the wrong dimension (e.g.
    ``axis=2`` -> 0 on a 2-D array) instead of raising.
    """
    data = np.arange(6).reshape((2, 3))
    with pytest.raises(ValueError, match="out of bounds"):
        _sliding_window(data, window_size=2, axis=axis)


@pytest.mark.parametrize("step_size", [0, -1, -2])
def test__sliding_window_rejects_non_positive_step(step_size):
    """A non-positive step is not a forward slide and must raise.

    A negative step would otherwise reverse the window order via the slice.
    """
    with pytest.raises(ValueError, match="step_size must be a positive integer"):
        _sliding_window(np.arange(6), window_size=2, step_size=step_size)


@pytest.mark.parametrize(
    ("time_halfbandwidth_product", "expected_n_tapers"), [(3, 5), (1, 1), (1.75, 2)]
)
def test_n_tapers(time_halfbandwidth_product, expected_n_tapers):
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(
        sampling_frequency=1000,
        time_series=time_series,
        time_halfbandwidth_product=time_halfbandwidth_product,
    )
    assert m.n_tapers == expected_n_tapers


@pytest.mark.parametrize(
    ("sampling_frequency", "time_window_duration", "expected_duration"),
    [(1000, None, 0.1), (2000, None, 0.05), (1000, 0.1, 0.1)],
)
def test_time_window_duration(sampling_frequency, time_window_duration, expected_duration):
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(
        time_series=time_series,
        sampling_frequency=sampling_frequency,
        time_window_duration=time_window_duration,
    )
    assert m.time_window_duration == expected_duration


@pytest.mark.parametrize(
    ("sampling_frequency", "time_window_step", "expected_step"),
    [(1000, None, 0.1), (2000, None, 0.05), (1000, 0.1, 0.1)],
)
def test_time_window_step(sampling_frequency, time_window_step, expected_step):
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(
        time_series=time_series,
        sampling_frequency=sampling_frequency,
        time_window_step=time_window_step,
    )
    assert m.time_window_step == expected_step


@pytest.mark.parametrize(
    ("sampling_frequency", "time_window_duration", "expected_n_time_samples_per_window"),
    [(1000, None, 100), (1000, 0.1, 100), (2000, 0.025, 50)],
)
def test_n_time_samples(
    sampling_frequency, time_window_duration, expected_n_time_samples_per_window
):
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(
        time_series=time_series,
        sampling_frequency=sampling_frequency,
        time_window_duration=time_window_duration,
    )
    assert m.n_time_samples_per_window == expected_n_time_samples_per_window


@pytest.mark.parametrize(
    ("sampling_frequency", "time_window_duration", "n_fft_samples", "expected_n_fft_samples"),
    [(1000, None, 128, 128), (1000, 0.1, None, 100)],
)
def test_n_fft_samples(
    sampling_frequency, time_window_duration, n_fft_samples, expected_n_fft_samples
):
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(
        time_series=time_series,
        sampling_frequency=sampling_frequency,
        time_window_duration=time_window_duration,
        n_fft_samples=n_fft_samples,
    )
    assert m.n_fft_samples == expected_n_fft_samples


def test_n_fft_samples_smaller_than_window_raises():
    """n_fft_samples < window length would silently truncate the signal."""
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(
        time_series=time_series,
        sampling_frequency=1000,
        n_fft_samples=5,  # window is 100 samples
    )
    with pytest.raises(ValueError, match="n_fft_samples"):
        _ = m.n_fft_samples


def test_frequencies():
    # Window length must not exceed n_fft_samples, so use a 4-sample window,
    # which DPSS tapers need NW < 2 for.
    n_time_samples, n_trials, n_signals = 4, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    n_fft_samples = 4
    sampling_frequency = 1000
    m = Multitaper(
        time_series=time_series,
        sampling_frequency=sampling_frequency,
        time_halfbandwidth_product=1,
        n_fft_samples=n_fft_samples,
    )
    expected_frequencies = np.array([0, 250, -500, -250])
    assert np.allclose(m.frequencies, expected_frequencies)


def test_n_signals():
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(sampling_frequency=1000, time_series=time_series)
    assert m.n_signals == n_signals


def test_n_trials():
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(sampling_frequency=1000, time_series=time_series)
    assert m.n_trials == n_trials

    # Test with 2D input converted using prepare_time_series
    from spectral_connectivity.transforms import prepare_time_series

    time_series_2d = np.zeros((n_time_samples, n_signals))
    time_series_3d = prepare_time_series(time_series_2d, axis="signals")
    m = Multitaper(sampling_frequency=1000, time_series=time_series_3d)
    assert m.n_trials == 1


@pytest.mark.parametrize(
    ("time_halfbandwidth_product", "time_window_duration", "expected_frequency_resolution"),
    [(3, 0.10, 60), (1, 0.02, 100), (5, 1, 10)],
)
def test_frequency_resolution(
    time_halfbandwidth_product, time_window_duration, expected_frequency_resolution
):
    # 1000 samples at 1000 Hz, so even the 1 s window fits the signal.
    n_time_samples, n_trials, n_signals = 1000, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(
        sampling_frequency=1000,
        time_series=time_series,
        time_halfbandwidth_product=time_halfbandwidth_product,
        time_window_duration=time_window_duration,
    )
    assert m.frequency_resolution == expected_frequency_resolution


@pytest.mark.parametrize(
    ("time_window_step", "n_time_samples_per_step", "expected_n_samples_per_time_step"),
    [(None, None, 100), (0.001, None, 1), (0.002, None, 2), (None, 10, 10)],
)
def test_n_samples_per_time_step(
    time_window_step, n_time_samples_per_step, expected_n_samples_per_time_step
):
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))

    m = Multitaper(
        sampling_frequency=1000,
        time_window_duration=0.10,
        n_time_samples_per_step=n_time_samples_per_step,
        time_series=time_series,
        time_window_step=time_window_step,
    )
    assert m.n_time_samples_per_step == expected_n_samples_per_time_step


# (sampling_frequency, step) pairs where ``step / fs * fs`` falls just below
# ``step`` in floating point, so ``int()`` truncates to ``step - 1``.
_TRUNCATING_STEPS = [(100, 29), (100, 57), (100, 113), (30000, 59), (30000, 61), (30000, 118)]


@pytest.mark.parametrize(("sampling_frequency", "step"), _TRUNCATING_STEPS)
def test_step_duration_rounds_to_the_intended_sample_count(sampling_frequency, step):
    """A step given in seconds resolves to the nearest sample count, not the
    truncated one, for every (fs, step) pair where ``step / fs * fs < step``."""
    assert int(step / sampling_frequency * sampling_frequency) != step  # the hazard
    time_series = np.zeros((4 * step, 1, 1))
    m = Multitaper(
        time_series,
        sampling_frequency=sampling_frequency,
        time_window_duration=2 * step / sampling_frequency,
        time_window_step=step / sampling_frequency,
    )
    assert m.n_time_samples_per_window == 2 * step
    assert m.n_time_samples_per_step == step


@pytest.mark.parametrize(
    ("sampling_frequency", "time_window_step", "expected_samples"),
    # 49.5 and 2.5 samples round half to even: to 50 and 2.
    [(1000, 0.0495, 50), (250, 0.01, 2)],
)
def test_time_window_step_reports_the_step_actually_used(
    sampling_frequency, time_window_step, expected_samples
):
    """A step that is not a whole number of samples is rounded; the reported
    duration (and the mt_time_window_step provenance) must describe the
    rounded step the windows actually advance by, not the request."""
    time_series = np.random.default_rng(0).standard_normal((sampling_frequency, 1, 2))
    m = Multitaper(
        time_series,
        sampling_frequency=sampling_frequency,
        time_window_duration=0.2,
        time_window_step=time_window_step,
    )
    actual_step = expected_samples / sampling_frequency
    assert m.n_time_samples_per_step == expected_samples
    assert m.time_window_step == actual_step
    np.testing.assert_allclose(np.diff(to_host(m.time)), actual_step)
    result = multitaper_connectivity(
        time_series,
        sampling_frequency=sampling_frequency,
        time_window_duration=0.2,
        time_window_step=time_window_step,
        method="power",
    )
    assert result.attrs["mt_time_window_step"] == actual_step


@pytest.mark.parametrize(
    ("sampling_frequency", "time_window_duration", "expected_samples"),
    [(1000, 0.0995, 100), (250, 0.21, 52)],
)
def test_time_window_duration_reports_the_window_actually_used(
    sampling_frequency, time_window_duration, expected_samples
):
    m = Multitaper(
        np.zeros((sampling_frequency, 1, 1)),
        sampling_frequency=sampling_frequency,
        time_window_duration=time_window_duration,
    )
    assert m.n_time_samples_per_window == expected_samples
    assert m.time_window_duration == expected_samples / sampling_frequency


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_window_duration": 0.2, "n_time_samples_per_window": 100},
        {
            "time_window_duration": 0.2,
            "time_window_step": 0.05,
            "n_time_samples_per_step": 20,
        },
    ],
)
def test_multitaper_rejects_a_duration_and_sample_count_that_disagree(kwargs):
    """Given both spellings of the window or step, Multitaper must not silently
    pick one (formerly the window duration but the step count won); like
    ShortTimeFourierTransform, it raises when they resolve differently."""
    with pytest.raises(ValueError, match="disagree"):
        Multitaper(np.zeros((1000, 1, 1)), sampling_frequency=1000, **kwargs)


def test_multitaper_accepts_a_duration_and_sample_count_that_agree():
    m = Multitaper(
        np.zeros((1000, 1, 1)),
        sampling_frequency=1000,
        time_window_duration=0.2,
        n_time_samples_per_window=200,
        time_window_step=0.0495,  # rounds to 50 samples
        n_time_samples_per_step=50,
    )
    assert m.n_time_samples_per_window == 200
    assert m.n_time_samples_per_step == 50


def test_explicit_step_sample_count_agreeing_with_duration_is_used():
    """When both are given and agree, the integer sample count is the step
    actually taken, and the reported duration agrees with it."""
    time_series = np.zeros((1000, 1, 1))
    m = Multitaper(
        time_series,
        sampling_frequency=100,
        time_window_duration=1.0,
        time_window_step=0.29,
        n_time_samples_per_step=29,
    )
    assert m.n_time_samples_per_step == 29
    assert m.time_window_step == pytest.approx(0.29)
    assert m.fft().shape[0] == (1000 - 100) // 29 + 1 == len(m.time)


def test_multitaper_equal_duration_and_step_are_non_overlapping():
    """Window and step given as the same duration must resolve to the same
    sample count; truncating only the step silently created overlap."""
    m = Multitaper(
        np.zeros((1000, 1, 1)),
        sampling_frequency=100,
        time_window_duration=0.57,
        time_window_step=0.57,
    )
    assert m.n_time_samples_per_window == 57
    assert m.n_time_samples_per_step == 57
    assert "(non-overlapping)" in m.summarize_parameters()
    assert m.fft().shape[0] == 1000 // 57


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        # A positive step that rounds to zero samples names the step and the rate.
        (
            {"time_window_duration": 0.5, "time_window_step": 0.0001},
            r"n_time_samples_per_step resolved to 0.*time_window_step \(0\.0001\)",
        ),
        # A Hann window needs 2 samples, and the advice says which duration gives them.
        (
            {"time_window_duration": 0.0001},
            (
                r"n_time_samples_per_window resolved to 0, but each window needs at least 2 "
                r"samples\. If you set time_window_duration \(0\.0001\).*use a duration >= 0\.004 s"
            ),
        ),
        (
            {"time_window_duration": 0.002},
            r"n_time_samples_per_window resolved to 1, but each window needs at least 2 samples",
        ),
        (
            {"n_time_samples_per_window": 1},
            "n_time_samples_per_window must be an integer of at least 2",
        ),
        # Argument checks come before the window and step are resolved.
        ({"time_window_duration": 0.002, "fft_workers": 0}, "fft_workers must be"),
        (
            {"time_window_duration": 0.5, "time_window_step": 0.0001, "start_time": np.nan},
            "start_time must be a finite scalar",
        ),
    ],
    ids=[
        "step_rounds_to_zero",
        "window_rounds_to_zero",
        "window_rounds_to_one",
        "one_sample",
        "fft_workers",
        "start",
    ],
)
def test_stft_rejects_windows_and_steps_it_cannot_use(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ShortTimeFourierTransform(np.ones((1000, 1, 1)), sampling_frequency=500, **kwargs)


@pytest.mark.parametrize("sampling_frequency", [500.0, 300.0, 44100.0])
def test_stft_advised_window_duration_is_accepted(sampling_frequency):
    """Following the too-short-window advice gives the shortest Hann window."""
    time_series = np.ones((1000, 1, 1))
    with pytest.raises(ValueError, match="needs at least 2 samples") as error:
        ShortTimeFourierTransform(
            time_series, sampling_frequency, time_window_duration=0.1 / sampling_frequency
        )
    advised = float(re.search(r"use a duration >= (\S+) s", str(error.value)).group(1))
    stft = ShortTimeFourierTransform(
        time_series, sampling_frequency, time_window_duration=advised
    )
    assert stft.n_time_samples_per_window == 2


def test_stft_explicit_step_is_not_re_truncated():
    """STFT forwards an explicit step both as a duration and a sample count;
    the sample count must survive the round trip through the duration."""
    transform = ShortTimeFourierTransform(
        np.random.default_rng(0).standard_normal((1000, 1, 1)),
        sampling_frequency=100,
        n_time_samples_per_window=100,
        n_time_samples_per_step=57,
    )
    assert transform.n_time_samples_per_step == 57
    assert transform.time_window_step == pytest.approx(0.57)
    n_windows = (1000 - 100) // 57 + 1
    assert n_windows == 16
    assert transform.fft().shape[0] == n_windows
    assert len(transform.time) == n_windows
    np.testing.assert_allclose(
        to_host(transform.time), (np.arange(n_windows) * 57 + 49.5) / 100
    )
    assert transform._provenance_metadata()["n_time_samples_per_step"] == 57
    assert f"Number of windows: {n_windows}" in transform.summarize_parameters()
    assert "Window step:      0.570 s" in transform.summarize_parameters()


def test_welch_step_is_consistent_between_metadata_and_inner_transform():
    """Welch reports the rounded step; the inner STFT must step by that same
    count so ``n_segments`` and provenance describe the segments averaged."""
    transform = Welch(
        np.random.default_rng(0).standard_normal((1000, 1, 2)),
        sampling_frequency=100,
        n_time_samples_per_segment=114,
        segment_overlap=0.5,
    )
    n_segments = (1000 - 114) // 57 + 1
    assert transform.n_time_samples_per_step == 57
    assert transform._stft.n_time_samples_per_step == 57
    assert transform.n_segments == n_segments
    assert transform.fft().shape[2] == n_segments
    assert transform._provenance_metadata()["n_time_samples_per_step"] == 57
    assert transform._provenance_metadata()["n_segments"] == n_segments


@pytest.mark.parametrize("time_window_duration", [0.1, 0.2, 2.4, 0.16])
def test_time(time_window_duration):
    sampling_frequency = 1500
    start_time, end_time = -2.4, 2.4
    n_trials, n_signals = 10, 2
    n_time_samples = int((end_time - start_time) * sampling_frequency) + 1
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    expected_time = np.arange(start_time, end_time, time_window_duration)
    if not np.allclose(expected_time[-1] + time_window_duration, end_time):
        expected_time = expected_time[:-1]
    # Windows are labeled by their center time, not their start.
    expected_time = expected_time + (round(time_window_duration * sampling_frequency) - 1) / (
        2 * sampling_frequency
    )
    m = Multitaper(
        sampling_frequency=sampling_frequency,
        time_series=time_series,
        start_time=start_time,
        time_window_duration=time_window_duration,
    )
    assert np.allclose(m.time, expected_time)


def test_start_time_offsets_window_centers_and_accepts_numpy_scalars():
    """``start_time`` is the time of the first sample; NumPy scalars, 0-d
    arrays (e.g. ``time[0]`` of a float32 time axis), and single-element arrays
    (``time[0]`` of a column time axis, as the tutorials build it) are scalars
    too."""
    expected = 2.5 + (np.arange(2) * 50 + 24.5) / 100
    for start_time in (2.5, np.float32(2.5), np.array(2.5), np.array([2.5]), [2.5]):
        m = Multitaper(
            np.zeros((100, 3, 1)),
            sampling_frequency=100,
            time_window_duration=0.5,
            start_time=start_time,
        )
        assert m.time.shape == (2,)
        np.testing.assert_allclose(to_host(m.time), expected, rtol=1e-6)


@pytest.mark.parametrize(
    "make_transform",
    [
        lambda data, start_time: Multitaper(
            data, sampling_frequency=100, time_window_duration=0.5, start_time=start_time
        ),
        lambda data, start_time: ShortTimeFourierTransform(
            data, sampling_frequency=100, time_window_duration=0.5, start_time=start_time
        ),
        lambda data, start_time: Welch(
            data, sampling_frequency=100, segment_duration=0.5, start_time=start_time
        ),
        lambda data, start_time: MorletWavelet(
            data, sampling_frequency=100, frequencies=[20.0], start_time=start_time
        ),
    ],
    ids=["Multitaper", "ShortTimeFourierTransform", "Welch", "MorletWavelet"],
)
@pytest.mark.parametrize(
    "start_time",
    [np.array([1.0, 2.0, 3.0]), [0.0, 1.0], float("nan"), float("inf")],
    ids=["per-trial-array", "list", "nan", "inf"],
)
def test_start_time_must_be_a_finite_scalar(make_transform, start_time):
    """``time`` is one-dimensional, so a per-trial start time cannot be
    represented; reject it at construction instead of failing in ``time``."""
    with pytest.raises(ValueError, match="start_time must be a finite scalar"):
        make_transform(np.zeros((100, 3, 1)), start_time)


@pytest.mark.parametrize("argument", ["frequencies", "n_cycles"])
def test_morlet_accepts_pandas_series_parameters(argument):
    """A pandas Series has a ``get`` method, but it is a host array-like, not a
    CuPy array; treating it as one called ``Series.get()`` without a key."""
    import pandas as pd

    time_series = np.random.default_rng(52).standard_normal((500, 3, 2))
    values = {"frequencies": [4.0, 8.0], "n_cycles": [5.0, 7.0]}
    as_list = MorletWavelet(time_series, 250, **values).fft()
    values[argument] = pd.Series(values[argument])
    as_series = MorletWavelet(time_series, 250, **values).fft()
    np.testing.assert_array_equal(to_host(as_series), to_host(as_list))


def test_morlet_start_time_accepts_a_single_element_array():
    """MorletWavelet takes the same start_time as the windowed transforms, so
    the ``time[0]`` of a column time axis offsets its sample times."""
    morlet = MorletWavelet(
        np.zeros((100, 3, 1)),
        sampling_frequency=100,
        frequencies=[20.0],
        start_time=np.array([2.5]),
    )
    assert morlet.start_time == 2.5
    np.testing.assert_allclose(to_host(morlet.time)[0], 2.5)


def test_tapers():
    n_time_samples, n_trials, n_signals = 100, 10, 2
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(time_series, sampling_frequency=1000, is_low_bias=False)
    assert m.tapers.shape == (n_time_samples, m.n_tapers)

    # Custom tapers span the whole (100-sample) window and are used as given.
    custom_tapers = np.random.default_rng(303).standard_normal((n_time_samples, 3))
    m = Multitaper(time_series, sampling_frequency=1000, tapers=custom_tapers)
    np.testing.assert_array_equal(to_host(m.tapers), custom_tapers)
    assert m.fft().shape == (1, n_trials, 3, m.n_fft_samples, n_signals)


@pytest.mark.parametrize(
    ("eigenvalues", "expected_kept"),
    [
        (np.array([0.95, 0.95, 0.95]), [0, 1, 2]),
        # The low-bias mask, not a prefix: the middle taper is dropped.
        (np.array([0.95, 0.8, 0.95]), [0, 2]),
        # No taper passes the threshold: keep only the most concentrated one.
        (np.array([0.5, 0.85, 0.7]), [1]),
    ],
)
def test__get_low_bias_tapers(eigenvalues, expected_kept):
    tapers = np.arange(3 * 100, dtype=float).reshape((3, 100))  # distinct rows
    falls_back = not np.any(eigenvalues > 0.9)
    # The fallback keeps a poorly concentrated taper, so it must be announced.
    with pytest.warns(UserWarning, match="lowest-bias taper") if falls_back else nullcontext():
        filtered_tapers, filtered_eigenvalues = _get_low_bias_tapers(
            to_device(tapers), to_device(eigenvalues)
        )
    np.testing.assert_array_equal(to_host(filtered_tapers), tapers[expected_kept])
    np.testing.assert_array_equal(to_host(filtered_eigenvalues), eigenvalues[expected_kept])


@pytest.mark.parametrize(
    ("n_time_samples", "time_halfbandwidth_product", "n_tapers"),
    [(1000, 3, 5), (31, 6, 4), (31, 7, 4)],
)
def test_dpss_windows(n_time_samples, time_halfbandwidth_product, n_tapers):
    tapers, eigenvalues = dpss_windows(
        n_time_samples, time_halfbandwidth_product, n_tapers, is_low_bias=False
    )
    nitime_tapers, nitime_eigenvalues = nitime_dpss_windows(
        n_time_samples, time_halfbandwidth_product, n_tapers
    )
    assert np.allclose(np.sum(tapers**2, axis=1), 1.0)
    assert np.allclose(tapers, nitime_tapers)
    assert np.allclose(eigenvalues, nitime_eigenvalues)


def test__multitaper_fft():
    n_windows, n_trials, n_time_samples, n_tapers, n_fft_samples = (2, 10, 100, 3, 100)
    sampling_frequency = 1000
    time_series = np.ones((n_windows, n_trials, n_time_samples))
    tapers = np.ones((n_time_samples, n_tapers))

    fourier_coefficients = to_host(
        _multitaper_fft(
            to_device(tapers), to_device(time_series), n_fft_samples, sampling_frequency
        )
    )
    assert fourier_coefficients.shape == (n_windows, n_trials, n_fft_samples, n_tapers)
    # All-ones data under all-ones tapers is a constant, so every window, trial
    # and taper has a single DC coefficient n_time_samples / sampling_frequency.
    expected = np.zeros(n_fft_samples)
    expected[0] = n_time_samples / sampling_frequency
    np.testing.assert_allclose(
        fourier_coefficients,
        np.broadcast_to(
            expected[np.newaxis, np.newaxis, :, np.newaxis], fourier_coefficients.shape
        ),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("n_time_samples", "n_fft_samples"), [(100, 100), (101, 101), (100, 128), (100, 257)]
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_multitaper_fft_real_input_rfft_path(
    monkeypatch, n_time_samples, n_fft_samples, dtype
):
    """The GPU branch (rfft + exact conjugate mirror) matches the full FFT.

    ``ON_GPU`` is forced on so the branch also runs on the CPU backend. Its
    output must equal the complex FFT up to rounding, keep the dtype, and be
    exactly conjugate-symmetric so minimum_phase_decomposition's exact check
    takes the half-spectrum path. Odd and even lengths and zero padding cover
    the Nyquist bin and the mirror's slice bounds.
    """
    from spectral_connectivity import transforms

    rng = np.random.default_rng(0)
    time_series = rng.standard_normal((2, 3, 2, n_time_samples)).astype(dtype)
    tapers = rng.standard_normal((n_time_samples, 3)).astype(dtype)
    expected = np.fft.fft(time_series[..., np.newaxis] * tapers, n=n_fft_samples, axis=-2)
    expected /= 1000.0

    monkeypatch.setattr(transforms, "ON_GPU", True)
    coefficients = to_host(
        _multitaper_fft(to_device(tapers), to_device(time_series), n_fft_samples, 1000.0)
    )

    assert coefficients.dtype == np.result_type(dtype, np.complex64)
    assert coefficients.shape == expected.shape
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(coefficients, expected, rtol=rtol, atol=rtol * 1e-2)
    mirrored = np.conj(coefficients[..., (-np.arange(n_fft_samples)) % n_fft_samples, :])
    np.testing.assert_array_equal(coefficients, mirrored)


@pytest.mark.parametrize("n_fft_samples", [100, 101])
def test_multitaper_fft_rfft_path_zeroes_self_mirrored_imaginary_parts(
    monkeypatch, n_fft_samples
):
    """cuFFT's rfft can leave ~1e-15 in the imaginary part of the zero and
    Nyquist bins, which are their own mirrors; they must come out exactly real so
    the spectrum stays exactly conjugate-symmetric (else the Wilson factorization
    silently falls back to its slower two-sided path)."""
    from spectral_connectivity import transforms
    from spectral_connectivity.minimum_phase_decomposition import _is_conjugate_symmetric

    real_rfft = transforms.rfft
    monkeypatch.setattr(transforms, "ON_GPU", True)
    monkeypatch.setattr(
        transforms, "rfft", lambda *args, **kwargs: real_rfft(*args, **kwargs) + 1e-15j
    )
    rng = np.random.default_rng(2)
    time_series = to_device(rng.standard_normal((1, 2, 3, n_fft_samples)))
    tapers = to_device(rng.standard_normal((n_fft_samples, 2)))
    coefficients = _multitaper_fft(tapers, time_series, n_fft_samples, 1000.0)

    host = to_host(coefficients)
    assert (host[..., 0, :].imag == 0).all()
    if n_fft_samples % 2 == 0:
        assert (host[..., n_fft_samples // 2, :].imag == 0).all()
    # (..., n_fft, n_tapers, 1): frequency on axis -3, where the check expects it.
    assert _is_conjugate_symmetric(coefficients[..., xp.newaxis])


def test_multitaper_fft_complex_input_keeps_full_fft(monkeypatch):
    """Complex input has no conjugate symmetry, so it must take the full FFT."""
    from spectral_connectivity import transforms

    rng = np.random.default_rng(1)
    time_series = rng.standard_normal((1, 2, 2, 64)) + 1j * rng.standard_normal((1, 2, 2, 64))
    tapers = rng.standard_normal((64, 2))
    expected = np.fft.fft(time_series[..., np.newaxis] * tapers, axis=-2) / 500.0

    monkeypatch.setattr(transforms, "ON_GPU", True)
    coefficients = to_host(
        _multitaper_fft(to_device(tapers), to_device(time_series), 64, 500.0)
    )
    np.testing.assert_allclose(coefficients, expected, rtol=1e-12, atol=1e-15)


def test_multitaper_real_input_is_exactly_conjugate_symmetric():
    """On either backend, real input gives exactly conjugate-symmetric coefficients.

    cuFFT's complex FFT is symmetric only to rounding, which used to send every
    GPU Wilson factorization down the slower two-sided path.
    """
    from spectral_connectivity.minimum_phase_decomposition import _is_conjugate_symmetric

    rng = np.random.default_rng(2)
    multitaper = Multitaper(
        rng.standard_normal((1000, 3, 4)),
        sampling_frequency=1000,
        time_window_duration=0.25,
        n_fft_samples=300,
    )
    connectivity = Connectivity.from_transform(multitaper)
    assert _is_conjugate_symmetric(connectivity._expectation_cross_spectral_matrix())


def test_fft():
    n_time_samples, n_trials, n_signals, n_windows = 100, 10, 2, 1
    time_series = np.zeros((n_time_samples, n_trials, n_signals))
    m = Multitaper(sampling_frequency=1000, time_series=time_series)
    coefficients = to_host(m.fft())
    assert coefficients.shape == (
        n_windows,
        n_trials,
        m.tapers.shape[1],
        m.n_fft_samples,
        n_signals,
    )
    np.testing.assert_array_equal(coefficients, 0)

    # An all-ones input is pure DC, which the default constant detrend removes...
    ones = np.ones((n_time_samples, n_trials, n_signals))
    np.testing.assert_allclose(
        to_host(Multitaper(ones, sampling_frequency=1000).fft()), 0, atol=1e-12
    )
    # ...and without detrending each taper's coefficients are the taper's own
    # transform over 1 / sampling_frequency, identical for every trial and signal.
    sampling_frequency = 1000
    m = Multitaper(ones, sampling_frequency=sampling_frequency, detrend_type=None)
    expected = np.fft.fft(to_host(m.tapers), n=m.n_fft_samples, axis=0).T / sampling_frequency
    coefficients = to_host(m.fft())
    np.testing.assert_allclose(
        coefficients,
        np.broadcast_to(
            expected[np.newaxis, np.newaxis, :, :, np.newaxis], coefficients.shape
        ),
        rtol=1e-10,
        atol=1e-12,
    )


_EVERY_TRANSFORM = pytest.mark.parametrize(
    "construct",
    [
        lambda x: Multitaper(x, sampling_frequency=1000),
        lambda x: ShortTimeFourierTransform(x, sampling_frequency=1000),
        lambda x: Welch(x, sampling_frequency=1000, n_time_samples_per_segment=50),
        lambda x: MorletWavelet(
            x, sampling_frequency=1000, frequencies=np.array([50.0, 100.0])
        ),
    ],
    ids=["Multitaper", "ShortTimeFourierTransform", "Welch", "MorletWavelet"],
)


@_EVERY_TRANSFORM
@pytest.mark.parametrize(
    "dims",
    [("trial", "time", "signal"), ("time", "channel", "epoch"), ("unit", "samples", "run")],
    ids="-".join,
)
def test_transforms_refuse_a_dataarray_whose_dimension_names_contradict_its_axes(
    construct, dims
):
    """A transform reads its input by position, as (time, trial, signal). A
    labeled input whose names put a role on another axis would be transformed
    along the wrong one without any sign of it, so it is refused; the message
    names each misplaced dimension and both ways out."""
    labeled = xr.DataArray(np.random.default_rng(43).standard_normal((40, 100, 2)), dims=dims)
    with pytest.raises(
        ValueError,
        match=r"(?s)reads .* by position.*transpose.*\.values.*multitaper_connectivity",
    ):
        construct(labeled)


@pytest.mark.parametrize(
    ("dims", "advice"),
    [
        (("trial", "time", "signal"), "time_series.transpose('time', 'trial', 'signal')"),
        # Two named roles leave the third dimension for the remaining one.
        (("run", "time", "signal"), "time_series.transpose('time', 'run', 'signal')"),
        (("dim_0", "trial", "time"), "time_series.transpose('time', 'trial', 'dim_0')"),
        # One named role leaves two axes unassigned, so no call can be spelled out.
        (("dim_0", "dim_1", "time"), "Transpose it to (time, trial, signal) order"),
        # Nor when two names claim one role, or the remaining one is a frequency axis.
        (("time", "samples", "trial"), "Transpose it to (time, trial, signal) order"),
        (("time", "signal", "frequency"), "Transpose it to (time, trial, signal) order"),
    ],
    ids=lambda value: "-".join(value) if isinstance(value, tuple) else None,
)
def test_axis_order_error_spells_out_only_the_transpose_the_names_determine(dims, advice):
    """The suggested call must run as written: a placeholder such as
    ``time_dim`` is not a variable the user has."""
    labeled = xr.DataArray(np.zeros((40, 100, 2)), dims=dims)
    with pytest.raises(ValueError, match="reads time_series by position") as error:
        Multitaper(labeled, sampling_frequency=1000)
    assert advice in str(error.value)
    assert "time_dim" not in str(error.value)
    assert "None" not in str(error.value)


def test_axis_order_check_applies_to_labeled_arrays_only():
    """A Dataset has dimension names but is not an array: it gets xarray's own
    refusal to become one, not a failure inside the axis-order check."""
    dataset = xr.Dataset({"lfp": (("trial", "time", "signal"), np.zeros((4, 100, 2)))})
    with pytest.raises(TypeError, match="Dataset"):
        Multitaper(dataset, sampling_frequency=1000)


@_EVERY_TRANSFORM
@pytest.mark.parametrize(
    "dims",
    [
        ("time", "trial", "signal"),
        ("samples", "epochs", "channels"),
        ("dim_0", "dim_1", "dim_2"),
        ("time", "session", "signal"),
    ],
    ids="-".join,
)
def test_transforms_read_a_dataarray_whose_names_agree_with_its_axes_by_position(
    construct, dims
):
    """Names in the transform's own order, and names that say nothing about
    the role of an axis, leave the input read as the same array."""
    time_series = np.random.default_rng(44).standard_normal((100, 4, 2))
    labeled = xr.DataArray(time_series, dims=dims)
    np.testing.assert_array_equal(
        to_host(construct(labeled).fft()), to_host(construct(time_series).fft())
    )


@pytest.mark.parametrize(
    "construct",
    [
        lambda x: Multitaper(sampling_frequency=1000, time_series=x),
        lambda x: ShortTimeFourierTransform(x, sampling_frequency=1000),
        lambda x: Welch(x, sampling_frequency=1000, n_time_samples_per_segment=50),
    ],
    ids=["Multitaper", "ShortTimeFourierTransform", "Welch"],
)
def test_windowed_transforms_require_3d_input(construct):
    """Non-3-D input fails with a message showing how to reshape it; nested
    lists are converted like arrays."""
    rng = np.random.default_rng(42)
    time_series = rng.standard_normal((100, 2, 2))
    np.testing.assert_array_equal(
        to_host(construct(time_series.tolist()).fft()), to_host(construct(time_series).fft())
    )
    with pytest.raises(ValueError, match=r"Expected 3D array.*got 1D"):
        construct(rng.standard_normal(100))
    with pytest.raises(
        ValueError, match=r"(?s)Expected 3D array.*got 2D.*prepare_time_series"
    ):
        construct(rng.standard_normal((100, 5)))
    with pytest.raises(ValueError, match=r"Expected 3D array.*got 4D"):
        construct(rng.standard_normal((100, 10, 5, 3)))
    assert construct(rng.standard_normal((100, 10, 5))).fft().ndim == 5


def test_prepare_time_series_single_trial():
    """Test helper function for converting 2D (time, signals) to 3D."""
    rng = np.random.default_rng(42)
    from spectral_connectivity.transforms import prepare_time_series

    # Case 1: Single trial with multiple signals
    time_series_2d = rng.standard_normal((100, 5))  # 100 time points, 5 signals
    result = prepare_time_series(time_series_2d, axis="signals")
    assert result.shape == (100, 1, 5)  # (n_time, 1 trial, n_signals)

    # Verify data is preserved
    assert np.allclose(result[:, 0, :], time_series_2d)


def test_prepare_time_series_single_signal():
    """Test helper function for converting 2D (time, trials) to 3D."""
    rng = np.random.default_rng(42)
    from spectral_connectivity.transforms import prepare_time_series

    # Case 2: Multiple trials with single signal
    time_series_2d = rng.standard_normal((100, 10))  # 100 time points, 10 trials
    result = prepare_time_series(time_series_2d, axis="trials")
    assert result.shape == (100, 10, 1)  # (n_time, n_trials, 1 signal)

    # Verify data is preserved
    assert np.allclose(result[:, :, 0], time_series_2d)


def test_prepare_time_series_1d():
    """Test helper function for converting 1D (time,) to 3D."""
    rng = np.random.default_rng(42)
    from spectral_connectivity.transforms import prepare_time_series

    # 1D input: single trial, single signal
    time_series_1d = rng.standard_normal(100)
    result = prepare_time_series(time_series_1d)
    assert result.shape == (100, 1, 1)  # (n_time, 1 trial, 1 signal)

    # Verify data is preserved
    assert np.allclose(result[:, 0, 0], time_series_1d)


def test_prepare_time_series_3d_passthrough():
    """Test that prepare_time_series passes through 3D arrays unchanged."""
    rng = np.random.default_rng(42)
    from spectral_connectivity.transforms import prepare_time_series

    # 3D input should be returned unchanged
    time_series_3d = rng.standard_normal((100, 10, 5))
    result = prepare_time_series(time_series_3d)
    assert result.shape == (100, 10, 5)
    assert np.allclose(result, time_series_3d)


def test_prepare_time_series_invalid_axis():
    """Test that prepare_time_series raises error for invalid axis."""
    rng = np.random.default_rng(42)
    from spectral_connectivity.transforms import prepare_time_series

    time_series_2d = rng.standard_normal((100, 5))
    with pytest.raises(ValueError, match=r"axis must be.*'signals'.*'trials'"):
        prepare_time_series(time_series_2d, axis="invalid")


def test_prepare_time_series_requires_axis_for_2d():
    """Test that prepare_time_series requires axis parameter for 2D input."""
    rng = np.random.default_rng(42)
    from spectral_connectivity.transforms import prepare_time_series

    time_series_2d = rng.standard_normal((100, 5))
    with pytest.raises(ValueError, match=r"For 2D input.*must specify.*axis.*parameter"):
        prepare_time_series(time_series_2d)


def test_multitaper_dimension_consistency():
    """Test that Multitaper produces consistent output for properly shaped 3D input."""
    rng = np.random.default_rng(42)
    n_time_samples, n_trials, n_signals = 100, 10, 5
    time_series = rng.standard_normal((n_time_samples, n_trials, n_signals))

    m = Multitaper(time_series=time_series, sampling_frequency=1000)

    # Check that properties report correct dimensions
    assert m.n_signals == n_signals
    assert m.n_trials == n_trials

    # Check that FFT output has correct shape
    fft_result = m.fft()
    assert fft_result.shape[1] == n_trials  # trials dimension
    assert fft_result.shape[4] == n_signals  # signals dimension


# Parameter validation


def test_multitaper_rejects_negative_sampling_freq():
    """Test that Multitaper rejects negative sampling frequencies."""
    rng = np.random.default_rng(42)
    time_series = rng.standard_normal((100, 1, 1))

    with pytest.raises(ValueError, match=r"sampling_frequency must be finite"):
        Multitaper(time_series=time_series, sampling_frequency=-1000)

    with pytest.raises(ValueError, match=r"sampling_frequency must be finite"):
        Multitaper(time_series=time_series, sampling_frequency=0)


def test_multitaper_rejects_invalid_time_halfbandwidth():
    """Test that Multitaper rejects invalid time_halfbandwidth_product values."""
    rng = np.random.default_rng(42)
    time_series = rng.standard_normal((100, 1, 1))

    # Test negative value
    with pytest.raises(ValueError, match=r"time_halfbandwidth_product.*must be at least 1"):
        Multitaper(
            sampling_frequency=1000, time_series=time_series, time_halfbandwidth_product=-1
        )

    # Test zero
    with pytest.raises(ValueError, match=r"time_halfbandwidth_product.*must be at least 1"):
        Multitaper(
            sampling_frequency=1000, time_series=time_series, time_halfbandwidth_product=0
        )

    # Test value less than 1
    with pytest.raises(ValueError, match=r"time_halfbandwidth_product.*must be at least 1"):
        Multitaper(
            sampling_frequency=1000, time_series=time_series, time_halfbandwidth_product=0.5
        )


def test_multitaper_rejects_negative_time_window_duration():
    """Test that Multitaper rejects negative time_window_duration."""
    rng = np.random.default_rng(42)
    time_series = rng.standard_normal((100, 1, 1))

    with pytest.raises(ValueError, match=r"time_window_duration.*must be positive"):
        Multitaper(
            time_series=time_series,
            sampling_frequency=1000,
            time_window_duration=-0.5,
        )

    with pytest.raises(ValueError, match=r"time_window_duration.*must be positive"):
        Multitaper(time_series=time_series, sampling_frequency=1000, time_window_duration=0)


def test_multitaper_rejects_negative_time_window_step():
    """Test that Multitaper rejects negative time_window_step."""
    rng = np.random.default_rng(42)
    time_series = rng.standard_normal((100, 1, 1))

    with pytest.raises(ValueError, match=r"time_window_step.*must be positive"):
        Multitaper(time_series=time_series, sampling_frequency=1000, time_window_step=-0.1)

    with pytest.raises(ValueError, match=r"time_window_step.*must be positive"):
        Multitaper(time_series=time_series, sampling_frequency=1000, time_window_step=0)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_multitaper_warns_on_nan_input(bad_value):
    """Multitaper warns for NaN or Inf input, naming the affected trials and
    signals, and saying the values propagate and how to find them."""
    time_series = np.random.default_rng(42).standard_normal((100, 3, 4))
    time_series[50, 1, 2] = bad_value
    time_series[60, 2, 0] = bad_value

    with pytest.warns(
        UserWarning,
        match=re.escape(
            "time_series contains 2 NaN or infinite values (0-based indices: trials "
            "[1, 2], signals [0, 2])"
        ),
    ) as record:
        Multitaper(time_series=time_series, sampling_frequency=1000)
    message = str(record[0].message)
    assert "propagate to the outputs" in message
    assert "canonical_coherence and global_coherence raise a ValueError instead" in message
    assert "np.argwhere(~np.isfinite(x))" in message


_NONFINITE = np.random.default_rng(43).standard_normal((400, 2, 3))
_NONFINITE[10, 1, 0] = np.nan
_NONFINITE[200, 0, 2] = np.inf


# The wrapper's measures include one (weighted_phase_lag_index) whose
# arithmetic on Inf raised NumPy's "invalid value encountered in divide".
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda: multitaper_connectivity(
                _NONFINITE, 1000, method=["power", "weighted_phase_lag_index"]
            ),
            id="wrapper",
        ),
        pytest.param(
            lambda: Connectivity.from_transform(Multitaper(_NONFINITE, 1000)),
            id="Multitaper",
        ),
        pytest.param(
            lambda: Connectivity.from_transform(
                ShortTimeFourierTransform(_NONFINITE, 1000, n_time_samples_per_window=100)
            ),
            id="STFT",
        ),
        pytest.param(
            lambda: Connectivity.from_transform(
                Welch(_NONFINITE, 1000, n_time_samples_per_segment=100)
            ),
            id="Welch",
        ),
    ],
)
def test_nonfinite_time_series_warns_once(call):
    """NaN or Inf in a time series gives the transform's one warning, without
    the coefficients' restatement of it or NumPy RuntimeWarnings about the
    values it propagates."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()
    assert [str(w.message).split(" (")[0] for w in record] == [
        "time_series contains 2 NaN or infinite values"
    ]


def test_nonfinite_coefficients_from_another_transform_still_warn():
    """Connectivity.from_transform drops the coefficients' warning only after
    this package's transforms warned about their input; for any other
    transform it is the only sign of the NaN."""
    transform = Multitaper(np.random.default_rng(44).standard_normal((100, 1, 2)), 1000)
    coefficients = transform.fft()
    coefficients[0, 0, 0, 1, 0] = np.nan

    class NonFiniteTransform:
        frequencies = transform.frequencies
        time = transform.time

        def fft(self):
            return coefficients.copy()

    with pytest.warns(UserWarning, match=r"fourier_coefficients contains NaN or Inf"):
        Connectivity.from_transform(NonFiniteTransform())


def test_fft_without_the_finite_flag_works():
    """A subclass from outside the package whose constructor does not record
    whether its time series is finite still transforms (as if it were)."""
    series = np.random.default_rng(45).standard_normal((100, 1, 2))
    transform = Multitaper(series, 1000)
    expected = to_host(transform.fft())
    del transform._time_series_is_finite
    np.testing.assert_array_equal(to_host(transform.fft()), expected)


_RNG = np.random.default_rng(42)
_WITH_NAN = _RNG.standard_normal((100, 1, 1))
_WITH_NAN[50, 0, 0] = np.nan
_TRANSPOSED = _RNG.standard_normal((10, 1, 100))  # fewer time points than signals
_TRIALS_FIRST = _RNG.standard_normal((20, 200, 3))  # (trials, time, signals)
_LONG = _RNG.standard_normal((1000, 1, 1))
_TWO_SIGNALS = _RNG.standard_normal((4000, 1, 2))
_GAP = {"time_window_duration": 0.5, "time_window_step": 1.0}
_GAP_IN_SAMPLES = {"n_time_samples_per_window": 100, "n_time_samples_per_step": 150}
_LARGE_NW = {"time_halfbandwidth_product": 11}
_POWER = {"method": "power"}
# One iteration with an unreachable tolerance cannot converge.
_UNCONVERGED = {
    "time_halfbandwidth_product": 4,
    "taper_weighting": "adaptive",
    "adaptive_max_iterations": 1,
    "adaptive_tolerance": 1e-15,
}
_SHORT_SMOOTHING = {"frequencies": [10.0, 40.0], "n_cycles": 7, "smoothing_time": 0.1}
_BOTH_TARGETS = {
    "sampling_frequency": 1000,
    "signal_duration": 2.0,
    "frequency_resolution": 5.0,
    "desired_n_tapers": 7,
}
_ONE_TAPER = {
    "sampling_frequency": 1000,
    "signal_duration": 2.0,
    "frequency_resolution": 4.0,
}
_NAN_MESSAGE = "NaN or infinite value"
_TRANSPOSED_MESSAGE = "data may be transposed"
_TRIALS_FIRST_MESSAGE = "20 time points but 200 trials"
_GAP_MESSAGE = "creates gaps"
_LARGE_NW_MESSAGE = "unusually large"
_ADAPTIVE_MESSAGE = "did not converge"


# Each call is written here, in the user's code, on the line of its lambda,
# which is the line every warning must name. Welch and the wrapper build their
# transforms inside the package. A Welch step never exceeds its segment, and
# Welch has no NW.
@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(lambda: Multitaper(_WITH_NAN, 1000), _NAN_MESSAGE, id="Multitaper-nan"),
        pytest.param(
            lambda: Multitaper(_TRANSPOSED, 1000),
            _TRANSPOSED_MESSAGE,
            id="Multitaper-transposed",
        ),
        pytest.param(
            lambda: Multitaper(_LONG, 1000, **_GAP), _GAP_MESSAGE, id="Multitaper-gap"
        ),
        pytest.param(
            lambda: Multitaper(_LONG, 1000, **_LARGE_NW),
            _LARGE_NW_MESSAGE,
            id="Multitaper-large_nw",
        ),
        pytest.param(
            lambda: ShortTimeFourierTransform(_WITH_NAN, 1000), _NAN_MESSAGE, id="STFT-nan"
        ),
        pytest.param(
            lambda: ShortTimeFourierTransform(_TRANSPOSED, 1000),
            _TRANSPOSED_MESSAGE,
            id="STFT-transposed",
        ),
        pytest.param(
            lambda: ShortTimeFourierTransform(_LONG, 1000, **_GAP), _GAP_MESSAGE, id="STFT-gap"
        ),
        pytest.param(
            lambda: ShortTimeFourierTransform(_LONG, 1000, **_GAP_IN_SAMPLES),
            _GAP_MESSAGE,
            id="STFT-gap_in_samples",
        ),
        pytest.param(
            lambda: Welch(_WITH_NAN, 1000, n_time_samples_per_segment=4),
            _NAN_MESSAGE,
            id="Welch-nan",
        ),
        pytest.param(
            lambda: Welch(_TRANSPOSED, 1000, n_time_samples_per_segment=4),
            _TRANSPOSED_MESSAGE,
            id="Welch-transposed",
        ),
        pytest.param(
            lambda: Multitaper(_TRIALS_FIRST, 1000),
            _TRIALS_FIRST_MESSAGE,
            id="Multitaper-trials_first",
        ),
        pytest.param(
            lambda: ShortTimeFourierTransform(_TRIALS_FIRST, 1000),
            _TRIALS_FIRST_MESSAGE,
            id="STFT-trials_first",
        ),
        pytest.param(
            lambda: Welch(_TRIALS_FIRST, 1000, n_time_samples_per_segment=10),
            _TRIALS_FIRST_MESSAGE,
            id="Welch-trials_first",
        ),
        pytest.param(
            lambda: MorletWavelet(_TRIALS_FIRST, 1000, frequencies=[300.0], n_cycles=3),
            _TRIALS_FIRST_MESSAGE,
            id="MorletWavelet-trials_first",
        ),
        pytest.param(
            lambda: MorletWavelet(_TRANSPOSED, 1000, frequencies=[300.0], n_cycles=3),
            _TRANSPOSED_MESSAGE,
            id="MorletWavelet-transposed",
        ),
        pytest.param(
            lambda: multitaper_connectivity(_TRIALS_FIRST, 1000, **_POWER),
            _TRIALS_FIRST_MESSAGE,
            id="wrapper-trials_first",
        ),
        pytest.param(
            lambda: multitaper_connectivity(_WITH_NAN, 1000, **_POWER),
            _NAN_MESSAGE,
            id="wrapper-nan",
        ),
        pytest.param(
            lambda: multitaper_connectivity(_TRANSPOSED, 1000, **_POWER),
            _TRANSPOSED_MESSAGE,
            id="wrapper-transposed",
        ),
        pytest.param(
            lambda: multitaper_connectivity(_LONG, 1000, **_POWER, **_GAP),
            _GAP_MESSAGE,
            id="wrapper-gap",
        ),
        pytest.param(
            lambda: multitaper_connectivity(_LONG, 1000, **_POWER, **_LARGE_NW),
            _LARGE_NW_MESSAGE,
            id="wrapper-large_nw",
        ),
        pytest.param(
            lambda: Multitaper(_TWO_SIGNALS, 256, **_UNCONVERGED).fft(),
            _ADAPTIVE_MESSAGE,
            id="Multitaper-adaptive_not_converged",
        ),
        pytest.param(
            lambda: multitaper_connectivity(_TWO_SIGNALS, 256, **_POWER, **_UNCONVERGED),
            _ADAPTIVE_MESSAGE,
            id="wrapper-adaptive_not_converged",
        ),
        pytest.param(
            lambda: dpss_windows(100, 0.5, 1),
            "lowest-bias taper",
            id="dpss_windows-no_low_bias_taper",
        ),
        pytest.param(
            lambda: Welch(_LONG, 30000), "default segment length", id="Welch-default_segment"
        ),
        pytest.param(
            lambda: MorletWavelet(_TWO_SIGNALS, 1000.0, **_SHORT_SMOOTHING),
            "shorter than 4 wavelet standard deviations",
            id="MorletWavelet-short_smoothing",
        ),
        pytest.param(
            lambda: suggest_parameters(**_BOTH_TARGETS),
            "were specified",
            id="suggest_parameters-both_targets",
        ),
        pytest.param(
            lambda: suggest_parameters(**_ONE_TAPER),
            "leaves 1 taper",
            id="suggest_parameters-one_taper",
        ),
    ],
)
def test_warnings_point_at_the_users_call(call, message):
    """Each warning is a UserWarning that names the user's line, not package internals."""
    # Record every warning: some calls warn about more than one thing.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()
    matching = [
        (w.category, w.filename, w.lineno) for w in record if message in str(w.message)
    ]
    assert matching == [(UserWarning, __file__, call.__code__.co_firstlineno)]


@pytest.mark.parametrize(
    ("shape", "advice", "time_first"),
    [
        # (trials, time, signals), also with more signals than trials
        ((20, 2000, 3), "time_series.transpose(1, 0, 2)", (2000, 20, 3)),
        ((20, 2000, 32), "time_series.transpose(1, 0, 2)", (2000, 20, 32)),
        # (trials, signals, time), as MNE's epochs.get_data()
        ((60, 32, 201), "time_series.transpose(2, 0, 1)", (201, 60, 32)),
        ((5, 64, 1000), "time_series.transpose(2, 0, 1)", (1000, 5, 64)),
        # the same, with more channels than time samples
        ((50, 306, 201), "time_series.transpose(2, 0, 1)", (201, 50, 306)),
        # (signals, trials, time)
        ((3, 500, 200), "time_series.T", (200, 500, 3)),
        ((32, 60, 201), "time_series.T", (201, 60, 32)),
        ((3, 1, 2000), "time_series.T", (2000, 1, 3)),
    ],
)
def test_layout_warning_s_advice_puts_time_first(shape, advice, time_first):
    """The transpose the warning shows for each order gives (time, trials,
    signals). ``time_series.T`` alone would turn MNE's order into (time,
    signals, trials), which is as wrong and no longer warned about."""
    time_series = np.zeros(shape)
    # Its windows may be as short as 2 samples; Multitaper's tapers need more.
    with pytest.warns(UserWarning, match="Your time series has only") as record:
        ShortTimeFourierTransform(time_series, 1000)
    (warning,) = record
    assert f">>> time_series = {advice}\n" in str(warning.message)
    assert eval(advice, {"time_series": time_series}).shape == time_first


@pytest.mark.parametrize("shape", [(100, 999, 2), (100, 1, 2), (64, 5, 64)])
def test_many_short_trials_are_not_warned_about(shape):
    """Fewer than 10 trials per time sample is an ordinary epoched recording,
    and as many signals as time samples a possible one."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Multitaper(np.ones(shape), 1000)


_TRIALS_FIRST = np.random.default_rng(0).standard_normal((20, 200, 3))


@pytest.mark.parametrize(
    ("shape", "shown"),
    [
        ((20, 200, 3), ["transpose(1, 0, 2)"]),
        ((20, 200, 20), ["transpose(1, 0, 2)"]),
        ((10, 5, 100), ["transpose(2, 0, 1)", "T"]),
        ((10, 10, 100), ["transpose(2, 0, 1)", "T"]),
    ],
)
def test_layout_warning_shows_only_orders_the_lengths_allow(shape, shown):
    """Advice for another order would put a short axis on time."""
    with pytest.warns(UserWarning, match="Your time series has only") as record:
        ShortTimeFourierTransform(np.zeros(shape), 1000)
    message = str(record[0].message)
    assert re.findall(r">>> time_series = time_series\.(.+)", message) == shown


def test_layout_warning_covers_a_2d_array():
    with pytest.warns(UserWarning, match=r"\(n_signals, n_time_samples\) or"):
        multitaper_connectivity(np.zeros((10, 100)), 1000, method="power")


@pytest.mark.parametrize("artifact_samples", ["nonfinite", np.zeros((20, 200), dtype=bool)])
def test_layout_warning_with_artifact_samples(artifact_samples):
    with pytest.warns(UserWarning, match="Your time series has only"):
        Multitaper(_TRIALS_FIRST, 1000, artifact_samples=artifact_samples)


def test_morlet_layout_warning_with_smoothing():
    with pytest.warns(UserWarning, match="Your time series has only"):
        MorletWavelet(
            _TRIALS_FIRST, 1000, frequencies=[300.0], n_cycles=3, smoothing_time=0.01
        )


def test_morlet_that_fails_does_not_warn_first():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="smoothing_time is longer"):
            MorletWavelet(
                _TRIALS_FIRST, 1000, frequencies=[300.0], n_cycles=3, smoothing_time=5
            )
    assert record == []


@pytest.mark.parametrize("fails", [False, True])
def test_dataarray_call_does_not_silence_a_later_layout_warning(fails):
    """The named axes vouch for one call only, also when it raises."""
    labeled = xr.DataArray(_TRIALS_FIRST, dims=("time", "trial", "signal"))
    if fails:
        with pytest.raises(ValueError, match="n_tapers"):
            multitaper_connectivity(labeled, 1000, method="power", n_tapers=0)
    else:
        multitaper_connectivity(labeled, 1000, method="power")
    with pytest.warns(UserWarning, match="Your time series has only"):
        Multitaper(_TRIALS_FIRST, 1000)


@pytest.mark.parametrize("n_trials_and_signals", [(300, 2), (2, 40)])
def test_layout_is_not_questioned_when_dimension_names_give_it(n_trials_and_signals):
    """multitaper_connectivity puts a DataArray's axes in order by name, so few
    time samples are no sign of a wrong order; the bare array is warned about."""
    n_trials, n_signals = n_trials_and_signals
    data = np.random.default_rng(0).standard_normal((n_trials, 20, n_signals))
    labeled = xr.DataArray(data, dims=("trial", "time", "signal"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = multitaper_connectivity(labeled, 1000, method="power")
    with pytest.warns(UserWarning, match="Your time series has only 20 time points"):
        bare = multitaper_connectivity(data.transpose(1, 0, 2), 1000, method="power")
    np.testing.assert_array_equal(result.values, bare.values)


@pytest.mark.parametrize(
    ("time_series", "kwargs"),
    [
        (_WITH_NAN, {}),
        (_TRANSPOSED, {}),
        (_TRIALS_FIRST, {}),
        (_LONG, _GAP),
        (_LONG, _GAP_IN_SAMPLES),
    ],
    ids=["nan", "transposed", "trials_first", "gap", "gap_in_samples"],
)
def test_stft_that_fails_to_construct_does_not_warn_first(time_series, kwargs):
    """Input warnings come after every check, so an invalid STFT only raises."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="start_time must be a finite scalar"):
            ShortTimeFourierTransform(time_series, 1000, start_time=np.nan, **kwargs)
    assert record == []


@pytest.mark.parametrize(
    "n_tapers",
    [0, -1, True, np.True_, 51],
    ids=["zero", "negative", "bool", "numpy_bool", "above_window"],
)
def test_multitaper_rejects_an_invalid_taper_count_at_construction(n_tapers):
    """An impossible n_tapers fails when the transform is built, not later
    inside fft(); a bool is not a count. The window here is 50 samples."""
    with pytest.raises(ValueError, match="n_tapers"):
        Multitaper(
            np.zeros((500, 2, 2)),
            sampling_frequency=100,
            time_window_duration=0.5,
            n_tapers=n_tapers,
        )


def test_multitaper_reports_the_supplied_taper_count():
    """With custom tapers and no explicit n_tapers, n_tapers is the number of
    taper columns used, not the count NW would imply."""
    mt = Multitaper(np.zeros((100, 1, 2)), sampling_frequency=100, tapers=np.ones((100, 3)))
    assert mt.n_tapers == 3
    assert mt._provenance_metadata()["n_tapers"] == 3
    assert mt.fft().shape[2] == 3
    assert mt.n_tapers == 3
    assert mt._provenance_metadata()["n_tapers"] == 3


def test_multitaper_warns_and_reports_the_tapers_it_uses_when_low_bias_drops_some():
    """At NW = 3 on a 1000-sample window only 5 DPSS tapers have a concentration
    above 0.9, so low-bias filtering keeps 5 of 50 requested. Construction says
    so, and every reported count is the 5 used; the provenance keeps the 50
    requested."""
    data = np.random.default_rng(0).standard_normal((1000, 1, 3))
    with pytest.warns(
        UserWarning, match=r"using 5 of the 50 DPSS tapers you requested \(n_tapers=50\)"
    ) as record:
        mt = Multitaper(data, sampling_frequency=500, n_tapers=50)
    message = str(record[0].message)
    for remedy in (
        "concentration > 0.9",
        "is_low_bias=False",
        "raise time_halfbandwidth_product to about 25.5",
        "pass n_tapers=5",
    ):
        assert remedy in message
    assert mt.n_tapers == 5
    assert mt.fft().shape[2] == 5
    assert "n_tapers=5)" in repr(mt)
    assert re.search(r"Number of tapers:\s+5 \(of 50 requested", mt.summarize_parameters())
    metadata = mt._provenance_metadata()
    assert metadata["n_tapers"] == 5
    assert metadata["requested_n_tapers"] == 50

    # Without low-bias filtering every requested taper is used, silently.
    kept = Multitaper(data, sampling_frequency=500, n_tapers=50, is_low_bias=False)
    assert kept.n_tapers == 50
    assert kept.fft().shape[2] == 50


def test_multitaper_rejects_n_tapers_that_disagrees_with_the_tapers():
    with pytest.raises(ValueError, match="n_tapers"):
        Multitaper(
            np.zeros((100, 1, 2)), sampling_frequency=100, n_tapers=2, tapers=np.ones((100, 3))
        )
    # Agreeing counts, or n_tapers omitted, are accepted.
    Multitaper(
        np.zeros((100, 1, 2)), sampling_frequency=100, n_tapers=3, tapers=np.ones((100, 3))
    )
    Multitaper(np.zeros((100, 1, 2)), sampling_frequency=100, tapers=np.ones((100, 3)))


def test_multitaper_configuration_and_array_snapshots_are_immutable():
    """Derived state cannot become stale through public mutation."""
    source = np.arange(200.0).reshape(100, 1, 2)
    custom_tapers = np.ones((100, 3))
    m = Multitaper(
        source,
        sampling_frequency=100,
        time_halfbandwidth_product=2,
        n_tapers=3,
        tapers=custom_tapers,
    )

    source[0, 0, 0] = -1
    custom_tapers[0, 0] = -1
    assert m.time_series[0, 0, 0] == 0
    assert m.tapers[0, 0] == 1

    if ON_GPU:
        # CuPy has no read-only flag; the properties still return detached copies.
        m.time_series[0, 0, 0] = 99
        m.tapers[0, 0] = 99
    else:
        with pytest.raises(ValueError, match="read-only"):
            m.time_series[0, 0, 0] = 5
        with pytest.raises(ValueError, match="read-only"):
            m.tapers[0, 0] = 5
        exposed_time_series = m.time_series
        exposed_time_series.flags.writeable = True
        exposed_time_series[0, 0, 0] = 99
        exposed_tapers = m.tapers
        exposed_tapers.flags.writeable = True
        exposed_tapers[0, 0] = 99
    assert m.time_series[0, 0, 0] == 0
    assert m.tapers[0, 0] == 1
    with pytest.raises(AttributeError, match="immutable after construction"):
        m.time_halfbandwidth_product = 4
    with pytest.raises(AttributeError, match="immutable after construction"):
        m.sampling_frequency = 200


def test_multitaper_provenance_uses_explicit_backend_neutral_fields():
    """Unrelated public attributes do not silently alter serialized metadata."""
    m = Multitaper(np.zeros((100, 1, 2)), sampling_frequency=100)
    m.unrelated_extension_attribute = 42
    metadata = m._provenance_metadata()

    assert set(metadata) == set(m._PROVENANCE_FIELDS) | {
        "transform",
        "taper_kind",
        "spectral_bandwidth",
        "spectral_bandwidth_definition",
        "spectral_bandwidth_units",
        "requested_n_tapers",
    }
    assert "unrelated_extension_attribute" not in metadata
    assert isinstance(metadata["start_time"], np.ndarray)
    assert metadata["fft_workers"] is None


def test_short_time_fourier_transform_hann_shape_and_peak():
    from scipy.signal import stft

    sampling_frequency = 128
    time = np.arange(256) / sampling_frequency
    signal = np.sin(2 * np.pi * 16 * time)
    noise = np.random.default_rng(400).standard_normal((256, 2))
    data = (signal[:, np.newaxis] + 0.5 * noise)[:, np.newaxis, :]
    transform = ShortTimeFourierTransform(
        data,
        sampling_frequency=sampling_frequency,
        time_window_duration=1,
        time_window_step=0.5,
    )

    coefficients = to_host(transform.fft())
    assert coefficients.shape == (3, 1, 1, 128, 2)
    positive_power = np.abs(coefficients[0, 0, 0, :65, 0]) ** 2
    assert to_host(transform.frequencies)[np.argmax(positive_power)] == pytest.approx(16)
    assert transform.equivalent_noise_bandwidth == pytest.approx(1.5)

    # Per-window one-sided PSD must equal SciPy's periodic-Hann STFT with PSD
    # scaling (|Z|**2 is the two-sided density; interior bins are doubled).
    _, _, scipy_coefficients = stft(
        data[:, 0, :],
        fs=sampling_frequency,
        window="hann",
        nperseg=128,
        noverlap=64,
        detrend="constant",
        return_onesided=True,
        boundary=None,
        padded=False,
        scaling="psd",
        axis=0,
    )  # (n_frequencies, n_signals, n_windows)
    expected_power = np.abs(scipy_coefficients) ** 2
    expected_power[1:-1] *= 2
    power = Connectivity.from_transform(transform).power()  # (n_windows, n_freq, n_signals)
    np.testing.assert_allclose(power, np.moveaxis(expected_power, -1, 0), rtol=1e-10)


def test_welch_packs_segments_on_observation_axis():
    from scipy.signal import welch

    data = np.random.default_rng(401).standard_normal((256, 3, 2))
    transform = Welch(
        data,
        sampling_frequency=128,
        n_time_samples_per_segment=64,
        segment_overlap=0.5,
    )

    assert transform.n_segments == 7
    assert transform.fft().shape == (1, 3, 7, 64, 2)
    assert transform.time.shape == (1,)

    # Averaging segments and trials must reproduce SciPy's periodic-Hann Welch
    # PSD (constant detrend, density scaling, one-sided), averaged over trials.
    expected_frequencies, expected_power = welch(
        data,
        fs=128,
        window="hann",
        nperseg=64,
        noverlap=32,
        detrend="constant",
        scaling="density",
        return_onesided=True,
        axis=0,
    )  # (n_frequencies, n_trials, n_signals)
    connectivity = Connectivity.from_transform(transform)
    np.testing.assert_allclose(connectivity.frequencies, expected_frequencies)
    np.testing.assert_allclose(
        connectivity.power()[0], expected_power.mean(axis=1), rtol=1e-10
    )


def test_morlet_wavelet_tracks_requested_frequency_and_smoothing():
    sampling_frequency = 128
    time = np.arange(256) / sampling_frequency
    signal = np.sin(2 * np.pi * 16 * time)
    data = np.stack((signal, signal), axis=-1)[:, np.newaxis, :]
    with _short_smoothing_window():
        transform = MorletWavelet(
            data,
            sampling_frequency,
            frequencies=np.array([8.0, 16.0, 32.0]),
            n_cycles=5,
            smoothing_time=0.25,
        )

    coefficients = to_host(transform.fft())
    assert coefficients.shape == (8, 1, 32, 3, 2)
    mean_power = np.mean(np.abs(coefficients[..., 0]) ** 2, axis=(0, 1, 2))
    assert to_host(transform.frequencies)[np.argmax(mean_power)] == pytest.approx(16)

    connectivity = Connectivity.from_transform(transform)
    assert connectivity.power().shape[-2] == 3
    np.testing.assert_array_equal(connectivity.frequencies, to_host(transform.frequencies))
    canonical, _ = connectivity.canonical_coherence([0, 1])
    mic, _ = connectivity.maximized_imaginary_coherency([0, 1])
    assert canonical.shape[-3] == 3
    assert mic.shape[-3] == 3
    with pytest.raises(ValueError, match="full two-sided spectrum"):
        connectivity.pairwise_spectral_granger_prediction()


def test_morlet_power_matches_multitaper_one_sided_psd_on_white_noise():
    """Both transforms report the one-sided PSD (2 * variance / fs) of white
    noise, so wavelet and multitaper power are on the same scale."""
    fs, variance = 500.0, 4.0
    data = np.sqrt(variance) * np.random.default_rng(926).standard_normal((10000, 20, 1))
    multitaper_power = Connectivity.from_transform(
        Multitaper(data, fs, time_halfbandwidth_product=4, time_window_duration=2.0)
    ).power()
    morlet_power = Connectivity.from_transform(
        MorletWavelet(
            data,
            fs,
            frequencies=[40.0, 80.0, 120.0],
            n_cycles=7,
            edge_mode="trim",
            smoothing_time=0.5,
        )
    ).power()
    expected = 2 * variance / fs
    np.testing.assert_allclose(np.nanmean(multitaper_power), expected, rtol=0.05)
    np.testing.assert_allclose(np.nanmean(morlet_power), expected, rtol=0.05)


def test_morlet_power_of_a_sinusoid_matches_its_amplitude():
    """Amplitude oracle: with a unit-energy wavelet scaled to a one-sided PSD, a
    sinusoid of amplitude A has peak power A^2 sqrt(pi) sigma_t at f0 (where
    sigma_t = n_cycles / (2 pi f0)) and its power integrates over frequency to
    the sinusoid's variance A^2 / 2 -- the same physical scale as the
    multitaper estimate."""
    from scipy.integrate import trapezoid

    fs, amplitude, f0, n_cycles = 1000.0, 2.0, 40.0, 7.0
    time = np.arange(4000) / fs
    data = (amplitude * np.cos(2 * np.pi * f0 * time))[:, np.newaxis, np.newaxis]
    frequencies = np.arange(20.0, 60.25, 0.5)
    power = Connectivity.from_transform(
        MorletWavelet(data, fs, frequencies=frequencies, n_cycles=n_cycles, edge_mode="trim")
    ).power()[..., 0]  # (n_time, n_frequencies)
    mean_power = power.mean(axis=0)

    sigma_t = n_cycles / (2 * np.pi * f0)
    assert abs(frequencies[np.argmax(mean_power)] - f0) <= 0.5
    np.testing.assert_allclose(
        mean_power.max(), amplitude**2 * np.sqrt(np.pi) * sigma_t, rtol=0.02
    )
    np.testing.assert_allclose(trapezoid(mean_power, frequencies), amplitude**2 / 2, rtol=0.02)
    # A stationary sinusoid has constant power over time.
    at_f0 = power[:, np.argmin(np.abs(frequencies - f0))]
    assert at_f0.std() / at_f0.mean() < 1e-5


def test_morlet_warns_when_smoothing_window_is_shorter_than_four_wavelet_sigmas():
    """Coefficients closer than a few sigma_t = n_cycles / (2 pi f) are strongly
    autocorrelated, so a 0.1 s window at 10 Hz with 7 cycles (sigma_t = 0.111 s)
    holds fewer than ~2 independent samples and pushes coherence toward 1."""
    data = np.random.default_rng(929).standard_normal((4000, 1, 2))
    with pytest.warns(
        UserWarning, match="shorter than 4 wavelet standard deviations"
    ) as record:
        MorletWavelet(data, 1000.0, frequencies=[10.0, 40.0], n_cycles=7, smoothing_time=0.1)
    message = str(record[0].message)
    assert "smoothing_time=0.1 s" in message
    assert "10 Hz" in message
    assert "0.111 s" in message  # sigma_t at the lowest frequency
    assert "0.446 s" in message  # 4 * sigma_t, the recommended minimum
    assert "multiple trials" in message


def test_morlet_smoothing_warning_uses_the_widest_wavelet_not_the_lowest_frequency():
    """With per-frequency cycles the widest envelope can sit at a higher
    frequency; the guidance must be computed from max(sigma_t)."""
    data = np.random.default_rng(930).standard_normal((4000, 1, 2))
    # sigma_t = [3 / (2 pi 10), 12 / (2 pi 20)] = [0.048, 0.095] s -> 4 sigma_t max = 0.38 s.
    with pytest.warns(UserWarning, match="at 20 Hz"):
        MorletWavelet(
            data, 1000.0, frequencies=[10.0, 20.0], n_cycles=[3.0, 12.0], smoothing_time=0.3
        )


def test_morlet_does_not_warn_for_an_adequate_smoothing_window_or_without_smoothing():
    """pyproject turns warnings into errors, so constructing here asserts that
    no smoothing warning is emitted."""
    data = np.random.default_rng(931).standard_normal((4000, 1, 2))
    MorletWavelet(
        data, 1000.0, frequencies=[10.0, 40.0], n_cycles=7, smoothing_time=0.5
    )  # 4 sigma_t = 0.446
    MorletWavelet(data, 1000.0, frequencies=[10.0, 40.0], n_cycles=7)


def test_morlet_short_smoothing_window_does_not_warn_with_multiple_trials():
    """The warning concerns a single trial, where the smoothing window is the
    only source of observations. Independent trials already give the
    trial/taper expectation at least two independent observations, so a short
    window with several trials (e.g. the README recipe: 4 trials, 0.5 s at
    4 Hz, where 4 sigma_t = 1.11 s) must not warn or advise adding trials."""
    rng = np.random.default_rng(932)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for n_trials in (2, 4, 100):
            MorletWavelet(
                rng.standard_normal((2000, n_trials, 2)),
                500.0,
                frequencies=[4.0, 8.0, 16.0, 32.0],
                smoothing_time=0.5,
                n_smoothing_frequencies=3,
                smoothing_kernel="hann",
                padding_mode="reflect",
                edge_mode="nan",
            )


def _reference_morlet_kernel(frequency, n_cycles, sampling_frequency):
    """Independent Morlet convolution kernel, scaled as ``MorletWavelet.fft``.

    Returns
    -------
    half_width : int
        Samples on each side of the wavelet center.
    kernel : np.ndarray, shape (2 * half_width + 1, 1, 1)
        Time-reversed conjugate wavelet for ``fftconvolve`` along axis 0.
    """
    sigma = n_cycles / (2 * np.pi * frequency)
    half_width = int(np.ceil(5 * sigma * sampling_frequency))
    wavelet_time = np.arange(-half_width, half_width + 1) / sampling_frequency
    oscillation = np.exp(2j * np.pi * frequency * wavelet_time)
    oscillation -= np.exp(-0.5 * (2 * np.pi * frequency * sigma) ** 2)
    wavelet = oscillation * np.exp(-(wavelet_time**2) / (2 * sigma**2))
    wavelet /= np.sqrt(np.sum(np.abs(wavelet) ** 2))
    kernel = np.conjugate(wavelet[::-1]) * np.sqrt(2 / sampling_frequency)
    return half_width, kernel[:, np.newaxis, np.newaxis]


def test_morlet_default_zero_padding_matches_same_convolution():
    from scipy.signal import fftconvolve

    rng = np.random.default_rng(918)
    data = rng.standard_normal((96, 2, 2))
    transform = MorletWavelet(data, 64, frequencies=np.array([8.0]), n_cycles=4)

    _, kernel = _reference_morlet_kernel(8.0, n_cycles=4, sampling_frequency=64)
    expected = fftconvolve(data, kernel, mode="same", axes=0)

    np.testing.assert_allclose(to_host(transform.fft())[:, :, 0, 0], expected)


@pytest.mark.parametrize("padding_mode", ["reflect", "edge"])
def test_morlet_padding_modes_match_padded_convolution(padding_mode):
    from scipy.signal import fftconvolve

    # Several frequencies, so each wavelet has its own half-width and output slot.
    rng = np.random.default_rng(920)
    data = rng.standard_normal((96, 3, 2))
    frequencies = np.array([6.0, 8.0, 16.0])
    transform = MorletWavelet(
        data, 64, frequencies=frequencies, n_cycles=4, padding_mode=padding_mode
    )
    coefficients = to_host(transform.fft())

    for frequency_index, frequency in enumerate(frequencies):
        half_width, kernel = _reference_morlet_kernel(
            frequency, n_cycles=4, sampling_frequency=64
        )
        padded = np.pad(data, ((half_width, half_width), (0, 0), (0, 0)), mode=padding_mode)
        expected = fftconvolve(padded, kernel, mode="valid", axes=0)

        np.testing.assert_allclose(
            coefficients[:, :, 0, frequency_index], expected, atol=1e-12
        )


def test_morlet_edge_mask_nan_and_trim_contracts():
    rng = np.random.default_rng(919)
    data = rng.standard_normal((256, 2, 2))
    frequencies = np.array([8.0, 16.0, 32.0])
    kept = MorletWavelet(
        data,
        128,
        frequencies=frequencies,
        n_cycles=5,
        smoothing_time=0.25,
        n_smoothing_frequencies=3,
        edge_mode="keep",
    )
    masked = MorletWavelet(
        data,
        128,
        frequencies=frequencies,
        n_cycles=5,
        smoothing_time=0.25,
        n_smoothing_frequencies=3,
        edge_mode="nan",
    )
    trimmed = MorletWavelet(
        data,
        128,
        frequencies=frequencies,
        n_cycles=5,
        edge_mode="trim",
    )

    masked_valid = to_host(masked.valid_time_frequency)
    np.testing.assert_array_equal(to_host(kept.valid_time_frequency), masked_valid)
    assert not np.all(masked_valid)
    masked_power = Connectivity.from_transform(masked).power()
    np.testing.assert_array_equal(np.isnan(masked_power[..., 0]), ~masked_valid)
    assert np.all(np.isfinite(Connectivity.from_transform(kept).power()))
    assert np.all(to_host(trimmed.valid_time_frequency))
    trimmed_time = to_host(trimmed.time)
    edge_half_width = to_host(trimmed.edge_half_width).max()
    assert trimmed_time[0] >= edge_half_width
    assert trimmed_time[-1] <= (len(data) - 1) / 128 - edge_half_width


def test_morlet_hann_kernel_has_nonzero_endpoints():
    """A Hann smoothing kernel must weight every sample in the window; a
    symmetric Hann of the window size would zero its endpoints, so a size-3
    kernel would not smooth at all."""
    np.testing.assert_allclose(
        to_host(MorletWavelet._kernel_values(3, "hann")), [0.5, 1.0, 0.5]
    )
    np.testing.assert_allclose(
        to_host(MorletWavelet._kernel_values(5, "hann")), [0.25, 0.75, 1.0, 0.75, 0.25]
    )
    assert np.all(to_host(MorletWavelet._kernel_values(2, "hann")) > 0)


@pytest.mark.parametrize("measure", ["phase_slope_index", "delay", "group_delay"])
def test_adjacent_bin_measures_reject_non_uniform_frequency_grid(measure):
    """Measures that combine adjacent bins need equal spacing; a wavelet grid
    is arbitrary, so a non-uniform grid must be rejected, not silently used."""
    data = np.random.default_rng(927).standard_normal((2000, 2, 2))
    non_uniform = Connectivity.from_transform(
        MorletWavelet(data, 200, frequencies=[4.0, 8.0, 16.0, 32.0], smoothing_time=0.5)
    )
    with pytest.raises(ValueError, match="uniformly spaced"):
        getattr(non_uniform, measure)()
    uniform = Connectivity.from_transform(
        MorletWavelet(data, 200, frequencies=[10.0, 20.0, 30.0, 40.0], smoothing_time=0.5)
    )
    if measure == "phase_slope_index":
        getattr(uniform, measure)()
    else:
        # The smoothing neighborhood's samples are correlated, which the
        # coherence-significance null inside delay/group_delay reports.
        with pytest.warns(UserWarning, match="assumes independent observations"):
            getattr(uniform, measure)()


@pytest.mark.parametrize("measure", ["delay", "group_delay"])
def test_delay_significance_rejects_non_uniform_weights(measure):
    """The zero-coherence null uses the raw observation count, which is wrong
    for unequally weighted observations."""
    data = np.random.default_rng(928).standard_normal((2000, 4, 2))
    weighted = Connectivity.from_transform(
        MorletWavelet(
            data,
            200,
            frequencies=np.arange(5.0, 60.0, 1.0),
            smoothing_time=0.2,
            smoothing_kernel="hann",
        )
    )
    with pytest.raises(ValueError, match="non-uniform observation_weights"):
        getattr(weighted, measure)(frequency_range=(10, 40))


def test_morlet_boxcar_edge_mask_counts_the_valid_bins_of_each_frequency():
    """A boxcar edge mask only drops observations, so a measure that counts
    them pools time with each frequency's count of valid bins: the result is
    the one computed from those bins alone."""
    data = np.random.default_rng(925).standard_normal((400, 1, 2))
    with _short_smoothing_window():
        transform = MorletWavelet(
            data,
            200,
            frequencies=np.array([10.0, 20.0, 40.0]),
            smoothing_kernel="boxcar",
            edge_mode="nan",
            smoothing_time=0.2,
        )
    connectivity = Connectivity.from_transform(
        transform, expectation_type="time_trials_tapers"
    )
    valid = to_host(transform.valid_time_frequency)
    assert (valid.sum(axis=0) < valid.shape[0]).all()  # every frequency drops bins
    # The smoothing neighborhood's samples are correlated, which it reports.
    with pytest.warns(UserWarning, match="assumes independent observations"):
        ppc = connectivity.pairwise_phase_consistency()
    coefficients = to_host(transform.fft())
    n_kept = connectivity.n_valid_observations
    for frequency in range(valid.shape[1]):
        kept = Connectivity(
            coefficients[valid[:, frequency]][..., [frequency], :],
            expectation_type="time_trials_tapers",
            frequencies=transform.frequencies[[frequency]],
            is_one_sided=True,
        )
        assert n_kept[frequency] == kept.n_observations
        np.testing.assert_allclose(
            ppc[frequency], kept.pairwise_phase_consistency()[0], rtol=1e-12, atol=1e-15
        )


def test_morlet_frequency_smoothing_is_local_cross_spectral_average():
    rng = np.random.default_rng(920)
    data = rng.standard_normal((128, 3, 2))
    frequencies = np.array([8.0, 12.0, 20.0])
    raw = MorletWavelet(data, 64, frequencies=frequencies, n_cycles=3)
    smoothed = MorletWavelet(
        data,
        64,
        frequencies=frequencies,
        n_cycles=3,
        n_smoothing_frequencies=3,
        smoothing_kernel="boxcar",
    )
    raw_coefficients = to_host(raw.fft())[:, :, 0]
    # Reflection maps the first frequency neighborhood to [12, 8, 12] Hz.
    expected = np.mean(
        raw_coefficients[:, :, [1, 0, 1], :][..., :, :, np.newaxis]
        * np.conjugate(raw_coefficients[:, :, [1, 0, 1], :][..., :, np.newaxis, :]),
        axis=(1, 2),
    )
    actual = Connectivity.from_transform(smoothed).cross_spectral_density()[:, 0]
    np.testing.assert_allclose(actual, expected)


def test_morlet_hann_frequency_smoothing_weights_the_cross_spectral_average():
    rng = np.random.default_rng(922)
    data = rng.standard_normal((128, 3, 2))
    frequencies = np.array([6.0, 8.0, 12.0, 16.0, 20.0])
    raw = MorletWavelet(data, 64, frequencies=frequencies, n_cycles=3)
    smoothed = MorletWavelet(
        data,
        64,
        frequencies=frequencies,
        n_cycles=3,
        n_smoothing_frequencies=5,
        smoothing_kernel="hann",
    )
    raw_coefficients = to_host(raw.fft())[:, :, 0]  # (time, trial, frequency, signal)
    weights = np.array([0.25, 0.75, 1.0, 0.75, 0.25])  # interior of hann(7)

    # Centre frequency (index 2): neighborhood [0, 1, 2, 3, 4], no reflection.
    outer = raw_coefficients[..., :, np.newaxis] * np.conjugate(
        raw_coefficients[..., np.newaxis, :]
    )
    weighted = np.sum(weights[None, None, :, None, None] * outer, axis=2) / weights.sum()
    expected = weighted.mean(axis=1)  # unweighted mean over trials

    actual = Connectivity.from_transform(smoothed).cross_spectral_density()[:, 2]
    np.testing.assert_allclose(actual, expected)


def test_morlet_hann_weights_are_used_and_reject_debiased_measure():
    data = np.random.default_rng(921).standard_normal((128, 1, 2))
    transform = MorletWavelet(
        data,
        64,
        frequencies=np.array([8.0, 12.0, 20.0]),
        n_cycles=3,
        smoothing_time=0.25,
        smoothing_kernel="hann",
    )
    connectivity = Connectivity.from_transform(transform)

    assert np.unique(transform.observation_weights).size > 1
    with pytest.raises(ValueError, match="non-uniform observation_weights"):
        connectivity.pairwise_phase_consistency()


@pytest.mark.parametrize("edge_mode", ["keep", "trim"])
def test_morlet_uniform_weights_take_unweighted_path(edge_mode):
    """Equal-weight (boxcar) smoothing without edge masking supplies no
    observation weights, so Connectivity uses the plain mean; the result equals
    the explicitly weighted expectation with all-one weights."""
    rng = np.random.default_rng(924)
    transform = MorletWavelet(
        rng.standard_normal((192, 3, 3)),
        64,
        frequencies=np.array([8.0, 12.0]),
        n_cycles=3,
        smoothing_time=0.25,
        edge_mode=edge_mode,
    )
    assert transform.observation_weights is None
    connectivity = Connectivity.from_transform(transform)
    assert connectivity.observation_weights is None

    coefficients = transform.fft()
    weighted = Connectivity(
        coefficients,
        frequencies=transform.frequencies,
        is_one_sided=True,
        observation_weights=np.ones((*coefficients.shape[:-1], 1)),
    )
    np.testing.assert_allclose(connectivity.power(), weighted.power(), rtol=1e-12)
    np.testing.assert_allclose(
        connectivity.magnitude_squared_coherence(),
        weighted.magnitude_squared_coherence(),
        rtol=1e-12,
        equal_nan=True,
    )


def test_morlet_weights_apply_to_global_and_legacy_canonical_coherence():
    rng = np.random.default_rng(923)
    transform = MorletWavelet(
        rng.standard_normal((192, 4, 4)),
        64,
        frequencies=np.array([6.0, 10.0, 16.0, 24.0]),
        n_cycles=3,
        smoothing_time=0.25,
        smoothing_kernel="hann",
        edge_mode="nan",
    )
    connectivity = Connectivity.from_transform(transform)
    # Edge bins masked by edge_mode="nan" carry zero weight, hence zero power.
    with pytest.warns(UserWarning, match="zero total power"):
        scores, _ = connectivity.global_coherence()
    canonical, _ = connectivity.canonical_coherence(np.array([0, 0, 1, 1]))

    valid = to_host(transform.valid_time_frequency)
    invalid = ~valid
    assert np.isnan(scores[..., 0][invalid]).all()
    assert np.isnan(canonical[..., 0, 1][invalid]).all()

    time_index, frequency_index = np.argwhere(valid)[0]
    coefficients = to_host(transform.fft())[time_index, :, :, frequency_index, :]
    weights = to_host(transform.observation_weights)[time_index, :, :, frequency_index, 0]
    weighted = coefficients.reshape(-1, 4).T * np.sqrt(weights.reshape(-1))[None, :]

    singular_values = np.linalg.svd(weighted, compute_uv=False)
    expected_global = singular_values[0] ** 2 / np.sum(singular_values**2)
    np.testing.assert_allclose(scores[time_index, frequency_index, 0], expected_global)

    def _whiten_group(indices):
        u, _, vh = np.linalg.svd(weighted[indices], full_matrices=False)
        return u @ vh

    first = _whiten_group([0, 1])
    second = _whiten_group([2, 3])
    expected_canonical = (
        np.linalg.svd(first @ np.conjugate(second.T), compute_uv=False)[0] ** 2
    )
    np.testing.assert_allclose(
        canonical[time_index, frequency_index, 0, 1], expected_canonical
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_smoothing_frequencies": 2}, "positive odd integer"),
        ({"smoothing_kernel": "triangle"}, "boxcar.*hann"),
        ({"padding_mode": "wrap"}, "constant.*reflect.*edge"),
        ({"edge_mode": "drop"}, "keep.*nan.*trim"),
    ],
)
def test_morlet_rejects_invalid_edge_and_smoothing_controls(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MorletWavelet(
            np.ones((64, 1, 2)),
            sampling_frequency=64,
            frequencies=[8, 16],
            **kwargs,
        )


def test_multitaper_weighting_modes_are_finite_and_default_is_stable():
    from scipy.signal.windows import dpss as scipy_dpss

    data = np.random.default_rng(402).standard_normal((256, 4, 2))
    default = Multitaper(data, sampling_frequency=128, time_halfbandwidth_product=3)
    uniform = Multitaper(
        data,
        sampling_frequency=128,
        time_halfbandwidth_product=3,
        taper_weighting="uniform",
    )
    eigen = Multitaper(
        data,
        sampling_frequency=128,
        time_halfbandwidth_product=3,
        taper_weighting="eigen",
    )
    adaptive = Multitaper(
        data,
        sampling_frequency=128,
        time_halfbandwidth_product=3,
        taper_weighting="adaptive",
    )

    np.testing.assert_array_equal(to_host(default.fft()), to_host(uniform.fft()))
    assert eigen.taper_eigenvalues is not None
    assert len(eigen.taper_eigenvalues) == eigen.fft().shape[2]
    assert np.all(np.isfinite(to_host(eigen.fft())))
    assert np.all(np.isfinite(to_host(adaptive.fft())))
    assert not np.allclose(to_host(adaptive.fft()), to_host(uniform.fft()))

    # Eigen weighting scales each taper's coefficients by sqrt(eigenvalue),
    # normalized to unit mean-square weight. Keep all 2 * NW tapers so the last
    # one is poorly concentrated (eigenvalue ~0.71) and the weights differ.
    all_tapers = {
        "sampling_frequency": 128,
        "time_halfbandwidth_product": 3,
        "n_tapers": 6,
        "is_low_bias": False,
    }
    _, eigenvalues = scipy_dpss(256, 3, 6, return_ratios=True)
    assert eigenvalues.min() < 0.75
    weights = np.sqrt(eigenvalues) / np.sqrt(np.mean(eigenvalues))
    uniform_all = to_host(Multitaper(data, taper_weighting="uniform", **all_tapers).fft())
    eigen_all = to_host(Multitaper(data, taper_weighting="eigen", **all_tapers).fft())
    np.testing.assert_allclose(
        eigen_all, uniform_all * weights[np.newaxis, np.newaxis, :, np.newaxis, np.newaxis]
    )


def test_adaptive_weighting_matches_eigen_for_white_noise():
    # For a flat (white) spectrum the process noise level equals the mean taper
    # power, so Thomson's denominator collapses to the spectrum and the adaptive
    # weights approach sqrt(eigenvalue) -- i.e. the eigenvalue weighting. This
    # only holds when the noise term is on the same power-spectral-density scale
    # as the periodogram; the previous code left it a factor of the sampling
    # frequency too large, which this oracle would catch.
    data = np.random.default_rng(913).standard_normal((3000, 1, 1))
    eigen = Multitaper(
        data,
        sampling_frequency=500,
        time_halfbandwidth_product=4,
        taper_weighting="eigen",
    ).fft()
    adaptive = Multitaper(
        data,
        sampling_frequency=500,
        time_halfbandwidth_product=4,
        taper_weighting="adaptive",
        adaptive_max_iterations=200,
    ).fft()
    relative_difference = np.abs(adaptive - eigen) / (np.abs(eigen) + 1e-12)
    assert float(np.median(relative_difference)) < 0.05


def test_adaptive_weighting_is_invariant_to_input_scale():
    # The weights are ratios, so scaling the input must not change them once the
    # noise term is on the periodogram's scale.
    data = np.random.default_rng(914).standard_normal((1024, 1, 2))

    def transform(values, weighting):
        return to_host(
            Multitaper(
                values,
                sampling_frequency=256,
                time_halfbandwidth_product=3,
                taper_weighting=weighting,
            ).fft()
        )

    uniform = transform(data, "uniform")
    adaptive = transform(data, "adaptive")
    weights = adaptive / uniform
    # Scaling up and, critically, far down (so the power spectral density falls
    # below machine epsilon) must leave the ratio weights unchanged: an absolute
    # epsilon floor on the PSD-valued denominator would discard these low-power
    # estimates.
    for scale in (1000.0, 1e-7):
        scaled = transform(data * scale, "adaptive") / transform(data * scale, "uniform")
        np.testing.assert_allclose(weights, scaled, rtol=1e-9, atol=1e-9)


def test_adaptive_weighting_isolates_nan_windows():
    """A NaN confined to one time window must not change the adaptive weights of
    the other, healthy windows: the PSD-scale floor is per window/trial."""
    rng = np.random.default_rng(916)
    data = rng.standard_normal((4096, 5, 1))

    def adaptive(values):
        return to_host(
            Multitaper(
                values,
                sampling_frequency=256,
                time_halfbandwidth_product=3,
                taper_weighting="adaptive",
                time_window_duration=8.0,  # two 2048-sample windows
            ).fft()
        )

    clean = adaptive(data)
    assert clean.shape[0] == 2  # two windows
    corrupted = data.copy()
    corrupted[3000, 0, 0] = np.nan  # a single NaN inside the second window only
    with pytest.warns(UserWarning, match="NaN or infinite"):
        contaminated = adaptive(corrupted)

    # The first window's data is untouched, so its coefficients must be unchanged.
    np.testing.assert_allclose(contaminated[0], clean[0], rtol=1e-9, atol=1e-12)


def test_adaptive_weighting_converges_despite_nan_window():
    """A NaN window's spectrum stays NaN and can never meet the tolerance; it
    must not block convergence (and trigger a spurious warning) for the rest."""
    data = np.random.default_rng(918).standard_normal((4096, 5, 1))
    data[3000, 0, 0] = np.nan
    with pytest.warns(UserWarning, match="NaN or infinite"):
        multitaper = Multitaper(
            data,
            sampling_frequency=256,
            time_halfbandwidth_product=3,
            taper_weighting="adaptive",
            time_window_duration=8.0,
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*did not converge")
        multitaper.fft()


def test_adaptive_weighting_warns_on_non_convergence():
    data = np.random.default_rng(915).standard_normal((512, 1, 2))
    multitaper = Multitaper(
        data,
        sampling_frequency=256,
        time_halfbandwidth_product=4,
        taper_weighting="adaptive",
        adaptive_max_iterations=1,
        adaptive_tolerance=1e-15,
    )
    with pytest.warns(UserWarning, match="did not converge"):
        multitaper.fft()


_ADAPTIVE_ORACLE_KWARGS = {
    "sampling_frequency": 500.0,
    "time_halfbandwidth_product": 4.0,
    "n_tapers": 8,  # all 2 * NW tapers, matching nitime's Kmax with low_bias=False
    "detrend_type": None,
    "is_low_bias": False,
    "n_fft_samples": 2048,
}


def _sharp_ar2(rng, n_time_samples):
    """AR(2) process with a sharp spectral peak (poles near the unit circle)."""
    from scipy.signal import lfilter

    x = lfilter([1.0], [1.0, -1.8, 0.9], rng.standard_normal(n_time_samples + 200))[200:]
    return x - x.mean()


def test_adaptive_power_matches_nitime_thomson_estimate():
    """Oracle: nitime's adaptive multitaper PSD on one window with the same
    tapers. nitime estimates the broadband noise level from the
    eigenvalue-weighted spectrum rather than the time-domain variance, so the
    agreement is close but not exact; the eigen and uniform estimates differ
    from it by far more at low-power bins, which is what the adaptive weights
    correct (the signal has ~50 dB of dynamic range plus a 60 Hz line)."""
    from nitime.algorithms.spectral import multi_taper_psd

    fs, n = (
        _ADAPTIVE_ORACLE_KWARGS["sampling_frequency"],
        _ADAPTIVE_ORACLE_KWARGS["n_fft_samples"],
    )
    x = _sharp_ar2(np.random.default_rng(7), n) + 5 * np.sin(
        2 * np.pi * 60 * np.arange(n) / fs
    )
    x -= x.mean()

    def two_sided_power(weighting):
        transform = Multitaper(
            x[:, np.newaxis, np.newaxis], taper_weighting=weighting, **_ADAPTIVE_ORACLE_KWARGS
        )
        return np.mean(np.abs(to_host(transform.fft())[0, 0, :, :, 0]) ** 2, axis=0)

    _, expected, _ = multi_taper_psd(
        x,
        Fs=fs,
        NW=4.0,
        adaptive=True,
        jackknife=False,
        low_bias=False,
        sides="twosided",
        NFFT=n,
    )
    adaptive = two_sided_power("adaptive")
    np.testing.assert_allclose(adaptive, expected, rtol=0.02)
    assert np.median(np.abs(adaptive - expected) / expected) < 1e-3
    # The tolerance is tight enough to tell adaptive weighting from the others.
    eigen = two_sided_power("eigen")
    assert np.median(np.abs(eigen - expected) / expected) > 0.05


def test_adaptive_coherence_is_joint_estimate_shrunk_by_weight_cosine_similarity():
    """Adaptive weights are baked into each signal's coefficients, so the
    cross-spectrum is normalized by sqrt(sum d_x^2 sum d_y^2) instead of
    Thomson's joint sum(d_x d_y). The package coherence therefore equals the
    jointly normalized coherence times the cosine similarity of the two weight
    vectors: it is bounded by 1 but, for a perfectly coherent pair whose
    spectra (hence weights) differ, does not reach it."""
    from scipy.signal import lfilter

    n = _ADAPTIVE_ORACLE_KWARGS["n_fft_samples"]
    x = _sharp_ar2(np.random.default_rng(7), n)
    y = lfilter(np.ones(20) / 20.0, [1.0], x)  # a linear filter of x: true coherence 1
    data = np.stack([x, y], axis=-1)[:, np.newaxis, :]
    uniform = Multitaper(data, taper_weighting="uniform", **_ADAPTIVE_ORACLE_KWARGS)
    adaptive = Multitaper(data, taper_weighting="adaptive", **_ADAPTIVE_ORACLE_KWARGS)

    coefficients = to_host(uniform.fft())[0, 0]  # (n_tapers, n_fft, 2): unweighted Y_k
    weights = np.abs(
        to_host(adaptive.fft())[0, 0] / coefficients
    )  # RMS-normalized d_k per signal
    assert np.all(np.isfinite(weights))
    d_x, d_y = weights[..., 0], weights[..., 1]
    y_x, y_y = coefficients[..., 0], coefficients[..., 1]
    joint_cross = np.sum(d_x * d_y * y_x * np.conj(y_y), axis=0) / np.sum(d_x * d_y, axis=0)
    power_x = np.sum(d_x**2 * np.abs(y_x) ** 2, axis=0) / np.sum(d_x**2, axis=0)
    power_y = np.sum(d_y**2 * np.abs(y_y) ** 2, axis=0) / np.sum(d_y**2, axis=0)
    joint_coherence = np.abs(joint_cross) / np.sqrt(power_x * power_y)
    cosine_similarity = np.sum(d_x * d_y, axis=0) / np.sqrt(
        np.sum(d_x**2, axis=0) * np.sum(d_y**2, axis=0)
    )

    connectivity = Connectivity.from_transform(adaptive)
    package = np.abs(connectivity.coherency()[0, :, 0, 1])
    n_frequencies = len(connectivity.frequencies)
    np.testing.assert_allclose(
        package, (joint_coherence * cosine_similarity)[:n_frequencies], rtol=1e-9
    )
    assert np.all(package <= 1 + 1e-12)
    # The shrinkage is material: the jointly normalized estimate recovers the
    # true coherence of 1 at most frequencies, the package estimate does not.
    assert np.median(joint_coherence[:n_frequencies]) > 0.99
    assert np.median(package) < 0.95
    assert np.median(cosine_similarity[:n_frequencies]) < 0.95


def test_welch_default_segment_warns_on_coarse_resolution():
    """The warning reports the bandwidth the transform itself reports."""
    data = np.random.default_rng(916).standard_normal((30000, 1, 1))
    with pytest.warns(UserWarning, match="default segment length") as record:
        welch = Welch(data, sampling_frequency=30000)
    assert welch.equivalent_noise_bandwidth == pytest.approx(1.5 * 30000 / 256)
    assert "175.8 Hz equivalent noise bandwidth" in str(record[0].message)


def test_welch_default_segment_reads_the_length_of_a_nested_list():
    time_series = np.random.default_rng(918).standard_normal((600, 2, 2))
    np.testing.assert_array_equal(
        to_host(Welch(time_series.tolist(), sampling_frequency=100).fft()),
        to_host(Welch(time_series, sampling_frequency=100).fft()),
    )


@pytest.mark.parametrize(
    ("time_series", "kwargs", "match"),
    [
        (
            np.ones((1000, 1, 1)),
            {"segment_duration": 0.001},
            (
                r"segment_duration=0\.001 s is 0 samples at sampling_frequency=500 Hz; a Welch "
                r"segment needs at least 2 samples \(segment_duration >= 0\.004 s\)"
            ),
        ),
        (
            np.ones((1, 1, 1)),
            {},
            (
                r"Welch needs a segment of at least 2 samples, but the time series has "
                r"shape \(1, 1, 1\)"
            ),
        ),
    ],
    ids=["duration_rounds_to_zero", "one_sample_series"],
)
def test_welch_reports_a_short_segment_in_its_own_terms(time_series, kwargs, match):
    with pytest.raises(ValueError, match=match):
        Welch(time_series, sampling_frequency=500, **kwargs)


def test_welch_explicit_segment_does_not_warn():
    data = np.random.default_rng(917).standard_normal((30000, 1, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        Welch(data, sampling_frequency=30000, segment_duration=1.0)


@pytest.mark.parametrize("transform_cls", [ShortTimeFourierTransform, Welch])
def test_transform_rejects_non_positive_sampling_frequency(transform_cls):
    with pytest.raises(ValueError, match="sampling_frequency must be finite"):
        transform_cls(np.ones((64, 1, 2)), sampling_frequency=0)


@pytest.mark.parametrize(
    "transform_cls",
    [Multitaper, Welch, ShortTimeFourierTransform],
    ids=["Multitaper", "Welch", "ShortTimeFourierTransform"],
)
def test_transforms_require_sampling_frequency(transform_cls):
    """No transform assumes a rate: it labels frequencies and scales power."""
    with pytest.raises(
        TypeError, match="missing 1 required positional argument: 'sampling_frequency'"
    ):
        transform_cls(np.ones((64, 1, 2)))


def test_morlet_time_and_weights_follow_smoothing_step_for_one_sample_window():
    """A one-sample smoothing window with a larger step must still decimate
    ``time`` and ``observation_weights`` to match ``fft()``."""
    rng = np.random.default_rng(5)
    with _short_smoothing_window():
        wavelet = MorletWavelet(
            rng.standard_normal((2000, 1, 2)),
            sampling_frequency=1000.0,
            frequencies=[10.0, 20.0],
            smoothing_time=0.001,
            smoothing_step=0.005,
            edge_mode="nan",  # masks edges, so the weights are non-uniform
        )
    n_time = wavelet.fft().shape[0]
    assert n_time == 400
    # Each one-sample window is its own sample time, stepped by 5 samples.
    np.testing.assert_allclose(to_host(wavelet.time), np.arange(0, 2000, 5) / 1000.0)
    assert wavelet.observation_weights.shape[0] == n_time
    assert wavelet.valid_time_frequency.shape[0] == n_time
    Connectivity.from_transform(wavelet)


@pytest.mark.parametrize("bad_rate", [float("nan"), float("inf")])
def test_multitaper_rejects_non_finite_sampling_frequency(bad_rate):
    with pytest.raises(ValueError, match="sampling_frequency must be finite"):
        Multitaper(np.ones((64, 1, 2)), sampling_frequency=bad_rate)


def test_morlet_rejects_non_positive_sampling_frequency():
    with pytest.raises(ValueError, match="sampling_frequency must be finite"):
        MorletWavelet(np.ones((64, 1, 2)), sampling_frequency=-1, frequencies=[4, 8])


def test_morlet_accepts_device_arrays_for_frequencies_and_n_cycles():
    """CuPy arrays reject implicit ``np.asarray`` conversion; the frequency and
    cycle parameters must be brought to the host explicitly."""

    class DeviceLike:
        def __init__(self, values):
            self._values = np.asarray(values, dtype=float)

        def __array__(self, dtype=None, copy=None):
            msg = "Implicit conversion to a NumPy array is not allowed."
            raise TypeError(msg)

        def get(self):
            return self._values.copy()

        @property
        def __cuda_array_interface__(self):
            # Like cupy.ndarray: marks this as a device array.
            return {"shape": self._values.shape, "version": 3}

    transform = MorletWavelet(
        np.ones((64, 1, 2)),
        sampling_frequency=100,
        frequencies=DeviceLike([4.0, 8.0]),
        n_cycles=DeviceLike([3.0, 5.0]),
    )
    np.testing.assert_array_equal(to_host(transform.frequencies), [4.0, 8.0])
    np.testing.assert_array_equal(to_host(transform.n_cycles), [3.0, 5.0])


def test_morlet_rejects_frequencies_at_or_above_nyquist():
    with pytest.raises(ValueError, match="below Nyquist"):
        MorletWavelet(np.ones((64, 1, 2)), sampling_frequency=100, frequencies=[10, 60])


def test_welch_rejects_out_of_range_overlap():
    with pytest.raises(ValueError, match="segment_overlap"):
        Welch(np.ones((256, 1, 2)), sampling_frequency=128, segment_overlap=1.0)


def test_nonuniform_weighting_rejects_custom_tapers():
    with pytest.raises(ValueError, match="custom tapers"):
        Multitaper(
            np.ones((64, 2, 2)),
            sampling_frequency=64,
            time_halfbandwidth_product=2,
            n_tapers=3,
            tapers=np.ones((64, 3)),
            taper_weighting="adaptive",
        )


@pytest.mark.parametrize(
    "tapers",
    [np.ones((10, 3)), np.ones((100,)), np.ones((100, 3, 1))],
    ids=["too-short", "1-D", "3-D"],
)
def test_custom_tapers_must_match_window_length(tapers):
    """Custom tapers must be (n_time_samples_per_window, n_tapers); a mismatch
    is rejected at construction instead of failing inside fft()."""
    with pytest.raises(ValueError, match=r"tapers must have shape \(100, n_tapers\)"):
        Multitaper(np.zeros((100, 10, 2)), sampling_frequency=1000, tapers=tapers)


@pytest.mark.skipif(_backend.ON_GPU, reason="tracemalloc sees host allocations only")
def test_morlet_fft_peak_memory_stays_near_twice_output_size():
    """Coefficients are filled in place rather than stacked from a list.

    Stacking per-frequency results holds the coefficients twice, and the
    windowing copy adds a third; filling one array keeps the peak near twice
    the output.
    """
    time_series = np.random.default_rng(0).standard_normal((10_000, 1, 8))
    morlet = MorletWavelet(
        time_series, sampling_frequency=1000, frequencies=np.linspace(4, 100, 40)
    )
    # Tracing may already be on (PYTHONTRACEMALLOC, -X tracemalloc); measure
    # from a baseline and leave it running in that case.
    was_tracing = tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline, _ = tracemalloc.get_traced_memory()
        coefficients = morlet.fft()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    assert peak - baseline < 2.5 * coefficients.nbytes


def test_default_frequency_grid_matches_scipy_on_every_backend():
    """The default grid follows SciPy on every backend (CuPy's rule gives 3645)."""
    multitaper = Multitaper(
        np.zeros((3601, 1, 1)), sampling_frequency=1000, time_halfbandwidth_product=1
    )
    assert multitaper.n_fft_samples == scipy.fft.next_fast_len(3601) == 3630
    np.testing.assert_allclose(
        to_host(multitaper.frequencies), np.fft.fftfreq(3630, d=1 / 1000), rtol=1e-12
    )


_COMPLEX_REFUSING_TRANSFORMS = {
    "Multitaper": lambda series: Multitaper(series, sampling_frequency=100),
    "ShortTimeFourierTransform": lambda series: ShortTimeFourierTransform(
        series, sampling_frequency=100, n_time_samples_per_window=50
    ),
    "Welch": lambda series: Welch(series, sampling_frequency=100),
    "MorletWavelet": lambda series: MorletWavelet(
        series, sampling_frequency=100, frequencies=[13.0]
    ),
    # The wrapper builds a Multitaper, which refuses it.
    "Multitaper (wrapper)": lambda series: multitaper_connectivity(
        series, sampling_frequency=100, method="magnitude_squared_coherence"
    ),
}


@pytest.mark.parametrize("transform", list(_COMPLEX_REFUSING_TRANSFORMS))
def test_transforms_refuse_a_complex_time_series(transform):
    """The transforms report only non-negative frequencies and assume the
    negative ones mirror them, which holds only for real signals. A complex
    series was accepted: power doubled a +13 Hz tone and lost a -13 Hz one, and
    MorletWavelet cast the input to real, turning 1j * cos into zeros."""
    rng = np.random.default_rng(13)
    time = np.arange(400) / 100
    series = np.exp(2j * np.pi * 13 * time)[:, np.newaxis, np.newaxis] + 0.1 * (
        rng.standard_normal((400, 1, 2)) + 1j * rng.standard_normal((400, 1, 2))
    )
    name = transform.split(" ")[0]
    with pytest.raises(TypeError, match=f"{name} got a complex-valued time series"):
        _COMPLEX_REFUSING_TRANSFORMS[transform](series)
    # Its real and imaginary parts are accepted as separate real signals.
    _COMPLEX_REFUSING_TRANSFORMS[transform](
        np.concatenate([series.real, series.imag], axis=-1)
    )
