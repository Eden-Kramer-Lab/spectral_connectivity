import re
import warnings
from contextlib import nullcontext
from unittest.mock import PropertyMock, patch

import numpy as np
import pytest
import scipy.special
import scipy.stats
from scipy.integrate import trapezoid
from scipy.ndimage import label

from spectral_connectivity._granger import (
    _sanitized_nonnegative_granger,
)
from spectral_connectivity.connectivity import (
    EXPECTATION_AXES,
    PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS,
    Connectivity,
    DirectedOrientationWarning,
    SidednessWarning,
    _bandpass,
    _get_independent_frequency_step,
    _max_psd_discrepancy,
    _total_inflow,
    _total_outflow,
    _unwrap_across_undefined,
)
from spectral_connectivity.simulate import simulate_MVAR, simulate_shared_oscillation
from spectral_connectivity.statistics import jackknife_confidence_interval
from spectral_connectivity.transforms import MorletWavelet, Multitaper
from tests._backend_helpers import ON_GPU, to_device, to_host
from tests._monte_carlo import replicate_mean_and_limit
from tests._var_oracle import (
    _STRONG_CHAIN_COEFFICIENTS,
    _analytic_var,
    _companion_spectral_radius,
    _fourier_coefficients_with_cross_spectrum,
)

PHASE_LAG_MEASURES = (
    "phase_lag_index",
    "weighted_phase_lag_index",
    "directed_phase_lag_index",
    "debiased_squared_phase_lag_index",
    "debiased_squared_weighted_phase_lag_index",
)

# Scalar reference implementations pinning the vectorized significant-frequency
# selection used by group_delay and delay.


def _find_largest_significant_group(
    is_significant: np.ndarray,
) -> np.ndarray:
    """Find the largest cluster of significant values over frequencies.

    If frequency value is significant and its neighbor in the next frequency
    is also a significant value, then they are part of the same cluster.

    If there are two clusters of the same size, the first one encountered
    is the significant cluster. All other significant values are set to
    false.

    Parameters
    ----------
    is_significant : bool array

    Returns
    -------
    is_significant_largest : bool array

    """
    labeled, _ = label(is_significant)
    label_groups, label_counts = np.unique(labeled, return_counts=True)

    if not np.all(label_groups == 0):
        label_counts[0] = 0
        max_group = label_groups[np.argmax(label_counts)]
        return labeled == max_group
    return np.zeros(is_significant.shape, dtype=bool)


def _get_independent_frequencies(
    is_significant: np.ndarray, frequency_step: int
) -> np.ndarray:
    """Set non-distinguishable points to false based on frequency step.

    Given a `frequency_step` that determines the distance to the next
    significant point, sets non-distinguishable points to false.

    Parameters
    ----------
    is_significant : bool array

    Returns
    -------
    is_significant_independent : bool array

    """
    index = is_significant.nonzero()[0]
    independent_index = index[0 : len(index) : frequency_step]
    return np.isin(np.arange(0, len(is_significant)), independent_index)


def _find_largest_independent_group(
    is_significant: np.ndarray, frequency_step: int, min_group_size: int = 3
) -> np.ndarray:
    """Find the largest significant cluster and return independent points.

    Find the largest significant cluster of frequency points and
    return the independent frequency points of that cluster.

    Scalar reference for the vectorized production helper
    ``_largest_independent_group_along_frequency``.

    Parameters
    ----------
    is_significant : bool array
    frequency_step : int
        The number of points between each independent frequency step
    min_group_size : int
        The minimum number of points for a group to be considered

    Returns
    -------
    is_significant : bool array

    """
    is_significant = _find_largest_significant_group(is_significant)
    is_significant = _get_independent_frequencies(is_significant, frequency_step)
    if sum(is_significant) < min_group_size:
        is_significant[:] = False
    return is_significant


@pytest.mark.parametrize("axis", [(0), (1), (2), (3)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cross_spectrum(axis, dtype):
    """Test that the cross spectrum is correct for each dimension."""
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (2, 2, 2, 2, 2)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=dtype
    )

    signal_fourier_coefficient = [
        2 * np.exp(1j * np.pi / 2),
        3 * np.exp(1j * -np.pi / 2),
    ]
    fourier_ind = [slice(0, 4)] * 5
    fourier_ind[-1] = slice(None)
    fourier_ind[axis] = slice(1, 2)
    fourier_coefficients[tuple(fourier_ind)] = signal_fourier_coefficient

    expected_cross_spectral_matrix = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals, n_signals),
        dtype=dtype,
    )

    expected_slice = np.array([[4, -6], [-6, 9]], dtype=dtype)
    expected_ind = [slice(0, 5)] * 6
    expected_ind[-1] = slice(None)
    expected_ind[-2] = slice(None)
    expected_ind[axis] = slice(1, 2)
    expected_cross_spectral_matrix[tuple(expected_ind)] = expected_slice

    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients, is_one_sided=False)
    assert np.allclose(expected_cross_spectral_matrix, this_Conn._cross_spectral_matrix)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_power(dtype):
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 1, 1, 1, 2)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=dtype
    )

    fourier_coefficients[..., :] = [
        2 * np.exp(1j * np.pi / 2),
        3 * np.exp(1j * -np.pi / 2),
    ]

    expected_power = np.zeros((n_time_samples, n_fft_samples, n_signals))

    expected_power[..., :] = [4, 9]

    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients)
    assert np.allclose(expected_power, this_Conn.power())


def test_one_sided_power_and_csd_return_detached_arrays():
    """A returned array must not alias an internal cache: mutating it must not
    change later results. The one-sided path returned the cache directly."""
    rng = np.random.default_rng(6)
    coefficients = rng.standard_normal((1, 20, 3, 9, 2)) + 1j * rng.standard_normal(
        (1, 20, 3, 9, 2)
    )
    connectivity = Connectivity(
        coefficients, is_one_sided=True, frequencies=np.arange(coefficients.shape[-2])
    )

    power = connectivity.power()
    power *= 2.0
    np.testing.assert_allclose(connectivity.power(), power / 2.0, equal_nan=True)

    two_sided_connectivity = Connectivity(coefficients)
    coherence_before = two_sided_connectivity.magnitude_squared_coherence()
    two_sided = two_sided_connectivity.power(one_sided=False)
    two_sided *= 0.0
    assert np.all(two_sided_connectivity.power(one_sided=False) > 0)
    np.testing.assert_allclose(
        two_sided_connectivity.magnitude_squared_coherence(), coherence_before, equal_nan=True
    )

    coherence_before = connectivity.magnitude_squared_coherence()
    csd = connectivity.cross_spectral_density()
    csd *= 3.0
    np.testing.assert_allclose(
        connectivity.magnitude_squared_coherence(), coherence_before, equal_nan=True
    )


@pytest.mark.parametrize("n_fft_samples", [5, 6])
def test_cross_spectral_density_is_one_sided_and_matches_power_diagonal(
    n_fft_samples,
):
    """CSD uses the same one-sided scaling as public power."""
    rng = np.random.default_rng(101)
    coefficients = rng.standard_normal((2, 3, 2, n_fft_samples, 3)) + 1j * (
        rng.standard_normal((2, 3, 2, n_fft_samples, 3))
    )
    conn = Connectivity(coefficients)
    csd = conn.cross_spectral_density()

    assert csd.shape == (2, n_fft_samples // 2 + 1, 3, 3)
    np.testing.assert_allclose(csd, np.conj(np.swapaxes(csd, -1, -2)))
    diagonal = np.diagonal(csd, axis1=-2, axis2=-1).real
    np.testing.assert_allclose(diagonal, conn.power())


def test_cross_spectral_density_recovers_planted_amplitude_and_phase():
    """Two coherent 40 Hz sinusoids: the CSD peaks there with their phase and power.

    Signal 1 (amplitude 2) leads signal 0 (amplitude 1) by pi / 3. The CSD's
    ``[..., i, j]`` is ``E[X_i conj(X_j)]``, so ``[..., 1, 0]`` has angle
    ``+pi / 3``, with the sign ``coherence_phase`` documents for "``i`` leads
    ``j``". Integrated over the peak, the one-sided cross-power of two
    coherent sinusoids is ``A0 * A1 / 2 = 1``.
    """
    sampling_frequency = 500
    time_series = simulate_shared_oscillation(
        40,
        sampling_frequency,
        1000,
        n_trials=50,
        amplitudes=[1.0, 2.0],
        phase_offsets=[0.0, np.pi / 3],
        noise_levels=0.5,
        random_state=0,
    )
    multitaper = Multitaper(
        time_series, sampling_frequency=sampling_frequency, time_halfbandwidth_product=2
    )
    connectivity = Connectivity.from_transform(multitaper)
    frequencies = connectivity.frequencies
    csd = connectivity.cross_spectral_density()[0]  # (n_frequencies, n_signals, n_signals)

    peak = np.argmax(np.abs(csd[:, 0, 1]))
    assert frequencies[peak] == 40.0
    assert np.angle(csd[peak, 1, 0]) == pytest.approx(np.pi / 3, abs=0.05)
    assert connectivity.coherence_phase()[0, peak, 1, 0] > 0

    band = np.abs(frequencies - frequencies[peak]) <= 2 * multitaper.frequency_resolution
    cross_power = trapezoid(csd[band, 0, 1], frequencies[band])
    assert np.abs(cross_power) == pytest.approx(1.0, rel=0.05)


@pytest.mark.parametrize(
    ("expectation_type", "expected_shape"),
    [("trials_tapers", (1, 4, 5)), ("trials", (1, 3, 4, 5)), ("tapers", (1, 2, 4, 5))],
)
def test_expectation(expectation_type, expected_shape):
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 2, 3, 4, 5)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=complex
    )

    this_Conn = Connectivity(
        fourier_coefficients=fourier_coefficients,
        expectation_type=expectation_type,
    )
    expectation_function = this_Conn._expectation
    assert expectation_function(fourier_coefficients).shape == expected_shape


@pytest.mark.parametrize(
    ("expectation_type", "expected_n_observations"),
    [("trials_tapers", 6), ("trials", 2), ("tapers", 3)],
)
def test_n_observations(expectation_type, expected_n_observations):
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 2, 3, 4, 5)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=complex
    )

    this_Conn = Connectivity(
        fourier_coefficients=fourier_coefficients,
        expectation_type=expectation_type,
    )
    assert this_Conn.n_observations == expected_n_observations


def test_class_docstring_shape_table_matches_every_expectation_type():
    """The ``expectation_type`` table in the class Notes gives the shape each
    value returns for its stated sizes: 4 windows, 3 trials, 5 tapers, 126
    non-negative frequencies (250 FFT bins), 2 signals. No two kept axes
    share a size, so the table cannot swap two of them unnoticed."""
    rows = re.findall(
        r'^\s*``"(\w+)"``\s+\(([^)]*)\)\s+\(([^)]*)\)\s*$',
        Connectivity.__doc__ or "",
        flags=re.MULTILINE,
    )
    assert sorted(name for name, *_ in rows) == sorted(EXPECTATION_AXES)
    sizes = {"n_time_windows": 4, "n_trials": 3, "n_tapers": 5}
    coefficients = np.ones((4, 3, 5, 250, 2), dtype=complex)
    for expectation_type, kept_axes, shape in rows:
        coherence = Connectivity(coefficients, expectation_type=expectation_type)
        documented = tuple(int(size) for size in shape.split(",") if size.strip())
        assert coherence.magnitude_squared_coherence().shape == documented, expectation_type
        kept = [axis.strip() for axis in kept_axes.split(",") if axis.strip()]
        assert documented[: len(kept)] == tuple(sizes[axis] for axis in kept)
        assert documented[len(kept) :] == (126, 2, 2)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_coherency(dtype):
    """A constant phase difference with proportional magnitudes has coherency
    of magnitude 1 and angle equal to that phase difference, even when the
    per-trial magnitudes and absolute phases vary."""
    rng = np.random.default_rng(193)
    n_time_samples, n_trials, n_tapers, n_fft_samples = (1, 30, 1, 1)
    shape = (n_time_samples, n_trials, n_tapers, n_fft_samples)
    magnitude = rng.uniform(0.5, 2.0, shape)
    common_phase = rng.uniform(0, 2 * np.pi, shape)
    # Signal 0 leads signal 1 by 2*pi/3, well away from the +/-pi branch cut.
    phase_difference = 2 * np.pi / 3
    fourier_coefficients = np.stack(
        [
            magnitude * np.exp(1j * (common_phase + phase_difference)),
            1.5 * magnitude * np.exp(1j * common_phase),
        ],
        axis=-1,
    ).astype(dtype)
    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients)
    coherency = this_Conn.coherency().squeeze()

    # The diagonal is NaN by design (self-coherency is not reported).
    expected_coherence_magnitude = np.array([[np.nan, 1.0], [1.0, np.nan]])
    expected_phase = np.array([[np.nan, phase_difference], [-phase_difference, np.nan]])
    np.testing.assert_allclose(np.abs(coherency), expected_coherence_magnitude, rtol=1e-6)
    np.testing.assert_allclose(np.angle(coherency), expected_phase, atol=1e-6)


def test_imaginary_coherence_is_zero_for_in_phase_signals():
    """Test that imaginary coherence sets signals with the same phase
    to zero."""
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 30, 1, 1, 2)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=complex
    )

    fourier_coefficients[..., :] = [2 * np.exp(1j * 0), 3 * np.exp(1j * 0)]
    expected_imaginary_coherence = np.zeros((2, 2))

    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients)
    assert np.allclose(this_Conn.imaginary_coherence().squeeze(), expected_imaginary_coherence)


def test_imaginary_coherence_matches_hand_computed_definition():
    """|Im(S_01)| / sqrt(S_00 S_11) from a hand-computed trial/taper average,
    and exactly 1 for consistent quadrature coupling."""
    rng = np.random.default_rng(219)
    shape = (1, 50, 2, 1, 2)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    coefficients[..., 1] += 0.7 * np.exp(1j * 1.1) * coefficients[..., 0]
    observations = coefficients[0, :, :, 0, :].reshape(-1, 2)  # (n_obs, n_signals)
    cross_01 = np.mean(observations[:, 0] * np.conj(observations[:, 1]))
    power = np.mean(np.abs(observations) ** 2, axis=0)
    expected = np.abs(cross_01.imag) / np.sqrt(power[0] * power[1])
    assert expected > 0.1  # a genuinely nonzero value

    actual = Connectivity(coefficients).imaginary_coherence().squeeze()
    assert actual[0, 1] == pytest.approx(expected, rel=1e-12)
    assert actual[1, 0] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(np.diag(actual), 0.0, atol=1e-15)  # roundoff on some NumPy

    quadrature = np.ones((1, 10, 1, 1, 2), dtype=complex)
    quadrature[..., 0] = 2j * rng.uniform(0.5, 2.0, (1, 10, 1, 1))
    quadrature[..., 1] *= 2 * np.abs(quadrature[..., 0])
    quadrature_result = Connectivity(quadrature).imaginary_coherence().squeeze()
    assert quadrature_result[0, 1] == pytest.approx(1.0)


def test_imaginary_coherency_preserves_pair_orientation():
    coefficients = np.empty((1, 8, 1, 1, 2), dtype=complex)
    coefficients[..., 0] = np.exp(1j * np.pi / 2)
    coefficients[..., 1] = 1.0
    signed = Connectivity(coefficients).imaginary_coherency().squeeze()

    assert signed[0, 1] == pytest.approx(1.0)
    assert signed[1, 0] == pytest.approx(-1.0)
    assert np.isnan(signed[0, 0])


def test_imaginary_coherency_is_nan_where_power_is_not_finite_and_zero_where_it_is_zero():
    """A pair is NaN where a signal's power is NaN (a bin with no observation)
    or infinite (overflow): coherency masks both with nan + 0j, whose imaginary
    part is 0. A pair with a zero-power signal stays 0, as documented."""
    rng = np.random.default_rng(3)
    # (n_time_windows, n_trials, n_tapers, n_frequencies, n_signals)
    coefficients = rng.standard_normal((1, 6, 1, 4, 4)) + 1j * rng.standard_normal(
        (1, 6, 1, 4, 4)
    )
    # A real coefficient whose square overflows: power inf (a complex one's
    # cross term inf - inf would make it NaN).
    coefficients[..., 1] = 1e160 * coefficients[..., 1].real
    coefficients[..., 2] = 0.0  # zero power
    coefficients[0, 2, 0, :, 3] = np.nan  # NaN power
    with warnings.catch_warnings():
        # The NaN-coefficient, overflow, and zero-power warnings.
        warnings.simplefilter("ignore")
        connectivity = Connectivity(coefficients)
        power = connectivity.power(one_sided=False)[0]
        signed = connectivity.imaginary_coherency()[0]
    assert np.isposinf(power[:, 1]).all()
    assert np.isnan(power[:, 3]).all()
    not_finite = np.array([False, True, False, True])
    expected_nan = (
        not_finite[:, np.newaxis] | not_finite[np.newaxis, :] | np.eye(4, dtype=bool)
    )
    np.testing.assert_array_equal(
        np.isnan(signed), np.broadcast_to(expected_nan, signed.shape)
    )
    np.testing.assert_array_equal(signed[:, 0, 2], 0.0)
    np.testing.assert_array_equal(signed[:, 2, 0], 0.0)


def _rescaling_coefficients(n_trials, n_windows=2):
    """Correlated coefficients of 6 signals and complex scales from 1e-6 to 1e6."""
    rng = np.random.default_rng(104)
    shape = (n_windows, n_trials, 1, 5, 6)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    coefficients = coefficients @ (np.eye(6) + 0.5 * rng.standard_normal((6, 6)))
    scales = 10.0 ** np.linspace(-6, 6, 6) * np.exp(1j * rng.uniform(-np.pi, np.pi, 6))
    return coefficients, scales, rng


@pytest.mark.parametrize(
    ("shrinkage", "n_trials"),
    [(None, 12), (0.3, 12), ("auto", 12), (0.3, 4), ("auto", 4)],
)
def test_partial_coherence_is_invariant_under_rescaling_the_signals(shrinkage, n_trials):
    """Rescaling the signals by 1e-6 to 1e6 (powers 1e-12 to 1e12), with
    arbitrary phases, leaves partial coherence unchanged to rounding, with
    fewer observations than signals (4 of 6) too once shrinkage makes the
    matrix well conditioned; without it, see the next test."""
    coefficients, scales, _ = _rescaling_coefficients(n_trials)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="partial_coherence uses 4 observations")
        original = Connectivity(coefficients).partial_coherence(shrinkage=shrinkage)
        rescaled = Connectivity(coefficients * scales).partial_coherence(shrinkage=shrinkage)
    np.testing.assert_allclose(rescaled, original, rtol=0, atol=1e-12, equal_nan=True)


def test_rank_deficient_partial_coherence_moves_under_rescaling_only_by_rounding():
    """With 4 observations of 6 signals and no shrinkage, only the 1e-12
    loading makes the matrix invertible, and perturbing the data by one unit
    in the last place moves the estimate by up to 3e-4 (5e-5 RMS here).
    Rescaling the signals by 1e-6 to 1e6 moves it by no more than that, as
    the coherency matrix is inverted: an RMS change 1.0-1.2 times the
    perturbation's for 20 draws.

    Regression: the loaded matrix was inverted in the signals' units, which
    moved it by 1.2-4.3 times as much as the perturbation (1.8 here)."""
    coefficients, scales, rng = _rescaling_coefficients(n_trials=4, n_windows=40)
    perturbed = coefficients * (
        1 + np.finfo(float).eps * rng.standard_normal(coefficients.shape)
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="partial_coherence uses 4 observations")
        original, rounded, rescaled = (
            Connectivity(each).partial_coherence()
            for each in (coefficients, perturbed, coefficients * scales)
        )

    def rms_change(estimate):
        return np.sqrt(np.nanmean(np.abs(estimate - original) ** 2))

    assert rms_change(rounded) > 1e-6  # the perturbation is amplified
    assert rms_change(rescaled) <= 1.3 * rms_change(rounded)


def _analytic_partial_coherence(n_fft):
    """Partial coherence and coherence of the strong chain 0 -> 1 -> 2.

    From the analytic spectrum ``S`` of ``_STRONG_CHAIN_COEFFICIENTS`` with
    identity innovations: ``P = inv(S)``, partial coherence
    ``|P_ij|^2 / (P_ii P_jj)`` and coherence ``|S_ij|^2 / (S_ii S_jj)``, each of
    shape ``(n_nonnegative_frequencies, 3, 3)``. Also returns ``S`` on the full
    FFT grid.
    """
    _, _, spectrum = _analytic_var(_STRONG_CHAIN_COEFFICIENTS, np.eye(3), n_fft)
    non_negative = spectrum[: n_fft // 2 + 1]

    def normalized(matrix):
        diagonal = np.real(np.diagonal(matrix, axis1=-2, axis2=-1))
        return np.abs(matrix) ** 2 / (diagonal[..., :, None] * diagonal[..., None, :])

    return normalized(np.linalg.inv(non_negative)), normalized(non_negative), spectrum


def test_partial_coherence_matches_inverse_spectrum_oracle_on_chain():
    """Fed the exact spectrum of the chain, partial coherence is the analytic
    one: the direct links are non-zero and the mediated 0-2 link is zero while
    its pairwise coherence is large."""
    assert _companion_spectral_radius(_STRONG_CHAIN_COEFFICIENTS) < 1
    expected, coherence, spectrum = _analytic_partial_coherence(256)
    connectivity = Connectivity(
        fourier_coefficients=_fourier_coefficients_with_cross_spectrum(spectrum)
    )
    actual = connectivity.partial_coherence(regularization=1e-12)[0]

    off_diagonal = ~np.eye(3, dtype=bool)
    np.testing.assert_allclose(
        actual[:, off_diagonal], expected[:, off_diagonal], rtol=0, atol=1e-8
    )
    # Premise: the oracle separates the direct links from the mediated one.
    assert expected[:, 0, 1].max() == pytest.approx(0.250, abs=1e-3)
    assert expected[:, 1, 2].max() == pytest.approx(0.817, abs=1e-3)
    assert expected[:, 0, 2].max() < 1e-12
    assert coherence[:, 0, 2].max() == pytest.approx(0.785, abs=1e-3)


def test_partial_coherence_removes_mediated_link_on_simulated_chain():
    """On data simulated from the chain, each partial-coherence curve tracks
    the analytic one, and the mediated 0-2 link stays near zero although the
    pairwise 0-2 coherence is large.

    The multitaper estimate is positively biased, so its peak overshoots the
    analytic peak; the mean absolute deviation over frequency is compared
    instead. The FFT length equals the window so both share one grid.
    """
    n_time_samples = 2000
    time_series = simulate_MVAR(
        _STRONG_CHAIN_COEFFICIENTS,
        n_time_samples=n_time_samples,
        n_trials=60,
        random_state=0,
    )
    connectivity = Connectivity.from_transform(
        Multitaper(
            time_series,
            sampling_frequency=200,
            time_halfbandwidth_product=3,
            n_fft_samples=n_time_samples,
        )
    )
    partial = connectivity.partial_coherence()[0]
    expected, _, _ = _analytic_partial_coherence(n_time_samples)

    for i, j in [(0, 1), (1, 2), (0, 2)]:
        deviation = np.mean(np.abs(partial[:, i, j] - expected[:, i, j]))
        assert deviation < 0.05, ((i, j), deviation)
    assert partial[:, 0, 2].max() < 0.05
    assert connectivity.magnitude_squared_coherence()[0, :, 0, 2].max() > 0.5


@pytest.mark.parametrize("regularization", [-1, np.inf, np.nan, True, [0.1]])
def test_partial_coherence_rejects_invalid_regularization(regularization):
    coefficients = np.ones((1, 2, 2, 2, 2), dtype=complex)
    with pytest.raises(ValueError, match="regularization"):
        Connectivity(coefficients).partial_coherence(regularization=regularization)


def test_phase_locking_value():
    """Make sure phase locking value ignores magnitudes."""
    rng = np.random.default_rng(42)
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 30, 1, 1, 2)
    fourier_coefficients = rng.uniform(
        0, 2, (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals)
    ) * np.exp(1j * np.pi / 2)
    # (n_time_samples, n_fft_samples, n_signals, n_signals)
    expected_phase_locking_value = np.ones(
        (n_time_samples, n_fft_samples, n_signals, n_signals)
    )
    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients)
    phase_locking_value = this_Conn.phase_locking_value()

    assert phase_locking_value.shape == expected_phase_locking_value.shape
    np.testing.assert_allclose(phase_locking_value, expected_phase_locking_value)


def test_corrected_imaginary_phase_locking_value():
    """ciPLV rejects zero lag and retains consistent quadrature locking."""
    zero_lag = np.ones((1, 10, 1, 1, 2), dtype=complex)
    zero_result = Connectivity(zero_lag).corrected_imaginary_phase_locking_value().squeeze()
    assert zero_result[0, 1] == 0.0

    quadrature = zero_lag.copy()
    quadrature[..., 0] = 1j
    quadrature_result = (
        Connectivity(quadrature).corrected_imaginary_phase_locking_value().squeeze()
    )
    assert quadrature_result[0, 1] == pytest.approx(1.0)
    assert quadrature_result[1, 0] == pytest.approx(1.0)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("lag", [1e-4, 1e-3, 0.3])
def test_corrected_imaginary_phase_locking_value_of_a_small_consistent_lag(dtype, lag):
    """A perfectly consistent lag ``phi`` gives ``|sin phi| / sqrt(1 - cos**2
    phi) = 1`` for any ``phi`` in (0, pi). A complex64 PLV rounds ``cos(1e-4)``
    to 1, which made the denominator 0 and the result 0; the coefficients hold
    the lag to float32 precision, so the result is 1 at either precision, and
    it is reported at the precision of ``dtype``."""
    rng = np.random.default_rng(3)
    common = np.exp(1j * rng.uniform(0, 2 * np.pi, 10))
    coefficients = np.zeros((1, 1, 10, 4, 2), dtype=np.complex64)
    coefficients[..., 0] = common[None, None, :, None]
    coefficients[..., 1] = (common * np.exp(-1j * lag))[None, None, :, None]

    result = Connectivity(coefficients, dtype=dtype).corrected_imaginary_phase_locking_value()

    assert result.dtype == np.finfo(dtype).dtype
    np.testing.assert_allclose(result[..., 0, 1], 1.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result[..., 1, 0], 1.0, rtol=0, atol=1e-6)


def test_phase_lag_index_sets_zero_phase_signals_to_zero():
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 30, 1, 1, 2)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=complex
    )

    fourier_coefficients[..., :] = [2 * np.exp(1j * 0), 3 * np.exp(1j * 0)]
    expected_phase_lag_index = np.zeros((2, 2))

    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients)
    assert np.allclose(this_Conn.phase_lag_index().squeeze(), expected_phase_lag_index)


@pytest.mark.parametrize(
    "phase_difference", [np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, 7 * np.pi / 8]
)
def test_phase_lag_index_sets_angles_up_to_pi_to_same_value(phase_difference):
    """Any consistent phase lead in (0, pi) gives the same PLI of +1 (and -1
    for the reversed pair), regardless of the lag size or magnitudes."""
    rng = np.random.default_rng(42)
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 30, 1, 1, 2)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=complex
    )
    fourier_coefficients[..., 0] = rng.uniform(
        0.1, 2, (n_time_samples, n_trials, n_tapers, n_fft_samples)
    ) * np.exp(1j * np.pi / 2)
    fourier_coefficients[..., 1] = rng.uniform(
        0.1, 2, (n_time_samples, n_trials, n_tapers, n_fft_samples)
    ) * np.exp(1j * (np.pi / 2 - phase_difference))

    expected_phase_lag_index = np.zeros((2, 2))
    expected_phase_lag_index[0, 1] = 1
    expected_phase_lag_index[1, 0] = -1

    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients)

    assert np.allclose(this_Conn.phase_lag_index().squeeze(), expected_phase_lag_index)


def test_directed_phase_lag_index_orientation_and_complement():
    coefficients = np.empty((1, 12, 1, 1, 2), dtype=complex)
    coefficients[..., 0] = np.exp(1j * np.pi / 2)
    coefficients[..., 1] = 1.0
    dpli = Connectivity(coefficients).directed_phase_lag_index().squeeze()

    assert dpli[0, 1] == 1.0
    assert dpli[1, 0] == 0.0
    assert dpli[0, 0] == 0.5
    np.testing.assert_allclose(dpli + dpli.T, 1.0)


def test_mic_and_mim_reduce_to_imaginary_coherency_for_scalar_groups():
    coefficients = np.empty((1, 20, 2, 1, 2), dtype=complex)
    coefficients[..., 0] = 1j
    coefficients[..., 1] = 1.0
    conn = Connectivity(coefficients)

    mic, mic_labels = conn.maximized_imaginary_coherency([0, 1])
    mim, mim_labels = conn.multivariate_interaction_measure([0, 1])

    np.testing.assert_array_equal(mic_labels, [0, 1])
    np.testing.assert_array_equal(mim_labels, [0, 1])
    assert mic.squeeze()[0, 1] == pytest.approx(1.0)
    assert mim.squeeze()[0, 1] == pytest.approx(1.0)
    assert np.isnan(mic.squeeze()[0, 0])


def test_mim_sums_both_modes_of_a_rank_two_imaginary_coupling():
    """With two groups of two signals, real within-group spectra W_a and W_b,
    and cross-spectrum ``i W_a^(1/2) Q_a diag(0.9, 0.8) Q_b^T W_b^(1/2)`` for
    rotations Q_a and Q_b, the whitened imaginary cross-spectrum has singular
    values 0.9 and 0.8. MIM is the sum of their squares, 1.45, which exceeds 1
    and differs from the 0.81 of the strongest mode alone; MIC is 0.9. (A
    scalar or rank-one coupling cannot tell MIM from MIC squared.)"""

    def rotation(angle):
        return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    def symmetric_root(matrix):
        values, vectors = np.linalg.eigh(matrix)
        return vectors @ np.diag(np.sqrt(values)) @ vectors.T

    within_a = np.array([[2.0, 0.5], [0.5, 1.0]])
    within_b = np.array([[1.5, -0.3], [-0.3, 0.8]])
    coupling = rotation(0.4) @ np.diag([0.9, 0.8]) @ rotation(-1.1).T
    cross = 1j * symmetric_root(within_a) @ coupling @ symmetric_root(within_b)
    spectrum = np.block([[within_a, cross], [cross.conj().T, within_b]])
    assert np.linalg.eigvalsh(spectrum).min() > 0
    n_fft = 4
    connectivity = Connectivity(
        _fourier_coefficients_with_cross_spectrum(np.broadcast_to(spectrum, (n_fft, 4, 4)))
    )
    labels = [0, 0, 1, 1]

    mim, _ = connectivity.multivariate_interaction_measure(labels)
    mic, _ = connectivity.maximized_imaginary_coherency(labels)

    np.testing.assert_allclose(mim[0, :, 0, 1], 0.9**2 + 0.8**2, rtol=1e-10)
    np.testing.assert_allclose(mim[0, :, 1, 0], 0.9**2 + 0.8**2, rtol=1e-10)
    np.testing.assert_allclose(mic[0, :, 0, 1], 0.9, rtol=1e-10)


def test_scalar_mic_mim_handle_edge_masked_morlet_data():
    """Edge-masked Morlet data supplies NaN bins; scalar MIC/MIM must mask them
    (as the component-resolved path does) rather than crash the batched SVD."""
    from spectral_connectivity import MorletWavelet

    rng = np.random.default_rng(7)
    wavelet = MorletWavelet(
        rng.standard_normal((1500, 4, 4)),
        sampling_frequency=250.0,
        frequencies=np.array([10.0, 20.0, 40.0]),
        smoothing_time=0.3,
        edge_mode="nan",
    )
    connectivity = Connectivity.from_transform(wavelet)
    labels = np.array([0, 0, 1, 1])
    mic, _ = connectivity.maximized_imaginary_coherency(labels)
    mim, _ = connectivity.multivariate_interaction_measure(labels)

    validity = to_host(wavelet.valid_time_frequency)  # (time, frequency)
    for value in (mic, mim):
        off_diagonal = value[..., 0, 1]
        assert np.all(np.isnan(off_diagonal[~validity]))  # invalid bins are NaN
        assert np.all(np.isfinite(off_diagonal[validity]))  # valid bins computed


def test_scalar_mic_mim_mask_only_participating_groups():
    """A NaN confined to one group must not invalidate a connection between two
    other, healthy groups; each connection is masked using only its own groups."""
    rng = np.random.default_rng(8)
    coefficients = rng.standard_normal((1, 40, 2, 6, 3)) + 1j * rng.standard_normal(
        (1, 40, 2, 6, 3)
    )
    coefficients[..., 2] = np.nan  # group 2 is entirely invalid
    with pytest.warns(UserWarning, match="NaN or Inf"):
        connectivity = Connectivity(coefficients)
    labels = np.array([0, 1, 2])

    for measure in (
        "maximized_imaginary_coherency",
        "multivariate_interaction_measure",
    ):
        value, _ = getattr(connectivity, measure)(labels)
        # The 0<->1 connection uses only healthy groups and must stay finite.
        assert np.all(np.isfinite(value[..., 0, 1]))
        assert np.all(np.isfinite(value[..., 1, 0]))
        # Connections that include the invalid group 2 are NaN.
        assert np.all(np.isnan(value[..., 0, 2]))
        assert np.all(np.isnan(value[..., 1, 2]))


def test_exact_cacoh_reduces_to_scalar_complex_coherency():
    rng = np.random.default_rng(923)
    first = rng.standard_normal(200) + 1j * rng.standard_normal(200)
    second = 0.6 * np.exp(-0.8j) * first + 0.8 * (
        rng.standard_normal(200) + 1j * rng.standard_normal(200)
    )
    coefficients = np.stack((first, second), axis=-1)[np.newaxis, :, np.newaxis, np.newaxis]
    connectivity = Connectivity(coefficients)

    result = connectivity.canonical_coherency([0, 1])
    score = result.scores.squeeze()
    csd = to_host(connectivity._expectation_cross_spectral_matrix()).squeeze()
    coherency = csd[0, 1] / np.sqrt(csd[0, 0].real * csd[1, 1].real)

    assert abs(score) == pytest.approx(abs(coherency), rel=1e-9)
    # Filter signs are fixed by the pattern convention, so the score is exactly
    # the conjugate coherency, not merely equal up to a sign (a pi phase flip).
    ratio = score / np.conjugate(coherency)
    assert ratio.imag == pytest.approx(0.0, abs=1e-7)
    assert ratio.real == pytest.approx(1.0, rel=1e-9)


def test_cacoh_phase_distinguishes_lead_from_lag():
    """A lagging seed must not be reported with its phase shifted by pi."""
    from spectral_connectivity import Multitaper

    fs = 500.0
    t = np.arange(0, 4, 1 / fs)
    rng = np.random.default_rng(3)
    trials = []
    for _ in range(20):
        offset = rng.uniform(0, 2 * np.pi)
        x = np.sin(2 * np.pi * 20 * t + offset)
        y = np.sin(2 * np.pi * 20 * t + offset - 2.0)  # y lags x by 2 rad
        trials.append(np.stack([y, x], 1) + 0.1 * rng.standard_normal((t.size, 2)))
    data = np.stack(trials, 1)
    connectivity = Connectivity.from_transform(
        Multitaper(data, fs, time_window_duration=4.0, time_halfbandwidth_product=2)
    )
    index = np.argmin(np.abs(connectivity.frequencies - 20))
    pairwise_phase = connectivity.coherence_phase()[0, index, 0, 1]
    score = connectivity.canonical_coherency(np.array([0, 1])).scores[0, index, 0, 0]
    # coherence_phase[0, 1] is angle(S_yx) = phase(y) - phase(x) = -2 rad.
    assert pairwise_phase == pytest.approx(-2.0, abs=0.05)
    # Scores use the conjugate convention: angle(score) == -coherence_phase.
    assert np.angle(score) == pytest.approx(2.0, abs=0.05)
    assert np.angle(score) == pytest.approx(-pairwise_phase, abs=0.05)


def test_exact_cacoh_matches_dense_phase_grid_oracle():
    rng = np.random.default_rng(924)
    coefficients = rng.standard_normal((1, 300, 1, 1, 4)) + 1j * rng.standard_normal(
        (1, 300, 1, 1, 4)
    )
    connectivity = Connectivity(coefficients)
    result = connectivity.canonical_coherency([0, 0, 1, 1], regularization=0.0)
    csd = to_host(connectivity._expectation_cross_spectral_matrix()).squeeze()

    def inverse_sqrt(matrix):
        values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
        return (vectors / np.sqrt(values)[np.newaxis, :]) @ vectors.T

    Taa = inverse_sqrt(csd[:2, :2].real)
    Tbb = inverse_sqrt(csd[2:, 2:].real)
    phases = np.linspace(0, np.pi, 20001)
    grid_maximum = max(
        np.linalg.svd(
            Taa @ np.real(np.exp(-1j * phase) * csd[:2, 2:]) @ Tbb,
            compute_uv=False,
        )[0]
        for phase in phases
    )
    assert abs(result.scores.squeeze()) == pytest.approx(grid_maximum, abs=2e-8)


def test_rich_mic_scores_filters_and_patterns_match_svd_oracle():
    rng = np.random.default_rng(925)
    coefficients = rng.standard_normal((1, 250, 1, 1, 4)) + 1j * rng.standard_normal(
        (1, 250, 1, 1, 4)
    )
    connectivity = Connectivity(coefficients)
    result = connectivity.maximized_imaginary_coherency_components(
        [0, 0, 1, 1], n_components=2, regularization=0.0
    )
    # Cross-spectral matrix C[i, j] = mean_k x_i conj(x_j), computed by hand.
    observations = coefficients[0, :, 0, 0, :]  # (n_trials, n_signals)
    csd = np.mean(observations[:, :, np.newaxis] * np.conj(observations[:, np.newaxis, :]), 0)
    filters = result.filters.squeeze()
    patterns = result.patterns.squeeze()
    first_filters = filters[:, 0, :2].T  # (n_group_signals, n_components)
    second_filters = filters[:, 1, 2:].T

    # Oracle (Ewald 2012): singular values of Re(Caa)^-1/2 Im(Cab) Re(Cbb)^-1/2;
    # filters are the whitened singular vectors.
    def inverse_sqrt(matrix):
        values, vectors = np.linalg.eigh(matrix)
        return (vectors / np.sqrt(values)) @ vectors.T

    whiten_a = inverse_sqrt(csd[:2, :2].real)
    whiten_b = inverse_sqrt(csd[2:, 2:].real)
    left, singular_values, right_h = np.linalg.svd(whiten_a @ csd[:2, 2:].imag @ whiten_b)
    np.testing.assert_allclose(result.scores.squeeze(), singular_values, rtol=1e-10)
    for component in range(2):
        # Each singular-vector pair is defined up to a joint sign flip, which
        # the outer product of the two filters removes.
        expected_outer = np.outer(whiten_a @ left[:, component], whiten_b @ right_h[component])
        np.testing.assert_allclose(
            np.outer(first_filters[:, component], second_filters[:, component]),
            expected_outer,
            atol=1e-10,
        )
    # Filters are normalized to unit variance and uncorrelated: f.T Re(C) f = I.
    np.testing.assert_allclose(
        first_filters.T @ csd[:2, :2].real @ first_filters, np.eye(2), atol=1e-12
    )
    np.testing.assert_allclose(
        second_filters.T @ csd[2:, 2:].real @ second_filters, np.eye(2), atol=1e-12
    )

    reconstructed = np.asarray(
        [
            first_filters[:, component].T @ csd[:2, 2:].imag @ second_filters[:, component]
            for component in range(2)
        ]
    )
    np.testing.assert_allclose(result.scores.squeeze(), reconstructed, atol=1e-12)
    assert np.all(np.diff(result.scores.squeeze()) <= 0)
    np.testing.assert_allclose(patterns[:, 0, :2].T, csd[:2, :2].real @ first_filters)
    np.testing.assert_allclose(patterns[:, 1, 2:].T, csd[2:, 2:].real @ second_filters)
    assert np.isnan(filters[:, 0, 2:]).all()
    assert np.isnan(filters[:, 1, :2]).all()


def test_rich_cacoh_filters_and_patterns_match_definition():
    rng = np.random.default_rng(931)
    coefficients = rng.standard_normal((1, 300, 1, 1, 4)) + 1j * rng.standard_normal(
        (1, 300, 1, 1, 4)
    )
    connectivity = Connectivity(coefficients)
    result = connectivity.canonical_coherency([0, 0, 1, 1], regularization=0.0)
    csd = to_host(connectivity._expectation_cross_spectral_matrix()).squeeze()
    score = result.scores.squeeze()
    filters = result.filters.squeeze()  # (side, signal)
    patterns = result.patterns.squeeze()
    filter_a = filters[0, :2]
    filter_b = filters[1, 2:]

    # The score magnitude is the filter-projected coherence at the fitted phase.
    phi = -np.angle(score)
    projected = np.real(np.exp(-1j * phi) * csd[:2, 2:])
    assert abs(score) == pytest.approx(filter_a @ projected @ filter_b, abs=1e-8)
    # Haufe patterns = within-group real CSD @ filter.
    np.testing.assert_allclose(patterns[0, :2], csd[:2, :2].real @ filter_a, atol=1e-10)
    np.testing.assert_allclose(patterns[1, 2:], csd[2:, 2:].real @ filter_b, atol=1e-10)
    assert np.isnan(filters[0, 2:]).all()
    assert np.isnan(filters[1, :2]).all()


def test_multivariate_components_allow_more_components_for_larger_groups():
    # Groups of unequal size: the (size-5, size-5) connection supports 3
    # components while the connections touching the size-2 group return NaN for
    # the unavailable third component (a per-connection, not global, bound).
    rng = np.random.default_rng(932)
    coefficients = rng.standard_normal((1, 8, 1, 1, 12)) + 1j * rng.standard_normal(
        (1, 8, 1, 1, 12)
    )
    labels = [0, 0] + [1] * 5 + [2] * 5
    result = Connectivity(coefficients).canonical_coherency(labels, n_components=3)
    connection_labels = result.connections.tolist()
    big = connection_labels.index([1, 2])
    small = connection_labels.index([0, 1])
    assert np.isfinite(result.scores[0, :, big, 2]).all()
    assert np.isnan(result.scores[0, :, small, 2]).all()


def test_multivariate_components_reject_when_no_connection_is_large_enough():
    connectivity = Connectivity(np.ones((1, 4, 2, 1, 4), dtype=complex))
    with pytest.raises(ValueError, match="largest per-connection"):
        connectivity.canonical_coherency([0, 0, 1, 1], n_components=3)


def test_multivariate_components_rank_truncates_whitening():
    # rank equal to the group size is a no-op; a smaller rank keeps only the
    # top whitening directions and changes the result (exercises the rank branch
    # of the inverse-square-root whitening).
    rng = np.random.default_rng(934)
    coefficients = rng.standard_normal((1, 200, 1, 1, 6)) + 1j * rng.standard_normal(
        (1, 200, 1, 1, 6)
    )
    labels = [0, 0, 0, 1, 1, 1]
    connectivity = Connectivity(coefficients)
    full = connectivity.maximized_imaginary_coherency_components(labels, rank=3)
    same = connectivity.maximized_imaginary_coherency_components(labels, rank=None)
    truncated = connectivity.maximized_imaginary_coherency_components(labels, rank=2)
    np.testing.assert_allclose(full.scores, same.scores, atol=1e-10)
    assert not np.allclose(full.scores, truncated.scores)


def test_multivariate_components_warn_on_rank_deficient_group():
    rng = np.random.default_rng(933)
    coefficients = rng.standard_normal((1, 6, 2, 16, 6)) + 1j * rng.standard_normal(
        (1, 6, 2, 16, 6)
    )
    coefficients[..., 2] = coefficients[..., 0]  # duplicate channel -> rank 2 of 3
    connectivity = Connectivity(coefficients)
    with pytest.warns(UserWarning, match="null space"):
        connectivity.maximized_imaginary_coherency_components(
            [0, 0, 0, 1, 1, 1], n_components=3
        )


def test_multicomponent_cacoh_components_are_uncorrelated_within_each_group():
    """Successive components are deflated in whitened space (CCA-style), so
    the component signals ``a_k^T x`` are mutually uncorrelated with unit
    variance within each group: ``A Re(Caa) A^T = I`` for the stacked filters.
    Channel-space orthogonality (``A A^T`` diagonal) is *not* the invariant --
    it depends on the channel basis."""
    rng = np.random.default_rng(926)
    coefficients = rng.standard_normal((1, 300, 1, 1, 6)) + 1j * rng.standard_normal(
        (1, 300, 1, 1, 6)
    )
    connectivity = Connectivity(coefficients)
    result = connectivity.canonical_coherency([0, 0, 0, 1, 1, 1], n_components=3)
    csd = to_host(connectivity._expectation_cross_spectral_matrix()).squeeze()
    filters = result.filters.squeeze()  # (component, side, signal)

    for side, indices in enumerate((slice(0, 3), slice(3, 6))):
        local = filters[:, side, indices]  # (component, group signal)
        component_covariance = local @ csd[indices, indices].real @ local.T
        np.testing.assert_allclose(component_covariance, np.eye(3), atol=1e-8)
    assert result.group_membership.tolist() == [
        [True, True, True, False, False, False],
        [False, False, False, True, True, True],
    ]


def test_multicomponent_cacoh_is_invariant_to_within_group_mixing():
    """CaCoh whitens each group, so an invertible real mixing of one group's
    channels must not change any component's coherence: the deflation has to
    happen in whitened space, not on the channel-space filters (which made
    component 2 depend on the channel basis)."""
    rng = np.random.default_rng(5)
    n_observations = 400
    observations = rng.standard_normal((n_observations, 6)) + 1j * rng.standard_normal(
        (n_observations, 6)
    )
    observations = observations @ (
        rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    )
    mixing = np.eye(6)
    mixing[0, 0] = 10.0  # rescale one channel of group 0 ...
    mixing[1, 2] = 0.7  # ... and mix two others
    labels = [0, 0, 0, 1, 1, 1]

    def cacoh(data):
        coefficients = data[np.newaxis, :, np.newaxis, np.newaxis, :]
        return Connectivity(coefficients).canonical_coherency(
            labels, n_components=3, regularization=0.0
        )

    base = cacoh(observations)
    mixed = cacoh(observations @ mixing.T)
    magnitudes = np.abs(base.scores[0, 0, 0])
    assert np.all(np.diff(magnitudes) <= 1e-10)  # deflated maxima are nested
    assert magnitudes[-1] > 0.05  # three genuine components, no phantom
    np.testing.assert_allclose(np.abs(mixed.scores[0, 0, 0]), magnitudes, atol=1e-8)
    # The sign convention (dominant pattern coefficient) is not mixing-invariant,
    # so the phase is invariant modulo pi.
    np.testing.assert_allclose(
        np.exp(2j * np.angle(mixed.scores)), np.exp(2j * np.angle(base.scores)), atol=1e-7
    )


def test_single_component_cacoh_matches_reference_values():
    """``n_components=1`` is untouched by the multi-component deflation
    rewrite: these values were recorded from the previous implementation."""
    rng = np.random.default_rng(926)
    shape = (1, 300, 1, 4, 6)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    mixing = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    connectivity = Connectivity(coefficients @ mixing.T)
    labels = [0, 0, 0, 1, 1, 1]

    result = connectivity.canonical_coherency(labels, n_components=1, regularization=0.0)
    expected = np.array(
        [
            -0.3155533259549125 + 0.53533243028994j,
            -0.45746410150711864 + 0.48380284370675963j,
            -0.4677036349374889 + 0.4739229712029209j,
        ]
    )
    np.testing.assert_allclose(result.scores[0, :, 0, 0], expected, rtol=1e-7, atol=1e-9)

    truncated = connectivity.canonical_coherency(labels, n_components=1, rank=2)
    expected_rank2 = np.array(
        [
            -0.2513435224216316 + 0.5014039550925226j,
            -0.24636457719656235 + 0.4589689712533661j,
            -0.23909146778158655 + 0.48089648128444523j,
        ]
    )
    np.testing.assert_allclose(
        truncated.scores[0, :, 0, 0], expected_rank2, rtol=1e-7, atol=1e-9
    )


@pytest.mark.parametrize(
    "method", ["canonical_coherency", "maximized_imaginary_coherency_components"]
)
def test_multivariate_components_zero_components_beyond_group_rank(method):
    """A rank-deficient group cannot support more components than its rank; the
    extra "phantom" components must come back with a zero score and an all-zero
    filter/pattern, as the warning promises, not a spurious optimized value or
    an arbitrary null-space singular vector."""
    rng = np.random.default_rng(4)
    coefficients = rng.standard_normal((1, 400, 1, 1, 5)) + 1j * rng.standard_normal(
        (1, 400, 1, 1, 5)
    )
    # Append a copy of channel 0 as channel 5, making group A = {0, 2, 5} rank 2.
    coefficients = np.concatenate(
        [coefficients, coefficients[..., :1]], axis=-1
    )  # channels 0..5, channel 5 == channel 0
    connectivity = Connectivity(coefficients)
    with pytest.warns(UserWarning, match="phantom"):
        result = getattr(connectivity, method)([0, 1, 0, 1, 1, 0], n_components=3)
    # Group A ({0, 2, 5}) has a duplicated channel -> rank 2; the third component
    # is unsupported.
    phantom_score = np.abs(result.scores[..., 0, 2])
    phantom_filters = result.filters[..., 0, 2, :, :]
    phantom_patterns = result.patterns[..., 0, 2, :, :]
    assert np.nanmax(phantom_score) < 1e-10
    assert np.nanmax(np.abs(phantom_filters)) < 1e-10
    assert np.nanmax(np.abs(phantom_patterns)) < 1e-10
    # The two supported components are still non-degenerate.
    assert np.nanmax(np.abs(result.scores[..., 0, 0])) > 1e-3


@pytest.mark.parametrize(
    "method", ["canonical_coherency", "maximized_imaginary_coherency_components"]
)
def test_multivariate_components_validate_group_geometry(method):
    connectivity = Connectivity(np.ones((1, 4, 2, 1, 4), dtype=complex))
    with pytest.raises(ValueError, match="length n_signals"):
        getattr(connectivity, method)([0, 1])
    with pytest.raises(ValueError, match="n_components"):
        getattr(connectivity, method)([0, 0, 1, 1], n_components=3)


@pytest.mark.parametrize(
    "method",
    [
        "canonical_coherence",
        "canonical_coherency",
        "maximized_imaginary_coherency",
        "multivariate_interaction_measure",
        "maximized_imaginary_coherency_components",
    ],
)
@pytest.mark.parametrize("missing_label", [np.nan, None])
@pytest.mark.parametrize("present_labels", [[0, 0, 1], ["a", "a", "b"]])
def test_group_measures_reject_missing_labels(method, missing_label, present_labels):
    """A missing label must not create an empty, all-false signal group, nor,
    among string labels, a group named "nan" or "None"."""
    rng = np.random.default_rng(924)
    coefficients = rng.standard_normal((1, 6, 2, 8, 4)) + 1j * rng.standard_normal(
        (1, 6, 2, 8, 4)
    )
    connectivity = Connectivity(coefficients)

    with pytest.raises(ValueError, match="missing values"):
        getattr(connectivity, method)([*present_labels, missing_label])


def test_mic_rejects_single_group_and_non_positive_rank():
    coefficients = np.empty((1, 20, 2, 1, 3), dtype=complex)
    coefficients[..., 0] = 1j
    coefficients[..., 1] = 1.0
    coefficients[..., 2] = 0.5j
    conn = Connectivity(coefficients)
    with pytest.raises(ValueError, match="at least two groups"):
        conn.maximized_imaginary_coherency([0, 0, 0])
    with pytest.raises(ValueError, match="rank must be a positive integer"):
        conn.multivariate_interaction_measure([0, 1, 1], rank=0)


def test_partial_coherence_warns_and_nans_on_zero_power():
    rng = np.random.default_rng(919)
    coefficients = rng.standard_normal((1, 6, 2, 4, 3)) + 1j * rng.standard_normal(
        (1, 6, 2, 4, 3)
    )
    coefficients[:, :, :, 0, :] = 0.0  # a fully dead frequency bin
    conn = Connectivity(coefficients, is_one_sided=False)
    with pytest.warns(UserWarning, match="zero power"):
        result = conn.partial_coherence(regularization=1e-10)
    assert np.isnan(result[:, 0]).all()


def test_mic_and_mim_are_invariant_to_within_group_real_mixing():
    rng = np.random.default_rng(103)
    coefficients = rng.standard_normal((1, 300, 2, 3, 4)) + 1j * (
        rng.standard_normal((1, 300, 2, 3, 4))
    )
    labels = np.array([0, 0, 1, 1])
    original = Connectivity(coefficients)

    first_mix = np.array([[2.0, 0.4], [-0.3, 1.2]])
    second_mix = np.array([[0.8, -0.2], [0.5, 1.7]])
    mixed = coefficients.copy()
    mixed[..., :2] = np.einsum("...i,ji->...j", coefficients[..., :2], first_mix)
    mixed[..., 2:] = np.einsum("...i,ji->...j", coefficients[..., 2:], second_mix)
    transformed = Connectivity(mixed)

    original_mic, _ = original.maximized_imaginary_coherency(labels)
    mixed_mic, _ = transformed.maximized_imaginary_coherency(labels)
    original_mim, _ = original.multivariate_interaction_measure(labels)
    mixed_mim, _ = transformed.multivariate_interaction_measure(labels)

    np.testing.assert_allclose(mixed_mic, original_mic, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(mixed_mim, original_mim, rtol=1e-9, atol=1e-10)


def test_cacoh_magnitude_is_at_least_mic():
    # CaCoh maximizes |Re(exp(-i*phi) * whitened CSD)| over all phases; MIC is
    # the imaginary-axis (phi = pi/2) special case, so |CaCoh| >= MIC.
    rng = np.random.default_rng(935)
    coefficients = rng.standard_normal((1, 300, 2, 3, 4)) + 1j * (
        rng.standard_normal((1, 300, 2, 3, 4))
    )
    connectivity = Connectivity(coefficients)
    labels = [0, 0, 1, 1]
    cacoh = connectivity.canonical_coherency(labels, n_components=1)
    mic = connectivity.maximized_imaginary_coherency_components(labels, n_components=1)
    assert np.all(np.abs(cacoh.scores) >= mic.scores - 1e-9)


def test_cacoh_zero_cross_spectrum_does_not_warn():
    # Independent one-hot observations give identity within-group spectra and an
    # exactly zero between-group spectrum. The phase objective is therefore flat:
    # both finite-difference derivatives are zero throughout Newton refinement.
    coefficients = np.zeros((1, 4, 1, 1, 4), dtype=complex)
    coefficients[0, :, 0, 0, :] = np.eye(4)
    connectivity = Connectivity(coefficients, is_one_sided=True, frequencies=np.array([1.0]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = connectivity.canonical_coherency([0, 0, 1, 1], n_components=2)

    np.testing.assert_array_equal(result.scores, 0.0)


def test_cacoh_components_stay_uncorrelated_for_zero_cross_spectrum():
    """With an exactly zero between-group cross-spectrum every direction scores
    0 and the SVD's singular vectors are arbitrary, so deflating by a projector
    built from them can return the same filter for every component. The
    components must still be distinct and uncorrelated within each group:
    ``A Re(Caa) A^T = I`` for the stacked filters."""
    coefficients = np.zeros((1, 6, 1, 1, 6), dtype=complex)
    coefficients[0, :, 0, 0, :] = np.eye(6)
    connectivity = Connectivity(coefficients, is_one_sided=True, frequencies=np.array([1.0]))
    result = connectivity.canonical_coherency([0, 0, 0, 1, 1, 1], n_components=3)
    csd = to_host(connectivity._expectation_cross_spectral_matrix()).squeeze()
    filters = result.filters.squeeze()  # (component, side, signal)

    np.testing.assert_array_equal(result.scores, 0.0)
    for side, indices in enumerate((slice(0, 3), slice(3, 6))):
        local = filters[:, side, indices]  # (component, group signal)
        component_covariance = local @ csd[indices, indices].real @ local.T
        np.testing.assert_allclose(component_covariance, np.eye(3), atol=1e-10)


def test_component_methods_invariant_to_within_group_real_mixing():
    # Within-group whitening makes the scores invariant to invertible real
    # within-group mixing. MIC components all come from one whitened SVD, and
    # CaCoh deflates its higher components in whitened space, so every
    # component of both is invariant. (mne-connectivity's CaCoh deflates with the
    # channel-space filters instead, so its higher components are not.)
    rng = np.random.default_rng(936)
    coefficients = rng.standard_normal((1, 300, 2, 3, 4)) + 1j * (
        rng.standard_normal((1, 300, 2, 3, 4))
    )
    labels = np.array([0, 0, 1, 1])
    original = Connectivity(coefficients)
    first_mix = np.array([[2.0, 0.4], [-0.3, 1.2]])
    second_mix = np.array([[0.8, -0.2], [0.5, 1.7]])
    mixed = coefficients.copy()
    mixed[..., :2] = np.einsum("...i,ji->...j", coefficients[..., :2], first_mix)
    mixed[..., 2:] = np.einsum("...i,ji->...j", coefficients[..., 2:], second_mix)
    transformed = Connectivity(mixed)

    original_mic = original.maximized_imaginary_coherency_components(
        labels, n_components=2
    ).scores
    mixed_mic = transformed.maximized_imaginary_coherency_components(
        labels, n_components=2
    ).scores
    np.testing.assert_allclose(mixed_mic, original_mic, rtol=1e-7, atol=1e-9)

    original_cacoh = original.canonical_coherency(labels, n_components=2).scores
    mixed_cacoh = transformed.canonical_coherency(labels, n_components=2).scores
    np.testing.assert_allclose(
        np.abs(mixed_cacoh), np.abs(original_cacoh), rtol=1e-7, atol=1e-9
    )
    # The sign convention is not mixing-invariant: the phase is invariant mod pi.
    np.testing.assert_allclose(
        np.exp(2j * np.angle(mixed_cacoh)), np.exp(2j * np.angle(original_cacoh)), atol=1e-7
    )


def test_weighted_phase_lag_index_sets_zero_phase_signals_to_zero():
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 30, 1, 1, 2)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=complex
    )

    fourier_coefficients[..., :] = [2 * np.exp(1j * 0), 3 * np.exp(1j * 0)]
    expected_phase_lag_index = np.zeros((2, 2))

    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients)
    assert np.allclose(
        this_Conn.weighted_phase_lag_index().squeeze(), expected_phase_lag_index
    )


def test_weighted_phase_lag_index_equals_phase_lag_index_for_identical_observations():
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 30, 1, 1, 2)
    fourier_coefficients = np.zeros(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals), dtype=complex
    )

    fourier_coefficients[..., :] = [
        1 * np.exp(1j * 3 * np.pi / 4),
        1 * np.exp(1j * 5 * np.pi / 4),
    ]

    this_Conn = Connectivity(fourier_coefficients=fourier_coefficients)
    assert np.allclose(this_Conn.phase_lag_index(), this_Conn.weighted_phase_lag_index())


def _two_signal_coefficients(first, second):
    """Stack per-observation coefficients, shape (1, n_trials, n_tapers, 1), into
    Fourier coefficients of shape (1, n_trials, n_tapers, 1, 2)."""
    return np.stack([first, second], axis=-1)


def _imaginary_cross_spectrum(coefficients):
    """Per-observation Im(z_0 conj(z_1)), flattened to shape (n_observations,)."""
    return np.imag(coefficients[..., 0] * np.conj(coefficients[..., 1])).ravel()


def _consistent_lead_coefficients(rng, lead, shape=(1, 200, 5, 1)):
    """Random magnitudes and absolute phases; signal 0 leads signal 1 by ``lead``
    (which may vary per observation)."""
    common_phase = rng.uniform(0, 2 * np.pi, shape)
    first = rng.uniform(0.5, 3, shape) * np.exp(1j * (common_phase + lead))
    second = rng.uniform(0.5, 3, shape) * np.exp(1j * common_phase)
    return _two_signal_coefficients(first, second)


def _three_quarters_lead(rng, shape=(1, 200, 5, 1)):
    """Per-observation lead of +pi/2 for 3/4 of observations and -pi/2 for 1/4."""
    n_observations = int(np.prod(shape))
    signs = np.ones(n_observations)
    signs[: n_observations // 4] = -1
    return rng.permutation(signs).reshape(shape) * np.pi / 2


def _independent_phase_coefficients(rng, shape=(1, 200, 5, 1)):
    """Two signals with independent uniform phases and random magnitudes."""
    first = rng.uniform(0.5, 3, shape) * np.exp(1j * rng.uniform(0, 2 * np.pi, shape))
    second = rng.uniform(0.5, 3, shape) * np.exp(1j * rng.uniform(0, 2 * np.pi, shape))
    return _two_signal_coefficients(first, second)


def test_debiased_squared_phase_lag_index():
    """Equals (n * PLI**2 - 1) / (n - 1) with PLI the mean sign of Im(S_01).

    The plain PLI**2 differs by ~1/n, so the closed form (not a loose
    near-zero bound) is what distinguishes the debiased estimator.
    """
    rng = np.random.default_rng(0)
    n_observations = 200 * 5

    independent = _independent_phase_coefficients(rng)
    pli = np.mean(np.sign(_imaginary_cross_spectrum(independent)))
    expected = (n_observations * pli**2 - 1) / (n_observations - 1)
    result = Connectivity(independent).debiased_squared_phase_lag_index().squeeze()
    assert result[0, 1] == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert result[1, 0] == pytest.approx(expected, rel=1e-12, abs=1e-15)
    # Unbiased under the null: within a few 1 / n of zero (not <= 0).
    assert abs(result[0, 1]) < 30 / n_observations

    # 3/4 of observations lead, 1/4 lag -> PLI = 0.5 exactly.
    coupled = _consistent_lead_coefficients(rng, _three_quarters_lead(rng))
    coupled_result = Connectivity(coupled).debiased_squared_phase_lag_index().squeeze()
    expected_coupled = (n_observations * 0.25 - 1) / (n_observations - 1)
    assert coupled_result[0, 1] == pytest.approx(expected_coupled, rel=1e-12)


def test_debiased_squared_weighted_phase_lag_index():
    """Matches ((sum Im)**2 - sum Im**2) / ((sum |Im|)**2 - sum Im**2) (Vinck
    2011, eq. 8), is unbiased (not non-positive) for independent phases, and is
    exactly 1 for a consistent phase lead."""
    rng = np.random.default_rng(0)
    n_observations = 200 * 5

    def hand_computed(coefficients):
        imaginary = _imaginary_cross_spectrum(coefficients)
        squared_sum = np.sum(imaginary**2)
        return (np.sum(imaginary) ** 2 - squared_sum) / (
            np.sum(np.abs(imaginary)) ** 2 - squared_sum
        )

    independent = _independent_phase_coefficients(rng)
    result = Connectivity(independent).debiased_squared_weighted_phase_lag_index().squeeze()
    assert result[0, 1] == pytest.approx(hand_computed(independent), rel=1e-10, abs=1e-15)
    assert result[1, 0] == pytest.approx(result[0, 1], rel=1e-12)
    assert abs(result[0, 1]) < 30 / n_observations

    coupled = _consistent_lead_coefficients(rng, _three_quarters_lead(rng))
    coupled_result = Connectivity(coupled).debiased_squared_weighted_phase_lag_index()
    expected_coupled = hand_computed(coupled)
    assert expected_coupled > 0.1
    assert coupled_result.squeeze()[0, 1] == pytest.approx(expected_coupled, rel=1e-10)

    locked = _consistent_lead_coefficients(rng, np.pi / 3)
    locked_result = Connectivity(locked).debiased_squared_weighted_phase_lag_index()
    assert locked_result.squeeze()[0, 1] == pytest.approx(1.0, rel=1e-12)


def test_pairwise_phase_consistency():
    """Matches (|sum exp(i dphi)|**2 - n) / (n**2 - n) (Vinck 2010), ignores
    magnitudes, and is unbiased (not non-positive) for independent phases."""
    rng = np.random.default_rng(0)
    n_observations = 200 * 5

    def hand_computed(coefficients):
        unit = coefficients / np.abs(coefficients)
        resultant = np.sum(unit[..., 0] * np.conj(unit[..., 1]))
        return (np.abs(resultant) ** 2 - n_observations) / (n_observations**2 - n_observations)

    independent = _independent_phase_coefficients(rng)
    ppc = Connectivity(independent).pairwise_phase_consistency().squeeze()
    assert ppc[0, 1] == pytest.approx(hand_computed(independent), rel=1e-10, abs=1e-15)
    assert ppc[1, 0] == pytest.approx(ppc[0, 1], rel=1e-12)
    np.testing.assert_allclose(np.diag(ppc), 1.0)
    # Unbiased under the null: within a few 1 / n of zero (not <= 0).
    assert abs(ppc[0, 1]) < 20 / n_observations

    # Power is ignored: unit-magnitude coefficients with the same phases give
    # the same result.
    unit_magnitude = independent / np.abs(independent)
    unit_ppc = Connectivity(unit_magnitude).pairwise_phase_consistency().squeeze()
    np.testing.assert_allclose(ppc, unit_ppc, rtol=1e-10, atol=1e-15)

    # Phase differences of pi for 3/4 and 0 for 1/4 of observations give a
    # resultant of n / 2, so PPC = (n / 4 - 1) / (n - 1).
    coupled = _consistent_lead_coefficients(rng, _three_quarters_lead(rng) + np.pi / 2)
    coupled_ppc = Connectivity(coupled).pairwise_phase_consistency().squeeze()
    expected_coupled = (n_observations / 4 - 1) / (n_observations - 1)
    assert coupled_ppc[0, 1] == pytest.approx(expected_coupled, rel=1e-10)


def _von_mises_lead_coefficients(rng, mean_lead, concentration, n_replicates, n_observations):
    """Coefficients whose phase difference is von Mises, one replicate per time window.

    Signal 0 leads signal 1 by an independent von Mises(mean_lead,
    concentration) angle in each observation; magnitudes and the common phase
    are random. Shape (n_replicates, n_observations, 1, 1, 2): the default
    expectation averages the trial axis, so each measure returns one estimate
    per replicate, at ``[:, 0, 0, 1]``.
    """
    shape = (n_replicates, n_observations, 1, 1)
    lead = rng.vonmises(mean_lead, concentration, shape)
    return _consistent_lead_coefficients(rng, lead, shape)


def _von_mises_expectation(function, mean, concentration):
    """E[function(angle)] for a von Mises(mean, concentration) angle.

    Integrated over one period, split at pi so that a function of the sign of
    sin(angle) is smooth on each piece.
    """
    return scipy.stats.vonmises(concentration, loc=mean).expect(
        function, lb=0, ub=2 * np.pi, points=[np.pi], epsabs=1e-12
    )


@pytest.mark.parametrize("n_observations", [4, 7])
def test_pairwise_phase_consistency_is_unbiased_and_squared_plv_is_not(n_observations):
    """E[PPC] = rho**2 and E[PLV**2] = rho**2 + (1 - rho**2) / n, checked at n = 4 and 7.

    For n independent phase differences with population resultant length rho
    (I1(kappa) / I0(kappa) for a von Mises phase), |sum exp(i dphi)|**2 has
    expectation n + n (n - 1) rho**2: n unit terms and n (n - 1) cross terms.
    Dividing by n**2 gives the squared phase locking value, biased up by
    (1 - rho**2) / n; the pairwise phase consistency averages the cross terms
    alone, so it is unbiased. A wrong count in either normalization moves the
    mean by order 1 / n, which is large against the Monte Carlo error when n
    is small.
    """
    rng = np.random.default_rng(20261120)
    concentration = 1.5
    connectivity = Connectivity(
        _von_mises_lead_coefficients(rng, 0.6, concentration, 100_000, n_observations)
    )
    squared_resultant_length = (
        scipy.special.i1e(concentration) / scipy.special.i0e(concentration)
    ) ** 2
    plv_bias = (1 - squared_resultant_length) / n_observations

    squared_plv = connectivity.phase_locking_value()[:, 0, 0, 1] ** 2
    ppc = connectivity.pairwise_phase_consistency()[:, 0, 0, 1]

    mean_squared_plv, squared_plv_limit = replicate_mean_and_limit(squared_plv)
    mean_ppc, ppc_limit = replicate_mean_and_limit(ppc)
    assert abs(mean_squared_plv - (squared_resultant_length + plv_bias)) < squared_plv_limit
    assert abs(mean_ppc - squared_resultant_length) < ppc_limit
    # The bias that separates the two estimators is many times the limits.
    assert plv_bias > 10 * max(squared_plv_limit, ppc_limit)


def test_debiased_squared_phase_lag_index_is_unbiased_for_the_squared_sign_imbalance():
    """E[debiased PLI**2] = (P(Im > 0) - P(Im < 0))**2; PLI**2 adds (1 - q**2) / n.

    The sign of Im(X_0 conj(X_1)) is that of sin(dphi): +1 with probability
    p = P(0 < dphi < pi), from the von Mises density, and -1 otherwise, so its
    mean is q = 2 p - 1. The mean of n independent signs, squared, has
    expectation q**2 + (1 - q**2) / n, and (n PLI**2 - 1) / (n - 1) removes
    exactly that bias. The mean lead of 0.6 rad keeps q**2 away from 0 and 1,
    so replacing n - 1 by n, or returning the plain square, moves the mean.
    """
    rng = np.random.default_rng(20261121)
    mean_lead, concentration, n_observations = 0.6, 1.5, 5
    connectivity = Connectivity(
        _von_mises_lead_coefficients(rng, mean_lead, concentration, 100_000, n_observations)
    )
    probability_leading = _von_mises_expectation(
        lambda angle: np.sin(angle) > 0, mean_lead, concentration
    )
    squared_sign_imbalance = (2 * probability_leading - 1) ** 2
    plain_bias = (1 - squared_sign_imbalance) / n_observations

    debiased = connectivity.debiased_squared_phase_lag_index()[:, 0, 0, 1]
    squared_pli = connectivity.phase_lag_index()[:, 0, 0, 1] ** 2

    mean_debiased, debiased_limit = replicate_mean_and_limit(debiased)
    mean_squared_pli, squared_pli_limit = replicate_mean_and_limit(squared_pli)
    assert 0.1 < squared_sign_imbalance < 0.9
    assert abs(mean_debiased - squared_sign_imbalance) < debiased_limit
    assert abs(mean_squared_pli - (squared_sign_imbalance + plain_bias)) < squared_pli_limit
    assert plain_bias > 10 * max(debiased_limit, squared_pli_limit)


def test_debiased_squared_weighted_phase_lag_index_has_zero_mean_without_a_phase_lag():
    """With Im(X) symmetric about 0 its expectation is exactly 0; checked at n = 5.

    The estimator is sum_{j != k} Im_j Im_k / sum_{j != k} |Im_j| |Im_k|. Given
    the magnitudes |Im_k|, the signs of a symmetric Im are independent fair
    coin flips, so every cross term of the numerator has mean 0 while the
    denominator is fixed. The plain squared index (sum Im)**2 / (sum |Im|)**2
    keeps the j == k terms: its expectation is E[sum Im**2 / (sum |Im|)**2],
    at least 1 / n by the Cauchy-Schwarz inequality. Phase differences
    concentrated about 0 (zero-lag locking) with random amplitudes give such a
    symmetric Im.
    """
    rng = np.random.default_rng(20261122)
    n_observations = 5
    connectivity = Connectivity(
        _von_mises_lead_coefficients(rng, 0.0, 2.0, 100_000, n_observations)
    )

    debiased = connectivity.debiased_squared_weighted_phase_lag_index()[:, 0, 0, 1]
    squared_wpli = connectivity.weighted_phase_lag_index()[:, 0, 0, 1] ** 2

    mean_debiased, debiased_limit = replicate_mean_and_limit(debiased)
    mean_squared_wpli, squared_wpli_limit = replicate_mean_and_limit(squared_wpli)
    assert abs(mean_debiased) < debiased_limit
    assert mean_squared_wpli > 1 / n_observations - squared_wpli_limit
    assert 1 / n_observations > 10 * max(debiased_limit, squared_wpli_limit)


def test_debiased_squared_weighted_phase_lag_index_with_equal_weights_is_unbiased():
    """With |Im(X)| the same in every observation its expectation is exactly q**2; checked at n = 5.

    The weights then cancel, and the estimator is that of the debiased squared
    phase lag index: the mean over pairs j != k of s_j s_k for the signs s of
    Im(X), whose expectation is the squared sign imbalance q**2. Unit
    amplitudes with a lead of +pi/3 in 3/4 of the observations and -pi/3 in
    the rest give q = 1/2. The test without a phase lag cannot see the
    estimator's denominator; this one does: with the j == k terms left in it,
    the mean would be 0.25 (n - 1) / n = 0.20.
    """
    rng = np.random.default_rng(20261126)
    n_observations = 5
    shape = (100_000, n_observations, 1, 1)
    lead = np.where(rng.random(shape) < 0.75, 1, -1) * np.pi / 3
    common_phase = rng.uniform(0, 2 * np.pi, shape)
    connectivity = Connectivity(
        _two_signal_coefficients(np.exp(1j * (common_phase + lead)), np.exp(1j * common_phase))
    )

    debiased = connectivity.debiased_squared_weighted_phase_lag_index()[:, 0, 0, 1]

    mean_debiased, limit = replicate_mean_and_limit(debiased)
    assert abs(mean_debiased - 0.25) < limit
    # The shift from a denominator with its j == k terms is many times the limit.
    assert 0.25 / n_observations > 5 * limit


def test_debiased_squared_weighted_phase_lag_index_converges_to_the_population_ratio():
    """At moderate n its mean is (E[Im X])**2 / (E|Im X|)**2, up to a bias of order 1 / n.

    With amplitudes independent of the phase difference, Im(X) is an amplitude
    times sin(dphi) and the amplitude moments cancel in the ratio, leaving
    (E[sin(dphi)])**2 / (E|sin(dphi)|)**2 for a von Mises dphi. The limit is
    about 4% of that value, and the estimator's own bias uses part of it on
    one side, so a small error in the normalization is not seen here: a
    denominator 2% too large or 5% too small passes.
    """
    rng = np.random.default_rng(20261123)
    mean_lead, concentration, n_observations = 0.6, 2.0, 50
    connectivity = Connectivity(
        _von_mises_lead_coefficients(rng, mean_lead, concentration, 20_000, n_observations)
    )
    population = (
        _von_mises_expectation(np.sin, mean_lead, concentration)
        / _von_mises_expectation(lambda angle: np.abs(np.sin(angle)), mean_lead, concentration)
    ) ** 2

    debiased = connectivity.debiased_squared_weighted_phase_lag_index()[:, 0, 0, 1]

    mean_debiased, monte_carlo_limit = replicate_mean_and_limit(debiased)
    # The numerator and denominator are unbiased for (E[Im])**2 and (E|Im|)**2,
    # but their ratio is not: to first order (the delta method for a ratio of
    # U-statistics) its bias is
    #   (4 / n) (theta Var|Im| / (E|Im|)**2 - E[Im] Cov(Im, |Im|) / (E|Im|)**3),
    # theta being the population ratio, which is -0.23 / n for this phase
    # distribution and amplitudes uniform on [0.5, 3]. Allow 0.5 / n for it.
    ratio_bias_allowance = 0.5 / n_observations
    assert 0.3 < population < 0.6
    assert monte_carlo_limit < ratio_bias_allowance
    assert abs(mean_debiased - population) < monte_carlo_limit + ratio_bias_allowance


def test__bandpass_keeps_the_masked_bins():
    data = np.arange(0, 10).reshape((2, 5))
    frequencies = np.arange(0, 5) * 2.0  # 0, 2, 4, 6, 8
    mask = np.array([False, True, True, False, False])
    filtered_data, filtered_frequencies = _bandpass(
        to_device(data), frequencies, mask, axis=-1
    )
    np.testing.assert_array_equal(filtered_frequencies, [2.0, 4.0])
    np.testing.assert_array_equal(to_host(filtered_data), [[1, 2], [6, 7]])


@pytest.mark.parametrize("measure", ["group_delay", "delay", "phase_slope_index"])
@pytest.mark.parametrize(
    "band",
    [[10.0], [10.0, 20.0, 30.0], [20.0, 10.0], [np.nan, 10.0], [0.0, np.inf]],
)
def test_frequency_range_must_be_two_finite_ordered_values(measure, band):
    rng = np.random.default_rng(19)
    shape = (1, 6, 2, 32, 2)
    connectivity = Connectivity(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        frequencies=np.fft.fftfreq(32, d=1 / 100.0),
    )
    with pytest.raises(ValueError, match="frequency_range must be two finite"):
        getattr(connectivity, measure)(frequency_range=band)


@pytest.mark.parametrize("measure", ["group_delay", "delay", "phase_slope_index"])
@pytest.mark.parametrize(
    "band",
    [
        pytest.param([60.0, 70.0], id="beyond-nyquist"),
        pytest.param([12.6, 15.5], id="between-adjacent-bins"),
    ],
)
def test_frequency_range_must_contain_a_frequency_bin(measure, band):
    """A well-formed band holding no bin must raise, not return a silent result.

    Regression: group_delay returned all-NaN delays and delay an empty
    frequency axis without a warning; only phase_slope_index raised.
    """
    rng = np.random.default_rng(19)
    shape = (1, 6, 2, 32, 2)
    connectivity = Connectivity(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        frequencies=np.fft.fftfreq(32, d=1 / 100.0),  # bins every 3.125 Hz to 50 Hz
    )
    with pytest.raises(ValueError, match="contains no frequency bin"):
        getattr(connectivity, measure)(frequency_range=band)


@pytest.mark.parametrize(
    ("frequency_difference", "frequency_resolution", "expected_step"),
    [(2.0, 5.0, 3), (5.0, 2.0, 1), (2.0, 2.0, 1)],
)
def test__get_independent_frequency_step(
    frequency_difference, frequency_resolution, expected_step
):
    step = _get_independent_frequency_step(frequency_difference, frequency_resolution)
    assert step == expected_step


@pytest.mark.parametrize(
    ("is_significant", "expected_is_significant"),
    [
        (
            np.array([False, True, True, False, True, True, True, False]),
            np.array([False, False, False, False, True, True, True, False]),
        ),
        (np.ones((10,), dtype=bool), np.ones((10,), dtype=bool)),
    ],
)
def test__find_largest_significant_group(is_significant, expected_is_significant):
    assert np.allclose(
        _find_largest_significant_group(is_significant), expected_is_significant
    )


def test__find_largest_significant_group_with_no_significant():
    is_significant = np.zeros((10,), dtype=bool)
    expected_is_significant = np.zeros((10,), dtype=bool)

    assert np.allclose(
        _find_largest_significant_group(is_significant), expected_is_significant
    )


def test__get_independent_frequencies():
    is_significant = np.zeros((10,), dtype=bool)
    is_significant[3:7] = True
    frequency_step = 2

    expected_is_significant = np.zeros((10,), dtype=bool)
    expected_is_significant[3:7:frequency_step] = True

    assert np.allclose(
        _get_independent_frequencies(is_significant, frequency_step),
        expected_is_significant,
    )


@pytest.mark.parametrize(
    ("min_group_size", "expected_is_significant"),
    [
        (3, np.zeros((10,), dtype=bool)),
        (
            1,
            np.array(
                [False, False, False, False, True, False, True, False, False, False],
                dtype=bool,
            ),
        ),
    ],
)
def test__find_largest_independent_group(min_group_size, expected_is_significant):
    is_significant = np.zeros((10,), dtype=bool)
    is_significant[1:3] = True
    is_significant[4:7] = True
    is_significant[8] = True
    frequency_step = 2

    assert np.allclose(
        _find_largest_independent_group(
            is_significant, frequency_step, min_group_size=min_group_size
        ),
        expected_is_significant,
    )


def test_largest_independent_group_vectorized_matches_reference():
    """The vectorized selection equals the per-slice reference exactly.

    ``_find_significant_frequencies`` selects the largest independent
    significant cluster per (batch, pair) slice with a single vectorized pass
    instead of ``np.apply_along_axis(_find_largest_independent_group, ...)``.
    The two must agree bit-for-bit (it is boolean logic) over random inputs and
    the edge cases (all/none significant, a single frequency, tied clusters).
    The chunked path (bounded memory) must match the single-pass path.
    """
    from spectral_connectivity import connectivity as conn_mod
    from spectral_connectivity.connectivity import (
        _largest_independent_group_along_frequency,
    )

    rng = np.random.default_rng(0)
    for _ in range(200):
        n_batch = int(rng.integers(1, 4))
        n_frequencies = int(rng.integers(1, 25))
        n_pairs = int(rng.integers(1, 6))
        is_significant = rng.random((n_batch, n_frequencies, n_pairs)) < rng.uniform(0.1, 0.9)
        frequency_step = int(rng.integers(1, 4))
        min_group_size = int(rng.integers(1, 5))
        reference = np.apply_along_axis(
            _find_largest_independent_group,
            -2,
            is_significant,
            frequency_step,
            min_group_size,
        )
        vectorized = _largest_independent_group_along_frequency(
            is_significant, frequency_step, min_group_size
        )
        np.testing.assert_array_equal(vectorized, reference)
        # A tiny chunk cap forces the slices through several bounded chunks and
        # must give the identical result.
        with patch.object(conn_mod, "_SIGNIFICANCE_SELECTION_CHUNK_ELEMENTS", 7):
            chunked = _largest_independent_group_along_frequency(
                is_significant, frequency_step, min_group_size
            )
        np.testing.assert_array_equal(chunked, reference)

    # An empty frequency band (n_frequencies == 0) must return an empty result,
    # not raise (the reshape cannot infer a -1 dimension at size 0).
    empty = np.zeros((2, 0, 3), dtype=bool)
    empty_result = _largest_independent_group_along_frequency(empty, 2, 3)
    assert empty_result.shape == (2, 0, 3)
    assert empty_result.dtype == bool
    assert empty_result.size == 0

    # Explicit edge cases, including two equal-size clusters (first is kept).
    tie = np.array([[True, True, False, True, True, False]]).reshape(1, 6, 1)
    for shape_case in (
        np.zeros((1, 8, 2), bool),
        np.ones((1, 8, 2), bool),
        np.ones((1, 1, 3), bool),
        tie,
    ):
        for frequency_step in (1, 2, 3):
            for min_group_size in (1, 3):
                np.testing.assert_array_equal(
                    _largest_independent_group_along_frequency(
                        shape_case, frequency_step, min_group_size
                    ),
                    np.apply_along_axis(
                        _find_largest_independent_group,
                        -2,
                        shape_case,
                        frequency_step,
                        min_group_size,
                    ),
                )


def test__total_inflow():
    transfer_function = np.ones((2, 3, 3))
    noise_variance = [4, 2, 3]
    expected_total_inflow = 3 * np.ones((2, 3, 1))

    total_inflow = _total_inflow(to_device(transfer_function), to_device(noise_variance))
    assert np.allclose(to_host(total_inflow), expected_total_inflow)


def test__total_outflow():
    MVAR_Fourier_coefficients = np.ones((2, 3, 3))
    noise_variance = np.array([0.25, 0.5, 1 / 3])
    expected_total_outflow = np.ones((2, 1, 3)) * np.sqrt(1.0 / noise_variance * 3)

    assert np.allclose(
        to_host(
            _total_outflow(to_device(MVAR_Fourier_coefficients), to_device(noise_variance))
        ),
        expected_total_outflow,
    )


def test_directed_transfer_function():
    """DTF of j -> i is |H_ij|**2 / sum_k |H_ik|**2, returned at [j, i]."""
    # The coefficients are unused: the transfer function is patched below.
    c = Connectivity(fourier_coefficients=np.ones((1, 1, 1, 1, 2), dtype=complex))
    # |H|**2 = [[1, 4], [9, 25]] ([target, source]); the complex entries check
    # that the squared magnitude, not the real part, is used. The result is
    # [source, target], so each target's column sums to 1 over sources.
    transfer_function = np.array([[1.0, 2.0j], [3.0, 4.0 - 3.0j]])
    expected = np.array([[1 / 5, 9 / 34], [4 / 5, 25 / 34]])
    with patch.object(
        Connectivity, "_transfer_function", new_callable=PropertyMock
    ) as mock_prop:
        mock_prop.return_value = to_device(transfer_function)
        dtf = c.directed_transfer_function()
    np.testing.assert_allclose(dtf, expected, rtol=1e-12)


def test_partial_directed_coherence():
    """PDC of j -> i is |A_ij|**2 / sum_k |A_kj|**2, returned at [j, i]."""
    # The coefficients are unused: the MVAR coefficients are patched below.
    c = Connectivity(fourier_coefficients=np.ones((1, 1, 1, 1, 2), dtype=complex))
    # |A|**2 = [[1, 4], [9, 25]] ([target, source]). The result is
    # [source, target], so each source's row sums to 1 over targets.
    mvar_coefficients = np.array([[1.0, 2.0j], [3.0, 4.0 - 3.0j]])
    expected = np.array([[1 / 10, 9 / 10], [4 / 29, 25 / 29]])
    with patch.object(
        Connectivity, "_MVAR_Fourier_coefficients", new_callable=PropertyMock
    ) as mock_prop:
        mock_prop.return_value = to_device(mvar_coefficients)
        pdc = c.partial_directed_coherence()
    np.testing.assert_allclose(pdc, expected, rtol=1e-12)


def test_directed_coherence_is_bounded_and_normalized():
    """Directed coherence must stay in [0, 1] and normalize over sources.

    Regression test for a noise-variance broadcasting bug: the source noise
    variance was applied on the target axis (-2) instead of the source axis
    (-1), producing values > 1 whenever channels had unequal noise variances.
    The squared directed coherence sums to 1 over sources (like DTF), axis -2
    of the returned ``[source, target]`` array.
    """
    c = Connectivity(fourier_coefficients=np.ones((1, 1, 1, 1, 2), dtype=complex))
    transfer_function = np.arange(1, 5).reshape((2, 2)).astype(float)  # [target, src]
    noise_covariance = np.diag([10.0, 1.0])  # unequal per-source noise variances
    with (
        patch.object(
            Connectivity, "_transfer_function", new_callable=PropertyMock
        ) as mock_transfer,
        patch.object(
            Connectivity, "_noise_covariance", new_callable=PropertyMock
        ) as mock_noise,
    ):
        mock_transfer.return_value = to_device(transfer_function)
        mock_noise.return_value = to_device(noise_covariance)
        dc = c.directed_coherence()
        assert np.all((dc >= 0.0) & (dc <= 1.0))
        assert np.allclose(dc.sum(axis=-2), 1.0)
        expected = np.array([[10 / 14, 90 / 106], [4 / 14, 16 / 106]])
        assert np.allclose(np.squeeze(dc), expected)


@pytest.fixture(scope="module")
def three_signal_var_connectivity():
    """Connectivity of a three-signal VAR(1) with uncorrelated innovations."""
    from spectral_connectivity import Multitaper
    from spectral_connectivity.simulate import simulate_MVAR

    coefficients = np.array([[[0.5, 0.3, 0.4], [-0.5, 0.3, 1.0], [0.0, -0.3, -0.2]]])
    time_series = simulate_MVAR(
        coefficients,
        noise_covariance=np.eye(3),
        n_time_samples=500,
        n_trials=20,
        random_state=0,
    )
    return Connectivity.from_transform(
        Multitaper(time_series, sampling_frequency=200, time_halfbandwidth_product=2)
    )


@pytest.mark.parametrize(
    ("measure", "axis"),
    [
        # Inflow-normalized: each target's values sum to 1 over sources.
        ("directed_transfer_function", -2),
        ("directed_coherence", -2),
        # Outflow-normalized: each source's values sum to 1 over targets.
        ("partial_directed_coherence", -1),
        ("generalized_partial_directed_coherence", -1),
    ],
)
def test_directed_transfer_family_is_normalized(three_signal_var_connectivity, measure, axis):
    """The [..., source, target] result sums to 1 along its normalized axis,
    and not along the other one."""
    result = getattr(three_signal_var_connectivity, measure)()
    assert np.allclose(result.sum(axis=axis), 1)
    other_axis = -1 if axis == -2 else -2
    assert not np.allclose(result.sum(axis=other_axis), 1)


def test_max_psd_discrepancy():
    """The helper reports the relative gap between the diagonal and true PSD."""

    def discrepancy(transfer_function, noise_covariance):
        return _max_psd_discrepancy(to_device(transfer_function), to_device(noise_covariance))

    # Diagonal covariance: the diagonal denominator equals the true PSD.
    dense_H = np.arange(1, 5).reshape((1, 1, 2, 2)).astype(float)
    assert discrepancy(dense_H, np.diag([1.0, 2.0])[np.newaxis]) == 0.0
    # Single signal: not assessable.
    assert discrepancy(np.ones((1, 1, 1, 1)), np.array([[[3.0]]])) == 0.0
    # Aggregate cross-power a pairwise-correlation threshold would miss: 20
    # equicorrelated sources at rho=0.09 (every pair < 0.1) with an all-ones
    # transfer row omit ~63% of the true PSD.
    n, rho = 20, 0.09
    equicorrelated = ((1 - rho) * np.eye(n) + rho * np.ones((n, n)))[np.newaxis]
    all_ones = np.ones((1, 1, n, n))
    assert np.isclose(discrepancy(all_ones, equicorrelated), 0.631, atol=0.01)
    # True power exactly 0 (a rank-deficient but valid PSD covariance) with
    # nonzero diagonal power: the diagonal formula is infinitely wrong, so the
    # discrepancy is +inf and must not be dropped as unassessable.
    singular_cov = np.array([[1.0, -1.0], [-1.0, 1.0]])[np.newaxis]
    invertible_H = np.array([[1.0, 1.0], [1.0, 0.0]])[np.newaxis, np.newaxis]
    assert discrepancy(invertible_H, singular_cov) == np.inf
    # No power at all (0/0) is genuinely unassessable and stays 0.
    assert discrepancy(np.zeros((1, 1, 2, 2)), np.eye(2)[np.newaxis]) == 0.0


def test_directed_coherence_warns_on_material_cross_power():
    """directed_coherence warns when the diagonal denominator omits material power.

    The denominator ``sum_k nv_k|H_ik|^2`` equals the true PSD ``(H Cov H^H)_ii``
    only for uncorrelated innovations. It must warn when the omitted cross-power
    is a material fraction of the true PSD -- including the dimension-aware case
    where every pairwise correlation is below any fixed threshold but the sources
    jointly omit most of the power -- and stay silent for a diagonal covariance.
    """
    dense_H = np.arange(1, 5).reshape((1, 1, 2, 2)).astype(float)
    n, rho = 20, 0.09
    equicorrelated = ((1 - rho) * np.eye(n) + rho * np.ones((n, n)))[np.newaxis]
    # (transfer_function, noise_covariance, should_warn)
    cases = [
        (dense_H, np.array([[1.0, 0.9], [0.9, 1.0]])[np.newaxis], True),
        (dense_H, np.diag([1.0, 2.0])[np.newaxis], False),
        (np.ones((1, 1, n, n)), equicorrelated, True),  # weak pairwise, large sum
        # True power 0 vs diagonal power 2 -> infinite discrepancy -> must warn.
        (
            np.array([[1.0, 1.0], [1.0, 0.0]])[np.newaxis, np.newaxis],
            np.array([[1.0, -1.0], [-1.0, 1.0]])[np.newaxis],
            True,
        ),
    ]
    for transfer_function, noise_covariance, should_warn in cases:
        c = Connectivity(
            fourier_coefficients=np.ones(
                (1, 1, 1, 1, transfer_function.shape[-1]), dtype=complex
            )
        )
        with (
            patch.object(
                Connectivity, "_transfer_function", new_callable=PropertyMock
            ) as mock_transfer,
            patch.object(
                Connectivity, "_noise_covariance", new_callable=PropertyMock
            ) as mock_noise,
        ):
            mock_transfer.return_value = to_device(transfer_function)
            mock_noise.return_value = to_device(noise_covariance)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                c.directed_coherence()
            warned = any("uncorrelated MVAR innovations" in str(w.message) for w in caught)
            assert warned is should_warn


def test_single_signal_connectivity_raises_but_power_works():
    """Connectivity on a single signal raises; power() still works."""
    c = Connectivity(fourier_coefficients=np.ones((1, 2, 1, 4, 1), dtype=complex))
    for method in (c.magnitude_squared_coherence, c.phase_locking_value, c.global_coherence):
        with pytest.raises(ValueError, match=r"(?s)at least 2 signals.*method='power'"):
            method()
    with pytest.raises(ValueError, match="at least 2 signals"):
        c.canonical_coherence(group_labels=np.array([0]))
    # A pair of the one signal with itself is in range, yet is not a pair.
    with pytest.raises(ValueError, match="at least 2 signals"):
        c.subset_pairwise_spectral_granger_prediction([(0, 0)])
    # Power is well-defined for a single signal.
    power = c.power()
    assert power.shape[-1] == 1
    assert np.all(np.isfinite(power))


def test_debiased_measures_require_multiple_observations():
    """Debiased PLI / PPC divide by (n_obs - 1); reject n_observations == 1."""
    # n_trials == n_tapers == 1 => n_observations == 1 with default expectation.
    c = Connectivity(fourier_coefficients=np.ones((1, 1, 1, 4, 2), dtype=complex))
    assert c.n_observations == 1
    with pytest.raises(ValueError, match="at least 2 observations"):
        c.debiased_squared_phase_lag_index()
    with pytest.raises(ValueError, match="at least 2 observations"):
        c.pairwise_phase_consistency()


def test_coherency_zero_power_returns_nan():
    """A dead (all-zero) channel yields NaN coherency, not huge values."""
    rng = np.random.default_rng(0)
    fourier = rng.standard_normal((1, 1, 2, 4, 2)) + 1j * rng.standard_normal((1, 1, 2, 4, 2))
    fourier[..., 1] = 0.0  # signal 1 is a flat/dead channel -> zero power
    c = Connectivity(fourier_coefficients=fourier)
    with pytest.warns(UserWarning, match="zero power"):
        coherency = c.coherency()
    # Pairs involving the dead channel are undefined -> NaN (not > 1).
    assert np.all(np.isnan(coherency[..., 0, 1]))
    assert np.all(np.isnan(coherency[..., 1, 0]))

    # imaginary_coherence has the same guard and must also return NaN (not a
    # clipped value) for the dead-channel pairs.
    c_imag = Connectivity(fourier_coefficients=fourier)
    with pytest.warns(UserWarning, match="zero power"):
        imag_coh = c_imag.imaginary_coherence()
    assert np.all(np.isnan(imag_coh[..., 0, 1]))
    assert np.all(np.isnan(imag_coh[..., 1, 0]))


@pytest.mark.parametrize("expectation_type", sorted(EXPECTATION_AXES))
def test_phase_lag_index_family_matches_per_fcn_reference(expectation_type):
    """The tiled phase-lag-index family matches the per-fcn reference path.

    phase_lag_index, weighted_phase_lag_index and
    debiased_squared_weighted_phase_lag_index now share tiled, reduced imaginary
    cross-spectrum moments instead of re-forming the full outer product per
    ``fcn``. Each must equal the original per-fcn computation. Parametrized over
    ``expectation_type`` because ``debiased_squared_weighted_phase_lag_index``
    scales by ``n_observations``, which changes with it. Also checks that
    computing one measure does not corrupt a cached moment another relies on.
    """
    rng = np.random.default_rng(0)
    shape = (2, 8, 5, 32, 5)
    fc = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)

    def zero_diagonal_imag(x):
        imag = x.imag
        n_signals = imag.shape[-1]
        di = np.diag_indices(n_signals)
        imag[..., di[0], di[1]] = 0
        return imag

    def non_negative(a):  # the non-negative bins (DC through Nyquist) reported
        return a[..., : a.shape[-3] // 2 + 1, :, :]

    conn = Connectivity(fc, expectation_type=expectation_type)
    n_observations = conn.n_observations

    # Reference moments computed independently by averaging a transform of the
    # per-observation cross-spectral matrix (a fresh matrix per call, since
    # zero_diagonal_imag mutates the imaginary view in place).
    def moment(transform):
        imag = zero_diagonal_imag(to_host(conn._cross_spectral_matrix))
        return to_host(conn._expectation(to_device(transform(imag))))

    mean_sign = moment(np.sign)
    mean_imag = moment(lambda imag: imag)
    mean_abs = moment(np.abs)
    mean_sq = moment(np.square)

    expected_pli = non_negative(mean_sign.real)
    weights = mean_abs.copy()
    weights[weights < np.finfo(float).eps] = 1
    expected_wpli = non_negative(mean_imag / weights)
    imag_sum = mean_imag * n_observations
    sq_sum = mean_sq * n_observations
    abs_sum = mean_abs * n_observations
    dwpli_weights = abs_sum**2 - sq_sum
    dwpli_weights[dwpli_weights == 0] = np.nan
    expected_dwpli = non_negative((imag_sum**2 - sq_sum) / dwpli_weights)
    # The diagonal has no phase lag, so it is 0 rather than 0 / 0.
    diagonal = np.arange(shape[-1])
    expected_dwpli[..., diagonal, diagonal] = 0.0

    # The moments form Im(X_i conj(X_j)) in real arithmetic, which can differ
    # by an ulp from the matmul reference; the signs agree on this data.
    np.testing.assert_array_equal(conn.phase_lag_index(), expected_pli)
    np.testing.assert_allclose(
        conn.weighted_phase_lag_index(), expected_wpli, rtol=1e-12, atol=1e-15
    )
    cold_dwpli = conn.debiased_squared_weighted_phase_lag_index()
    np.testing.assert_allclose(cold_dwpli, expected_dwpli, rtol=1e-12, atol=1e-15)

    # Computing wpli (which guards its weights in place on a copy) must not
    # change a later debiased_squared_weighted_phase_lag_index result.
    warm = Connectivity(fc, expectation_type=expectation_type)
    warm.weighted_phase_lag_index()
    np.testing.assert_array_equal(warm.debiased_squared_weighted_phase_lag_index(), cold_dwpli)


PHASE_LAG_MOMENTS = ("sign", "nonzero", "imaginary", "absolute", "squared")


def _many_observation_coefficients(rng, n_signals=4):
    """Coefficients with exactly ``PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS``
    averaged observations (trials x 4 tapers), shape (1, n_trials, 4, 16, n_signals).
    """
    n_trials = -(-PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS // 4)
    shape = (1, n_trials, 4, 16, n_signals)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@pytest.mark.parametrize(
    ("many_observations", "expected_keys"),
    [(False, {"sign", "absolute"}), (True, set(PHASE_LAG_MOMENTS))],
)
def test_lone_phase_lag_index_computes_all_moments_only_with_many_observations(
    many_observations, expected_keys
):
    """Reducing the two moments a later measure might need pays off only when
    each tile holds many observations per reduced value. With few (a
    time-resolved single-trial spectrum), a lone PLI computes only its own."""
    rng = np.random.default_rng(2)
    if many_observations:
        fc = _many_observation_coefficients(rng)
    else:
        shape = (8, 1, 3, 16, 4)  # 3 observations in each of 8 windows
        fc = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    conn = Connectivity(fc)
    assert (conn.n_observations >= PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS) == many_observations

    pli = conn.phase_lag_index()
    assert set(conn._imaginary_moment_cache) == expected_keys
    np.testing.assert_array_equal(pli, Connectivity(fc).phase_lag_index())


@pytest.mark.parametrize("offset", [-1, 0], ids=["just_below", "at"])
def test_phase_lag_moment_regime_switches_at_the_threshold(offset):
    """A lone PLI reduces all five moments from exactly
    ``PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS`` observations, not one fewer."""
    n_observations = PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS + offset
    shape = (1, n_observations, 1, 16, 3)
    rng = np.random.default_rng(4)
    conn = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    assert conn.n_observations == n_observations

    conn.phase_lag_index()
    expected = set(PHASE_LAG_MOMENTS) if offset == 0 else {"sign", "absolute"}
    assert set(conn._imaginary_moment_cache) == expected


def test_reassigning_observation_weights_recomputes_phase_lag_moments():
    """Weights assigned after a measure has run replace the unweighted moments
    it cached (all five, with this many observations)."""
    rng = np.random.default_rng(6)
    fc = _many_observation_coefficients(rng)
    weights = rng.uniform(0.2, 1.8, size=(*fc.shape[:-1], 1))
    conn = Connectivity(fc)
    unweighted = conn.weighted_phase_lag_index()
    assert set(conn._imaginary_moment_cache) == set(PHASE_LAG_MOMENTS)

    conn.observation_weights = weights
    reweighted = conn.weighted_phase_lag_index()
    expected = Connectivity(fc, observation_weights=weights).weighted_phase_lag_index()
    assert not np.allclose(unweighted, expected, equal_nan=True)  # premise
    np.testing.assert_array_equal(reweighted, expected)


@pytest.mark.parametrize("first_measure", PHASE_LAG_MEASURES)
def test_phase_lag_moments_are_computed_together_once(first_measure):
    """With many observations, any one phase-lag measure caches all five
    moments from one pass over the tiles, so every later measure of the family
    reads them without re-forming a tile."""
    conn = Connectivity(_many_observation_coefficients(np.random.default_rng(1)))

    with patch.object(
        conn, "_reduce_phase_lag_tile", wraps=conn._reduce_phase_lag_tile
    ) as reduce_tile:
        getattr(conn, first_measure)()
        assert reduce_tile.call_count == 1  # 4 signals fit in one tile
        cached = dict(conn.__dict__["_imaginary_moment_cache"])
        assert set(cached) == set(PHASE_LAG_MOMENTS)

        for measure in PHASE_LAG_MEASURES:
            getattr(conn, measure)()
        assert reduce_tile.call_count == 1
    # The cached arrays themselves are reused, not recomputed and replaced.
    for key, moment in conn.__dict__["_imaginary_moment_cache"].items():
        assert moment is cached[key]


def _cap_phase_lag_workspace(monkeypatch, shape, sources_per_tile):
    """Size the phase-lag tile workspace for ``sources_per_tile`` source signals.

    A tile holds the non-negative bins of every observation for each
    source-target pair, so one source row of two-sided coefficients of
    ``shape`` (time, trial, taper, fft bin, signal) takes
    ``n_time * n_trials * n_tapers * n_nonnegative * n_signals`` elements.
    """
    import spectral_connectivity.connectivity as connectivity_module

    n_nonnegative = shape[3] // 2 + 1
    elements_per_source = int(np.prod(shape[:3])) * n_nonnegative * shape[-1]
    monkeypatch.setattr(
        connectivity_module,
        "PHASE_LAG_INDEX_MAX_WORKSPACE_ELEMENTS",
        sources_per_tile * elements_per_source,
    )


def test_failed_phase_lag_reduction_caches_nothing(monkeypatch):
    """An error partway through the tile loop must not leave partially filled
    moments in the cache for a later measure to return."""
    rng = np.random.default_rng(3)
    shape = (1, 4, 3, 8, 3)
    fc = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    expected = Connectivity(fc).debiased_squared_phase_lag_index()

    # One source signal per tile, and the second tile fails after the first
    # has been written.
    _cap_phase_lag_workspace(monkeypatch, shape, sources_per_tile=1)
    conn = Connectivity(fc)
    reduce_tile = conn._reduce_phase_lag_tile
    calls = []

    def fail_on_second_tile(*args):
        calls.append(args[3])
        if len(calls) == 2:
            raise MemoryError
        return reduce_tile(*args)

    with (
        patch.object(conn, "_reduce_phase_lag_tile", side_effect=fail_on_second_tile),
        pytest.raises(MemoryError),
    ):
        conn.phase_lag_index()
    assert calls == [0, 1]
    assert not conn.__dict__["_imaginary_moment_cache"]
    np.testing.assert_array_equal(conn.debiased_squared_phase_lag_index(), expected)


@pytest.fixture
def hann_morlet_coefficients():
    """Morlet coefficients and their non-uniform (Hann) observation weights.

    Returns
    -------
    coefficients : ndarray, shape (30, 4, 20, 2, 3)
        One-sided (time, trial, smoothing sample, frequency, signal): 80
        observations, enough that without weights a lone measure would reduce
        all five phase-lag moments.
    weights : ndarray, shape (30, 4, 20, 2, 1)
    """
    rng = np.random.default_rng(11)
    wavelet = MorletWavelet(
        rng.standard_normal((600, 4, 3)),
        200.0,
        frequencies=[10.0, 20.0],
        smoothing_time=0.1,
        smoothing_kernel="hann",
    )
    coefficients = to_host(wavelet.fft())
    weights = to_host(wavelet.observation_weights)
    assert np.ptp(weights) > 0  # the weighted path, not a uniform shortcut
    return coefficients, weights


def test_weighted_phase_lag_moments_are_computed_per_request(hann_morlet_coefficients):
    """With observation weights each moment is a full weighted expectation, so a
    lone measure computes only the moments it needs, and a later measure adds
    only its missing ones."""
    coefficients, weights = hann_morlet_coefficients
    conn = Connectivity(
        coefficients,
        observation_weights=weights,
        is_one_sided=True,
        frequencies=[10.0, 20.0],
    )
    # Only the weights keep this on the per-request path.
    assert conn.n_observations >= PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS
    cache = conn._imaginary_moment_cache

    conn.phase_lag_index()
    assert set(cache) == {"sign", "absolute"}  # "absolute" scales the no-lag test
    cached_absolute = cache["absolute"]

    conn.weighted_phase_lag_index()
    assert set(cache) == {"sign", "imaginary", "absolute"}
    assert cache["absolute"] is cached_absolute  # not recomputed


@pytest.mark.parametrize("weighted", [False, True])
def test_weighted_phase_lag_index_is_exactly_one_at_a_tiny_constant_lag(
    weighted, hann_morlet_coefficients
):
    """At a constant 1e-13 rad lag every observation's Im(X_0 conj X_1) is a
    tiny positive difference of large products. E[Im] and E[|Im|] average the
    same per-observation values, so wPLI is exactly 1, not a ratio of two
    differently rounded estimates."""
    if weighted:
        coefficients, weights = hann_morlet_coefficients
        signal = coefficients[..., 0]
    else:
        rng = np.random.default_rng(12)
        shape = (1, 50, 5, 8)
        signal = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        weights = None
    lagged = np.stack([signal, signal * np.exp(-1j * 1e-13)], axis=-1)
    conn = Connectivity(
        lagged,
        observation_weights=weights,
        is_one_sided=weighted,
        frequencies=[10.0, 20.0] if weighted else None,
    )

    np.testing.assert_array_equal(conn.weighted_phase_lag_index()[..., 0, 1], 1.0)
    np.testing.assert_array_equal(conn.phase_lag_index()[..., 0, 1], 1.0)


def test_phase_lag_moments_match_definition_under_observation_weights(
    hann_morlet_coefficients,
):
    """With observation weights, each moment is the weighted mean over trials
    and smoothing samples of a function of Im(X_i conj X_j), diagonal zeroed."""
    coefficients, weights = hann_morlet_coefficients
    conn = Connectivity(
        coefficients,
        observation_weights=weights,
        is_one_sided=True,
        frequencies=[10.0, 20.0],
    )

    real, imag = coefficients.real, coefficients.imag
    imaginary = (
        imag[..., :, np.newaxis] * real[..., np.newaxis, :]
        - real[..., :, np.newaxis] * imag[..., np.newaxis, :]
    )
    diagonal = np.arange(coefficients.shape[-1])
    imaginary[..., diagonal, diagonal] = 0
    pair_weights = weights[..., np.newaxis]  # (time, trial, sample, frequency, 1, 1)

    def weighted_mean(values):
        return np.sum(pair_weights * values, axis=(1, 2)) / np.sum(pair_weights, axis=(1, 2))

    definitions = {
        "sign": np.sign,
        "imaginary": lambda values: values,
        "absolute": np.abs,
        "squared": np.square,
    }
    moments = conn._imaginary_cross_spectrum_moments(*definitions)
    for (key, function), moment in zip(definitions.items(), moments, strict=True):
        np.testing.assert_allclose(
            to_host(moment),
            weighted_mean(function(imaginary)),
            rtol=1e-12,
            atol=1e-12,
            err_msg=key,
        )


def _connectivity_with_one_nan_observation():
    """Coefficients with one NaN observation at non-negative bin 5, and the
    (time, non-negative frequency) bins it invalidates."""
    rng = np.random.default_rng(5)
    shape = (1, 8, 3, 16, 2)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    coefficients[0, 3, 1, 5, 0] = np.nan
    with pytest.warns(UserWarning, match="NaN or Inf"):
        conn = Connectivity(coefficients)
    invalid = np.zeros((1, 9), dtype=bool)
    invalid[0, 5] = True
    return conn, invalid


def _morlet_connectivity_with_nan_edges():
    """Morlet ``edge_mode="nan"`` marks its edge bins invalid through zero
    observation weights; returns those (time, frequency) bins."""
    rng = np.random.default_rng(6)
    wavelet = MorletWavelet(
        rng.standard_normal((600, 4, 2)), 200.0, frequencies=[10.0, 20.0], edge_mode="nan"
    )
    conn = Connectivity.from_transform(wavelet)
    return conn, ~to_host(wavelet.valid_time_frequency)


@pytest.mark.parametrize(
    "make_connectivity",
    [_connectivity_with_one_nan_observation, _morlet_connectivity_with_nan_edges],
)
def test_phase_lag_moments_propagate_nan_observations(make_connectivity):
    """A bin with a missing observation is NaN in every phase-lag measure, as
    the mean of sign(Im) is; the sign moment's positive/negative counts alone
    would treat the NaN as a zero-sign observation."""
    conn, invalid = make_connectivity()
    assert invalid.any()
    assert (~invalid).any()
    for measure in PHASE_LAG_MEASURES:
        # Pre-existing: the weighted measures' _divide_where meets NaN / NaN
        # moments and NumPy may emit "invalid value encountered in divide".
        quiet_nan_division = (
            np.errstate(invalid="ignore") if "weighted" in measure else nullcontext()
        )
        with quiet_nan_division:
            value = getattr(conn, measure)()
        for pair in [(0, 1), (1, 0)]:
            pair_value = value[..., pair[0], pair[1]]
            assert np.isnan(pair_value[invalid]).all(), measure
            assert np.isfinite(pair_value[~invalid]).all(), measure


def test_phase_lag_index_away_from_a_nan_observation_is_the_mean_sign():
    """The bins without the NaN observation keep the plain mean of sign(Im)."""
    conn, invalid = _connectivity_with_one_nan_observation()
    coefficients = to_host(conn.fourier_coefficients)[..., :9, :]
    real, imag = coefficients.real, coefficients.imag
    imaginary = imag[..., 0] * real[..., 1] - real[..., 0] * imag[..., 1]
    expected = np.mean(np.sign(imaginary), axis=(1, 2))
    np.testing.assert_array_equal(
        conn.phase_lag_index()[..., 0, 1][~invalid], expected[~invalid]
    )


@pytest.mark.parametrize("n_trials", [4, 20], ids=["few_observations", "many_observations"])
def test_phase_lag_index_counts_a_real_cross_spectrum_as_zero_sign(n_trials):
    """An observation whose cross-spectrum is real (a flat trial on one
    channel) has sign(Im) = 0 and adds nothing to the mean sign, in both
    moment regimes."""
    rng = np.random.default_rng(5)
    shape = (1, n_trials, 4, 16, 3)
    fc = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fc[0, 1, :, :, 0] = 0
    conn = Connectivity(fc)
    assert (conn.n_observations >= PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS) == (n_trials == 20)

    coefficients = fc[..., :9, :]
    real, imag = coefficients.real, coefficients.imag
    imaginary = imag[..., 0] * real[..., 1] - real[..., 0] * imag[..., 1]
    expected = np.mean(np.sign(imaginary), axis=(1, 2))
    np.testing.assert_array_equal(conn.phase_lag_index()[..., 0, 1], expected)


def test_phase_lag_family_single_measure_matches_batch():
    """PLI alone equals PLI after the rest of the family filled the cache."""
    rng = np.random.default_rng(13)
    shape = (2, 6, 4, 16, 4)
    fc = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    batch = Connectivity(fc)
    batch.weighted_phase_lag_index()
    batch.debiased_squared_phase_lag_index()
    batch.debiased_squared_weighted_phase_lag_index()
    np.testing.assert_array_equal(batch.phase_lag_index(), Connectivity(fc).phase_lag_index())


@pytest.mark.parametrize("weighted", [False, True])
def test_phase_lag_moments_partial_last_block(monkeypatch, weighted):
    """Five signals in tiles of two source rows (2, 2, then a partial 1) give
    the same moments as one tile, with and without observation weights."""
    rng = np.random.default_rng(14)
    shape = (2, 4, 3, 12, 5)
    fc = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weights = rng.uniform(0.5, 1.5, (*shape[:-1], 1)) if weighted else None
    single_block = Connectivity(fc, observation_weights=weights)
    expected = single_block._imaginary_cross_spectrum_moments(*PHASE_LAG_MOMENTS)

    _cap_phase_lag_workspace(monkeypatch, shape, sources_per_tile=2)
    tiled = Connectivity(fc, observation_weights=weights)
    with patch.object(
        tiled, "_reduce_phase_lag_tile", wraps=tiled._reduce_phase_lag_tile
    ) as reduce_tile:
        actual = tiled._imaginary_cross_spectrum_moments(*PHASE_LAG_MOMENTS)
    source_rows = [(call.args[3], call.args[4]) for call in reduce_tile.call_args_list]
    assert source_rows == [(0, 2), (2, 4), (4, 5)]

    for key, actual_moment, expected_moment in zip(
        PHASE_LAG_MOMENTS, actual, expected, strict=True
    ):
        if ON_GPU:
            # cuBLAS picks its reduction order by tile shape: ~1 ulp apart.
            np.testing.assert_allclose(
                to_host(actual_moment),
                to_host(expected_moment),
                rtol=1e-14,
                atol=1e-15,
                err_msg=key,
            )
        else:
            np.testing.assert_array_equal(
                to_host(actual_moment), to_host(expected_moment), err_msg=key
            )


@pytest.mark.parametrize("sources_per_tile", [1, 2])
def test_phase_lag_family_uses_tiled_workspace_not_full_outer_product(
    monkeypatch, sources_per_tile
):
    """Every PLI variant works when the full observation CSM is unavailable,
    and several tiles (including a narrower last one) mirror into the same
    result as a single tile."""
    rng = np.random.default_rng(19)
    shape = (2, 5, 3, 12, 5)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    expected_conn = Connectivity(coefficients)
    expected = tuple(getattr(expected_conn, measure)() for measure in PHASE_LAG_MEASURES)

    # Tile ``sources_per_tile`` source signals at a time, then make any
    # accidental access to the full observation-level outer product fail loudly.
    _cap_phase_lag_workspace(monkeypatch, shape, sources_per_tile)
    tiled = Connectivity(coefficients)
    with patch.object(
        Connectivity,
        "_cross_spectral_matrix",
        new_callable=PropertyMock,
        side_effect=AssertionError("full outer product was materialized"),
    ):
        actual = tuple(getattr(tiled, measure)() for measure in PHASE_LAG_MEASURES)

    for measure, actual_measure, expected_measure in zip(
        PHASE_LAG_MEASURES, actual, expected, strict=True
    ):
        np.testing.assert_array_equal(actual_measure, expected_measure, err_msg=measure)


def test_phase_lag_index_family_fully_cached_path_matches_cold():
    """The fully-cached (no missing key) return path yields the cold result.

    When every requested moment is already cached, the method returns purely
    from the cache. Exercise that path with the reverse family order (dwpli
    caches imaginary/absolute/squared, so wpli then needs nothing new) and a
    repeated call, and require the values to match a fresh instance. This would
    catch a cache-return bug (e.g. iterating the cache instead of the requested
    keys) that the forward-order tests, which always add a key, cannot.
    """
    rng = np.random.default_rng(2)
    shape = (2, 6, 4, 16, 4)
    fc = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)

    warm = Connectivity(fc)
    warm.debiased_squared_weighted_phase_lag_index()  # caches imag/abs/squared
    wpli_from_cache = warm.weighted_phase_lag_index()  # all keys already cached
    pli_first = warm.phase_lag_index()
    pli_again = warm.phase_lag_index()  # sign already cached

    cold = Connectivity(fc)
    np.testing.assert_array_equal(wpli_from_cache, cold.weighted_phase_lag_index())
    np.testing.assert_array_equal(pli_first, cold.phase_lag_index())
    np.testing.assert_array_equal(pli_first, pli_again)


def test_debiased_weighted_pli_requires_multiple_observations():
    """debiased_squared_weighted_phase_lag_index guards n_observations < 2."""
    c = Connectivity(fourier_coefficients=np.ones((1, 1, 1, 4, 2), dtype=complex))
    assert c.n_observations == 1
    with pytest.raises(ValueError, match="at least 2 observations"):
        c.debiased_squared_weighted_phase_lag_index()


def test_subset_pairwise_granger_prediction():
    rng = np.random.default_rng(0)
    n_trials, n_time = 20, 64

    # Causal signals x -> y, with independent noise on y so the spectrum is
    # full rank.
    x = rng.standard_normal((n_trials, n_time))
    y = 0.1 * rng.standard_normal((n_trials, n_time))
    y[:, 1:] += 0.8 * x[:, :-1]

    # (n_trials, n_time, n_signals) -> two-sided FFT over time, then
    # (n_time_windows, n_trials, n_tapers, n_fft_samples, n_signals).
    fft_data = np.fft.fft(np.stack([x, y], axis=-1), axis=1)
    fourier_coefficients = fft_data[np.newaxis, :, np.newaxis, :, :]
    c = Connectivity(fourier_coefficients=fourier_coefficients)
    pairs = np.array([[0, 1]])
    gp_subset = c.subset_pairwise_spectral_granger_prediction(pairs)
    gp_all = c.pairwise_spectral_granger_prediction()
    # Output [i, j] is i -> j: the x -> y influence dominates y -> x.
    assert np.nanmean(gp_all[..., 0, 1]) > 10 * np.nanmean(gp_all[..., 1, 0])
    assert gp_subset.shape == gp_all.shape
    for i, j in pairs:
        assert np.allclose(gp_subset[..., i, j], gp_all[..., i, j], equal_nan=True)
        assert np.allclose(gp_subset[..., j, i], gp_all[..., j, i], equal_nan=True)


def test_subset_pairwise_granger_prediction_masks_global_diagonal():
    """Scattering compact pair blocks must not expose numerical self-Granger."""
    rng = np.random.default_rng(4)
    shape = (1, 8, 3, 16, 4)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    conn = Connectivity(coefficients)

    subset = conn.subset_pairwise_spectral_granger_prediction(np.array([[0, 1], [2, 3]]))

    assert np.isnan(np.diagonal(subset, axis1=-2, axis2=-1)).all()


def test_spectral_granger_variants_use_sanitizer_and_return_nonnegative():
    """Every Granger path sanitizes a nonempty set of finite results.

    A well-conditioned input avoids the all-NaN degeneracy that would make a
    non-negativity assertion pass vacuously. The raw (pre-sanitization) values
    for this input are all non-negative, so the non-negativity assertion alone
    cannot detect a missing sanitizer; the call-count assertion on the wrapped
    helper is what verifies that every variant routes through it.
    """
    rng = np.random.default_rng(0)
    n_time, n_trials, n_tapers, n_fft, n_signals = 1, 20, 3, 32, 4
    shape = (n_time, n_trials, n_tapers, n_fft, n_signals)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    conn = Connectivity(coefficients)

    computations = {
        "pairwise": conn.pairwise_spectral_granger_prediction,
        "conditional": conn.conditional_spectral_granger_prediction,
        "blockwise": lambda: conn.blockwise_spectral_granger_prediction(
            np.array([0, 0, 1, 1])
        )[0],
    }
    with patch(
        "spectral_connectivity._granger._sanitized_nonnegative_granger",
        wraps=_sanitized_nonnegative_granger,
    ) as sanitizer:
        for name, compute in computations.items():
            sanitizer.reset_mock()
            result = compute()
            assert sanitizer.call_count > 0, f"{name} bypassed the shared sanitizer"
            finite = np.isfinite(result)
            assert finite.any(), f"{name} returned no finite values"
            assert np.all(result[finite] >= 0.0), name


def test_jackknife_requires_three_observations():
    """With two observations each replicate has one, which forces magnitude-
    normalized measures to 1 and yields a zero-width interval."""
    rng = np.random.default_rng(8)
    shape = (1, 2, 1, 8, 2)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    # One taper per trial: the observations left out are trials.
    with pytest.raises(ValueError, match="at least 3 trials, got 2"):
        connectivity.jackknife("magnitude_squared_coherence", leave_out="observation")


def test_jackknife_rejects_structured_result_measures():
    """Component-result measures are not arrays; fail with a clear message
    rather than deep inside the interval computation."""
    rng = np.random.default_rng(9)
    shape = (1, 6, 2, 16, 3)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    with pytest.raises(TypeError, match="real array result"):
        connectivity.jackknife(
            "canonical_coherency", leave_out="observation", group_labels=np.array([0, 0, 1])
        )


@pytest.mark.parametrize(
    ("measure", "expected"),
    [
        ("magnitude_squared_coherence", "fisher_squared"),
        ("partial_coherence", "fisher_squared"),
        ("phase_locking_value", "fisher"),
        ("imaginary_coherence", "fisher"),
        ("weighted_phase_lag_index", "fisher"),
        ("coherence_phase", "circular"),
        ("power", "log"),
        ("phase_lag_index", "identity"),
    ],
)
def test_jackknife_auto_transformation_matches_the_measure_range(measure, expected):
    """``"auto"`` picks the variance-stabilizing scale for each measure family:
    atanh(sqrt(.)) for magnitude-squared measures in [0, 1], atanh(.) for
    magnitudes in [0, 1] and the weighted phase lag index in [-1, 1], circular
    for phases, log for power, identity otherwise.
    """
    rng = np.random.default_rng(11)
    shape = (1, 6, 2, 8, 3)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    if measure == "coherence_phase":
        # White noise has no resolvable phase, so the circular interval spans
        # the whole circle and is reported as such.
        with pytest.warns(UserWarning, match="covers the whole circle"):
            result = connectivity.jackknife(measure, leave_out="observation")
    else:
        result = connectivity.jackknife(measure, leave_out="observation")
    assert result.transformation == expected


@pytest.mark.parametrize(
    ("method", "transformation"),
    [("phase_locking_value", "fisher"), ("magnitude_squared_coherence", "fisher_squared")],
)
def test_jackknife_warns_only_for_off_diagonal_saturation(method, transformation):
    """A duplicated channel saturates the off-diagonal pair, which the Fisher
    warning must count; PLV's diagonal is 1 by definition (the coherency-derived
    measures NaN theirs) and must not be counted.

    Regression: every PLV jackknife warned, counting the diagonal (142 entries
    here instead of 66), and off-diagonal values a few ulp below 1 -- pinned by
    the atanh clip all the same -- were not counted (48 instead of 66 for
    magnitude_squared_coherence).
    """
    from spectral_connectivity import Multitaper

    rng = np.random.default_rng(12)
    signal = rng.standard_normal((64, 5))
    time_series = np.stack([signal, rng.standard_normal((64, 5)), signal], axis=-1)
    connectivity = Connectivity.from_transform(
        Multitaper(time_series, sampling_frequency=64, time_halfbandwidth_product=1)
    )
    estimate = getattr(connectivity, method)()
    n_frequencies = estimate.shape[-3]
    # The warning's criterion: pinned by the atanh clip (on the magnitude scale
    # for fisher_squared). Whether a duplicated pair lands exactly there at a
    # given bin depends on the NumPy version's rounding, so count it here.
    magnitude = np.sqrt(estimate) if transformation == "fisher_squared" else np.abs(estimate)
    pinned = magnitude >= 1 - np.finfo(float).eps
    off_diagonal = ~np.eye(3, dtype=bool)
    expected = int(np.count_nonzero(pinned[..., off_diagonal]))
    # Only the duplicated pair saturates, at nearly every frequency.
    assert np.count_nonzero(pinned[..., [0, 1], [1, 2]]) == 0
    assert expected > n_frequencies

    with pytest.warns(UserWarning, match="are saturated") as record:
        result = connectivity.jackknife(method, leave_out="observation")

    assert result.transformation == transformation
    assert len(record) == 1
    assert f"Fisher jackknife: {expected} value(s)" in str(record[0].message)


@pytest.mark.parametrize(
    "method",
    ["clear_cache", "from_transform", "from_multitaper"],
)
def test_jackknife_rejects_public_non_measure_methods(method):
    """Helpers and alternate constructors are not connectivity measures."""
    rng = np.random.default_rng(10)
    shape = (1, 3, 2, 16, 2)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    with pytest.raises(
        ValueError, match="is not a connectivity measure jackknife can compute"
    ):
        connectivity.jackknife(method, leave_out="observation")


class _UfuncWhereRejectingNamespace:
    """NumPy stand-in for the ``xp`` backend namespace whose ufuncs reject the
    ``where=`` keyword, emulating CuPy's ufunc signature on the CPU."""

    def __getattr__(self, name):
        attribute = getattr(np, name)
        if not isinstance(attribute, np.ufunc):
            return attribute

        def strict_ufunc(*args, **kwargs):
            if "where" in kwargs:
                msg = f"{name}() got an unexpected keyword argument 'where'"
                raise TypeError(msg)
            return attribute(*args, **kwargs)

        return strict_ufunc


def test_weighted_paths_avoid_ufunc_where_keyword(monkeypatch, backend_modules):
    """CuPy ufuncs reject the public ``where=`` keyword, so no backend call may
    use it. Emulate that restriction by swapping every module's ``xp`` namespace
    for one whose ufuncs raise on ``where=``, then exercise every path that
    divides under a mask: weighted expectations, adaptive tapers, CaCoh. On the
    GPU backend the real CuPy ufuncs enforce the restriction, so no emulation."""
    from spectral_connectivity import MorletWavelet, Multitaper

    if not ON_GPU:
        strict_namespace = _UfuncWhereRejectingNamespace()
        for module in backend_modules:
            assert module.xp is np  # the CPU backend this emulation replaces
            monkeypatch.setattr(module, "xp", strict_namespace)
        with pytest.raises(TypeError, match="where"):
            strict_namespace.divide(np.ones(2), np.ones(2), where=np.ones(2, dtype=bool))

    rng = np.random.default_rng(7)
    data = rng.standard_normal((600, 3, 3))
    wavelet = MorletWavelet(
        data, 200.0, frequencies=[10.0, 20.0], smoothing_time=0.1, smoothing_kernel="hann"
    )
    weighted = Connectivity.from_transform(wavelet)
    assert np.isfinite(weighted.power()).any()
    assert np.isfinite(weighted.magnitude_squared_coherence()).any()
    adaptive = Multitaper(data, 200.0, taper_weighting="adaptive")
    assert np.isfinite(to_host(adaptive.fft())).all()
    conn = Connectivity.from_transform(Multitaper(data, 200.0))
    assert np.isfinite(conn.canonical_coherency(np.array([0, 0, 1])).scores).any()


@pytest.mark.parametrize(
    "measure",
    ["pairwise_spectral_granger_prediction", "time_reversed_spectral_granger_prediction"],
)
def test_pairwise_granger_warns_when_a_pair_factorization_fails(measure, monkeypatch):
    """A LinAlgError inside one pair's factorization used to be swallowed
    silently, leaving NaN with no explanation; it must warn once, naming the
    measure and the affected pairs."""
    from spectral_connectivity import _granger

    rng = np.random.default_rng(18)
    shape = (1, 6, 2, 16, 3)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    def failing_transfer_function(*args, **kwargs):
        error_message = "Singular matrix"
        raise np.linalg.LinAlgError(error_message)

    monkeypatch.setattr(_granger, "_estimate_transfer_function", failing_transfer_function)
    with pytest.warns(UserWarning, match="source -> target") as record:
        result = getattr(connectivity, measure)()
    assert np.isnan(result).all()
    (nan_warning,) = [
        w for w in record if not issubclass(w.category, DirectedOrientationWarning)
    ]
    assert measure in str(nan_warning.message)
    assert "0 -> 1, 0 -> 2, 1 -> 0, 1 -> 2, 2 -> 0, 2 -> 1" in str(nan_warning.message)


def _granger_connectivity(defect=None):
    """Three noise signals; optionally signal 2 duplicates signal 0 or is dead."""
    from spectral_connectivity import Multitaper

    signals = np.random.default_rng(0).standard_normal((512, 10, 3))
    if defect == "duplicated":
        signals[..., 2] = signals[..., 0]
    elif defect == "dead":
        signals[..., 2] = 0.0
    return Connectivity.from_transform(
        Multitaper(signals, sampling_frequency=256, time_halfbandwidth_product=2)
    )


_GRANGER_MEASURES = {
    "pairwise_spectral_granger_prediction": lambda c: c.pairwise_spectral_granger_prediction(),
    "time_reversed_spectral_granger_prediction": (
        lambda c: c.time_reversed_spectral_granger_prediction()
    ),
    "subset_pairwise_spectral_granger_prediction": (
        lambda c: c.subset_pairwise_spectral_granger_prediction([(0, 2), (0, 1)])
    ),
    "conditional_spectral_granger_prediction": (
        lambda c: c.conditional_spectral_granger_prediction()
    ),
    "blockwise_spectral_granger_prediction": (
        lambda c: c.blockwise_spectral_granger_prediction(["a", "b", "c"])[0]
    ),
    "time_reversed_conditional_spectral_granger_prediction": (
        lambda c: c.time_reversed_conditional_spectral_granger_prediction()
    ),
    "time_reversed_blockwise_spectral_granger_prediction": (
        lambda c: c.time_reversed_blockwise_spectral_granger_prediction(["a", "b", "c"])[0]
    ),
}


@pytest.mark.parametrize(
    ("measure", "defect", "named_pairs"),
    [
        # A duplicated channel makes the (0, 2) factorization singular.
        ("pairwise_spectral_granger_prediction", "duplicated", "0 -> 2, 2 -> 0"),
        ("time_reversed_spectral_granger_prediction", "duplicated", "0 -> 2, 2 -> 0"),
        ("subset_pairwise_spectral_granger_prediction", "duplicated", "0 -> 2, 2 -> 0"),
        # Conditioning on every signal makes every pair's full model singular.
        (
            "conditional_spectral_granger_prediction",
            "duplicated",
            "0 -> 1, 0 -> 2, 1 -> 0, 1 -> 2, 2 -> 0, 2 -> 1",
        ),
        (
            "time_reversed_conditional_spectral_granger_prediction",
            "duplicated",
            "0 -> 1, 0 -> 2, 1 -> 0, 1 -> 2, 2 -> 0, 2 -> 1",
        ),
        ("blockwise_spectral_granger_prediction", "duplicated", "'a' -> 'c', 'c' -> 'a'"),
        (
            "time_reversed_blockwise_spectral_granger_prediction",
            "duplicated",
            "'a' -> 'c', 'c' -> 'a'",
        ),
        # A dead channel has no power to explain, so influences on it are NaN.
        ("pairwise_spectral_granger_prediction", "dead", "0 -> 2, 1 -> 2"),
        ("time_reversed_spectral_granger_prediction", "dead", "0 -> 2, 1 -> 2"),
        ("subset_pairwise_spectral_granger_prediction", "dead", "0 -> 2"),
        ("blockwise_spectral_granger_prediction", "dead", "'a' -> 'c', 'b' -> 'c'"),
        (
            "time_reversed_blockwise_spectral_granger_prediction",
            "dead",
            "'a' -> 'c', 'b' -> 'c'",
        ),
    ],
)
def test_granger_warns_once_naming_the_nan_pairs(measure, defect, named_pairs):
    """A real duplicated or dead channel must produce one warning that names
    the NaN pairs as source -> target, with advice that exists.

    Regression: the pair-naming warning fired only when a test monkeypatched a
    LinAlgError; for these inputs the Wilson factorization swallowed the
    failure and warned "did not converge for 1 of 1 sub-spectrum" (or nothing,
    for a dead channel) without naming the pair, and the advice mentioned a
    regularization parameter no Granger method has.
    """
    connectivity = _granger_connectivity(defect)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = _GRANGER_MEASURES[measure](connectivity)

    messages = [str(warning.message) for warning in record]
    named = [message for message in messages if "source -> target" in message]
    assert len(named) == 1, messages
    assert measure in named[0]
    assert f": {named_pairs} (" in named[0]
    assert "minimum_phase_max_iterations" in named[0]
    assert "regularization" not in named[0]
    # The generic, pair-less non-convergence warning is not repeated for the
    # measure's own factorizations, and no other warning reports the same NaN
    # bins. Conditional Granger's full model, forward (the factorization
    # cached and shared with DTF, PDC and the other directed measures) or
    # time-reversed, keeps it, so a full-model failure is reported the same
    # way in both directions.
    n_generic = sum("Wilson minimum-phase" in message for message in messages)
    shares_full_model = measure in (
        "conditional_spectral_granger_prediction",
        "time_reversed_conditional_spectral_granger_prediction",
    )
    assert n_generic == int(shares_full_model), messages
    assert not any("not positive" in message for message in messages), messages
    assert not any("not positive-definite" in message for message in messages), messages
    assert not any(issubclass(warning.category, RuntimeWarning) for warning in record)
    assert np.isnan(result).any()


@pytest.mark.parametrize("defect", [None, "duplicated", "dead"])
@pytest.mark.parametrize("measure", list(_GRANGER_MEASURES))
def test_batched_granger_factorization_matches_one_pair_at_a_time(
    measure, defect, monkeypatch
):
    """The GPU path factors several signal (or group) pairs per Wilson call.

    Convergence is tracked per sub-spectrum, so stacking pairs must reproduce
    the pair-by-pair values, NaN pattern and pair-naming warning. Forced here on
    any backend, with chunks of two pairs so that a partial chunk occurs.
    """
    named_per_run = []

    def compute():
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = _GRANGER_MEASURES[measure](_granger_connectivity(defect))
        named_per_run.append(
            [str(w.message) for w in record if "source -> target" in str(w.message)]
        )
        return result

    _assert_batched_granger_matches(compute, monkeypatch)
    assert named_per_run[1] == named_per_run[0]


_DIRECTED_MEASURES = {
    **_GRANGER_MEASURES,
    "directed_transfer_function": lambda c: c.directed_transfer_function(),
    "directed_coherence": lambda c: c.directed_coherence(),
    "partial_directed_coherence": lambda c: c.partial_directed_coherence(),
    "generalized_partial_directed_coherence": (
        lambda c: c.generalized_partial_directed_coherence()
    ),
    "direct_directed_transfer_function": lambda c: c.direct_directed_transfer_function(),
}


@pytest.mark.parametrize("measure", list(_DIRECTED_MEASURES))
def test_a_window_where_no_signal_has_power_is_nan_with_a_warning(measure):
    """In a time window where every signal is zero (an artifact blanked on
    every channel) every directed measure is NaN, with a warning, and the
    other window is as computed on its own.

    Regression: each zero-power signal was factored as an independent white
    signal also where no signal had power, so that window's factor was a
    rounding-level identity and conditional Granger, DTF, DC, PDC, gPDC and
    dDTF were a finite 0 there without a warning."""
    from spectral_connectivity import Multitaper

    signals = np.random.default_rng(0).standard_normal((1024, 10, 3))
    signals[1:, :, 1] += 0.8 * signals[:-1, :, 0]
    signals[512:] = 0.0

    def compute(signals):
        return to_host(
            _DIRECTED_MEASURES[measure](
                Connectivity.from_transform(
                    Multitaper(
                        signals,
                        sampling_frequency=256,
                        time_halfbandwidth_product=2,
                        time_window_duration=2.0,
                        time_window_step=2.0,
                    )
                )
            )
        )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compute(signals)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DirectedOrientationWarning)
        live_window = compute(signals[:512])

    messages = [str(w.message) for w in record]
    assert any(re.search("did not converge|NaN at every frequency", m) for m in messages)
    assert result.shape[0] == 2
    assert np.isnan(result[1]).all()
    assert np.isfinite(live_window).any()
    np.testing.assert_allclose(result[:1], live_window, rtol=0, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize(
    "measure",
    [
        "conditional_spectral_granger_prediction",
        "time_reversed_conditional_spectral_granger_prediction",
    ],
)
def test_conditional_granger_with_one_live_signal(measure):
    """Signal 0 has power and signals 1 and 2 none. Conditional Granger from
    the live signal to a dead one is NaN, with a warning naming those pairs:
    the reduced model without that source has no power. Between the dead
    signals, and from a dead signal to the live one, the reduced model keeps
    the live signal and the influence is 0. These are the values before the
    zero-power signals were factored as white signals.

    Regression: the reduced model without the live source, with no power,
    was factored as two white signals, so the influences from the live
    signal were a finite 0 without a warning."""
    coefficients = np.zeros((1, 10, 1, 32, 3), dtype=complex)
    coefficients[0, :, 0, :, 0] = np.fft.fft(
        np.random.default_rng(0).standard_normal((10, 32)), axis=-1
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = to_host(getattr(Connectivity(to_device(coefficients)), measure)())[0]

    named = [str(w.message) for w in record if "source -> target" in str(w.message)]
    assert len(named) == 1, named
    assert ": 0 -> 1, 0 -> 2 (" in named[0]
    nan_everywhere = np.isnan(result).all(axis=0)
    np.testing.assert_array_equal(
        nan_everywhere, [[True, True, True], [False, True, False], [False, False, True]]
    )
    np.testing.assert_allclose(result[:, [1, 2, 2, 1], [0, 0, 1, 2]], 0, atol=1e-14)


def _assert_batched_granger_matches(compute, monkeypatch):
    """Run ``compute`` one pair per Wilson call, then with the GPU batching path
    forced on any backend (chunks of two pairs), and check that the values and
    NaN pattern agree."""
    from spectral_connectivity import _granger

    monkeypatch.setattr(_granger, "ON_GPU", False)
    expected = compute()
    monkeypatch.setattr(_granger, "ON_GPU", True)
    monkeypatch.setattr(_granger, "_pairs_per_wilson_batch", lambda *args, **kwargs: 2)
    result = compute()
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12, equal_nan=True)


def test_batched_pairwise_granger_retries_pairs_alone_after_linalg_error(monkeypatch):
    """A LinAlgError in a stack of pairs must not leave the other pairs NaN."""
    from spectral_connectivity import _granger

    expected = _granger_connectivity().pairwise_spectral_granger_prediction()
    original = _granger._pair_spectral_granger

    def fail_on_stacks(pair_power, pair_csm, **kwargs):
        if pair_csm.shape[-4] > 1:
            error_message = "Singular matrix"
            raise np.linalg.LinAlgError(error_message)
        return original(pair_power, pair_csm, **kwargs)

    monkeypatch.setattr(_granger, "_pairs_per_wilson_batch", lambda *args, **kwargs: 3)
    monkeypatch.setattr(_granger, "_pair_spectral_granger", fail_on_stacks)
    result = _granger_connectivity().pairwise_spectral_granger_prediction()
    # Equal up to rounding: device kernels may round differently by batch size.
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("measure", "group_labels"),
    [
        # Three pairs in chunks of two: the subset result is concatenated
        # across chunks, the last one partial.
        ("subset", None),
        # Groups of sizes 2, 2 and 1: pairs are batched per block-size class,
        # (2, 2) with one pair and (2, 1) with two.
        ("blockwise", ["a", "a", "b", "c", "b"]),
    ],
)
def test_batched_granger_matches_across_chunks_and_block_sizes(
    measure, group_labels, monkeypatch
):
    """Batched subset and blockwise Granger reproduce the one-pair-at-a-time
    values when results are assembled from several chunks or size classes."""
    from spectral_connectivity import Multitaper

    signals = np.random.default_rng(3).standard_normal((512, 10, 5))
    signals[1:, :, 1] += 0.6 * signals[:-1, :, 0]
    signals[2:, :, 3] += 0.4 * signals[:-2, :, 4]

    def compute():
        connectivity = Connectivity.from_transform(
            Multitaper(signals, sampling_frequency=256, time_halfbandwidth_product=2)
        )
        if measure == "subset":
            return connectivity.subset_pairwise_spectral_granger_prediction(
                [(0, 2), (0, 1), (2, 1)]
            )
        return connectivity.blockwise_spectral_granger_prediction(group_labels)[0]

    _assert_batched_granger_matches(compute, monkeypatch)


def test_batched_pairwise_granger_leaves_only_a_pair_that_fails_alone_nan(monkeypatch):
    """A pair whose factorization fails even on its own ends up NaN and named in
    the warning; the batch retry leaves every other pair exact."""
    from spectral_connectivity import _granger

    expected = _granger_connectivity().pairwise_spectral_granger_prediction()
    original_scatter = _granger._scatter_pairwise_granger
    original_pair = _granger._pair_spectral_granger
    current_pairs = []

    def tracking_scatter(predictive_power, total_power, csm, pairs, **kwargs):
        current_pairs[:] = [tuple(pair) for pair in np.asarray(pairs).tolist()]
        return original_scatter(predictive_power, total_power, csm, pairs, **kwargs)

    def fail_with_pair_0_2(pair_power, pair_csm, **kwargs):
        if (0, 2) in current_pairs:
            error_message = "Singular matrix"
            raise np.linalg.LinAlgError(error_message)
        return original_pair(pair_power, pair_csm, **kwargs)

    monkeypatch.setattr(_granger, "_pairs_per_wilson_batch", lambda *args, **kwargs: 3)
    monkeypatch.setattr(_granger, "_scatter_pairwise_granger", tracking_scatter)
    monkeypatch.setattr(_granger, "_pair_spectral_granger", fail_with_pair_0_2)
    with pytest.warns(UserWarning, match=r": 0 -> 2, 2 -> 0 \("):
        result = _granger_connectivity().pairwise_spectral_granger_prediction()

    assert np.isnan(result[..., 0, 2]).all()
    assert np.isnan(result[..., 2, 0]).all()
    others = np.ones(result.shape[-2:], dtype=bool)
    others[[0, 2], [2, 0]] = False
    np.testing.assert_allclose(
        result[..., others], expected[..., others], rtol=0, atol=1e-12, equal_nan=True
    )


def test_conditional_granger_warns_when_only_one_early_pair_is_degenerate(monkeypatch):
    """The degenerate-spectrum flags of all pairs are combined before the single
    warning, so a degenerate first pair is reported even if later ones are not."""
    from spectral_connectivity import _granger

    original = _granger._estimate_conditional_spectral_granger_prediction

    def first_pair_degenerate(*args, **kwargs):
        value, _ = original(*args, **kwargs)
        reduced_indices, target = args[3], args[4]
        source = (set(range(len(reduced_indices) + 1)) - set(reduced_indices)).pop()
        return value, _granger.xp.asarray((source, target) == (0, 1))

    monkeypatch.setattr(
        _granger, "_estimate_conditional_spectral_granger_prediction", first_pair_degenerate
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _granger_connectivity().conditional_spectral_granger_prediction()
    assert sum("was not positive" in str(w.message) for w in record) == 1


def test_subset_granger_repeated_pair_keeps_its_last_occurrence():
    """Pairs are written in one scatter; a pair requested in both orders must
    still report the later request's values, as a pair-by-pair write would."""
    connectivity = _granger_connectivity()
    both = connectivity.subset_pairwise_spectral_granger_prediction([(0, 1), (2, 0), (1, 0)])
    last = connectivity.subset_pairwise_spectral_granger_prediction([(1, 0)])
    # The two request orders differ by far more than this tolerance (~1e-5;
    # each order converges to the Wilson tolerance separately).
    np.testing.assert_allclose(
        both[..., [0, 1], [1, 0]], last[..., [0, 1], [1, 0]], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("measure", list(_GRANGER_MEASURES))
def test_granger_is_silent_on_well_conditioned_signals(measure):
    connectivity = _granger_connectivity()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=DirectedOrientationWarning)
        result = _GRANGER_MEASURES[measure](connectivity)
    off_diagonal = ~np.eye(result.shape[-1], dtype=bool)
    if measure == "subset_pairwise_spectral_granger_prediction":
        off_diagonal[1, 2] = off_diagonal[2, 1] = False  # pair (1, 2) not requested
    assert np.isfinite(result[..., off_diagonal]).all()


def test_directed_measures_share_one_transfer_function_binding():
    """The cached full model and the Granger kernels both estimate the transfer
    function through ``_granger``, so one patch point reaches every path."""
    from spectral_connectivity import _granger

    rng = np.random.default_rng(2)
    shape = (1, 20, 3, 32, 3)
    conn = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    with patch.object(
        _granger,
        "_estimate_transfer_function",
        wraps=_granger._estimate_transfer_function,
    ) as transfer_function:
        conn.directed_transfer_function()
        assert transfer_function.call_count == 1
        conn.pairwise_spectral_granger_prediction()
        assert transfer_function.call_count > 1


def test_conditional_granger_factorizes_each_channel_set_once():
    """The full system and each leave-one-source-out system are factorized once.

    Every (target, source) pair reuses those factorizations, so the cost is
    ``n_signals + 1`` Wilson factorizations rather than ``n_signals ** 2``.
    """
    from spectral_connectivity import _granger

    rng = np.random.default_rng(1)
    shape = (1, 20, 3, 32, 4)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    conn = Connectivity(coefficients)
    # The full model is factorized (with its warnings) through _granger's
    # minimum_phase_decomposition, and every reduced model through its core.
    with (
        patch.object(
            _granger, "minimum_phase_decomposition", wraps=_granger.minimum_phase_decomposition
        ) as factorize_full,
        patch.object(
            _granger,
            "_minimum_phase_factor_and_flags",
            wraps=_granger._minimum_phase_factor_and_flags,
        ) as factorize_reduced,
    ):
        conn.conditional_spectral_granger_prediction()
    assert factorize_full.call_count == 1
    assert factorize_reduced.call_count == shape[-1]


@pytest.mark.parametrize(
    ("measure", "kwargs"),
    [
        ("conditional_spectral_granger_prediction", {}),
        ("blockwise_spectral_granger_prediction", {"group_labels": [0, 0, 1]}),
    ],
)
def test_complex64_granger_variants_report_the_working_precision(measure, kwargs):
    """Every spectral Granger variant is computed from the same Wilson
    factorization, which runs at complex128 (or better) regardless of the
    requested dtype, so all of them must report the same float64 result dtype
    as pairwise_spectral_granger_prediction rather than downcasting to the
    complex64 spectrum's float32 and misrepresenting the working precision."""
    rng = np.random.default_rng(0)
    shape = (1, 10, 3, 32, 3)
    shared = rng.standard_normal((*shape[:-1], 1)) + 1j * rng.standard_normal((*shape[:-1], 1))
    noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    connectivity = Connectivity(
        (shared + 0.35 * noise).astype(np.complex64), dtype=np.complex64
    )

    result = getattr(connectivity, measure)(**kwargs)
    result = result[0] if isinstance(result, tuple) else result
    pairwise = connectivity.pairwise_spectral_granger_prediction()
    assert pairwise.dtype == np.float64
    assert result.dtype == pairwise.dtype


def test_complex64_directed_measure_uses_viable_wilson_precision():
    """Correlated complex64 spectra must converge at the default 1e-8 tolerance."""
    rng = np.random.default_rng(0)
    shape = (1, 10, 3, 32, 3)
    shared = rng.standard_normal((*shape[:-1], 1)) + 1j * rng.standard_normal((*shape[:-1], 1))
    noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    coefficients64 = (shared + 0.35 * noise).astype(np.complex64)

    result64 = Connectivity(
        coefficients64, dtype=np.complex64
    ).pairwise_spectral_granger_prediction()
    result128 = Connectivity(
        coefficients64.astype(np.complex128), dtype=np.complex128
    ).pairwise_spectral_granger_prediction()

    off_diagonal = ~np.eye(shape[-1], dtype=bool)
    assert np.isfinite(result64[..., off_diagonal]).all()
    np.testing.assert_allclose(
        result64[..., off_diagonal],
        result128[..., off_diagonal],
        rtol=1e-5,
        atol=1e-7,
    )


def test_subset_cross_spectral_matrix_is_compact_and_fully_initialized():
    """Subset computation carries one 2-by-2 matrix per pair, not a full CSM."""
    rng = np.random.default_rng(12)
    coefficients = rng.standard_normal((2, 3, 2, 8, 5)) + 1j * rng.standard_normal(
        (2, 3, 2, 8, 5)
    )
    conn = Connectivity(coefficients)
    pairs = np.array([[0, 3], [2, 4]])

    compact = to_host(conn._subset_cross_spectral_matrix(pairs))
    full = to_host(conn._expectation_cross_spectral_matrix())
    assert compact.shape == (2, 2, 8, 2, 2)
    for pair_number, pair in enumerate(pairs):
        expected = full[..., pair[:, None], pair[None, :]]
        actual = np.take(compact, pair_number, axis=-4)
        np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "expectation_type",
    [
        "time",
        "trials",
        "tapers",
        "time_trials",
        "time_tapers",
        "trials_tapers",
        "time_trials_tapers",
    ],
)
def test_compact_subset_cross_spectrum_preserves_every_expectation(expectation_type):
    rng = np.random.default_rng(17)
    coefficients = rng.standard_normal((2, 3, 2, 8, 5)) + 1j * rng.standard_normal(
        (2, 3, 2, 8, 5)
    )
    conn = Connectivity(coefficients, expectation_type=expectation_type)
    pairs = np.array([[0, 3], [2, 4]])

    compact = to_host(conn._subset_cross_spectral_matrix(pairs))
    full = to_host(conn._expectation(conn._cross_spectral_matrix))
    for pair_number, pair in enumerate(pairs):
        expected = full[..., pair[:, None], pair[None, :]]
        actual = np.take(compact, pair_number, axis=-4)
        np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("expectation_type", ["trials", "trials_tapers", "time_tapers"])
def test_subset_cross_spectral_matrix_matches_weighted_full_expectation(
    expectation_type, monkeypatch
):
    """Weighted pairs reduced in several chunks match the full weighted CSM."""
    rng = np.random.default_rng(23)
    shape = (2, 3, 2, 8, 5)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weights = rng.uniform(0.5, 2.0, (*shape[:-1], 1))
    conn = Connectivity(
        coefficients, expectation_type=expectation_type, observation_weights=weights
    )
    pairs = np.array([[0, 3], [2, 4], [1, 0]])
    # One pair's coefficients per chunk, so every pair takes its own chunk.
    monkeypatch.setattr(
        "spectral_connectivity.connectivity.SUBSET_CROSS_SPECTRUM_MAX_WORKSPACE_ELEMENTS",
        2 * int(np.prod(shape[:-1])),
    )

    compact = to_host(conn._subset_cross_spectral_matrix(pairs))
    full = to_host(conn._expectation_cross_spectral_matrix())
    for pair_number, pair in enumerate(pairs):
        expected = full[..., pair[:, None], pair[None, :]]
        np.testing.assert_allclose(np.take(compact, pair_number, axis=-4), expected)


def test_subset_cross_spectral_matrix_reduces_only_each_pairs_signals():
    """Disjoint pairs covering every signal must not reduce a dense CSM."""
    rng = np.random.default_rng(29)
    shape = (1, 3, 1, 8, 8)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    conn = Connectivity(coefficients)
    reduced_signal_counts = []
    reduce = conn._reduced_cross_spectral_matrix

    def recording_reduce(fourier_coefficients):
        reduced_signal_counts.append(fourier_coefficients.shape[-1])
        return reduce(fourier_coefficients)

    with patch.object(conn, "_reduced_cross_spectral_matrix", recording_reduce):
        conn._subset_cross_spectral_matrix(np.array([[0, 1], [2, 3], [4, 5], [6, 7]]))
    assert reduced_signal_counts
    assert set(reduced_signal_counts) == {2}


@pytest.mark.parametrize(
    ("n_fft_samples", "expected_n_frequencies"),
    [
        (1024, 513),  # even N: N // 2 + 1 frequencies, including Nyquist
        (1023, 512),  # odd N: (N + 1) // 2 frequencies, no Nyquist bin
    ],
)
def test_nyquist_bin_count(n_fft_samples, expected_n_frequencies):
    """Non-negative frequency count for even and odd FFT lengths."""
    rng = np.random.default_rng(42)
    n_time_samples, n_trials, n_tapers, n_signals = 1, 2, 1, 2

    # Create random fourier coefficients with full frequency spectrum
    fourier_coefficients = rng.random(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals)
    ).astype(complex)

    c = Connectivity(fourier_coefficients=fourier_coefficients, is_one_sided=False)

    # magnitude_squared_coherence reports only the non-negative frequencies
    coherence = c.magnitude_squared_coherence()

    assert coherence.shape[-3] == expected_n_frequencies, (
        f"Expected {expected_n_frequencies} frequencies, got {coherence.shape[-3]}"
    )


@pytest.mark.parametrize("n_samples", [1000, 1023])
def test_nyquist_frequency_sign(n_samples):
    """Frequencies are the non-negative grid k * fs / N for even and odd N.

    Regression test for issue where fftfreq() returns negative Nyquist
    for even N, causing frequency axis misalignment in spectrograms. For odd N
    there is no Nyquist bin and the last frequency is below Nyquist.
    """
    from spectral_connectivity.transforms import Multitaper, prepare_time_series

    sampling_frequency = 1500
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(n_samples)

    signal_3d = prepare_time_series(signal)
    multitaper = Multitaper(
        signal_3d, sampling_frequency=sampling_frequency, n_fft_samples=n_samples
    )
    connectivity = Connectivity.from_transform(multitaper)
    n_fft = multitaper.n_fft_samples
    assert n_fft == n_samples

    freqs = connectivity.frequencies
    expected = np.arange(n_fft // 2 + 1) * sampling_frequency / n_fft
    np.testing.assert_allclose(freqs, expected)

    nyquist = sampling_frequency / 2
    if n_fft % 2 == 0:
        assert np.isclose(freqs[-1], nyquist), (
            f"Last frequency should be Nyquist ({nyquist} Hz), got {freqs[-1]} Hz"
        )
    else:
        assert freqs[-1] < nyquist, (
            f"For odd N, last frequency should be < Nyquist ({nyquist} Hz), got {freqs[-1]} Hz"
        )


def test_spectrogram_frequency_alignment():
    """Test that spectrogram power peaks align with correct frequencies.

    Regression test for frequency axis misalignment where negative Nyquist
    caused spectrograms to show power at wrong frequencies.
    """
    from spectral_connectivity.transforms import Multitaper, prepare_time_series

    # Create signal with known frequency content
    sampling_frequency = 500
    duration = 10
    time = np.arange(0, duration, 1 / sampling_frequency)
    n_time_samples = len(time)

    # Signal with 50 Hz that turns on at t=5s, plus constant 100 Hz
    signal_50 = np.sin(2 * np.pi * time * 50)
    signal_50[: n_time_samples // 2] = 0  # Turn on at t=5s
    signal_100 = np.sin(2 * np.pi * time * 100)
    signal = signal_50 + signal_100

    # Compute spectrogram
    signal_3d = prepare_time_series(signal)
    multitaper = Multitaper(
        signal_3d,
        sampling_frequency=sampling_frequency,
        time_halfbandwidth_product=1,
        time_window_duration=1.0,
        time_window_step=0.5,
    )
    connectivity = Connectivity.from_transform(multitaper)
    power = connectivity.power()

    # Find frequency bins
    freqs = connectivity.frequencies
    freq_50_idx = np.argmin(np.abs(freqs - 50))
    freq_100_idx = np.argmin(np.abs(freqs - 100))

    # Verify frequencies are correct
    assert np.abs(freqs[freq_50_idx] - 50) < 2, (
        f"50 Hz bin at {freqs[freq_50_idx]} Hz, should be ~50 Hz"
    )
    assert np.abs(freqs[freq_100_idx] - 100) < 2, (
        f"100 Hz bin at {freqs[freq_100_idx]} Hz, should be ~100 Hz"
    )

    # Verify power dynamics
    power_50 = power[:, freq_50_idx, 0]
    power_100 = power[:, freq_100_idx, 0]

    # 50 Hz should increase dramatically after t=5s
    power_50_before = power_50[: len(power_50) // 2].mean()
    power_50_after = power_50[len(power_50) // 2 :].mean()
    assert power_50_after > 100 * power_50_before, (
        "50 Hz power should increase >100x after t=5s"
    )

    # 100 Hz should remain constant
    power_100_before = power_100[: len(power_100) // 2].mean()
    power_100_after = power_100[len(power_100) // 2 :].mean()
    ratio = power_100_after / power_100_before
    assert 0.5 < ratio < 2.0, f"100 Hz power should be constant (ratio ~1.0), got {ratio:.2f}"


def _near_singular_fourier(perturbation, seed=999):
    """Build highly correlated (near-singular) Fourier coefficients."""
    rng = np.random.default_rng(seed)
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (1, 10, 1, 5, 3)
    shape = (n_time_samples, n_trials, n_tapers, n_fft_samples)
    fourier_coefficients = np.zeros((*shape, n_signals), dtype=complex)
    base_signal = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fourier_coefficients[..., 0] = base_signal
    for signal in (1, 2):
        fourier_coefficients[..., signal] = base_signal + perturbation * (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        )
    return fourier_coefficients


def test_mvar_regularized_inverse_ill_conditioned_is_finite():
    """Tikhonov regularization keeps an ill-conditioned (full-rank) inverse finite."""
    conn = Connectivity(fourier_coefficients=_near_singular_fourier(1e-2))
    mvar_coeffs = conn._MVAR_Fourier_coefficients
    assert mvar_coeffs is not None
    assert np.all(np.isfinite(mvar_coeffs))
    assert np.all(np.isfinite(conn._transfer_function))


def test_mvar_rank_deficient_fails_gracefully_without_linalg_error():
    """A rank-deficient input must not raise LinAlgError.

    With identical channels the cross-spectral matrix is exactly singular and
    the Wilson decomposition cannot converge; the result is NaN (with a
    convergence warning), but the regularized solve must not crash. On CuPy the
    batched Cholesky returns NaN instead of raising, so only NumPy warns that it
    failed (see ``minimum_phase_decomposition._get_initial_conditions``).
    Channels differing by 1e-10 are singular only to rounding, so whether the
    Cholesky start fails for them depends on the LAPACK build.
    """
    conn = Connectivity(fourier_coefficients=_near_singular_fourier(0.0))
    with (
        nullcontext() if ON_GPU else pytest.warns(UserWarning, match="Cholesky failed"),
        pytest.warns(UserWarning, match="did not converge"),
    ):
        mvar_coeffs = conn._MVAR_Fourier_coefficients  # must not raise LinAlgError
    # Downstream directed measures must also not crash; for a rank-deficient
    # input that fails to converge they propagate NaN rather than raising (the
    # failure was already reported by the warnings above, so none repeat here).
    dtf = conn.directed_transfer_function()
    assert np.isnan(to_host(mvar_coeffs)).all()
    assert np.isnan(dtf).all()


def test_regularized_solve_rhs_matches_batched_lhs():
    """RHS identity passed to xp.linalg.solve must match batched LHS shape.

    NumPy accepts an unbatched (M, M) identity against a batched LHS, but CuPy
    rejects the mismatch and crashes. We assert the contract on CPU so this
    class of bug is caught without GPU CI.
    """
    from spectral_connectivity import connectivity as conn_mod

    real_solve = conn_mod.xp.linalg.solve
    captured = []

    def recording_solve(a, b):
        captured.append((a.shape, b.shape))
        return real_solve(a, b)

    rng = np.random.default_rng(0)
    n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals = (2, 2, 2, 4, 3)
    fourier_coefficients = rng.standard_normal(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals)
    ) + 1j * rng.standard_normal(
        (n_time_samples, n_trials, n_tapers, n_fft_samples, n_signals)
    )
    conn = Connectivity(fourier_coefficients=fourier_coefficients.astype(complex))

    with patch.object(conn_mod.xp.linalg, "solve", side_effect=recording_solve):
        # Touch both fixed code paths.
        _ = conn._transfer_function  # _estimate_transfer_function
        _ = conn._MVAR_Fourier_coefficients  # _MVAR_Fourier_coefficients

    assert captured, "expected xp.linalg.solve to be called"
    for a_shape, b_shape in captured:
        assert a_shape == b_shape, (
            f"solve received mismatched shapes a={a_shape}, b={b_shape}; "
            "RHS must be broadcast to LHS batched shape for CuPy compatibility"
        )


def test_connectivity_rejects_wrong_ndim():
    """Test that Connectivity rejects inputs with wrong number of dimensions."""
    # Test 1D array
    fourier_1d = np.ones(10, dtype=np.complex128)
    with pytest.raises(ValueError, match="must be 5-dimensional, got 1D"):
        Connectivity(fourier_coefficients=fourier_1d)

    # Test 2D array
    fourier_2d = np.ones((10, 5), dtype=np.complex128)
    with pytest.raises(ValueError, match="must be 5-dimensional, got 2D"):
        Connectivity(fourier_coefficients=fourier_2d)

    # Test 3D array
    fourier_3d = np.ones((10, 5, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="must be 5-dimensional, got 3D"):
        Connectivity(fourier_coefficients=fourier_3d)

    # Test 4D array
    fourier_4d = np.ones((10, 5, 2, 100), dtype=np.complex128)
    with pytest.raises(ValueError, match="must be 5-dimensional, got 4D"):
        Connectivity(fourier_coefficients=fourier_4d)

    # Test 6D array
    fourier_6d = np.ones((10, 5, 2, 100, 3, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match="must be 5-dimensional, got 6D"):
        Connectivity(fourier_coefficients=fourier_6d)

    # Verify error message contains helpful information
    fourier_3d = np.ones((10, 5, 2), dtype=np.complex128)
    with pytest.raises(
        ValueError, match=r"Expected shape.*n_time_windows.*n_trials.*n_tapers"
    ):
        Connectivity(fourier_coefficients=fourier_3d)

    # Verify error message suggests using Multitaper
    fourier_2d = np.ones((10, 5), dtype=np.complex128)
    with pytest.raises(ValueError, match="use the Multitaper class"):
        Connectivity(fourier_coefficients=fourier_2d)


def test_connectivity_warns_on_nan():
    """Test that Connectivity warns when fourier_coefficients contains NaN or Inf."""
    # Test NaN values
    fourier_with_nan = np.ones((2, 2, 2, 100, 2), dtype=np.complex128)
    fourier_with_nan[0, 0, 0, 0, 0] = np.nan

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Connectivity(fourier_coefficients=fourier_with_nan)
        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert "NaN or Inf values" in str(w[0].message)
        assert "Check your input data" in str(w[0].message)

    # Test Inf values
    fourier_with_inf = np.ones((2, 2, 2, 100, 2), dtype=np.complex128)
    fourier_with_inf[0, 0, 0, 0, 0] = np.inf

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Connectivity(fourier_coefficients=fourier_with_inf)
        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert "NaN or Inf values" in str(w[0].message)

    # Test complex Inf values
    fourier_with_complex_inf = np.ones((2, 2, 2, 100, 2), dtype=np.complex128)
    fourier_with_complex_inf[0, 0, 0, 0, 0] = complex(np.inf, 1.0)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Connectivity(fourier_coefficients=fourier_with_complex_inf)
        assert len(w) == 1
        assert "NaN or Inf values" in str(w[0].message)
        # Check for actionable suggestions
        assert "interpolating" in str(w[0].message) or "artifact removal" in str(w[0].message)

    # Test valid data (no warning)
    fourier_valid = np.ones((2, 2, 2, 100, 2), dtype=np.complex128)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Connectivity(fourier_coefficients=fourier_valid)
        # Filter out any warnings that are not from Connectivity
        connectivity_warnings = [
            warning for warning in w if "fourier_coefficients" in str(warning.message)
        ]
        assert len(connectivity_warnings) == 0


def test_reduced_cross_spectral_matrix_matches_outer_product():
    """The reduced (batched-matmul) CSM matches the full outer-product mean.

    ``_expectation_cross_spectral_matrix`` contracts the averaged observation
    axes directly instead of materializing the per-observation outer product. It
    must agree, to floating-point tolerance, with the explicit
    ``self._expectation(self._cross_spectral_matrix)`` for every expectation
    type, and must propagate NaNs the same way.
    """
    n_time_windows, n_trials, n_tapers, n_frequencies, n_signals = 4, 6, 5, 32, 4
    rng = np.random.default_rng(7)
    shape = (n_time_windows, n_trials, n_tapers, n_frequencies, n_signals)
    fourier_coefficients = (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ).astype(np.complex128)

    for expectation_type in [
        "time",
        "trials",
        "tapers",
        "time_trials",
        "time_tapers",
        "trials_tapers",
        "time_trials_tapers",
    ]:
        conn = Connectivity(
            fourier_coefficients=fourier_coefficients,
            expectation_type=expectation_type,
        )
        reduced = to_host(conn._expectation_cross_spectral_matrix())
        reference = to_host(conn._expectation(conn._cross_spectral_matrix))
        assert reduced.shape == reference.shape, expectation_type
        np.testing.assert_allclose(
            reduced, reference, rtol=1e-10, atol=1e-12, err_msg=expectation_type
        )

    # NaN in one observation/signal must poison the same rows/columns as the
    # explicit outer-product mean would.
    nan_coefficients = fourier_coefficients.copy()
    nan_coefficients[0, 0, 0, 0, 1] = np.nan
    with pytest.warns(UserWarning, match="NaN or Inf"):
        conn = Connectivity(
            fourier_coefficients=nan_coefficients, expectation_type="trials_tapers"
        )
    reduced = to_host(conn._expectation_cross_spectral_matrix())
    reference = to_host(conn._expectation(conn._cross_spectral_matrix))
    np.testing.assert_array_equal(np.isnan(reduced), np.isnan(reference))


def test_weighted_expectation_matches_manual_cross_spectrum():
    rng = np.random.default_rng(922)
    coefficients = rng.standard_normal((2, 3, 4, 5, 2)) + 1j * rng.standard_normal(
        (2, 3, 4, 5, 2)
    )
    weights = rng.uniform(0.1, 1.0, size=(2, 3, 4, 5, 1))
    connectivity = Connectivity(coefficients, observation_weights=weights)

    outer = coefficients[..., :, np.newaxis] * np.conjugate(coefficients[..., np.newaxis, :])
    expected = (
        np.sum(outer * weights[..., np.newaxis], axis=(1, 2))
        / np.sum(weights, axis=(1, 2))[..., np.newaxis]
    )
    np.testing.assert_allclose(
        to_host(connectivity._expectation_cross_spectral_matrix()), expected
    )


_ZERO_WEIGHT_MEASURES = {
    "power": lambda c: c.power(),
    "cross_spectral_density": lambda c: c.cross_spectral_density(),
    "coherency": lambda c: c.coherency(),
    "phase_locking_value": lambda c: c.phase_locking_value(),
    "phase_lag_index": lambda c: c.phase_lag_index(),
    "weighted_phase_lag_index": lambda c: c.weighted_phase_lag_index(),
    "canonical_coherence": lambda c: c.canonical_coherence([0, 0, 1, 1])[0],
    "global_coherence": lambda c: c.global_coherence()[0],
}


@pytest.mark.parametrize("measure", list(_ZERO_WEIGHT_MEASURES))
def test_zero_weight_observation_is_omitted_even_when_not_finite(measure):
    """A zero weight omits its observation, so a NaN there (an invalid edge
    estimate) must give what physically removing the observation gives;
    ``0 * NaN`` made power and the cross-spectrum NaN even with four finite,
    positively weighted observations."""
    rng = np.random.default_rng(31)
    shape = (1, 1, 5, 8, 4)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weights = rng.uniform(0.5, 1.5, size=(*shape[:-1], 1))
    coefficients[:, :, -1] = np.nan
    weights[:, :, -1] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # NaN coefficients
        masked = Connectivity(coefficients, observation_weights=weights)
        result = _ZERO_WEIGHT_MEASURES[measure](masked)
    omitted = Connectivity(coefficients[:, :, :-1], observation_weights=weights[:, :, :-1])
    expected = _ZERO_WEIGHT_MEASURES[measure](omitted)

    # Some measures are NaN on the diagonal by design; the rest is finite.
    assert np.isfinite(expected).mean() >= 0.5
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14, equal_nan=True)


def _weighted_two_sided_spectrum(n_fft_samples, seed):
    """Random two-sided coefficients (1, 3, 2, n_fft_samples, 3), positive
    observation weights, and the non-negative bin count."""
    rng = np.random.default_rng(seed)
    shape = (1, 3, 2, n_fft_samples, 3)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weights = rng.uniform(0.1, 1.0, size=(*shape[:-1], 1))
    return coefficients, weights, n_fft_samples // 2 + 1


@pytest.mark.parametrize("n_fft_samples", [8, 9])
def test_weighted_phase_lag_measures_on_two_sided_spectrum(n_fft_samples):
    """The phase-lag moments reduce only the non-negative bins of a two-sided
    spectrum, so the observation weights must be restricted to the same bins."""
    coefficients, weights, n_nonnegative = _weighted_two_sided_spectrum(n_fft_samples, 11)

    imaginary = (
        coefficients[..., :n_nonnegative, :, np.newaxis]
        * np.conjugate(coefficients[..., :n_nonnegative, np.newaxis, :])
    ).imag
    weight = weights[..., :n_nonnegative, :, np.newaxis]

    def weighted_mean(values):
        return np.sum(values * weight, axis=(1, 2)) / np.sum(weight, axis=(1, 2))

    off_diagonal = ~np.eye(coefficients.shape[-1], dtype=bool)
    weighted = Connectivity(coefficients, observation_weights=weights)
    np.testing.assert_allclose(
        weighted.phase_lag_index()[..., off_diagonal],
        weighted_mean(np.sign(imaginary))[..., off_diagonal],
    )
    np.testing.assert_allclose(
        weighted.weighted_phase_lag_index()[..., off_diagonal],
        (weighted_mean(imaginary) / weighted_mean(np.abs(imaginary)))[..., off_diagonal],
    )

    # The debiased measures require uniform weights, which must reproduce the
    # unweighted result.
    uniform = Connectivity(coefficients, observation_weights=np.ones_like(weights))
    unweighted = Connectivity(coefficients)
    for measure in PHASE_LAG_MEASURES:
        result = getattr(uniform, measure)()
        assert result.shape[-3] == n_nonnegative, measure
        np.testing.assert_allclose(result, getattr(unweighted, measure)(), err_msg=measure)


@pytest.mark.parametrize("n_fft_samples", [8, 9])
def test_weighted_phase_locking_value_on_two_sided_spectrum(n_fft_samples):
    """PLV normalizes only the non-negative bins, so the weights it applies
    must be those bins' weights. The reference weights all bins, then trims."""
    coefficients, weights, n_nonnegative = _weighted_two_sided_spectrum(n_fft_samples, 12)

    connectivity = Connectivity(coefficients, observation_weights=weights)
    phase_locking_value = connectivity.phase_locking_value()
    assert phase_locking_value.shape[-3] == n_nonnegative
    np.testing.assert_allclose(
        phase_locking_value, np.abs(_reference_normalized_cross_spectrum(connectivity))
    )


@pytest.mark.parametrize(
    "weights",
    [
        np.ones((2, 3, 4, 5)),
        np.full((2, 3, 4, 5, 1), -1.0),
        np.full((2, 3, 4, 5, 1), np.nan),
    ],
)
def test_observation_weights_validation(weights):
    coefficients = np.ones((2, 3, 4, 5, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="observation_weights"):
        Connectivity(coefficients, observation_weights=weights)


def _reference_normalized_cross_spectrum(conn):
    """Honest per-observation phase-locking cross-spectrum (materialized).

    Normalizes each per-observation cross-spectrum entry ``z_i conj(z_j)`` by its
    magnitude and averages, then restricts to non-negative frequencies -- the
    original implementation the factorized ``_phase_locking_value`` replaced.
    """
    csm = to_host(conn._cross_spectral_matrix)
    magnitude = np.abs(csm)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = csm / magnitude
    normalized[magnitude == 0] = np.nan
    reduced = to_host(conn._expectation(to_device(normalized)))
    return reduced[..., : reduced.shape[-3] // 2 + 1, :, :]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("dead", [False, True])
@pytest.mark.parametrize(
    "expectation_type",
    [
        "time",
        "trials",
        "tapers",
        "time_trials",
        "time_tapers",
        "trials_tapers",
        "time_trials_tapers",
    ],
)
def test_phase_locking_value_matches_per_observation_reference(dtype, dead, expectation_type):
    """Factorized PLV/PPC equal the materialized per-observation reference.

    ``phase_locking_value`` now unit-normalizes each Fourier coefficient and
    reuses the batched reduced cross-spectral matmul, using
    ``(z_i conj(z_j)) / |z_i conj(z_j)| = (z_i/|z_i|) conj(z_j/|z_j|)``. It must
    match the honest per-observation normalization-then-average across every
    expectation mode, both dtypes, and a dead (all-zero) channel that makes the
    normalization undefined (NaN) -- the case ``blocks`` used to serve.
    """
    rng = np.random.default_rng(0)
    shape = (3, 4, 5, 8, 4)
    fc = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    if dead:
        fc[:, 1, :, :, 0] = 0.0  # dead channel 0 on trial 1

    conn = Connectivity(fourier_coefficients=fc, expectation_type=expectation_type)
    # Both the factorized measure and the reference normalize at the computation
    # dtype (complex128 default), so even a complex64 input agrees to ~1e-15.
    tol = {"rtol": 1e-9, "atol": 1e-11}

    ref_complex = _reference_normalized_cross_spectrum(conn)
    ref_plv = np.abs(ref_complex)

    def expect_dead_channel_warning():
        # The dead channel makes the z / |z| normalization undefined.
        if dead:
            return pytest.warns(UserWarning, match="zero magnitude")
        return nullcontext()

    with expect_dead_channel_warning():
        plv = conn.phase_locking_value()
        raw = to_host(conn._phase_locking_value())

    # NaN placement identical, values equal off the NaNs.
    np.testing.assert_array_equal(np.isnan(plv), np.isnan(ref_plv))
    np.testing.assert_array_equal(np.isnan(raw), np.isnan(ref_complex))
    finite = ~np.isnan(ref_plv)
    np.testing.assert_allclose(plv[finite], ref_plv[finite], **tol)
    np.testing.assert_allclose(raw[finite], ref_complex[finite], **tol)
    # Diagonal (self-consistency) is 1 where defined.
    diag = np.diagonal(plv, axis1=-2, axis2=-1)
    np.testing.assert_allclose(diag[~np.isnan(diag)], 1.0, **tol)
    # Documented bounds hold exactly for PLV (public method clips to [0, 1]),
    # including at the input precision where the raw normalization can overshoot.
    assert np.nanmin(plv) >= 0.0
    assert np.nanmax(plv) <= 1.0

    # Pairwise phase consistency built from the same complex reference. Every
    # expectation here averages >= 3 observations; the n_observations < 2 guard
    # is covered by test_debiased_measures_require_multiple_observations.
    n = conn.n_observations
    assert n >= 2
    plv_sum = ref_complex * n
    ref_ppc = ((plv_sum * plv_sum.conjugate() - n) / (n**2 - n)).real
    with expect_dead_channel_warning():
        ppc = conn.pairwise_phase_consistency()
    np.testing.assert_array_equal(np.isnan(ppc), np.isnan(ref_ppc))
    fppc = ~np.isnan(ref_ppc)
    np.testing.assert_allclose(ppc[fppc], ref_ppc[fppc], **tol)
    # PPC is not clipped (it can be slightly negative for random phases),
    # but must not exceed 1 beyond floating-point rounding.
    assert np.nanmax(ppc) <= 1.0 + 1e-9


def test_default_coordinates_created_when_omitted():
    """The constructor must populate frequencies/time defaults, as documented.

    Directly constructing Connectivity without frequencies/time should yield
    normalized frequencies and integer time indices rather than None, so that
    coordinate-dependent methods (e.g. group_delay) do not crash.
    """
    n_time_windows, n_trials, n_tapers, n_fft_samples, n_signals = 3, 1, 2, 8, 2
    rng = np.random.default_rng(0)
    fourier_coefficients = rng.standard_normal(
        (n_time_windows, n_trials, n_tapers, n_fft_samples, n_signals)
    ) + 1j * rng.standard_normal(
        (n_time_windows, n_trials, n_tapers, n_fft_samples, n_signals)
    )

    conn = Connectivity(fourier_coefficients=fourier_coefficients)

    assert conn.frequencies is not None
    assert conn.time is not None
    # Normalized frequencies: non-negative half of fftfreq(n_fft_samples).
    np.testing.assert_allclose(
        conn.frequencies,
        np.abs(np.fft.fftfreq(n_fft_samples))[: n_fft_samples // 2 + 1],
    )
    np.testing.assert_array_equal(conn.time, np.arange(n_time_windows))
    # A coordinate-dependent method must not raise.
    conn.group_delay()


@pytest.mark.parametrize(
    "measure",
    [
        "directed_transfer_function",
        "directed_coherence",
        "partial_directed_coherence",
        "generalized_partial_directed_coherence",
        "direct_directed_transfer_function",
    ],
)
def test_directed_measures_no_runtime_warning_on_nan_transfer_function(measure):
    """Directed measures must propagate NaN silently, not emit divide warnings.

    Force Wilson non-convergence with ``minimum_phase_max_iterations=1`` so the
    transfer function is deterministically NaN; normalizing by the
    inflow/outflow sum would emit ``invalid value encountered in divide`` unless
    scoped. The NaN is already reported via the convergence UserWarning.
    """
    from spectral_connectivity.transforms import Multitaper

    rng = np.random.default_rng(0)
    time_series = rng.standard_normal((256, 4, 3))
    conn = Connectivity.from_transform(
        Multitaper(time_series, sampling_frequency=256, time_halfbandwidth_product=3),
        minimum_phase_max_iterations=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        result = getattr(conn, measure)()
    # The forced non-convergence yields NaN; the point is it did so without a
    # RuntimeWarning (which would have been raised as an error above).
    assert np.isnan(result).any()


def test_power_one_sided_preserves_total_power():
    """The one-sided PSD must double interior bins to conserve total power.

    Summing the returned one-sided power (over frequency) must equal summing the
    full two-sided spectrum; otherwise integrating power() recovers only half
    the variance.
    """
    from spectral_connectivity.transforms import Multitaper

    rng = np.random.default_rng(0)
    for n_time in (512, 511):  # even and odd FFT lengths
        time_series = rng.standard_normal((n_time, 4, 2))
        # Pass the FFT length: by default 511 samples are padded to 512.
        multitaper = Multitaper(time_series, sampling_frequency=256, n_fft_samples=n_time)
        assert multitaper.n_fft_samples == n_time
        conn = Connectivity.from_transform(multitaper)
        one_sided = conn.power()  # non-negative frequencies, interior doubled
        two_sided = to_host(conn._power)  # full spectrum
        np.testing.assert_allclose(one_sided.sum(axis=-2), two_sided.sum(axis=-2), rtol=1e-10)


@pytest.mark.parametrize("n_time", [512, 511], ids=["even_fft", "odd_fft"])
def test_power_two_sided_integrates_to_signal_power_over_both_signs(n_time):
    """Parseval oracle for the two-sided density.

    ``power(one_sided=False)`` is the density of a spectrum laid out over
    negative and positive frequencies, returned at the non-negative ones. A
    real signal's negative frequencies mirror the interior positive ones, so
    summing over both signs counts those bins twice and the 0 Hz bin (and, for
    an even FFT length, the Nyquist bin) once: that sum times the frequency
    step is the tapered signal's mean square. ``detrend_type=None`` keeps a DC
    offset, so the two bins that are not mirrored carry power.

    The one-sided density is the same array with the mirrored bins doubled.
    """
    from spectral_connectivity.transforms import Multitaper

    rng = np.random.default_rng(3)
    sampling_frequency = 200.0
    time_series = rng.standard_normal((n_time, 3, 2)) + 2.5
    multitaper = Multitaper(
        time_series,
        sampling_frequency=sampling_frequency,
        detrend_type=None,
        n_fft_samples=n_time,  # by default 511 samples are padded to 512
    )
    connectivity = Connectivity.from_transform(multitaper)
    frequency_step = connectivity.frequencies[1] - connectivity.frequencies[0]

    two_sided = connectivity.power(one_sided=False)[0]  # (n_frequencies, n_signals)

    is_mirrored = np.ones(two_sided.shape[0], dtype=bool)
    is_mirrored[0] = False
    if n_time % 2 == 0:
        is_mirrored[-1] = False
    both_signs = np.where(is_mirrored[:, np.newaxis], 2 * two_sided, two_sided)
    unit_tapers = to_host(multitaper.tapers) / np.sqrt(sampling_frequency)
    tapered = unit_tapers[:, :, np.newaxis, np.newaxis] * time_series[:, np.newaxis]
    mean_square = (tapered**2).sum(axis=0).mean(axis=(0, 1))  # over tapers, trials
    np.testing.assert_allclose(
        both_signs.sum(axis=0) * frequency_step, mean_square, rtol=1e-10
    )
    np.testing.assert_array_equal(connectivity.power()[0], both_signs)
    np.testing.assert_array_equal(connectivity.power(one_sided=True)[0], both_signs)


def test_power_two_sided_is_refused_for_one_sided_coefficients():
    """Coefficients declared one-sided carry a one-sided scale of their own, so
    no two-sided density can be given for them."""
    rng = np.random.default_rng(0)
    coefficients = rng.standard_normal((1, 4, 2, 5, 2)) + 1j * rng.standard_normal(
        (1, 4, 2, 5, 2)
    )
    connectivity = Connectivity(
        coefficients, is_one_sided=True, frequencies=np.arange(coefficients.shape[-2])
    )
    with pytest.raises(ValueError, match="one-sided coefficients"):
        connectivity.power(one_sided=False)


@pytest.mark.parametrize("not_a_flag", [0, 1, "False"])
def test_power_one_sided_must_be_a_bool(not_a_flag):
    rng = np.random.default_rng(0)
    coefficients = rng.standard_normal((1, 4, 2, 8, 2)) + 1j * rng.standard_normal(
        (1, 4, 2, 8, 2)
    )
    with pytest.raises(TypeError, match="one_sided"):
        Connectivity(coefficients).power(one_sided=not_a_flag)


def test_real_valued_frequencies_ignore_nan_coefficients():
    """A NaN trial does not make a real signal's 0 Hz and Nyquist bins count
    as complex, which would switch them back to the complex null."""
    rng = np.random.default_rng(10)
    time_series = rng.standard_normal((64, 3, 2))
    time_series[:, 1] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        multitaper = Multitaper(time_series, sampling_frequency=100, n_fft_samples=64)
        real_bins = Connectivity.from_transform(multitaper).real_valued_frequencies
    np.testing.assert_array_equal(np.flatnonzero(real_bins), [0, 32])
    # A bin with no finite coefficient gives no evidence that it is real.
    coefficients = rng.standard_normal((1, 2, 2, 8, 2)) + 0j  # real everywhere
    coefficients[..., 2, :] = np.nan  # nan + 0j: only the real part is NaN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        real_bins = Connectivity(coefficients).real_valued_frequencies
    np.testing.assert_array_equal(real_bins, [True, True, False, True, True])


@pytest.mark.parametrize("n_fft", [64, 65])
def test_real_valued_frequencies_are_zero_and_nyquist_of_a_real_signal(n_fft):
    """A real signal's Fourier coefficients are real at 0 Hz and, for an even
    FFT length, at Nyquist; those of a complex one are real nowhere."""
    rng = np.random.default_rng(8)
    multitaper = Multitaper(
        rng.standard_normal((n_fft, 2, 2)), sampling_frequency=100, n_fft_samples=n_fft
    )
    expected = np.zeros(n_fft // 2 + 1, dtype=bool)
    expected[0] = True
    if n_fft % 2 == 0:
        expected[-1] = True
    real_bins = Connectivity.from_transform(multitaper).real_valued_frequencies
    np.testing.assert_array_equal(real_bins, expected)
    complex_coefficients = rng.standard_normal((1, 2, 3, n_fft, 2)) + 1j
    assert not Connectivity(complex_coefficients).real_valued_frequencies.any()


def _pair_with_squared_coherence(rng, n_observations, squared_coherence, real):
    """Two signals' coefficients over ``n_observations`` with exactly
    ``squared_coherence``: ``y = a x + b z`` for ``z`` orthogonal to ``x`` of
    the same norm, ``a**2 = squared_coherence`` and ``a**2 + b**2 = 1``."""

    def draw():
        values = rng.standard_normal(n_observations)
        return values if real else values + 1j * rng.standard_normal(n_observations)

    x, z = draw(), draw()
    z = z - np.vdot(x, z) / np.vdot(x, x) * x
    z *= np.linalg.norm(x) / np.linalg.norm(z)
    y = np.sqrt(squared_coherence) * x + np.sqrt(1 - squared_coherence) * z
    return np.stack([x, y], axis=-1)


def test_group_delay_tests_a_real_valued_bin_against_the_real_null():
    """The significance filter of ``group_delay`` and ``delay`` takes the
    zero-coherence null of real coefficients at a real-valued bin. Here three
    bins at the top of the spectrum have squared coherence 0.6 over five
    observations: p = 0.026 under the complex null at the two complex bins,
    but 0.071 under the real null at Nyquist. With Benjamini-Hochberg at 0.05
    only the two complex bins are significant, which is fewer than the
    three-bin cluster the delay fit needs, so the delay is undefined; the
    complex null at Nyquist made all three significant and gave a delay."""
    rng = np.random.default_rng(9)
    n_observations, n_fft = 5, 8
    coefficients = np.empty((1, 1, n_observations, n_fft, 2), dtype=complex)
    for bin_index in range(n_fft):
        is_real = bin_index in (0, n_fft // 2)
        coherence = 0.6 if bin_index in (2, 3, 4) else 0.0
        coefficients[0, 0, :, bin_index] = _pair_with_squared_coherence(
            rng, n_observations, coherence, real=is_real
        )
    connectivity = Connectivity(coefficients, is_one_sided=False)
    np.testing.assert_allclose(
        connectivity.magnitude_squared_coherence()[0, 2:, 0, 1], 0.6, rtol=1e-12
    )

    delay, _, _ = connectivity.group_delay(frequency_range=(0.25, 0.5))

    assert np.isnan(delay[0, 0, 1])


@pytest.mark.parametrize("n_fft", [64, 65])
@pytest.mark.parametrize("tone_bin", [13, -13])
def test_power_of_complex_coefficients_folds_both_signs_of_frequency(n_fft, tone_bin):
    """A complex tone at -f carries its power at -f only, so doubling P(f)
    counted a tone at +13 bins twice (one-sided total 2) and one at -13 bins
    not at all (about 0). P(f) + P(-f) gives each its full power, 1."""
    time = np.arange(n_fft)
    tone = np.exp(2j * np.pi * tone_bin * time / n_fft)
    # A unit-power tone's DFT, scaled so that the mean |X|**2 over bins is 1.
    coefficients = np.fft.fft(tone) / np.sqrt(n_fft)
    coefficients = np.broadcast_to(
        coefficients[None, None, None, :, None], (1, 1, 1, n_fft, 2)
    )

    power = Connectivity(coefficients.copy()).power(one_sided=True)[0, :, 0]

    assert power[abs(tone_bin)] == pytest.approx(n_fft, rel=1e-12)
    assert power.sum() == pytest.approx(n_fft, rel=1e-12)


@pytest.mark.parametrize("n_fft", [64, 65])
def test_power_of_a_real_signal_is_exactly_twice_its_positive_frequencies(n_fft):
    """Folding S(f) + conj(S(-f)) doubles the interior bins of a real
    signal's exactly conjugate-symmetric spectrum bit for bit, for power and
    the cross-spectral density alike."""
    rng = np.random.default_rng(5)
    multitaper = Multitaper(
        rng.standard_normal((n_fft, 3, 2)), sampling_frequency=100, n_fft_samples=n_fft
    )
    connectivity = Connectivity.from_transform(multitaper)
    interior = slice(1, (n_fft + 1) // 2)
    power = to_host(connectivity._power)[..., : n_fft // 2 + 1, :].copy()
    power[..., interior, :] *= 2
    np.testing.assert_array_equal(connectivity.power(one_sided=True), power)
    cross_spectrum = to_host(connectivity._expectation_cross_spectral_matrix())
    cross_spectrum = cross_spectrum[..., : n_fft // 2 + 1, :, :].copy()
    cross_spectrum[..., interior, :, :] *= 2
    np.testing.assert_array_equal(connectivity.cross_spectral_density(), cross_spectrum)


def test_cross_spectral_density_of_complex_coefficients_is_hermitian_with_power_diagonal():
    """For coefficients that are not conjugate-symmetric the fold
    S(f) + conj(S(-f)) is still Hermitian, and its diagonal is power()."""
    rng = np.random.default_rng(6)
    shape = (1, 3, 2, 16, 3)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    connectivity = Connectivity(coefficients)
    cross_spectrum = connectivity.cross_spectral_density()
    np.testing.assert_allclose(
        cross_spectrum, np.conj(np.swapaxes(cross_spectrum, -1, -2)), rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        np.diagonal(cross_spectrum, axis1=-2, axis2=-1).real,
        connectivity.power(one_sided=True),
        rtol=1e-14,
    )


def test_power_one_sided_integrates_to_signal_power():
    """Parseval oracle for the one-sided PSD convention.

    Integrating the returned one-sided density over the non-negative grid,
    ``sum(power) * df``, must recover the tapered signal's mean square,
    ``mean_k sum_t (u_k(t) x(t))**2`` for unit-energy tapers ``u_k``; for a
    constant signal that is exactly its squared value. ``detrend_type=None``
    keeps a DC offset so the undoubled DC bin -- and, for an even FFT length,
    the undoubled Nyquist bin -- carry power and are exercised.
    """
    from spectral_connectivity.transforms import Multitaper

    rng = np.random.default_rng(3)
    sampling_frequency = 200.0
    for n_time in (512, 511):  # even and odd FFT lengths
        time_series = rng.standard_normal((n_time, 3, 2)) + 2.5  # DC offset
        # Pass the FFT length: by default 511 samples are padded to 512.
        multitaper = Multitaper(
            time_series,
            sampling_frequency=sampling_frequency,
            detrend_type=None,
            n_fft_samples=n_time,
        )
        assert multitaper.n_fft_samples == n_time
        conn = Connectivity.from_transform(multitaper)
        frequency_step = conn.frequencies[1] - conn.frequencies[0]
        recovered = conn.power()[0].sum(axis=0) * frequency_step  # (n_signals,)

        # Multitaper scales its tapers to energy fs; undo that for the identity.
        unit_tapers = to_host(multitaper.tapers) / np.sqrt(sampling_frequency)
        assert unit_tapers.shape[0] == n_time
        tapered = unit_tapers[:, :, np.newaxis, np.newaxis] * time_series[:, np.newaxis]
        expected = (tapered**2).sum(axis=0).mean(axis=(0, 1))  # over tapers, trials
        np.testing.assert_allclose(recovered, expected, rtol=1e-10)

        constant = Connectivity.from_transform(
            Multitaper(
                np.full((n_time, 2, 2), 3.0),
                sampling_frequency=sampling_frequency,
                detrend_type=None,
                n_fft_samples=n_time,
            )
        )
        np.testing.assert_allclose(
            constant.power()[0].sum(axis=0) * frequency_step, 9.0, rtol=1e-10
        )


def test_power_preserves_float32_dtype():
    """power() must not upcast a float32 (complex64) spectrum to float64.

    Regression: the one-sided doubling multiplied by a float64 scale array,
    silently widening a complex64 spectrum back to float64 and defeating the
    memory/precision choice. The scale now matches the spectrum dtype.
    """
    rng = np.random.default_rng(0)
    fourier_coefficients = (
        rng.standard_normal((2, 3, 2, 8, 2)) + 1j * rng.standard_normal((2, 3, 2, 8, 2))
    ).astype(np.complex64)
    conn = Connectivity(fourier_coefficients=fourier_coefficients)
    assert conn._power.dtype == np.float32  # spectrum is genuinely float32
    assert conn.power().dtype == np.float32  # and power() must not widen it


def test_phase_slope_index_uses_adjacent_frequency_bins():
    """PSI must sum conj(C(f)) * C(f + df) over adjacent bins (Nolte 2008).

    The previous implementation summed over all i<j frequency-pair combinations,
    which is a different statistic. This checks the public result equals the
    adjacent-bin reference and differs from the all-pairs sum.
    """
    from spectral_connectivity.transforms import Multitaper

    rng = np.random.default_rng(0)
    time_series = rng.standard_normal((256, 12, 2))
    conn = Connectivity.from_transform(
        Multitaper(time_series, sampling_frequency=200, time_halfbandwidth_product=3)
    )

    # Reproduce the internal subsampling to build a faithful reference.
    frequencies = conn.frequencies
    bandpassed, band_freqs = conn.coherency(), frequencies
    step = _get_independent_frequency_step(frequencies[1] - frequencies[0], None)
    idx = np.arange(0, band_freqs.shape[0], step)
    bandpassed = bandpassed[..., idx, :, :]

    adjacent_ref = (
        (np.conj(bandpassed[..., :-1, :, :]) * bandpassed[..., 1:, :, :]).sum(axis=-3).imag
    )
    # All-pairs sum (the previous, incorrect statistic) for contrast.
    from itertools import combinations

    pair_index = np.array(list(combinations(range(bandpassed.shape[-3]), 2)))
    all_pairs_ref = (
        (
            np.conj(bandpassed[..., pair_index[:, 0], :, :])
            * bandpassed[..., pair_index[:, 1], :, :]
        )
        .sum(axis=-3)
        .imag
    )

    psi = conn.phase_slope_index()
    np.testing.assert_allclose(psi, adjacent_ref, atol=1e-12)
    # The two references genuinely differ, so this discriminates the fix.
    assert not np.allclose(adjacent_ref, all_pairs_ref)
    # PSI is antisymmetric in the signal pair.
    np.testing.assert_allclose(psi[..., 0, 1], -psi[..., 1, 0], atol=1e-12)


def _correlated_fixture():
    """Ordinary near-singular LFP-like fixture (highly correlated channels)."""
    from spectral_connectivity.transforms import Multitaper

    rng = np.random.default_rng(42)
    n_time, n_trials, n_signals, sf = 100, 5, 3, 500
    t = np.arange(n_time) / sf
    base = np.sin(2 * np.pi * 10 * t)
    sig = np.zeros((n_time, n_trials, n_signals))
    for k in range(n_trials):
        sig[:, k, 0] = base + 0.1 * rng.standard_normal(n_time)
        sig[:, k, 1] = np.sin(2 * np.pi * 10 * t + np.pi / 4) + 0.1 * rng.standard_normal(
            n_time
        )
        sig[:, k, 2] = 0.1 * base + 0.9 * rng.standard_normal(n_time)
    return Multitaper(sig, sampling_frequency=sf, time_halfbandwidth_product=2, n_tapers=3)


@pytest.mark.parametrize(
    "measure",
    [
        "directed_transfer_function",
        "partial_directed_coherence",
        "pairwise_spectral_granger_prediction",
    ],
)
def test_directed_measures_finite_on_ordinary_correlated_data(measure):
    """Directed measures must return finite values for realistic correlated data.

    Regression: the Wilson relative-tolerance change with the old
    max_iterations=60 returned an all-NaN minimum-phase factor for near-singular
    cross-spectral matrices (highly correlated channels), which the range tests
    accepted vacuously. This is a non-vacuous finiteness check.
    """
    conn = Connectivity.from_transform(_correlated_fixture())
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no non-convergence warning
        warnings.filterwarnings("ignore", category=DirectedOrientationWarning)
        result = getattr(conn, measure)()
    assert np.isfinite(result).mean() > 0.5


def test_minimum_phase_max_iterations_is_configurable():
    """Users can raise max_iterations to recover from Wilson non-convergence."""
    m = _correlated_fixture()
    conn_low = Connectivity.from_transform(m, minimum_phase_max_iterations=1)
    with pytest.warns(UserWarning, match="did not converge"):
        dtf_low = conn_low.directed_transfer_function()
    assert np.isnan(dtf_low).all()

    conn_high = Connectivity.from_transform(m, minimum_phase_max_iterations=500)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=DirectedOrientationWarning)
        dtf_high = conn_high.directed_transfer_function()
    assert np.isfinite(dtf_high).mean() > 0.5


@pytest.mark.parametrize(
    "measure",
    ["directed_transfer_function", "pairwise_spectral_granger_prediction"],
)
def test_directed_measures_are_scale_invariant(measure):
    """Rescaling the signal must not change these scale-invariant measures.

    Regression: the Tikhonov diagonal loading used lambda proportional to
    mean(|H|**2) (amplitude-squared units) added to H (amplitude units), so the
    regularization strength was not scale-covariant. Rescaling the signal by a
    large factor then changed the transfer-function inverse and shifted DTF /
    spectral Granger by orders of magnitude. lambda now scales with the RMS
    magnitude, restoring invariance.
    """
    from spectral_connectivity.simulate import simulate_MVAR
    from spectral_connectivity.transforms import Multitaper

    coeffs = np.array([[[0.5, 0.3], [0.0, 0.4]], [[-0.2, 0.0], [0.1, -0.3]]])
    ts = simulate_MVAR(
        coeffs,
        noise_covariance=np.eye(2),
        n_time_samples=600,
        n_trials=8,
        random_state=np.random.default_rng(0),
    )

    def compute(scale):
        m = Multitaper(
            ts * scale,
            sampling_frequency=1.0,
            time_halfbandwidth_product=3,
            start_time=0,
        )
        return getattr(Connectivity.from_transform(m), measure)()

    base = compute(1.0)
    scaled = compute(1e12)
    finite = np.isfinite(base) & np.isfinite(scaled)
    assert finite.any()
    np.testing.assert_allclose(scaled[finite], base[finite], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("measure", PHASE_LAG_MEASURES)
@pytest.mark.parametrize("scale", [1e-9, 1e9])
def test_phase_lag_family_is_scale_invariant(measure, scale):
    """The phase-lag measures are ratios of imaginary cross-spectrum moments,
    so rescaling the signal (e.g. volts vs microvolts) must not change them.

    Regression: weighted_phase_lag_index guarded its denominator with an
    absolute ``finfo(float).eps`` threshold on a quantity in signal**2 units,
    so inputs of order 1e-9 saw every weight replaced by 1 and wPLI collapsed
    toward 0.
    """
    rng = np.random.default_rng(16)
    shape = (1, 3, 4, 8, 3)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    mixing = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    coefficients = coefficients @ mixing.T  # correlated, phase-lagged channels
    reference = getattr(Connectivity(coefficients), measure)()
    scaled = getattr(Connectivity(coefficients * scale), measure)()
    np.testing.assert_allclose(scaled, reference, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "signs",
    [[0, 1, 1], [0, 0, 1, -1], [1, 1, 1, -1], [0, 1, -1, 1, 1]],
    ids=["one_zero", "two_zeros_balanced", "no_zero", "zero_among_five"],
)
def test_debiased_squared_phase_lag_index_averages_products_of_distinct_observations(signs):
    """The unbiased estimator of ``E[sign(Im S_xy)]**2`` is the mean of
    ``s_k s_l`` over ordered pairs of distinct observations,
    ``(n**2 m**2 - sum_k s_k**2) / (n (n - 1))`` with ``m`` the mean sign.
    Vinck's ``(n m**2 - 1) / (n - 1)`` is that form only when every sign is
    +/-1; an observation whose imaginary cross-spectrum is exactly 0 has sign 0
    and squared sign 0. Signs [0, +1, +1] gave 1/6 instead of 1/3."""
    signs = np.asarray(signs)
    n_observations = signs.size
    # Im(X_0 conj(X_1)) = -Im(X_1) for X_0 = 1, so X_1 = 1, -1j, 1j give 0, +1, -1.
    second = np.select([signs == 0, signs > 0], [1.0 + 0j, -1j], 1j)
    coefficients = np.zeros((1, 1, n_observations, 4, 2), dtype=complex)
    coefficients[..., 0] = 1.0
    coefficients[..., 1] = second[None, None, :, None]
    distinct = ~np.eye(n_observations, dtype=bool)
    expected = np.outer(signs, signs)[distinct].mean()

    result = Connectivity(coefficients).debiased_squared_phase_lag_index()

    np.testing.assert_allclose(result[0, :, 0, 1], expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(result[0, :, 1, 0], expected, rtol=0, atol=1e-15)


def test_debiased_squared_phase_lag_index_is_unbiased_with_in_phase_observations():
    """With in-phase observations (``Im S_xy`` exactly 0) mixed in, the mean
    sign is ``(1 - p0) q`` and the estimator stays unbiased for its square.
    Treating every squared sign as 1 subtracts ``p0 / (n - 1)`` too much."""
    rng = np.random.default_rng(20261121)
    mean_lead, concentration, n_observations, n_replicates = 0.6, 1.5, 5, 100_000
    in_phase_probability = 0.3
    coefficients = _von_mises_lead_coefficients(
        rng, mean_lead, concentration, n_replicates, n_observations
    )
    in_phase = rng.random(coefficients.shape[:3]) < in_phase_probability
    coefficients[..., 1] = np.where(
        in_phase[..., np.newaxis], 0.5 * coefficients[..., 0], coefficients[..., 1]
    )
    probability_leading = _von_mises_expectation(
        lambda angle: np.sin(angle) > 0, mean_lead, concentration
    )
    expected = ((1 - in_phase_probability) * (2 * probability_leading - 1)) ** 2
    shortcut_bias = in_phase_probability / (n_observations - 1)

    debiased = Connectivity(coefficients).debiased_squared_phase_lag_index()[:, 0, 0, 1]

    mean_debiased, limit = replicate_mean_and_limit(debiased)
    assert abs(mean_debiased - expected) < limit
    assert shortcut_bias > 10 * limit


def test_debiased_squared_phase_lag_index_is_zero_for_exactly_zero_imaginary_part():
    """Vinck's closed form ``(n * PLI**2 - 1) / (n - 1)`` assumes every sign is
    +/-1. When Im S_xy is exactly 0 for every observation (in-phase real
    signals, and the diagonal) the sign is 0, and the estimate must be 0 rather
    than the spurious lower bound ``-1 / (n - 1)``."""
    rng = np.random.default_rng(17)
    shape = (1, 3, 4, 8, 3)
    real_coefficients = rng.standard_normal(shape).astype(complex)
    connectivity = Connectivity(real_coefficients, is_one_sided=False)
    np.testing.assert_array_equal(connectivity.debiased_squared_phase_lag_index(), 0.0)


@pytest.mark.parametrize("scale", [1e-9, 1.0, 3.0, -0.7, 1e9])
def test_phase_lag_family_is_zero_for_in_phase_signals(scale):
    """A channel paired with a scaled copy of itself (zero-lag coupling, e.g.
    volume conduction) has no phase lag. Its per-observation imaginary
    cross-spectrum is rounding noise, not exactly 0, so an exact-zero guard
    reports wPLI as a ratio of rounding errors (|wPLI| up to 0.6), and the sign
    of that noise gives PLI and dPLI a false lead/lag direction.

    Regression: the zero-lag test compared E[|Im S_xy|] with exactly 0 instead
    of with the signals' own power, and PLI and dPLI had no zero-lag test.
    """
    from spectral_connectivity import Multitaper

    source = np.random.default_rng(18).standard_normal((1000, 20))
    time_series = np.stack([source, scale * source], axis=-1)
    connectivity = Connectivity.from_transform(
        Multitaper(time_series, sampling_frequency=500, time_halfbandwidth_product=3)
    )
    np.testing.assert_array_equal(connectivity.phase_lag_index()[..., 0, 1], 0.0)
    np.testing.assert_array_equal(connectivity.directed_phase_lag_index()[..., 0, 1], 0.5)
    np.testing.assert_array_equal(connectivity.weighted_phase_lag_index()[..., 0, 1], 0.0)
    np.testing.assert_array_equal(
        connectivity.debiased_squared_phase_lag_index()[..., 0, 1], 0.0
    )
    np.testing.assert_array_equal(
        connectivity.debiased_squared_weighted_phase_lag_index()[..., 0, 1], 0.0
    )


@pytest.fixture(scope="module")
def weakly_coupled_connectivity():
    """Two weakly coupled signals, 10 trials: most bins have a small magnitude,
    where an unclamped Fisher interval's lower bound falls below 0."""
    from spectral_connectivity import Multitaper

    rng = np.random.default_rng(19)
    source = rng.standard_normal((1000, 10))
    time_series = np.stack([source, 0.3 * source + rng.standard_normal((1000, 10))], -1)
    return Connectivity.from_transform(
        Multitaper(time_series, sampling_frequency=500, time_halfbandwidth_product=1)
    )


@pytest.mark.parametrize("method", ["phase_locking_value", "imaginary_coherence"])
def test_jackknife_of_a_nonnegative_magnitude_stays_in_its_range(
    weakly_coupled_connectivity, method
):
    """PLV and imaginary coherence are magnitudes in [0, 1]. Their Fisher
    interval is formed on atanh, whose back-transform tanh reaches below 0, so
    it must be clamped like fisher_squared's.

    Regression: 94% of imaginary-coherence lower bounds and 31% of its
    bias-corrected estimates were negative (down to -0.7) on this data.
    """
    result = weakly_coupled_connectivity.jackknife(method, leave_out="observation")
    lower, upper = result.confidence_interval
    assert result.transformation == "fisher"
    assert np.nanmin(lower) >= 0.0
    assert np.nanmin(result.bias_corrected) >= 0.0
    assert np.nanmax(upper) <= 1.0


@pytest.mark.parametrize(
    ("method", "transformation"),
    [("imaginary_coherency", "fisher"), ("weighted_phase_lag_index", "auto")],
)
def test_jackknife_fisher_stays_signed_for_a_signed_measure(
    weakly_coupled_connectivity, method, transformation
):
    """A Fisher interval on a signed measure in [-1, 1] must keep its negative
    bounds (only the non-negative magnitudes are clamped at 0), so swapping the
    two signals negates it and swaps its ends."""
    result = weakly_coupled_connectivity.jackknife(
        method, leave_out="observation", transformation=transformation
    )
    assert result.transformation == "fisher"
    lower, upper = result.confidence_interval
    assert np.nanmin(lower[..., 0, 1]) < 0.0
    assert np.nanmin(lower) >= -1.0
    assert np.nanmax(upper) <= 1.0
    np.testing.assert_allclose(lower[..., 0, 1], -upper[..., 1, 0], rtol=1e-12)
    np.testing.assert_allclose(
        result.bias_corrected[..., 0, 1], -result.bias_corrected[..., 1, 0], rtol=1e-12
    )


def test_jackknife_weighted_phase_lag_index_covers_on_its_default_scale():
    """The default (Fisher) interval of a strong weighted phase lag index covers
    it at the nominal rate, and one formed on the untransformed scale does not.

    For complex-Gaussian signals of unit power and coherency ``c``, the
    imaginary cross-spectrum of one observation is a difference of two
    independent exponential variables with means ``a, b = (sqrt(1 - Re(c)**2)
    +/- Im(c)) / 2``. Its mean is ``a - b`` and the mean of its magnitude
    ``(a**2 + b**2) / (a + b)``, which give the true index.

    4000 datasets (on the time axis) of 10 trials x 5 tapers at 5 independent
    frequencies: a limit of 0.8 points. The jackknife's coverage is approximate,
    hence the allowance of 1 point (measured 95.5% here in another simulation,
    against 90.1% untransformed).
    """
    rng = np.random.default_rng(514)
    shape = (4000, 10, 5, 5)
    coherency = 0.6 * np.exp(1.2j)

    def complex_gaussian():
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)

    first = complex_gaussian()
    second = (
        np.conj(coherency) * first + np.sqrt(1 - np.abs(coherency) ** 2) * complex_gaussian()
    )
    spread = np.sqrt(1 - coherency.real**2)
    larger, smaller = (spread + coherency.imag) / 2, (spread - coherency.imag) / 2
    truth = (larger**2 - smaller**2) / (larger**2 + smaller**2)
    connectivity = Connectivity(
        np.stack([first, second], axis=-1),
        frequencies=np.arange(1.0, 6.0),
        is_one_sided=True,
    )

    def coverage(**kwargs):
        result = connectivity.jackknife(
            "weighted_phase_lag_index", leave_out="trial", **kwargs
        )
        lower, upper = (bound[..., 0, 1] for bound in result.confidence_interval)
        return replicate_mean_and_limit(
            ((lower <= truth) & (truth <= upper)).astype(float).ravel()
        )

    allowance = 0.01
    covered, limit = coverage()
    assert abs(covered - 0.95) <= limit + allowance, covered
    untransformed, limit = coverage(transformation="identity")
    assert 0.95 - untransformed > 3 * limit + allowance, untransformed


def test_jackknife_warns_of_a_saturated_weighted_phase_lag_index():
    """When every observation has the same sign of the imaginary cross-spectrum,
    the index is +/-1 with or without any one of them, so the interval is a
    point: a sign of few observations, which the Fisher warning reports."""
    rng = np.random.default_rng(515)
    signal = rng.standard_normal((1, 4, 1, 3)) + 1j * rng.standard_normal((1, 4, 1, 3))
    connectivity = Connectivity(
        np.stack([signal, signal * np.exp(-0.5j)], axis=-1),
        frequencies=np.arange(1.0, 4.0),
        is_one_sided=True,
    )
    # Two entries, (0, 1) and (1, 0), at each of 3 frequencies; not the diagonal.
    with pytest.warns(UserWarning, match=r"Fisher jackknife: 6 value\(s\) are saturated"):
        result = connectivity.jackknife("weighted_phase_lag_index", leave_out="trial")
    np.testing.assert_allclose(result.estimate[..., 0, 1], 1.0, rtol=1e-12)
    np.testing.assert_allclose(result.confidence_interval[0][..., 0, 1], 1.0, rtol=1e-12)


def test_global_coherence_sparse_branch_orders_strongest_first():
    """global_coherence must order components strongest-first regardless of the
    order svds returns (which SciPy does not guarantee)."""
    from spectral_connectivity import _multivariate

    real_svds = _multivariate.svds

    def ascending_svds(matrix, k, **kwargs):
        u, s, vh = real_svds(matrix, k, **kwargs)
        order = np.argsort(s)  # force ascending
        return u[:, order], s[order], vh[order]

    def descending_svds(matrix, k, **kwargs):
        u, s, vh = real_svds(matrix, k, **kwargs)
        order = np.argsort(s)[::-1]  # force descending
        return u[:, order], s[order], vh[order]

    rng = np.random.default_rng(0)
    fc = rng.standard_normal((1, 8, 1, 4, 6)) + 1j * rng.standard_normal((1, 8, 1, 4, 6))
    # Force the per-bin svds fallback (the moderate-n_signals default is the
    # batched eigendecomposition, which never calls svds) so the mock takes
    # effect and this exercises the svds ordering logic it is written for.
    with patch.object(_multivariate, "GLOBAL_COHERENCE_MAX_DENSE_COMPONENTS", 1):
        with patch.object(_multivariate, "svds", ascending_svds):
            gc_asc, _ = Connectivity(fourier_coefficients=fc).global_coherence(max_rank=3)
        with patch.object(_multivariate, "svds", descending_svds):
            gc_desc, _ = Connectivity(fourier_coefficients=fc).global_coherence(max_rank=3)
    # Same result regardless of the order svds returned, and strongest-first.
    np.testing.assert_allclose(gc_asc, gc_desc)
    assert np.all(gc_asc[..., 0] >= gc_asc[..., 1] - 1e-9)
    assert np.all(gc_asc[..., 1] >= gc_asc[..., 2] - 1e-9)


def test_global_coherence_batched_matches_per_bin_fallback():
    """The batched path matches the per-bin svds/svd path, thin and wide.

    global_coherence batches over bins with an ``eigh`` of the cross-spectral
    matrix (``n_estimates >= n_signals``) or the economy SVD of the thin matrix
    (``n_estimates < n_signals``), falling back to a per-bin loop for large
    square matrices. All must agree on the coherence fractions (the vectors need
    not agree: they are defined only up to a per-component phase, or an arbitrary
    unitary rotation within a degenerate subspace), including NaN placement for
    zero-power bins.
    """
    from spectral_connectivity import _multivariate

    rng = np.random.default_rng(4)
    # wide: n_estimates (30) >= n_signals (8) -> eigh path
    # thin: n_estimates (2) <  n_signals (8) -> economy SVD path
    for shape in [(2, 10, 3, 20, 8), (2, 1, 2, 20, 8)]:
        fc = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
            np.complex128
        )
        fc = fc.copy()
        fc[0, :, :, 5, :] = 0.0  # a zero-power bin -> NaN on both paths
        max_available = min(shape[4], shape[1] * shape[2])

        for max_rank in (1, min(3, max_available)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gc_batched, _ = Connectivity(fc).global_coherence(max_rank=max_rank)
                # Force the per-bin fallback by lowering the batching threshold.
                with patch.object(_multivariate, "GLOBAL_COHERENCE_MAX_DENSE_COMPONENTS", 0):
                    gc_loop, _ = Connectivity(fc).global_coherence(max_rank=max_rank)
            np.testing.assert_array_equal(np.isnan(gc_batched), np.isnan(gc_loop))
            np.testing.assert_allclose(
                gc_batched, gc_loop, rtol=1e-9, atol=1e-11, equal_nan=True
            )
            assert np.all(gc_batched[~np.isnan(gc_batched)] >= 0)
            assert np.all(gc_batched[~np.isnan(gc_batched)] <= 1)


def test_global_coherence_batched_matches_per_bin_ill_conditioned():
    """Batched eigh and per-bin SVD agree even for near-duplicate channels.

    The batched path diagonalizes ``A @ Aᴴ`` with ``eigh``, which squares the
    condition number relative to the per-bin ``svd(A)``. For a nearly
    rank-deficient cross-spectral matrix (near-duplicate channels) the weakest
    components can lose relative precision, but the coherence fractions must
    still agree to a tight absolute tolerance, and the dominant component -- the
    usual use of this measure -- must agree closely. This guards the documented
    eigh/SVD tradeoff against a regression that widens the gap; the existing
    equivalence test uses only well-conditioned Gaussian data.
    """
    from spectral_connectivity import _multivariate

    rng = np.random.default_rng(20240827)
    n_time, n_trials, n_tapers, n_fft, n_signals = 2, 30, 2, 10, 4
    # Near-duplicate channels: a shared complex component broadcast across all
    # signals plus a tiny (1e-6) per-channel perturbation. The resulting per-bin
    # cross-spectral matrix is nearly rank-one (condition number ~1e6+), the
    # regime where eigh(A @ Aᴴ) and svd(A) diverge most.
    shared = rng.standard_normal(
        (n_time, n_trials, n_tapers, n_fft, 1)
    ) + 1j * rng.standard_normal((n_time, n_trials, n_tapers, n_fft, 1))
    perturbation = 1e-6 * (
        rng.standard_normal((n_time, n_trials, n_tapers, n_fft, n_signals))
        + 1j * rng.standard_normal((n_time, n_trials, n_tapers, n_fft, n_signals))
    )
    fc = (shared + perturbation).astype(np.complex128)

    for max_rank in (1, n_signals):
        gc_batched, _ = Connectivity(fc).global_coherence(max_rank=max_rank)
        # Force the per-bin svd/svds fallback (the well-conditioned reference).
        with patch.object(_multivariate, "GLOBAL_COHERENCE_MAX_DENSE_COMPONENTS", 0):
            gc_loop, _ = Connectivity(fc).global_coherence(max_rank=max_rank)

        np.testing.assert_array_equal(np.isnan(gc_batched), np.isnan(gc_loop))
        # Weak components may differ in relative terms but are ~machine-epsilon
        # in absolute terms, so compare all components on an absolute tolerance.
        np.testing.assert_allclose(gc_batched, gc_loop, atol=1e-8, equal_nan=True)
        # The dominant component holds essentially all the coherent power for
        # near-duplicate channels and must agree closely in relative terms.
        np.testing.assert_allclose(gc_batched[..., 0], gc_loop[..., 0], rtol=1e-6)
        assert np.all(gc_batched[..., 0] > 0.99)


def test_global_coherence_batched_chunking_matches_single_chunk():
    """The multi-chunk path matches processing all bins in one chunk.

    The default element cap keeps every test's bins in a single chunk, so the
    partial-last-chunk reshape/strided-write logic is otherwise unexercised.
    Force a tiny budget so bins are processed in several chunks (with a zero-power
    bin near a boundary) and require an identical result.
    """
    rng = np.random.default_rng(7)
    shape = (2, 10, 3, 20, 6)
    fc = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)
    fc = fc.copy()
    fc[0, :, :, 7, :] = 0.0  # zero-power bin (-> NaN), placed to straddle chunks

    with pytest.warns(UserWarning, match="zero total power"):
        gc_single, vec_single = Connectivity(fc).global_coherence(max_rank=2)
    # Budget chosen so `chunk` is only a few bins, forcing multiple iterations and
    # a partial final chunk (20 frequency bins do not divide evenly).
    with pytest.warns(UserWarning, match="zero total power"):
        gc_multi, vec_multi = Connectivity(fc).global_coherence(
            max_rank=2, max_workspace_elements=6 * 6 * 3
        )

    np.testing.assert_array_equal(np.isnan(gc_single), np.isnan(gc_multi))
    np.testing.assert_allclose(gc_single, gc_multi, equal_nan=True)
    np.testing.assert_allclose(vec_single, vec_multi, equal_nan=True)


def test_global_coherence_workspace_budget_is_configurable_and_result_invariant():
    """max_workspace_elements bounds peak memory without changing the result.

    Chunking is a memory-only concern: a tiny budget (many small chunks) and a
    huge budget (a single chunk) must yield the same fractions and vectors, and a
    non-positive budget must be rejected.
    """
    rng = np.random.default_rng(31)
    shape = (2, 10, 3, 20, 6)
    fc = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)
    c = Connectivity(fc)

    gc_default, vec_default = c.global_coherence(max_rank=2)
    gc_tiny, vec_tiny = c.global_coherence(max_rank=2, max_workspace_elements=5_000)
    gc_huge, vec_huge = c.global_coherence(max_rank=2, max_workspace_elements=10**9)

    np.testing.assert_array_equal(gc_default, gc_tiny)
    np.testing.assert_array_equal(gc_default, gc_huge)
    np.testing.assert_array_equal(vec_default, vec_tiny)
    np.testing.assert_array_equal(vec_default, vec_huge)

    # Must be a genuine positive integer: reject non-positive, fractional,
    # non-finite, and boolean budgets (a float would corrupt the chunk size and
    # crash later inside range(); bool is an int subclass).
    for bad in [0, -1, 2.5, np.nan, np.inf, True]:
        with pytest.raises(ValueError, match="max_workspace_elements must be a positive"):
            c.global_coherence(max_workspace_elements=bad)


def test_global_coherence_vectors_are_orthonormal_eigenvectors():
    """The returned vectors are unit-norm eigenvectors, even ill-conditioned.

    The coherence vectors are a documented output but are only checked for shape
    elsewhere. Verify (including near-duplicate, ill-conditioned channels) that
    the returned vectors are orthonormal and that every component is an
    eigenvector of the per-bin cross-spectral matrix with the eigenvalue implied
    by its global coherence.
    """
    rng = np.random.default_rng(8)
    n_time, n_trials, n_tapers, n_fft, n_signals = 1, 12, 2, 8, 4
    base = rng.standard_normal((n_time, n_trials, n_tapers, n_fft)) + 1j * rng.standard_normal(
        (n_time, n_trials, n_tapers, n_fft)
    )
    fc = np.zeros((n_time, n_trials, n_tapers, n_fft, n_signals), dtype=complex)
    fc[..., 0] = base
    fc[..., 1] = base * (1 + 1e-10)  # near-duplicate -> ill-conditioned
    fc[..., 2] = 0.5 * base + 0.01 * (
        rng.standard_normal(base.shape) + 1j * rng.standard_normal(base.shape)
    )
    fc[..., 3] = rng.standard_normal(base.shape) + 1j * rng.standard_normal(base.shape)

    global_coherence, vectors = Connectivity(fc).global_coherence(max_rank=2)

    # Per bin the vectors are orthonormal: V^H V = I.
    gram = np.conj(vectors).swapaxes(-1, -2) @ vectors
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(2), gram.shape), atol=1e-8)

    # Every component is an eigenvector of the per-bin cross-spectral matrix
    # A A^H with eigenvalue global_coherence * ||A||_F**2 (the fraction of total
    # power), computed here directly from the coefficients.
    n_frequencies = n_fft // 2 + 1  # the non-negative bins
    observations = (
        fc[..., :n_frequencies, :]
        .transpose(0, 3, 4, 1, 2)
        .reshape(n_time, n_frequencies, n_signals, n_trials * n_tapers)
    )
    cross_spectral = observations @ np.conj(observations).swapaxes(-1, -2)
    total_power = np.sum(np.abs(observations) ** 2, axis=(-2, -1))
    eigenvalues = global_coherence * total_power[..., np.newaxis]
    residual = cross_spectral @ vectors - vectors * eigenvalues[..., np.newaxis, :]
    np.testing.assert_allclose(
        np.linalg.norm(residual, axis=-2) / total_power[..., np.newaxis], 0.0, atol=1e-8
    )


def test_phase_slope_index_raises_with_fewer_than_two_bins():
    """Fewer than 2 frequency bins in the band must raise, not return a false 0."""
    from spectral_connectivity.transforms import Multitaper

    rng = np.random.default_rng(0)
    conn = Connectivity.from_transform(
        Multitaper(
            rng.standard_normal((256, 6, 2)),
            sampling_frequency=200,
            time_halfbandwidth_product=3,
        )
    )
    # A huge frequency_resolution subsamples the band to a single bin.
    with pytest.raises(ValueError, match="at least 2 frequency bins"):
        conn.phase_slope_index(frequency_resolution=1e6)


@pytest.mark.parametrize("bad_resolution", [0.0, -1.0, np.nan, np.inf])
def test_frequency_resolution_must_be_finite_positive(bad_resolution):
    """delay/phase_slope_index reject an invalid frequency_resolution."""
    from spectral_connectivity.transforms import Multitaper

    conn = Connectivity.from_transform(
        Multitaper(
            np.random.default_rng(0).standard_normal((256, 6, 2)),
            sampling_frequency=200,
            time_halfbandwidth_product=3,
        )
    )
    with pytest.raises(ValueError, match="frequency_resolution must be a finite"):
        conn.phase_slope_index(frequency_resolution=bad_resolution)


@pytest.mark.parametrize("measure", ["delay", "group_delay", "phase_slope_index"])
def test_single_frequency_bin_raises_clear_error(measure):
    """One frequency bin must raise a clear ValueError, not a raw IndexError."""
    # n_fft_samples = 1 -> a single non-negative frequency bin.
    fc = np.ones((2, 3, 2, 1, 2), dtype=complex)
    conn = Connectivity(fourier_coefficients=fc)
    assert conn.frequencies.size == 1
    with pytest.raises(ValueError, match="at least 2 frequency bins"):
        getattr(conn, measure)()


@pytest.mark.parametrize(
    "measure",
    [
        "phase_locking_value",
        "pairwise_phase_consistency",
        "corrected_imaginary_phase_locking_value",
    ],
)
def test_phase_locking_zero_power_is_nan_without_runtime_warning(measure):
    """A dead (zero) channel yields NaN with a UserWarning, not a RuntimeWarning."""
    fc = np.ones((1, 5, 2, 4, 2), dtype=complex)
    fc[..., 1] = 0.0  # dead second channel
    conn = Connectivity(fourier_coefficients=fc)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no leaked divide warning
        with pytest.warns(UserWarning, match="zero magnitude"):
            result = getattr(conn, measure)()
    # Every pair involving the dead channel is undefined, never a finite value.
    assert np.isnan(result[..., 1, :]).all()
    assert np.isnan(result[..., :, 1]).all()
    assert np.isfinite(result[..., 0, 0]).all()


def _leave_one_out_standard_error(statistic, observations):
    """Jackknife standard error of ``statistic`` over the observation axis.

    Recomputes ``statistic`` on ``observations`` with each observation (axis 0)
    deleted in turn and returns ``sqrt((n - 1) / n * sum((theta_k -
    mean(theta)) ** 2))`` (Efron & Stein 1981).
    """
    n_observations = observations.shape[0]
    replicates = np.stack(
        [statistic(np.delete(observations, k, axis=0)) for k in range(n_observations)]
    )
    return np.sqrt(
        (n_observations - 1)
        / n_observations
        * np.sum((replicates - replicates.mean(axis=0)) ** 2, axis=0)
    )


def _magnitude_squared_coherence(observations):
    """|S_01|**2 / (S_00 S_11) from observations of shape (n_obs, n_fft, 2),
    restricted to the non-negative frequencies."""
    n_nonnegative = observations.shape[1] // 2 + 1
    cross = np.mean(observations[..., 0] * np.conj(observations[..., 1]), axis=0)
    power = np.mean(np.abs(observations) ** 2, axis=0)
    return (np.abs(cross) ** 2 / (power[:, 0] * power[:, 1]))[:n_nonnegative]


def _fisher_squared_coherence(observations):
    return np.arctanh(np.sqrt(_magnitude_squared_coherence(observations)))


def _trial_taper_observations(coefficients):
    """(1, n_trials, n_tapers, n_fft, n_signals) -> (n_trials * n_tapers, n_fft,
    n_signals): each trial-taper eigencoefficient is one observation."""
    return coefficients[0].reshape(-1, *coefficients.shape[-2:])


def test_connectivity_jackknife_recomputes_leave_one_out_measure():
    """The standard error equals a hand-rolled leave-one-trial-taper-out
    jackknife of magnitude-squared coherence on the atanh(sqrt(.)) scale,
    mapped back with the delta method."""
    rng = np.random.default_rng(510)
    coefficients = rng.standard_normal((1, 4, 3, 16, 2)) + 1j * rng.standard_normal(
        (1, 4, 3, 16, 2)
    )
    connectivity = Connectivity(coefficients)

    result = connectivity.jackknife("magnitude_squared_coherence", leave_out="observation")

    assert result.n_replicates == 12
    # magnitude_squared_coherence is magnitude-*squared* coherence, so auto resolves to
    # the atanh(sqrt(.)) variance-stabilizing transform, not plain atanh.
    assert result.transformation == "fisher_squared"
    assert result.estimate.shape == (1, 9, 2, 2)
    assert result.standard_error.shape == result.estimate.shape

    observations = _trial_taper_observations(coefficients)
    coherence = _magnitude_squared_coherence(observations)
    transformed = np.arctanh(np.sqrt(coherence))
    transformed_standard_error = _leave_one_out_standard_error(
        _fisher_squared_coherence, observations
    )
    standard_error = 2 * np.sqrt(coherence) * (1 - coherence) * transformed_standard_error
    # Student t on n_replicates - 1 degrees of freedom, not the normal quantile.
    critical_value = scipy.stats.t.ppf(0.975, df=result.n_replicates - 1)

    np.testing.assert_allclose(result.estimate[0, :, 0, 1], coherence, rtol=1e-10)
    assert np.all(result.standard_error[0, :, 0, 1] > 0)
    np.testing.assert_allclose(result.standard_error[0, :, 0, 1], standard_error, rtol=1e-8)
    np.testing.assert_allclose(result.standard_error[0, :, 1, 0], standard_error, rtol=1e-8)
    np.testing.assert_allclose(
        result.confidence_interval[0][0, :, 0, 1],
        np.clip(np.tanh(transformed - critical_value * transformed_standard_error), 0, 1) ** 2,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        result.confidence_interval[1][0, :, 0, 1],
        np.tanh(transformed + critical_value * transformed_standard_error) ** 2,
        rtol=1e-8,
    )


def test_jackknife_leave_out_trial_recomputes_without_each_whole_trial():
    """leave_out='trial' matches a hand-rolled jackknife that deletes all of one
    trial's tapers at a time, on n_trials - 1 degrees of freedom."""
    rng = np.random.default_rng(511)
    shape = (1, 5, 3, 16, 2)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    result = Connectivity(coefficients).jackknife(
        "magnitude_squared_coherence", leave_out="trial"
    )

    def by_trial(trials):  # (n_trials, n_tapers, n_fft, 2): pool the trials' tapers
        return _fisher_squared_coherence(trials.reshape(-1, *trials.shape[2:]))

    coherence = _magnitude_squared_coherence(_trial_taper_observations(coefficients))
    transformed_standard_error = _leave_one_out_standard_error(by_trial, coefficients[0])
    standard_error = 2 * np.sqrt(coherence) * (1 - coherence) * transformed_standard_error
    critical_value = scipy.stats.t.ppf(0.975, df=4)

    assert result.n_replicates == 5
    np.testing.assert_allclose(result.estimate[0, :, 0, 1], coherence, rtol=1e-10)
    np.testing.assert_allclose(result.standard_error[0, :, 0, 1], standard_error, rtol=1e-8)
    np.testing.assert_allclose(
        result.confidence_interval[1][0, :, 0, 1],
        np.tanh(np.arctanh(np.sqrt(coherence)) + critical_value * transformed_standard_error)
        ** 2,
        rtol=1e-8,
    )


def test_jackknife_leave_out_trial_drops_the_trial_from_weights_and_every_window():
    """With observation weights and several time windows, each replicate drops
    the same trial from the coefficients and the weights, in every window."""
    rng = np.random.default_rng(516)
    shape = (3, 4, 2, 8, 2)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weights = rng.uniform(0.2, 1.0, (*shape[:-1], 1))

    result = Connectivity(coefficients, observation_weights=weights).jackknife(
        "magnitude_squared_coherence", leave_out="trial"
    )

    replicates = []
    for omitted in range(shape[1]):
        keep = np.arange(shape[1]) != omitted
        replicates.append(
            Connectivity(
                coefficients[:, keep], observation_weights=weights[:, keep]
            ).magnitude_squared_coherence()
        )
    full = Connectivity(
        coefficients, observation_weights=weights
    ).magnitude_squared_coherence()
    expected = jackknife_confidence_interval(
        full, np.stack(replicates), transformation="fisher_squared"
    )
    assert result.estimate.shape == (3, 5, 2, 2)
    np.testing.assert_allclose(result.standard_error, expected.standard_error, rtol=1e-10)


def test_jackknife_leave_out_trial_covers_when_coupling_varies_across_trials():
    """When each trial has its own coherency, leaving out one taper at a time
    treats a trial's tapers as independent draws and under-covers; leaving out
    whole trials does not.

    1000 datasets (on the time axis) of 10 trials x 7 tapers, each trial's
    coherency drawn from U(0, 0.9), so the pooled magnitude-squared coherence
    is 0.45**2. The jackknife's coverage is approximate, not exact, so the
    allowance around 95% is 0.02: the sampling SE of 1000 datasets x 3
    frequencies is 0.4-0.7% (the frequencies share each trial's coherency),
    and the jackknife's own bias here is about -0.4 points (measured 94.4-94.8%
    over four seeds). Leaving out observations measured 81.6-83.3%, about six
    allowances below 95%; the guard sits at three.
    """
    rng = np.random.default_rng(513)
    n_datasets, n_trials, n_tapers, n_fft = 1000, 10, 7, 4
    shape = (n_datasets, n_trials, n_tapers, n_fft)
    rho = rng.uniform(0, 0.9, (n_datasets, n_trials, 1, 1))

    def complex_gaussian():
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)

    first, independent = complex_gaussian(), complex_gaussian()
    second = rho * first + np.sqrt(1 - rho**2) * independent
    connectivity = Connectivity(np.stack([first, second], axis=-1))

    def coverage(leave_out):
        result = connectivity.jackknife("magnitude_squared_coherence", leave_out=leave_out)
        lower, upper = (bound[..., 0, 1] for bound in result.confidence_interval)
        return np.mean((lower <= 0.45**2) & (upper >= 0.45**2))

    assert abs(coverage("trial") - 0.95) < 0.02
    assert coverage("observation") < 0.95 - 3 * 0.02


@pytest.mark.parametrize(
    ("kwargs", "leave_out", "match"),
    [
        ({}, "trials", "leave_out must be 'observation' or 'trial'; got 'trials'"),
        ({}, ["trial"], "leave_out must be 'observation' or 'trial'; got ['trial']"),
        ({"expectation_type": "tapers"}, "trial", "expectation_type='tapers' does not"),
    ],
)
def test_jackknife_rejects_an_invalid_leave_out(kwargs, leave_out, match):
    rng = np.random.default_rng(514)
    shape = (1, 4, 3, 8, 2)
    connectivity = Connectivity(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape), **kwargs
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        connectivity.jackknife("magnitude_squared_coherence", leave_out=leave_out)


@pytest.mark.parametrize(
    ("expectation_type", "independent", "suggests_observation"),
    [
        ("trials_tapers", True, True),
        # Leaving out correlated observations is refused, so not suggested.
        ("trials_tapers", False, False),
        ("trials", True, False),
    ],
)
def test_jackknife_leave_out_trial_requires_three_trials(
    expectation_type, independent, suggests_observation
):
    rng = np.random.default_rng(515)
    shape = (1, 2, 3, 8, 2)
    connectivity = Connectivity(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        expectation_type=expectation_type,
        observations_are_independent=independent,
    )
    with pytest.raises(ValueError, match="at least 3 trials, got 2") as error:
        connectivity.jackknife("magnitude_squared_coherence", leave_out="trial")
    message = str(error.value)
    assert ("Pass leave_out='observation'" in message) is suggests_observation
    assert ("Collect at least 3 trials" in message) is not suggests_observation


def test_connectivity_jackknife_documents_and_accepts_fisher_squared():
    """The public annotation and docstring must expose the supported transform."""
    from typing import get_args

    rng = np.random.default_rng(514)
    coefficients = rng.standard_normal((1, 4, 2, 16, 2)) + 1j * rng.standard_normal(
        (1, 4, 2, 16, 2)
    )

    annotation = Connectivity.jackknife.__annotations__["transformation"]
    assert "fisher_squared" in get_args(annotation)
    assert "fisher_squared" in (Connectivity.jackknife.__doc__ or "")
    result = Connectivity(coefficients).jackknife(
        "magnitude_squared_coherence", leave_out="observation", transformation="fisher_squared"
    )
    assert result.transformation == "fisher_squared"

    observations = _trial_taper_observations(coefficients)
    coherence = _magnitude_squared_coherence(observations)
    expected_standard_error = (
        2
        * np.sqrt(coherence)
        * (1 - coherence)
        * _leave_one_out_standard_error(_fisher_squared_coherence, observations)
    )
    np.testing.assert_allclose(
        result.standard_error[0, :, 0, 1], expected_standard_error, rtol=1e-8
    )


def test_connectivity_jackknife_auto_uses_log_power_and_rejects_complex_result():
    rng = np.random.default_rng(511)
    coefficients = rng.standard_normal((1, 3, 2, 12, 2)) + 1j * rng.standard_normal(
        (1, 3, 2, 12, 2)
    )
    connectivity = Connectivity(coefficients)

    power = connectivity.jackknife("power", leave_out="observation")
    assert power.transformation == "log"
    assert np.all(power.confidence_interval[0] > 0)

    # The relative standard error is the jackknife SE of the log of the
    # one-sided power, mean |x(f)|**2 + mean |x(-f)|**2 at the interior bins
    # (these random coefficients are not conjugate-symmetric).
    def log_power(observations):
        two_sided = np.mean(np.abs(observations) ** 2, axis=0)
        one_sided = two_sided[:7].copy()
        one_sided[1:6] += two_sided[11:6:-1]
        return np.log(one_sided)

    expected_relative_error = _leave_one_out_standard_error(
        log_power, _trial_taper_observations(coefficients)
    )
    assert np.all(expected_relative_error > 0)
    np.testing.assert_allclose(
        power.standard_error[0] / power.estimate[0], expected_relative_error, rtol=1e-8
    )
    with pytest.raises(TypeError, match="real-valued measure"):
        connectivity.jackknife("coherency", leave_out="observation")


# Measures whose result is fixed by the normalization rather than the data from
# a single observation, with the set of values they are forced to. Partial
# coherence inverts a rank-one cross-spectrum: forced to 1 only for two signals
# (see test_partial_coherence_warns_when_signals_outnumber_observations), and
# null-space garbage for the three used here, so no saturation is asserted.
# Imaginary coherence is the absolute sine of one phase difference: fixed by a
# coherency of magnitude 1, but at no single value.
SINGLE_OBSERVATION_DEGENERATE_MEASURES = {
    "imaginary_coherence": None,
    "magnitude_squared_coherence": [1.0],
    "phase_locking_value": [1.0],
    "partial_coherence": None,
    "phase_lag_index": [-1.0, 1.0],
    "weighted_phase_lag_index": [-1.0, 1.0],
    "directed_phase_lag_index": [0.0, 1.0],
}


@pytest.mark.parametrize("measure", sorted(SINGLE_OBSERVATION_DEGENERATE_MEASURES))
def test_single_observation_normalized_measure_warns(measure):
    # A single observation (1 trial x 1 taper) forces every normalized value to
    # an extreme (apparent perfect connectivity or a perfectly consistent lag);
    # this must warn rather than silently return a misleading result.
    rng = np.random.default_rng(707)
    coefficients = rng.standard_normal((1, 1, 1, 16, 3)) + 1j * rng.standard_normal(
        (1, 1, 1, 16, 3)
    )
    connectivity = Connectivity(coefficients)
    # magnitude_squared_coherence reports through the shared coherency, hence no name match.
    with pytest.warns(UserWarning, match="is computed from a single observation"):
        result = getattr(connectivity, measure)()
    # And the degenerate result is indeed saturated at its extreme value(s).
    forced_values = SINGLE_OBSERVATION_DEGENERATE_MEASURES[measure]
    if forced_values is not None:
        off_diagonal = result[..., 0, 1]
        distance_to_extreme = np.min(
            np.abs(off_diagonal[..., np.newaxis] - np.asarray(forced_values)), axis=-1
        )
        np.testing.assert_allclose(distance_to_extreme, 0.0, atol=1e-6)


@pytest.mark.parametrize("measure", sorted(SINGLE_OBSERVATION_DEGENERATE_MEASURES))
def test_multiple_observations_normalized_measure_does_not_warn(measure):
    rng = np.random.default_rng(708)
    coefficients = rng.standard_normal((1, 4, 3, 16, 3)) + 1j * rng.standard_normal(
        (1, 4, 3, 16, 3)
    )
    connectivity = Connectivity(coefficients)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        getattr(connectivity, measure)()


# Measures of signal groups, or of all signals at once, that the rank-one
# cross-spectral matrix of a single observation fixes whatever the data, with
# the value each takes for two groups of two signals.
SINGLE_OBSERVATION_RANK_ONE_MEASURES = {
    "canonical_coherency": 1.0,
    "global_coherence": 1.0,
    "maximized_imaginary_coherency": 1.0,
    "maximized_imaginary_coherency_components": 1.0,
    "multivariate_interaction_measure": 2.0,
}


def _rank_one_measure_magnitudes(connectivity, measure):
    """Magnitudes of a global or two-group measure's defined values."""
    if measure == "global_coherence":
        return connectivity.global_coherence()[0]
    result = getattr(connectivity, measure)([0, 0, 1, 1])
    if isinstance(result, tuple):
        return result[0][..., 0, 1]
    return np.abs(result.scores)


@pytest.mark.parametrize("measure", sorted(SINGLE_OBSERVATION_RANK_ONE_MEASURES))
def test_single_observation_group_measure_warns(measure):
    # Independent noise, yet one observation fixes the value: that must warn
    # rather than be returned silently.
    rng = np.random.default_rng(709)
    shape = (1, 1, 1, 16, 4)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    with pytest.warns(UserWarning, match=f"{measure} is computed from a single observation"):
        magnitudes = _rank_one_measure_magnitudes(connectivity, measure)
    np.testing.assert_allclose(
        magnitudes, SINGLE_OBSERVATION_RANK_ONE_MEASURES[measure], atol=1e-6
    )


@pytest.mark.parametrize("measure", sorted(SINGLE_OBSERVATION_RANK_ONE_MEASURES))
def test_multiple_observations_group_measure_does_not_warn(measure):
    rng = np.random.default_rng(710)
    shape = (1, 4, 3, 16, 4)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # global_coherence's 3.0 frequency-axis notice is not about the data.
        warnings.filterwarnings("ignore", category=SidednessWarning)
        _rank_one_measure_magnitudes(connectivity, measure)


def test_single_observation_warning_counts_what_each_measure_averages():
    """A measure warns when its expectation averages one observation; global
    coherence counts the observations it pools the same way. Each message
    names the count that is 1 and offers only what would raise it."""
    rng = np.random.default_rng(712)

    def coefficients(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    def single_observation_message(compute):
        with pytest.warns(UserWarning, match="single observation") as record:
            compute()
        return next(
            str(warning.message)
            for warning in record
            if "single observation" in str(warning.message)
        )

    # One trial and one taper, averaged over both: either axis would help.
    message = single_observation_message(
        Connectivity(coefficients((1, 1, 1, 16, 4))).imaginary_coherence
    )
    assert "(n_observations == 1)" in message
    assert "more trials" in message
    assert "time_halfbandwidth_product" in message

    # One trial and three tapers, averaged over trials: tapers are not averaged,
    # so only more trials, or an expectation that averages tapers too, would help.
    over_trials = Connectivity(coefficients((1, 1, 3, 16, 4)), expectation_type="trials")
    assert over_trials.n_observations == 1
    message = single_observation_message(over_trials.imaginary_coherence)
    assert "(n_observations == 1)" in message
    assert "more trials" in message
    assert "averages more axes than 'trials'" in message
    assert "time_halfbandwidth_product" not in message

    # Five windows of one trial and one taper: global coherence of each window
    # pools one observation, and of all of them, five.
    five_windows = coefficients((5, 1, 1, 16, 4))
    per_window = Connectivity(five_windows, expectation_type="tapers")
    message = single_observation_message(per_window.global_coherence)
    assert "(n_observations == 1)" in message
    assert "time_halfbandwidth_product" in message
    assert "averages more axes than 'tapers'" in message
    assert "more trials" not in message
    pooled = Connectivity(five_windows, expectation_type="time_tapers")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=SidednessWarning)
        global_coherence, _ = pooled.global_coherence()
        Connectivity(five_windows, expectation_type="time").imaginary_coherence()
    assert np.all(global_coherence < 1.0 - 1e-6)


def test_granger_nan_warning_names_too_few_observations_as_a_cause():
    """One observation gives every pair a rank-one spectrum that cannot be
    factored. The warning must not only send the user to look for bad channels."""
    rng = np.random.default_rng(713)
    shape = (1, 1, 1, 16, 3)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    with pytest.warns(UserWarning, match="NaN at every frequency.*too few observations"):
        granger = connectivity.pairwise_spectral_granger_prediction()
    assert np.isnan(granger).all()


def test_canonical_coherence_warning_reads_plainly():
    """One observation is singular, and group labels print as the user gave them."""
    rng = np.random.default_rng(714)
    shape = (1, 1, 1, 8, 3)
    connectivity = Connectivity(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    with pytest.warns(
        UserWarning,
        match=r"uses 1 observation \(trials x tapers\).*group pair\(s\) \(CA1, PFC\)",
    ):
        connectivity.canonical_coherence(np.array(["CA1", "CA1", "PFC"]))


def test_canonical_coherence_warns_when_groups_outnumber_observations():
    """With fewer trial x taper observations than the two groups' signals, the
    groups' observation subspaces must intersect, forcing canonical coherence
    to 1 for any data; that must be announced, not returned silently."""
    rng = np.random.default_rng(12)
    shape = (1, 3, 3, 8, 10)  # 9 observations for 5 + 5 signals
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    labels = np.array([0] * 5 + [1] * 5)
    with pytest.warns(UserWarning, match="9 observations"):
        values, _ = Connectivity(coefficients).canonical_coherence(labels)
    # Independent noise, yet the value is forced to 1: the reason for the warning.
    np.testing.assert_allclose(values[..., 0, 1], 1.0)


def test_canonical_coherence_does_not_warn_with_enough_observations():
    rng = np.random.default_rng(13)
    shape = (1, 4, 3, 8, 10)  # 12 observations for 5 + 5 signals
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    values, _ = Connectivity(coefficients).canonical_coherence(np.array([0] * 5 + [1] * 5))
    assert np.all(values[..., 0, 1] < 1.0 - 1e-6)


def test_partial_coherence_warns_when_signals_outnumber_observations():
    """With fewer trial x taper observations than signals the cross-spectral
    matrix is rank-deficient; its regularized inverse is then dominated by the
    null space, and with exactly one null direction every partial coherence is
    forced to 1 for any data. That must be announced, not returned silently."""
    rng = np.random.default_rng(14)
    shape = (1, 1, 5, 8, 6)  # 5 observations for 6 white-noise channels
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    with pytest.warns(UserWarning, match="partial_coherence uses 5 observations"):
        values = Connectivity(coefficients).partial_coherence()
    # Independent noise, yet every pair is forced to 1: the reason for the warning.
    off_diagonal = values[..., ~np.eye(6, dtype=bool)]
    np.testing.assert_allclose(off_diagonal, 1.0)


def test_partial_coherence_does_not_warn_with_enough_observations():
    rng = np.random.default_rng(15)
    shape = (1, 2, 3, 8, 6)  # 6 observations for 6 channels: full rank
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        values = Connectivity(coefficients).partial_coherence()
    assert np.all(values[..., 0, 1] < 1.0 - 1e-6)


def _granger_test_coefficients(n_signals, *, duplicate=False):
    rng = np.random.default_rng(8)
    shape = (1, 20, 3, 16, n_signals)
    coefficients = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    if duplicate:
        coefficients[..., -1] = coefficients[..., 0]
    return coefficients


@pytest.mark.parametrize(
    "case",
    [
        "block_positivity",
        "conditional_positivity",
        "nan_pairs",
        "nan_pairs_through_wrapper",
        "wilson_nonconvergence",
        "wilson_nonconvergence_direct",
    ],
)
def test_granger_and_wilson_warnings_point_at_the_caller(monkeypatch, case):
    """Warnings raised deep in the Granger kernels or the Wilson factorization
    are attributed to the user's call, however it reaches them."""
    from spectral_connectivity import _granger, multitaper_connectivity
    from spectral_connectivity.minimum_phase_decomposition import (
        minimum_phase_decomposition,
    )

    if case == "block_positivity":
        real_eigvalsh = _granger.xp.linalg.eigvalsh
        monkeypatch.setattr(
            _granger.xp.linalg, "eigvalsh", lambda matrices: -np.abs(real_eigvalsh(matrices))
        )
        match = "positive-definite"
        call = lambda: Connectivity(  # noqa: E731
            _granger_test_coefficients(2)
        ).blockwise_spectral_granger_prediction(np.array([0, 1]))
    elif case == "conditional_positivity":
        real_squared_magnitude = _granger._squared_magnitude
        monkeypatch.setattr(
            _granger, "_squared_magnitude", lambda x: -real_squared_magnitude(x)
        )
        match = "was not positive"
        call = lambda: Connectivity(  # noqa: E731
            _granger_test_coefficients(3)
        ).conditional_spectral_granger_prediction()
    elif case == "nan_pairs":
        match = "source -> target"
        call = lambda: Connectivity(  # noqa: E731
            _granger_test_coefficients(3, duplicate=True)
        ).pairwise_spectral_granger_prediction()
    elif case == "nan_pairs_through_wrapper":
        series = np.random.default_rng(9).standard_normal((512, 5, 3))
        series[..., 2] = series[..., 0]
        match = "source -> target"
        call = lambda: multitaper_connectivity(  # noqa: E731
            series, sampling_frequency=256, method="pairwise_spectral_granger_prediction"
        )
    elif case == "wilson_nonconvergence":
        match = "did not converge"
        call = lambda: Connectivity(  # noqa: E731
            _granger_test_coefficients(3), minimum_phase_max_iterations=1
        ).directed_transfer_function()
    else:
        csm = Connectivity(_granger_test_coefficients(3))._expectation_cross_spectral_matrix()
        match = "did not converge"
        call = lambda: minimum_phase_decomposition(csm, max_iterations=1)  # noqa: E731

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()

    matching = [w for w in record if match in str(w.message)]
    assert matching
    assert {w.filename for w in matching} == {__file__}


def _warning_cases():
    """(match, call) pairs that raise each Connectivity warning from user code."""
    from spectral_connectivity import Multitaper, multitaper_connectivity

    rng = np.random.default_rng(21)

    def coefficients(shape=(1, 6, 3, 16, 3)):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    def with_dead_channel(shape=(1, 6, 3, 16, 3)):
        values = coefficients(shape)
        values[..., 0] = 0
        return values

    one_observation = coefficients((1, 1, 1, 16, 3))
    single_trial_series = rng.standard_normal((256, 1, 3))
    return {
        "single_observation": (
            "single",
            lambda: Connectivity(one_observation).magnitude_squared_coherence(),
        ),
        "single_observation_global_coherence": (
            "single",
            lambda: Connectivity(one_observation).global_coherence(),
        ),
        "single_observation_group_measure": (
            "single",
            lambda: Connectivity(one_observation).maximized_imaginary_coherency([0, 0, 1]),
        ),
        "single_observation_through_wrapper": (
            "single",
            lambda: multitaper_connectivity(
                single_trial_series,
                sampling_frequency=256,
                time_halfbandwidth_product=1,
                method="magnitude_squared_coherence",
            ),
        ),
        "zero_power_coherence": (
            "zero",
            lambda: Connectivity(with_dead_channel()).magnitude_squared_coherence(),
        ),
        "zero_magnitude_plv": (
            "zero magnitude",
            lambda: Connectivity(with_dead_channel()).phase_locking_value(),
        ),
        "partial_coherence_few_observations": (
            "fewer than",
            lambda: Connectivity(coefficients((1, 1, 2, 16, 3))).partial_coherence(),
        ),
        "global_coherence_rank": (
            "exceeds the number",
            lambda: Connectivity(coefficients()).global_coherence(max_rank=10),
        ),
        "correlated_observations": (
            "independent",
            lambda: Connectivity(
                coefficients(), observations_are_independent=False
            ).pairwise_phase_consistency(),
        ),
        "nonfinite_coefficients": (
            "NaN or Inf",
            lambda: Connectivity(np.full((1, 2, 1, 8, 2), np.nan, dtype=complex)),
        ),
        "multitaper_single_observation": (
            "single",
            lambda: Connectivity.from_transform(
                Multitaper(single_trial_series, 256, time_halfbandwidth_product=1)
            ).phase_locking_value(),
        ),
    }


@pytest.mark.parametrize("case", sorted(_warning_cases()))
def test_connectivity_warnings_point_at_the_caller(case):
    """Warnings raised below a measure (in shared helpers, decorators, or the
    constructor) are attributed to the user's call, however it reaches them."""
    match, call = _warning_cases()[case]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()
    matching = [w for w in record if match in str(w.message)]
    assert matching, [str(w.message)[:80] for w in record]
    assert {w.filename for w in matching} == {__file__}


def test_unwrap_passes_no_undefined_phase_to_numpy(monkeypatch):
    """A series that is NaN throughout stays NaN without reaching np.unwrap,
    which warns of NaN from NumPy 2.6; the other series unwrap as if alone."""
    phase = np.array([[np.nan] * 4, [0.0, 2.0, np.nan, -2.5]])
    unwrap = np.unwrap

    def unwrap_of_defined(values, **kwargs):
        assert not np.isnan(values).any()
        return unwrap(values, **kwargs)

    monkeypatch.setattr(np, "unwrap", unwrap_of_defined)
    unwrapped = _unwrap_across_undefined(phase)
    assert np.isnan(unwrapped[0]).all()
    # From the 2.0 before the gap, -2.5 is nearest as 2 pi - 2.5; from the
    # first phase, 0.0, it would stay -2.5.
    np.testing.assert_allclose(unwrapped[1], [0.0, 2.0, np.nan, 2 * np.pi - 2.5], rtol=1e-15)
