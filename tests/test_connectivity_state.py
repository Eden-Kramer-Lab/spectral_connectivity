"""State, cache invalidation, ownership, and serialization contracts."""

import copy
import pickle
import warnings
from functools import cached_property

import numpy as np
import pytest

from spectral_connectivity import Multitaper
from spectral_connectivity.connectivity import Connectivity
from spectral_connectivity.wrapper import fourier_connectivity
from tests._backend_helpers import ON_GPU, to_device, to_host


def test_transfer_function_is_cached():
    """Expensive directed-connectivity intermediates are cached per instance."""
    rng = np.random.default_rng(1)
    fourier = rng.standard_normal((1, 3, 2, 8, 2)) + 1j * rng.standard_normal((1, 3, 2, 8, 2))
    c = Connectivity(fourier_coefficients=fourier)
    assert c._minimum_phase_factor is c._minimum_phase_factor
    assert c._transfer_function is c._transfer_function
    assert c._noise_covariance is c._noise_covariance


def test_changing_inputs_clears_cached_intermediates():
    """Reassigning fourier_coefficients / expectation_type must not serve stale cache."""
    rng = np.random.default_rng(2)
    # Enough tapers that each trial's spectrum is well conditioned for Wilson
    # factorization under the per-trial "tapers" expectation.
    fourier = rng.standard_normal((1, 4, 6, 8, 2)) + 1j * rng.standard_normal((1, 4, 6, 8, 2))
    c = Connectivity(fourier_coefficients=fourier, expectation_type="trials_tapers")
    transfer_default = c._transfer_function

    # "tapers" retains the trials dimension, so the recomputed transfer function
    # has a different shape -- proving the cache was invalidated, not reused.
    c.expectation_type = "tapers"
    transfer_tapers = c._transfer_function
    assert transfer_tapers.shape != transfer_default.shape

    # Reassigning fourier_coefficients also clears the cache.
    minimum_phase = c._minimum_phase_factor
    c.fourier_coefficients = fourier
    assert c._minimum_phase_factor is not minimum_phase


def test_power_and_cross_spectrum_caches_invalidate():
    """Cached _power / reduced cross-spectrum must not serve stale results.

    Both are cached per instance for reuse across measures; reassigning the
    inputs must drop them so a later access recomputes from the new data.
    """
    rng = np.random.default_rng(5)
    shape = (2, 4, 3, 8, 2)
    fourier = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    c = Connectivity(fourier_coefficients=fourier, expectation_type="trials_tapers")

    # Populate the caches: coherency reads power + reduced CSM; a phase-lag-index
    # measure populates the shared imaginary-cross-spectrum moments.
    c.coherency()
    c.weighted_phase_lag_index()
    assert "_power" in c.__dict__
    assert "_cached_reduced_cross_spectral_matrix" in c.__dict__
    assert "_imaginary_moment_cache" in c.__dict__
    power_before = c._power
    csm_before = c._cached_reduced_cross_spectral_matrix
    wpli_before = c.weighted_phase_lag_index()

    # Reassigning to *different* data must recompute, not serve the stale cache.
    other = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    c.fourier_coefficients = other
    assert "_power" not in c.__dict__
    assert "_cached_reduced_cross_spectral_matrix" not in c.__dict__
    assert "_imaginary_moment_cache" not in c.__dict__
    assert not np.allclose(c._power, power_before)
    assert not np.allclose(c._cached_reduced_cross_spectral_matrix, csm_before)
    # The fused phase-lag-index family recomputes from the new data and matches a
    # fresh instance (a stale moment cache would fail this).
    fresh_wpli = Connectivity(
        fourier_coefficients=other, expectation_type="trials_tapers"
    ).weighted_phase_lag_index()
    assert not np.allclose(c.weighted_phase_lag_index(), wpli_before)
    np.testing.assert_array_equal(c.weighted_phase_lag_index(), fresh_wpli)

    # Changing expectation_type also invalidates (and changes the averaged shape).
    power_trials_tapers = c._power
    c.expectation_type = "tapers"  # retains the trials axis
    assert "_power" not in c.__dict__
    assert c._power.shape != power_trials_tapers.shape


def test_coherence_measures_retain_only_power_and_cross_spectrum():
    """Cheap derived quantities are recomputed rather than held.

    The pairwise power normalizer ``sqrt(P_i P_j)`` has the shape of the
    cross-spectral matrix. Holding it would add half again to the retained
    memory to save one outer product and square root per measure call.
    """
    rng = np.random.default_rng(6)
    shape = (1, 4, 3, 8, 3)
    fourier = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    c = Connectivity(fourier_coefficients=fourier, expectation_type="trials_tapers")
    constructed = set(c.__dict__)

    c.magnitude_squared_coherence()
    c.coherence_phase()
    c.imaginary_coherence()

    assert set(c.__dict__) - constructed == {"_power", "_cached_reduced_cross_spectral_matrix"}


def test_clear_cache_frees_intermediates_and_preserves_results():
    """clear_cache() drops every cached intermediate; results are unchanged."""
    rng = np.random.default_rng(7)
    shape = (1, 4, 6, 8, 3)
    fourier = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    c = Connectivity(fourier_coefficients=fourier, expectation_type="trials_tapers")
    constructed = set(c.__dict__)
    measures = [
        "magnitude_squared_coherence",
        "weighted_phase_lag_index",
        "directed_transfer_function",
    ]
    before = {measure: getattr(c, measure)() for measure in measures}
    assert {"_minimum_phase_factor", "_var_model"} <= set(c.__dict__)

    c.clear_cache()

    assert set(c.__dict__) == constructed
    for measure in measures:
        np.testing.assert_array_equal(getattr(c, measure)(), before[measure])


def test_subclass_cached_property_is_invalidated_automatically():
    """New dependent caches need no entry in a parallel name registry."""

    class ExtendedConnectivity(Connectivity):
        @cached_property
        def custom_cached_shape(self):
            return self._power.shape

    coefficients = np.ones((2, 3, 2, 8, 2), dtype=complex)
    connectivity = ExtendedConnectivity(coefficients)
    default_shape = connectivity.custom_cached_shape

    connectivity.expectation_type = "tapers"

    assert "custom_cached_shape" not in connectivity.__dict__
    assert connectivity.custom_cached_shape != default_shape


def test_fourier_coefficients_are_an_immutable_snapshot():
    """In-place edits must not silently bypass cache invalidation.

    The cached power / cross-spectrum assume the coefficients change only via
    assignment (which clears the caches). The constructor therefore stores a
    private snapshot, and the accessor never hands out a writable alias of it:
    mutating the caller's original array, or the array the property returns, must
    not serve stale scientific results.
    """
    rng = np.random.default_rng(9)
    shape = (1, 4, 2, 8, 3)
    fourier = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex128
    )

    c = Connectivity(fourier_coefficients=fourier)
    power_before = c.power().copy()
    coherence_before = c.magnitude_squared_coherence().copy()

    # Mutating the caller's original array must not reach the warmed instance.
    fourier[...] = 0.0
    np.testing.assert_array_equal(c.power(), power_before)
    np.testing.assert_array_equal(c.magnitude_squared_coherence(), coherence_before)

    # The getter returns an independent, read-only copy: an in-place edit raises
    # loudly rather than silently vanishing against a discarded object.
    returned = c.fourier_coefficients
    assert returned.base is None  # an owning copy, not a view of the snapshot
    if not ON_GPU:  # CuPy arrays have no writeable flag; the copy alone isolates them
        assert returned.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            returned[...] = 0.0
        # Even re-enabling writeability (permitted on an owning copy) and mutating
        # it cannot reach the instance: the copy shares no buffer with the snapshot.
        returned.flags.writeable = True
    returned[...] = 0.0
    np.testing.assert_array_equal(c.power(), power_before)
    np.testing.assert_array_equal(c.magnitude_squared_coherence(), coherence_before)


def test_fourier_coefficients_getter_returns_fresh_independent_copy():
    """Each getter call returns a distinct copy disconnected from the snapshot."""
    rng = np.random.default_rng(11)
    shape = (1, 4, 2, 8, 3)
    fourier = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex128
    )

    c = Connectivity(fourier_coefficients=fourier)
    power_before = c.power().copy()

    first = c.fourier_coefficients
    second = c.fourier_coefficients
    # Distinct objects, neither aliasing the backing snapshot.
    assert first is not second
    assert first is not c._fourier_coefficients
    assert first.base is None
    assert second.base is None
    np.testing.assert_array_equal(to_host(first), to_host(c._fourier_coefficients))

    # Re-enable and mutate one copy; the other copy, the snapshot, and the cache
    # are all untouched (independent buffers). CuPy arrays have no writeable flag.
    if not ON_GPU:
        first.flags.writeable = True
    first[...] = 0.0
    np.testing.assert_array_equal(c.power(), power_before)
    assert not np.array_equal(to_host(first), to_host(second))


def test_direct_construction_copies_and_is_isolated_from_caller_mutation():
    """Connectivity(fc) must defensively copy: mutating fc cannot reach it."""
    rng = np.random.default_rng(21)
    shape = (1, 4, 2, 8, 3)
    fourier = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex128
    )
    c = Connectivity(fourier_coefficients=fourier)
    # The stored snapshot owns its data (a copy), not a view of the caller's array.
    assert c._fourier_coefficients.base is None
    power_before = c.power().copy()
    fourier[...] = 0.0
    np.testing.assert_array_equal(c.power(), power_before)


def test_from_transform_adopts_without_copying():
    """from_transform takes ownership of fft() output without a full copy.

    Multitaper.fft() returns a swapaxes view that is referenced nowhere else, so
    Connectivity freezes it in place rather than copying the largest array in the
    pipeline. The stored array is that view (``base`` is not None), and the entire
    base chain is frozen so the backing buffer cannot be mutated.
    """
    rng = np.random.default_rng(22)
    m = Multitaper(
        rng.standard_normal((400, 6, 3)),
        sampling_frequency=400,
        time_halfbandwidth_product=3,
    )
    c = Connectivity.from_transform(m)

    stored = c._fourier_coefficients
    # Adopted (a view of fft() output), not an owning copy.
    assert stored.base is not None
    if ON_GPU:
        return  # CuPy arrays have no writeable flag to freeze; the rest is NumPy-only

    # The whole base chain is read-only, so the writable backing buffer of the
    # swapaxes view is unreachable for mutation.
    obj = stored
    while obj is not None:
        assert obj.flags.writeable is False
        obj = obj.base

    # Freezing only the outer view would leave the deepest base writable; confirm
    # the deepest base cannot be mutated.
    base = stored
    while base.base is not None:
        base = base.base
    with pytest.raises(ValueError, match="read-only"):
        base[(0,) * base.ndim] = 0.0


@pytest.mark.parametrize(
    "make",
    [
        lambda m: Connectivity.from_transform(m),  # adoption path (frozen view)
        lambda m: Connectivity(to_device(m.fft())),  # defensive-copy path
    ],
    ids=["adopt", "copy"],
)
def test_getter_copy_defeats_base_reenable_attack(make):
    """The getter must not expose any writable path to the internal snapshot.

    A read-only view would still let a caller reach the owning base through
    ``.base``, re-enable its ``writeable`` flag (NumPy allows this on an array
    that owns its data), then re-enable and mutate the view -- corrupting the
    snapshot behind the warmed caches. The getter therefore returns an
    independent, owning copy (``base is None``, so there is no base to re-enable);
    re-enabling and mutating that copy must not reach ``c._fourier_coefficients``.
    """
    rng = np.random.default_rng(23)
    m = Multitaper(
        rng.standard_normal((400, 6, 3)),
        sampling_frequency=400,
        time_halfbandwidth_product=3,
    )
    c = make(m)
    internal_before = to_host(c._fourier_coefficients).copy()
    power_before = c.power().copy()

    returned = c.fourier_coefficients
    assert returned.base is None  # an owning copy: no reachable snapshot base

    # Mutating the copy itself leaves the instance untouched, because the copy
    # shares no buffer with the snapshot. CuPy arrays have no writeable flag.
    if not ON_GPU:
        returned.flags.writeable = True
    returned[...] = 0.0

    np.testing.assert_array_equal(to_host(c._fourier_coefficients), internal_before)
    np.testing.assert_array_equal(c.power(), power_before)


def test_from_transform_adoption_matches_copy_numerically():
    """Adoption must not change results vs. the defensive-copy path."""
    rng = np.random.default_rng(24)
    m = Multitaper(
        rng.standard_normal((400, 6, 3)),
        sampling_frequency=400,
        time_halfbandwidth_product=3,
    )
    adopted = Connectivity.from_transform(m)
    copied = Connectivity(to_device(m.fft()))  # forces the copy path

    np.testing.assert_array_equal(adopted.power(), copied.power())
    for measure in ("magnitude_squared_coherence", "imaginary_coherence"):
        a = getattr(adopted, measure)()
        b = getattr(copied, measure)()
        # equal including matching NaN positions (the coherence diagonal)
        assert np.array_equal(a, b, equal_nan=True)


def test_from_transform_adoption_invalidates_cache_on_reassignment():
    """Reassigning fourier_coefficients on an adopted instance clears caches."""
    rng = np.random.default_rng(25)
    m = Multitaper(
        rng.standard_normal((400, 6, 3)),
        sampling_frequency=400,
        time_halfbandwidth_product=3,
    )
    c = Connectivity.from_transform(m)
    _ = c.power()
    assert "_power" in c.__dict__  # cached
    c.fourier_coefficients = to_device(m.fft()) * 2.0
    assert "_power" not in c.__dict__  # cleared
    # New power reflects the reassigned (4x) data.
    np.testing.assert_allclose(c.power(), 4.0 * Connectivity.from_transform(m).power())


def test_reassigning_different_geometry_resets_coordinates():
    """A geometry change on reassignment must reset (not silently keep) coords.

    Reassigning 8 -> 10 FFT bins previously left 5 frequency coordinates for 6
    power bins, so phase_slope_index silently dropped a bin and group_delay
    could fail. The coordinates are now reset to the new geometry with a warning.
    """
    rng = np.random.default_rng(0)
    fc8 = rng.standard_normal((2, 3, 2, 8, 2)) + 1j * rng.standard_normal((2, 3, 2, 8, 2))
    conn = Connectivity(fourier_coefficients=fc8)
    assert conn.frequencies.size == 8 // 2 + 1
    assert conn.time.size == 2

    fc10 = rng.standard_normal((3, 3, 2, 10, 2)) + 1j * rng.standard_normal((3, 3, 2, 10, 2))
    with pytest.warns(UserWarning, match="changed the FFT/time geometry"):
        conn.fourier_coefficients = fc10
    assert conn.frequencies.size == 10 // 2 + 1
    assert conn.time.size == 3
    # Coordinate-dependent methods are now consistent (no silent bin drop).
    assert conn.group_delay()[0].shape[-2:] == (2, 2)


def test_reassigning_same_geometry_keeps_coordinates_without_warning():
    """Same-geometry reassignment (the reuse pattern) must not warn or reset."""
    rng = np.random.default_rng(0)
    fc = rng.standard_normal((2, 3, 2, 8, 2)) + 1j * rng.standard_normal((2, 3, 2, 8, 2))
    conn = Connectivity(fourier_coefficients=fc)
    freqs_before = conn.frequencies.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no geometry warning
        conn.fourier_coefficients = fc
    np.testing.assert_array_equal(conn.frequencies, freqs_before)


def test_reassigning_one_sided_geometry_is_refused():
    """The new bins' frequencies are unknown, and only the constructor takes
    them; the refused assignment leaves the instance as it was."""
    rng = np.random.default_rng(26)
    coefficients = rng.standard_normal((2, 3, 1, 5, 2)) + 1j * rng.standard_normal(
        (2, 3, 1, 5, 2)
    )
    frequencies = np.fft.rfftfreq(9, 1 / 100)
    conn = Connectivity(coefficients, is_one_sided=True, frequencies=frequencies)

    replacement = rng.standard_normal((2, 3, 1, 7, 2)) + 1j * rng.standard_normal(
        (2, 3, 1, 7, 2)
    )
    with pytest.raises(ValueError, match=r"5 to 7, .* Construct a new Connectivity"):
        conn.fourier_coefficients = replacement
    np.testing.assert_array_equal(conn.frequencies, frequencies)
    np.testing.assert_array_equal(to_host(conn.fourier_coefficients), coefficients)

    conn.fourier_coefficients = replacement[..., :5, :]  # the same bins
    np.testing.assert_array_equal(conn.frequencies, frequencies)
    assert conn.is_one_sided


def _tapered_fft(transform, n_fft, dtype=complex, complex_signal=False):
    """``transform`` of random trials in the (window, trial, taper, frequency,
    signal) layout."""
    rng = np.random.default_rng(31)
    series = rng.standard_normal((4, n_fft, 2))
    if complex_signal:
        series = series + 1j * rng.standard_normal(series.shape)
    coefficients = transform(series * np.hanning(n_fft)[:, np.newaxis], axis=1)
    return coefficients.astype(dtype)[np.newaxis, :, np.newaxis]


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize("n_fft", [1000, 999])
def test_undeclared_rfft_output_is_reported(n_fft, dtype):
    """Read as a two-sided FFT, half its bins would be dropped and the rest
    mislabeled. Its 0 Hz bin is real, as a real signal's is, but its bins are
    not conjugate-symmetric. The warning names the caller's line."""
    coefficients = _tapered_fft(np.fft.rfft, n_fft, dtype)
    n_bins = n_fft // 2 + 1
    with pytest.warns(UserWarning, match="look one-sided") as record:
        connectivity = Connectivity(coefficients)
    (warning,) = record
    assert warning.filename == __file__
    message = str(warning.message)
    assert f"only the first {n_bins // 2 + 1} of their {n_bins} bins" in message
    assert "frequencies=np.fft.rfftfreq(n_fft_samples, 1 / sampling_frequency)" in message
    assert connectivity.frequencies.size == n_bins // 2 + 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Connectivity(coefficients, is_one_sided=False)
        Connectivity(coefficients, frequencies=np.fft.fftfreq(n_bins))
        Connectivity(coefficients, is_one_sided=True, frequencies=np.fft.rfftfreq(n_fft))


@pytest.mark.parametrize(
    "unusable", [0, np.nan, complex(np.nan, np.nan)], ids=["zero", "nan", "complex_nan"]
)
@pytest.mark.parametrize(
    "where", [(0, 0), (0, slice(None)), (..., 0), (0, 0, slice(None), 7, 0)]
)
def test_undeclared_rfft_is_reported_past_unusable_coefficients(unusable, where):
    """A rejected first trial, a padded first window, a dead first signal or one
    bad bin does not hide the asymmetry of the rest."""
    coefficients = np.concatenate([_tapered_fft(np.fft.rfft, 100)] * 2)
    coefficients[where] = unusable
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        Connectivity(coefficients)
    assert sum("look one-sided" in str(w.message) for w in record) == 1


def test_complex_signals_with_a_dead_signal_are_silent():
    coefficients = _tapered_fft(np.fft.fft, 1000, complex_signal=True)
    coefficients[..., 0] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Connectivity(coefficients)


def test_complex_signals_with_a_dead_first_trial_zero_bin_are_silent():
    coefficients = _tapered_fft(np.fft.fft, 1000, complex_signal=True)
    coefficients[:, 0, :, 0] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Connectivity(coefficients)


def test_fourier_connectivity_reports_undeclared_rfft_once():
    """By its own warning; Connectivity does not repeat it."""
    coefficients = _tapered_fft(np.fft.rfft, 1000)[0, :, 0]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fourier_connectivity(coefficients, method="magnitude_squared_coherence")
    assert len(record) == 1
    assert "no is_one_sided flag" in str(record[0].message)


def test_undeclared_rfft_is_reported_once_supplied_frequencies_are_discarded():
    """New geometry discards them, and with them what they said of the bins."""
    connectivity = Connectivity(
        _tapered_fft(np.fft.fft, 1000), frequencies=np.fft.fftfreq(1000, 1 / 100)
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        connectivity.fourier_coefficients = _tapered_fft(np.fft.rfft, 1000)
    assert sum("look one-sided" in str(w.message) for w in record) == 1


@pytest.mark.parametrize("n_bins", [4, 6])
def test_reassigning_fewer_or_more_one_sided_bins_is_refused(n_bins):
    rng = np.random.default_rng(0)

    def coefficients(n):
        return rng.standard_normal((1, 3, 1, n, 2)) + 1j * rng.standard_normal((1, 3, 1, n, 2))

    connectivity = Connectivity(coefficients(5), is_one_sided=True, frequencies=np.arange(5.0))
    with pytest.raises(ValueError, match="Construct a new Connectivity"):
        connectivity.fourier_coefficients = coefficients(n_bins)


@pytest.mark.parametrize("n_fft", [1998, 1000], ids=["same_bins", "other_bins"])
def test_undeclared_rfft_is_reported_on_reassignment(n_fft):
    """Also when the number of bins, 1000, does not change; not once the
    coefficients were declared two-sided."""
    connectivity = Connectivity(_tapered_fft(np.fft.fft, 1000))
    declared = Connectivity(_tapered_fft(np.fft.fft, 1000), is_one_sided=False)
    replacement = _tapered_fft(np.fft.rfft, n_fft)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        connectivity.fourier_coefficients = replacement
    (warning,) = [w for w in record if "look one-sided" in str(w.message)]
    assert warning.filename == __file__
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        declared.fourier_coefficients = replacement
    assert not any("look one-sided" in str(w.message) for w in record)


def test_reassigning_with_supplied_frequencies_of_the_same_bins_is_silent():
    frequencies = np.fft.fftfreq(1000, 1 / 100)
    connectivity = Connectivity(_tapered_fft(np.fft.fft, 1000), frequencies=frequencies)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        connectivity.fourier_coefficients = _tapered_fft(np.fft.rfft, 1998)


@pytest.mark.parametrize("declares", [True, False])
def test_a_transform_that_defines_is_one_sided_has_declared_it(declares):
    """from_transform passes on only True, but False was said too; without the
    attribute the message says to define it there."""

    class Transform:
        time = np.arange(1)
        frequencies = None

        def fft(self):
            return _tapered_fft(np.fft.rfft, 100)

    transform = Transform()
    if declares:
        transform.is_one_sided = False
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        connectivity = Connectivity.from_transform(transform)
        connectivity.fourier_coefficients = transform.fft()
    messages = [str(w.message) for w in record]
    assert len(messages) == (0 if declares else 2)
    assert all("define these as its attributes" in message for message in messages)


@pytest.mark.parametrize(
    "coefficients",
    [
        _tapered_fft(np.fft.fft, 1000),
        _tapered_fft(np.fft.fft, 999, np.complex64),
        _tapered_fft(np.fft.fft, 1000, complex_signal=True),
        _tapered_fft(np.fft.rfft, 1000)[..., [40], :],
        np.zeros((1, 4, 1, 8, 2), dtype=complex),
    ],
    ids=["real", "real, odd, complex64", "complex signal", "one bin", "zero"],
)
def test_undeclared_two_sided_coefficients_are_silent(coefficients):
    """The FFT of real signals is conjugate-symmetric, and that of complex
    ones, or random coefficients, has a complex 0 Hz bin."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Connectivity(coefficients)


@pytest.mark.parametrize("n_fft", [90, 89])
def test_one_sided_coefficients_need_their_frequencies(n_fft):
    """A grid of K bins from 0 to 0.5 is right only for the rfft of an even
    length: for an odd one every bin above 0 Hz would be labeled too high."""
    coefficients = np.zeros((1, 3, 1, n_fft // 2 + 1, 2), dtype=complex)
    with pytest.raises(ValueError, match=r"np\.fft\.rfftfreq\(n_fft_samples, 1 / sampling"):
        Connectivity(coefficients, is_one_sided=True)
    frequencies = np.fft.rfftfreq(n_fft, 1 / 250)
    connectivity = Connectivity(coefficients, is_one_sided=True, frequencies=frequencies)
    np.testing.assert_array_equal(connectivity.frequencies, frequencies)


def test_reassigning_incompatible_geometry_clears_observation_weights():
    rng = np.random.default_rng(27)
    coefficients = rng.standard_normal((2, 3, 1, 5, 2)) + 1j * rng.standard_normal(
        (2, 3, 1, 5, 2)
    )
    weights = np.ones((*coefficients.shape[:-1], 1))
    conn = Connectivity(
        coefficients,
        observation_weights=weights,
    )

    replacement = rng.standard_normal((2, 3, 1, 7, 2)) + 1j * rng.standard_normal(
        (2, 3, 1, 7, 2)
    )
    with pytest.warns(UserWarning, match="observation weights"):
        conn.fourier_coefficients = replacement

    assert conn.observation_weights is None
    assert conn.power().shape == (2, 4, 2)


def test_connectivity_rejects_mismatched_coordinate_lengths():
    """Supplied frequencies/time must match the data geometry."""
    fc = np.zeros((3, 2, 1, 8, 2), dtype=complex)  # n_time=3, n_fft=8
    with pytest.raises(ValueError, match="frequencies must have length"):
        Connectivity(fourier_coefficients=fc, frequencies=np.arange(4))
    with pytest.raises(ValueError, match="time must have length"):
        Connectivity(fourier_coefficients=fc, time=np.arange(5))


def test_connectivity_rejects_non_1d_or_nonfinite_coordinates():
    """Coordinates must be exactly 1-D and finite, not merely the right length."""
    fc = np.zeros((3, 2, 1, 8, 2), dtype=complex)  # n_time=3, n_fft=8
    # (n, 1) frequency array has the right len but wrong shape.
    with pytest.raises(ValueError, match=r"frequencies must be a 1-D array"):
        Connectivity(fourier_coefficients=fc, frequencies=np.zeros((8, 1)))
    with pytest.raises(ValueError, match=r"time must be a 1-D array"):
        Connectivity(fourier_coefficients=fc, time=np.zeros((3, 1)))
    # Non-finite coordinate.
    bad_freqs = np.linspace(0, 1, 8)
    bad_freqs[2] = np.nan
    with pytest.raises(ValueError, match="frequencies must contain only finite"):
        Connectivity(fourier_coefficients=fc, frequencies=bad_freqs)


@pytest.mark.parametrize("n_fft", [64, 3000, 3001])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fft_order_check_allows_for_the_coordinate_precision(n_fft, dtype):
    """FFT-order frequencies stored at float32 (e.g. from netCDF) still pass."""
    fc = np.zeros((1, 2, 1, n_fft, 2), dtype=complex)
    frequencies = np.fft.fftfreq(n_fft, 1 / 1000).astype(dtype)
    Connectivity(fourier_coefficients=fc, frequencies=frequencies)

    off_grid = frequencies.astype(float)
    off_grid[5] *= 1 + 1e-4
    with pytest.raises(ValueError, match="standard FFT order"):
        Connectivity(fourier_coefficients=fc, frequencies=off_grid.astype(dtype))


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        (flag, value)
        for flag in (
            "is_one_sided",
            "observations_are_independent",
            "time_bins_are_independent",
            "time_bins_are_disjoint",
            "observations_are_time_segments",
        )
        for value in ("False", None, 0, print)
        # None is is_one_sided's default: undeclared.
        if (flag, value) != ("is_one_sided", None)
    ],
)
def test_constructor_flags_must_be_bools(flag, value):
    """``bool()`` would read "False" or a function as True and None or 0 as
    False, silently changing how the spectrum is treated."""
    fc = np.zeros((1, 2, 1, 8, 2), dtype=complex)
    with pytest.raises(TypeError, match=f"{flag} must be a bool"):
        Connectivity(fourier_coefficients=fc, **{flag: value})


@pytest.mark.parametrize("value", [np.True_, np.array(True), np.array(False)])
def test_constructor_flags_accept_numpy_booleans(value):
    fc = np.zeros((1, 2, 1, 8, 2), dtype=complex)
    conn = Connectivity(fourier_coefficients=fc, observations_are_independent=value)
    assert conn.observations_are_independent is bool(value)


def test_empty_frequency_coordinate_is_accepted():
    fc = np.zeros((1, 2, 1, 0, 2), dtype=complex)
    Connectivity(fourier_coefficients=fc, frequencies=np.array([]))


def test_from_transform_connectivity_is_picklable():
    """A Connectivity built from Multitaper round-trips with standard pickle."""

    rng = np.random.default_rng(0)
    m = Multitaper(rng.standard_normal((128, 2, 3)), sampling_frequency=500)
    conn = Connectivity.from_transform(m)

    restored = pickle.loads(pickle.dumps(conn))
    np.testing.assert_allclose(
        restored.magnitude_squared_coherence(), conn.magnitude_squared_coherence()
    )


class _SlottedConnectivity(Connectivity):
    """Module-level slotted subclass so pickle can reference it by qualified name."""

    __slots__ = ("extra_metadata",)


class _StringSlottedConnectivity(Connectivity):
    """A subclass whose ``__slots__`` is a bare string (a single slot name)."""

    __slots__ = "extra_metadata"


@pytest.mark.parametrize("subclass", [_SlottedConnectivity, _StringSlottedConnectivity])
def test_pickle_and_copy_preserve_subclass_slots(subclass):
    """Python\'s default state handling preserves subclass slots."""

    rng = np.random.default_rng(1)
    m = Multitaper(rng.standard_normal((128, 2, 3)), sampling_frequency=500)
    conn = subclass.from_transform(m)
    conn.extra_metadata = {"subject": "s1"}

    for clone in (
        pickle.loads(pickle.dumps(conn)),
        copy.copy(conn),
        copy.deepcopy(conn),
    ):
        assert clone.extra_metadata == {"subject": "s1"}
        np.testing.assert_allclose(
            clone.magnitude_squared_coherence(), conn.magnitude_squared_coherence()
        )
