"""Exercise ``Connectivity`` under an emulated device (CuPy-like) array namespace.

CuPy is not installed in CI, so the host/device boundary is checked with a
proxy-array namespace built on NumPy that reproduces the CuPy behaviours that
break naive NumPy code:

* ``np.asarray(device_array)`` raises ``TypeError`` (CuPy refuses implicit
  device->host conversion); ``.get()`` returns a NumPy copy.
* Namespace functions and array operators reject bare ``numpy.ndarray``
  operands ("Unsupported type"), except the explicit converters
  (``asarray``/``array``/...). Python scalars, NumPy scalars, and NumPy index
  arrays (which CuPy converts itself) are accepted.
* ``isin`` follows CuPy's implementation (``element.ravel()`` then a device
  kernel), so a list or NumPy operand fails as it does on CuPy.
* ufuncs reject the ``where=`` keyword; ``flags.writeable`` is not settable
  and ``base`` is ``None``.

Under real NumPy every case below is a no-op, which is why the emulation is
needed to keep these regressions from returning.
"""

import operator
import types
from unittest.mock import patch

import numpy as np
import pytest
import scipy.fft

from spectral_connectivity import Connectivity, _backend, minimum_phase_decomposition
from spectral_connectivity.connectivity import PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS

_CONVERSION_MESSAGE = (
    "Implicit conversion to a NumPy array is not allowed. "
    "Please use `.get()` to construct a NumPy array explicitly."
)
_CONVERTERS = frozenset(
    {"asarray", "array", "asanyarray", "ascontiguousarray", "asfortranarray"}
)
# ndarray methods whose array-like arguments CuPy converts from host itself.
_HOST_TOLERANT_METHODS = frozenset({"take", "compress", "put"})


def _unwrap(obj, strict):
    if isinstance(obj, _DeviceArray):
        return obj._array
    if isinstance(obj, np.ndarray):
        if strict:
            msg = f"Unsupported type {type(obj)}"
            raise TypeError(msg)
        return obj
    if isinstance(obj, tuple):
        return tuple(_unwrap(item, strict) for item in obj)
    if isinstance(obj, list):
        return [_unwrap(item, strict) for item in obj]
    if isinstance(obj, dict):
        return {key: _unwrap(value, strict) for key, value in obj.items()}
    return obj


def _wrap(obj):
    if isinstance(obj, _DeviceArray):
        return obj
    if isinstance(obj, (np.ndarray, np.generic)):
        return _DeviceArray(obj)
    if isinstance(obj, tuple):
        return tuple(_wrap(item) for item in obj)
    if isinstance(obj, list):
        return [_wrap(item) for item in obj]
    return obj


class _Flags:
    """CuPy's flags expose only contiguity/owndata; nothing is settable."""

    def __setattr__(self, name, value):
        msg = f"attribute '{name}' of 'cupy._core.flags.Flags' objects is not writable"
        raise AttributeError(msg)


def _binary(op, reflected=False):
    def method(self, other):
        other_value = _unwrap(other, strict=True)
        if reflected:
            return _wrap(op(other_value, self._array))
        return _wrap(op(self._array, other_value))

    return method


class _DeviceArray:
    """Stand-in for ``cupy.ndarray`` wrapping a NumPy array."""

    __slots__ = ("_array",)
    __array_ufunc__ = None  # NumPy operators defer to our reflected operators
    __hash__ = None

    def __init__(self, array):
        object.__setattr__(self, "_array", np.asarray(array))

    def __array__(self, *args, **kwargs):
        raise TypeError(_CONVERSION_MESSAGE)

    def get(self):
        return self._array.copy()

    @property
    def __cuda_array_interface__(self):
        # Like cupy.ndarray; the backend identifies device arrays by it.
        return {"shape": self._array.shape, "version": 3}

    @property
    def flags(self):
        return _Flags()

    @property
    def base(self):
        return None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        attribute = getattr(self._array, name)
        if callable(attribute):
            strict = name not in _HOST_TOLERANT_METHODS

            def method(*args, **kwargs):
                return _wrap(attribute(*_unwrap(args, strict), **_unwrap(kwargs, strict)))

            return method
        return _wrap(attribute)

    def __getitem__(self, key):
        return _wrap(self._array[_unwrap(key, strict=False)])

    def __setitem__(self, key, value):
        self._array[_unwrap(key, strict=False)] = _unwrap(value, strict=False)

    def __len__(self):
        return len(self._array)

    def __iter__(self):
        for item in self._array:
            yield _wrap(item)

    def __bool__(self):
        return bool(self._array)

    def __float__(self):
        return float(self._array)

    def __int__(self):
        return int(self._array)

    def __complex__(self):
        return complex(self._array)

    def __repr__(self):
        return f"_DeviceArray({self._array!r})"

    __add__ = _binary(operator.add)
    __radd__ = _binary(operator.add, reflected=True)
    __sub__ = _binary(operator.sub)
    __rsub__ = _binary(operator.sub, reflected=True)
    __mul__ = _binary(operator.mul)
    __rmul__ = _binary(operator.mul, reflected=True)
    __truediv__ = _binary(operator.truediv)
    __rtruediv__ = _binary(operator.truediv, reflected=True)
    __pow__ = _binary(operator.pow)
    __rpow__ = _binary(operator.pow, reflected=True)
    __matmul__ = _binary(operator.matmul)
    __rmatmul__ = _binary(operator.matmul, reflected=True)
    __and__ = _binary(operator.and_)
    __rand__ = _binary(operator.and_, reflected=True)
    __or__ = _binary(operator.or_)
    __ror__ = _binary(operator.or_, reflected=True)
    __lt__ = _binary(operator.lt)
    __le__ = _binary(operator.le)
    __gt__ = _binary(operator.gt)
    __ge__ = _binary(operator.ge)
    __eq__ = _binary(operator.eq)
    __ne__ = _binary(operator.ne)
    __neg__ = lambda self: _wrap(-self._array)  # noqa: E731
    __abs__ = lambda self: _wrap(abs(self._array))  # noqa: E731
    __invert__ = lambda self: _wrap(~self._array)  # noqa: E731


def _wrap_function(function, name):
    strict = name not in _CONVERTERS
    is_ufunc = isinstance(function, np.ufunc)

    def wrapped(*args, **kwargs):
        if is_ufunc and "where" in kwargs:
            msg = f"{name}() got an unexpected keyword argument 'where'"
            raise TypeError(msg)
        return _wrap(function(*_unwrap(args, strict), **_unwrap(kwargs, strict)))

    return wrapped


def _device_isin(element, test_elements, assume_unique=False, invert=False):
    # cupy/_logic/truth.py: ``element.ravel()`` (AttributeError for a list),
    # then an ElementwiseKernel that rejects non-cupy operands.
    flat_element = element.ravel()
    flat_test = test_elements.ravel()
    for operand in (flat_element, flat_test):
        if not isinstance(operand, _DeviceArray):
            msg = f"Unsupported type {type(operand)}"
            raise TypeError(msg)
    return _wrap(np.isin(flat_element._array, flat_test._array, invert=invert)).reshape(
        element.shape
    )


def _device_take(a, indices, axis=None, out=None):
    # cupy.take dispatches to ``a.take``; a host ``a`` reaches NumPy, which
    # cannot convert device indices.
    return a.take(indices, axis, out)


class _DeviceNamespace:
    """``cupy``-like namespace view over a NumPy module."""

    ndarray = _DeviceArray

    def __init__(self, module, name):
        self._module = module
        self.__name__ = name

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name == "isin":
            return _device_isin
        if name == "take":
            return _device_take
        attribute = getattr(self._module, name)
        if isinstance(attribute, types.ModuleType):
            return _DeviceNamespace(attribute, f"{self.__name__}.{name}")
        if isinstance(attribute, type):
            return attribute  # dtypes, finfo, LinAlgError
        if callable(attribute):
            return _wrap_function(attribute, name)
        return attribute  # pi, nan, newaxis


@pytest.fixture
def xp(monkeypatch, backend_modules):
    """Swap every package module's ``xp``, and the FFT, signal, and sparse
    routines it took from ``_backend``, for the device emulation."""
    namespace = _DeviceNamespace(np, "cupy")
    # Match routines by identity so aliases (``detrend as _backend_detrend``)
    # are swapped too.
    routines = {
        id(getattr(_backend, name)): name
        for name in _backend.__all__
        if name not in ("xp", "ON_GPU")
    }
    for module in backend_modules:
        if module.xp is not np:
            pytest.skip("the emulation replaces the NumPy backend only")
        monkeypatch.setattr(module, "xp", namespace)
        for attribute, value in list(vars(module).items()):
            if id(value) in routines:
                monkeypatch.setattr(
                    module, attribute, _wrap_function(value, routines[id(value)])
                )
    return namespace


def _coefficients(rng, shape=(1, 4, 3, 16, 3)):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_emulation_reproduces_the_cupy_restrictions(xp):
    device = xp.asarray(np.ones(3))
    assert isinstance(device, xp.ndarray)
    with pytest.raises(TypeError, match="Implicit conversion"):
        np.asarray(device)
    with pytest.raises(TypeError, match="Unsupported type"):
        xp.isfinite(np.ones(3))
    with pytest.raises(TypeError, match="Unsupported type"):
        device + np.ones(3)
    with pytest.raises(AttributeError):
        xp.isin([0, 1], device)
    with pytest.raises(TypeError, match="Unsupported type"):
        xp.isin(np.arange(3), device)
    with pytest.raises(TypeError, match="where"):
        xp.divide(device, device, where=device > 0)
    assert isinstance(device.get(), np.ndarray)
    assert isinstance(xp.sum(device), xp.ndarray)  # reductions stay on device


def test_host_coefficients_are_moved_to_the_device(xp):
    """The first device operation on the coefficients must not see a bare
    NumPy array: ``Connectivity(host_array)`` has to convert it first."""
    connectivity = Connectivity(_coefficients(np.random.default_rng(0)))
    assert isinstance(connectivity._fourier_coefficients, xp.ndarray)
    power = connectivity.power()
    coherence = connectivity.magnitude_squared_coherence()
    assert isinstance(power, np.ndarray)
    assert np.isfinite(power).all()
    assert isinstance(coherence, np.ndarray)
    assert np.isfinite(coherence[..., 0, 1]).all()


def test_host_frequencies_are_moved_to_the_device(xp):
    """Host ``frequencies`` with device coefficients: the stored coordinate must
    live on the device, or ``frequencies`` indexes a NumPy array with a device
    index."""
    coefficients = _coefficients(np.random.default_rng(1))
    host_frequencies = np.fft.fftfreq(16, d=1 / 100.0)
    connectivity = Connectivity(xp.asarray(coefficients), frequencies=host_frequencies)
    np.testing.assert_array_equal(connectivity.frequencies, np.abs(host_frequencies[:9]))
    np.testing.assert_array_equal(connectivity.all_frequencies, host_frequencies)


@pytest.mark.parametrize("labels", [["a", "a", "b"], np.array([0, 0, 1])])
def test_canonical_coherence_accepts_host_group_labels(xp, labels):
    """Group membership is resolved on the host; the device coefficients must
    be indexed with device index arrays, not ``xp.isin`` over host labels."""
    connectivity = Connectivity(xp.asarray(_coefficients(np.random.default_rng(2))))
    values, unique_labels = connectivity.canonical_coherence(labels)
    assert isinstance(values, np.ndarray)
    assert np.isfinite(values[..., 0, 1]).all()
    np.testing.assert_array_equal(unique_labels, np.unique(labels))


def test_reassigned_coefficients_keep_the_time_coordinate_on_the_host(xp):
    """``time`` is a host coordinate at construction; the geometry reset on
    reassignment must keep it on the host, so ``np.asarray(conn.time)`` works."""
    rng = np.random.default_rng(3)
    connectivity = Connectivity(xp.asarray(_coefficients(rng)))
    with pytest.warns(UserWarning, match="changed the FFT/time geometry"):
        connectivity.fourier_coefficients = xp.asarray(_coefficients(rng, (2, 4, 3, 8, 3)))
    np.testing.assert_array_equal(np.asarray(connectivity.time), [0, 1])
    assert connectivity.frequencies.shape == (5,)


def test_backend_modules_include_every_array_module(backend_modules):
    """Discovery finds the modules that compute with ``xp``."""
    names = {module.__name__ for module in backend_modules}
    assert {
        "spectral_connectivity._array_utils",
        "spectral_connectivity._granger",
        "spectral_connectivity._multivariate",
        "spectral_connectivity.connectivity",
        "spectral_connectivity.minimum_phase_decomposition",
        "spectral_connectivity.transforms",
    } <= names


def test_wilson_factorization_of_real_signals_runs_on_the_device(xp, monkeypatch):
    """Directed measures on real-valued signals stay on the device.

    Their cross-spectra are conjugate-symmetric, so the Wilson factorization
    iterates on the non-negative frequencies with real FFTs, which the ``xp``
    fixture routes through the emulation so a host array reaching them fails here.
    """
    rng = np.random.default_rng(4)
    coefficients = scipy.fft.fft(rng.standard_normal((1, 6, 3, 32, 3)), axis=-2)
    cross_spectrum = Connectivity(coefficients)._expectation_cross_spectral_matrix()
    assert minimum_phase_decomposition._is_conjugate_symmetric(cross_spectrum)

    device_granger = Connectivity(coefficients).pairwise_spectral_granger_prediction()
    monkeypatch.undo()
    host_granger = Connectivity(coefficients).pairwise_spectral_granger_prediction()

    assert isinstance(device_granger, np.ndarray)
    np.testing.assert_array_equal(device_granger, host_granger)


def test_multitaper_transform_runs_on_the_device(xp):
    """The transform's FFT and detrend come from ``_backend``; the ``xp`` fixture
    emulates them, so the whole Multitaper-to-Connectivity path stays on the
    device."""
    from spectral_connectivity import Multitaper, transforms

    assert transforms.fft is not _backend.fft

    rng = np.random.default_rng(6)
    multitaper = Multitaper(
        rng.standard_normal((256, 3, 2)), sampling_frequency=256, detrend_type="linear"
    )
    assert isinstance(multitaper.fft(), _DeviceArray)
    coherence = Connectivity.from_transform(multitaper).magnitude_squared_coherence()
    assert isinstance(coherence, np.ndarray)  # public results come back to the host
    assert np.isfinite(coherence[..., 0, 1]).all()


def test_artifact_samples_run_on_the_device(xp, monkeypatch):
    """The mask, the zero-filled samples, the drop weights, and the measures
    that count each bin's kept observations (the jackknife among them, also
    reduced to frequency bands, with its replicates) stay on the device and
    match the host."""
    from spectral_connectivity import Multitaper

    rng = np.random.default_rng(11)
    time_series = rng.standard_normal((200, 4, 2))
    time_series[60, 1, 0] = np.nan
    measures = (
        "pairwise_phase_consistency",
        "debiased_squared_phase_lag_index",
        "debiased_squared_weighted_phase_lag_index",
        "canonical_coherence",
    )

    def compute():
        multitaper = Multitaper(
            time_series, 200, n_time_samples_per_window=50, artifact_samples="nonfinite"
        )
        connectivity = Connectivity.from_transform(multitaper)
        results = {
            measure: (
                connectivity.canonical_coherence(["a", "b"])[0]
                if measure == "canonical_coherence"
                else getattr(connectivity, measure)()
            )
            for measure in measures
        }
        results["n_valid_observations"] = connectivity.n_valid_observations
        results["jackknife"] = connectivity.jackknife(
            "magnitude_squared_coherence", leave_out="observation"
        ).standard_error
        bands = {"low": (10, 40), "high": (42, 90)}
        for method, frequency_reduction in (
            ("magnitude_squared_coherence", "mean"),
            ("power", "integral"),
        ):
            band_interval = connectivity.jackknife(
                method,
                leave_out="trial",
                frequency_bands=bands,
                frequency_reduction=frequency_reduction,
                keep_replicates=True,
            )
            results[f"jackknife_bands_{method}"] = band_interval.standard_error
            results[f"jackknife_replicates_{method}"] = band_interval.replicates
        results["delay"] = connectivity.group_delay()[0]
        return multitaper, results

    multitaper, on_device = compute()
    assert isinstance(multitaper.fft(), _DeviceArray)
    assert isinstance(multitaper.observation_weights, _DeviceArray)
    monkeypatch.undo()  # back to the NumPy backend for the reference
    _, host = compute()
    for name, value in on_device.items():
        assert isinstance(value, np.ndarray), name
        np.testing.assert_allclose(value, host[name], rtol=1e-12, equal_nan=True, err_msg=name)


@pytest.mark.parametrize("taper_weighting", ["uniform", "eigen", "adaptive"])
def test_missing_data_tapers_run_on_the_device(xp, monkeypatch, taper_weighting):
    """The missing-data tapers (computed on the host), their coefficients,
    weights, and taper counts reach the device and match the host."""
    from spectral_connectivity import Multitaper

    rng = np.random.default_rng(12)
    time_series = rng.standard_normal((200, 4, 2))
    time_series[60:64, 1, 0] = np.nan
    time_series[[110, 112, 130], 2, 1] = np.nan

    def compute():
        multitaper = Multitaper(
            time_series,
            200,
            n_time_samples_per_window=50,
            artifact_samples="nonfinite",
            artifact_handling="missing_data_tapers",
            taper_weighting=taper_weighting,
            detrend_type="linear",
        )
        connectivity = Connectivity.from_transform(multitaper)
        return multitaper, {
            "fft": multitaper.fft(),
            "pairwise_phase_consistency": connectivity.pairwise_phase_consistency(),
            "n_valid_observations": connectivity.n_valid_observations,
        }

    multitaper, on_device = compute()
    assert isinstance(on_device.pop("fft"), _DeviceArray)
    assert isinstance(multitaper.observation_weights, _DeviceArray)
    monkeypatch.undo()  # back to the NumPy backend for the reference
    _, host = compute()
    host.pop("fft")
    for name, value in on_device.items():
        assert isinstance(value, np.ndarray), name
        np.testing.assert_allclose(value, host[name], rtol=1e-12, equal_nan=True, err_msg=name)
    assert (host["n_valid_observations"][1:3, 0] < 20).all()  # tapers were dropped


@pytest.mark.parametrize("line_significance_threshold", [None, 1e-3])
def test_line_removal_and_the_harmonic_f_test_run_on_the_device(
    xp, line_significance_threshold
):
    """The line fit's small tables are built on the host and the windows stay
    on the device; the harmonic F-test returns host arrays."""
    from spectral_connectivity import Multitaper

    time = np.arange(512) / 256
    signals = np.random.default_rng(7).standard_normal((512, 2, 2))
    signals += np.cos(2 * np.pi * 60 * time)[:, np.newaxis, np.newaxis]
    multitaper = Multitaper(
        signals,
        sampling_frequency=256,
        time_window_duration=1.0,
        line_frequencies=[60.0],
        line_significance_threshold=line_significance_threshold,
    )
    assert isinstance(multitaper.fft(), _DeviceArray)
    result = multitaper.harmonic_f_test()
    assert isinstance(result.f_statistic, np.ndarray)
    assert np.isfinite(result.f_statistic[:, :, result.frequencies == 30.0]).all()


def test_phase_lag_family_runs_on_the_device(xp, monkeypatch):
    """The phase-lag tile loop (ufunc ``out=``, ``count_nonzero`` over an axis
    tuple, ``einsum``) runs on device arrays and matches the host result."""
    measures = (
        "phase_lag_index",
        "weighted_phase_lag_index",
        "directed_phase_lag_index",
        "debiased_squared_phase_lag_index",
        "debiased_squared_weighted_phase_lag_index",
    )
    # Enough observations that the first measure reduces all four moments.
    coefficients = _coefficients(
        np.random.default_rng(9), shape=(1, PHASE_LAG_ALL_MOMENTS_MIN_OBSERVATIONS, 1, 16, 3)
    )
    device = Connectivity(xp.asarray(coefficients))
    with patch.object(
        device, "_reduce_phase_lag_tile", wraps=device._reduce_phase_lag_tile
    ) as reduce_tile:
        on_device = {measure: getattr(device, measure)() for measure in measures}
    assert reduce_tile.call_count == 1
    assert isinstance(reduce_tile.call_args.args[0], xp.ndarray)

    monkeypatch.undo()  # back to the NumPy backend for the reference
    host = Connectivity(coefficients)
    for measure in measures:
        assert isinstance(on_device[measure], np.ndarray)
        np.testing.assert_array_equal(on_device[measure], getattr(host, measure)())


def test_weighted_phase_lag_family_runs_on_the_device(xp, monkeypatch):
    """With observation weights each moment is a weighted expectation of a
    per-observation function of Im(S); that path also runs on device arrays."""
    # The debiased measures reject non-uniform weights, so they are not here.
    measures = ("phase_lag_index", "weighted_phase_lag_index", "directed_phase_lag_index")
    rng = np.random.default_rng(10)
    coefficients = _coefficients(rng, shape=(1, 8, 1, 16, 3))
    weights = rng.uniform(0.5, 1.5, size=(1, 8, 1, 16, 1))
    device = Connectivity(xp.asarray(coefficients), observation_weights=xp.asarray(weights))
    on_device = {measure: getattr(device, measure)() for measure in measures}

    monkeypatch.undo()  # back to the NumPy backend for the reference
    host = Connectivity(coefficients, observation_weights=weights)
    for measure in measures:
        assert isinstance(on_device[measure], np.ndarray)
        np.testing.assert_allclose(on_device[measure], getattr(host, measure)(), rtol=1e-12)


def test_partial_coherence_shrinkage_runs_on_the_device(xp, monkeypatch):
    """The ``"auto"`` intensity (one observation layout, a real and a complex
    matmul, the in-place conjugate, uniform weights) and the shrunk inverse run
    on device arrays and match the host result."""
    rng = np.random.default_rng(11)
    coefficients = _coefficients(rng, shape=(2, 6, 2, 16, 4))
    weights = np.full((2, 6, 2, 16, 1), 0.5)

    def run(asarray):
        connectivity = Connectivity(
            asarray(coefficients),
            expectation_type="time_tapers",
            observation_weights=asarray(weights),
        )
        return (
            connectivity.partial_coherence_shrinkage(),
            connectivity.partial_coherence(shrinkage="auto"),
            connectivity.partial_coherence(shrinkage=0.3),
        )

    on_device = run(xp.asarray)
    monkeypatch.undo()  # back to the NumPy backend for the reference
    for actual, reference in zip(on_device, run(np.asarray), strict=True):
        assert isinstance(actual, np.ndarray)
        np.testing.assert_allclose(actual, reference, rtol=1e-12, equal_nan=True)


def test_fourier_connectivity_accepts_device_frequencies_and_time(xp, monkeypatch):
    """On the GPU, ``Multitaper.frequencies`` and ``.time`` are device arrays;
    passing them straight to ``fourier_connectivity`` must not convert them
    implicitly to NumPy."""
    from spectral_connectivity import fourier_connectivity

    coefficients = _coefficients(np.random.default_rng(11), shape=(2, 4, 3, 16, 3))
    frequencies = np.fft.fftfreq(16, d=1 / 100.0)
    time = np.array([0.0, 0.5])
    on_device = fourier_connectivity(
        xp.asarray(coefficients),
        frequencies=xp.asarray(frequencies),
        time=xp.asarray(time),
        method="magnitude_squared_coherence",
    )

    monkeypatch.undo()  # back to the NumPy backend for the reference
    host = fourier_connectivity(
        coefficients, frequencies=frequencies, time=time, method="magnitude_squared_coherence"
    )
    np.testing.assert_array_equal(on_device.time, time)
    np.testing.assert_allclose(on_device.values, host.values, rtol=1e-12)


def test_minimum_phase_decomposition_accepts_host_arrays(xp, monkeypatch):
    """The module-level Wilson factorization takes a host (NumPy) cross-spectrum
    on the device backend, as the Connectivity entry points do."""
    rng = np.random.default_rng(12)
    mixing = rng.standard_normal((2, 2))
    cross_spectrum = np.tile(mixing @ mixing.T + 2 * np.eye(2), (1, 32, 1, 1)).astype(complex)
    factor = minimum_phase_decomposition.minimum_phase_decomposition(cross_spectrum)
    assert isinstance(factor, xp.ndarray)

    monkeypatch.undo()  # back to the NumPy backend for the reference
    np.testing.assert_allclose(
        factor.get(),
        minimum_phase_decomposition.minimum_phase_decomposition(cross_spectrum),
        rtol=1e-12,
    )


def test_var_spectrum_runs_on_the_device(xp, monkeypatch):
    """VARSpectrum builds its coefficients with the backend's FFT and linear
    algebra, and the directed measures of them stay on the device."""
    from spectral_connectivity import VARSpectrum

    coefficients = np.stack([np.array([[0.5, 0.0], [0.4, 0.5]]), -0.6 * np.eye(2)])
    noise_covariance = np.array([[1.0, 0.3], [0.3, 2.0]])

    def compute():
        var = VARSpectrum(coefficients, noise_covariance, sampling_frequency=100)
        connectivity = Connectivity.from_transform(var)
        return var.fft(), connectivity.pairwise_spectral_granger_prediction()

    device_fft, device_granger = compute()
    assert isinstance(device_fft, _DeviceArray)
    monkeypatch.undo()
    host_fft, host_granger = compute()
    np.testing.assert_array_equal(device_fft.get(), host_fft)
    np.testing.assert_array_equal(device_granger, host_granger)


@pytest.mark.parametrize(
    ("kind", "measure"),
    [
        ("trial_shuffle", "magnitude_squared_coherence"),
        ("phase_rotation", "magnitude_squared_coherence"),
        ("conjugation", "magnitude_squared_coherence"),
        ("phase_rotation", "pairwise_spectral_granger_prediction"),
    ],
)
def test_surrogate_test_runs_on_the_device(xp, monkeypatch, kind, measure):
    """Surrogates are drawn on the host and applied to device coefficients;
    the p-values match the host computation exactly (same random numbers),
    including a Wilson-factorized directed measure on rotated real signals."""
    rng = np.random.default_rng(13)
    if "granger" in measure:
        # Coefficients of real signals, whose rotated surrogates stay
        # conjugate-symmetric and keep the factorization's real-FFT path.
        coefficients = scipy.fft.fft(rng.standard_normal((2, 6, 3, 16, 3)), axis=-2)
    else:
        coefficients = _coefficients(rng, shape=(2, 6, 3, 16, 3))
    extra = {"half_bandwidth": 0.07} if kind == "phase_rotation" else {}
    kwargs = {"kind": kind, "n_surrogates": 9, "random_state": 0, **extra}
    on_device = Connectivity(xp.asarray(coefficients)).surrogate_test(measure, **kwargs)

    monkeypatch.undo()  # back to the NumPy backend for the reference
    host = Connectivity(coefficients).surrogate_test(measure, **kwargs)
    assert isinstance(on_device.p_value, np.ndarray)
    np.testing.assert_array_equal(on_device.p_value, host.p_value)
    np.testing.assert_array_equal(on_device.fwer_p_value, host.fwer_p_value)


def test_surrogate_test_with_observation_weights_runs_on_the_device(xp, monkeypatch):
    """Weighted unit counting in surrogate_test transfers counts via to_numpy
    and matches the host result on the emulated device backend."""
    rng = np.random.default_rng(14)
    coefficients = _coefficients(rng, shape=(2, 6, 3, 16, 2))
    weights = np.ones((2, 6, 3, 16, 1))
    weights[0, 1:] = 0.0
    kwargs = {"kind": "conjugation", "n_surrogates": 5, "random_state": 0}
    with pytest.warns(UserWarning, match="observation_weights leave fewer than 2 independent"):
        on_device = Connectivity(
            xp.asarray(coefficients), observation_weights=xp.asarray(weights)
        ).surrogate_test("imaginary_coherence", **kwargs)

    monkeypatch.undo()
    with pytest.warns(UserWarning, match="observation_weights leave fewer than 2 independent"):
        host = Connectivity(coefficients, observation_weights=weights).surrogate_test(
            "imaginary_coherence", **kwargs
        )
    assert np.isnan(on_device.p_value[0]).all()
    np.testing.assert_array_equal(on_device.p_value, host.p_value)
    np.testing.assert_array_equal(on_device.fwer_p_value, host.fwer_p_value)


def test_undeclared_rfft_is_reported_on_the_device(xp):
    """The message is built without converting device values implicitly."""
    signals = np.random.default_rng(31).standard_normal((1, 4, 1, 100, 2))
    with pytest.warns(UserWarning, match="look one-sided"):
        Connectivity(xp.asarray(np.fft.rfft(signals, axis=-2)))
