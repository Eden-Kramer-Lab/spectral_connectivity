"""Frequency cropping, decimation, and band reduction of labeled results."""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, NamedTuple

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from spectral_connectivity._measure_registry import (
    _FREQUENCY_RANGE_MEASURES,
    _listed,
    _reduces_frequency,
)
from spectral_connectivity._provenance import _canonical_json, _with_frequency_grid_metadata
from spectral_connectivity.connectivity import (
    _GRID_SPACING_RTOL,
    _bins_on_bounds,
    _frequency_interval_mask,
    _FrequencySelection,
    _last_place,
)
from spectral_connectivity.utils import (
    _validated_flag,
    is_positive_integer,
    stacklevel_outside_package,
)

# The bins ``frequency_range`` selects on a grid left uncropped, as a mask over
# that grid, and the range's bounds.
_KeptBins = tuple[NDArray[np.bool_], tuple[float, float]]


def _band_integration_weights(
    frequencies: NDArray[np.floating],
    low: float,
    high: float,
    nyquist_frequency: float | None,
    kept: _KeptBins | None = None,
) -> NDArray[np.floating]:
    """Width of each bin's frequency cell that lies inside ``[low, high]``.

    Bin ``k`` owns the cell between the midpoints to its neighbours (the outer
    cells extend half a spacing, and never below 0 Hz on a non-negative grid),
    so ``sum(weights * density)`` integrates a piecewise-constant density
    exactly: any band edges, one-bin bands, and bands that tile additively.

    A grid anchored at 0 Hz is the one-sided spectrum of a real signal. Its DC
    and Nyquist bins are not doubled by the folding convention because each is
    its own mirror image (0 Hz) or alias (Nyquist), so their cells are folded
    onto the grid -- ``[0, spacing / 2]`` and ``[f_last - spacing / 2, f_last]``
    -- and weighted twice. Each edge bin then still contributes a full spacing
    of power and a band covering every bin integrates to
    ``sum(density) * spacing`` (Parseval). Only a bin at ``nyquist_frequency``
    is folded at the top: an odd-length FFT has no Nyquist bin, and after
    cropping the last bin is an ordinary interior bin whose density is already
    doubled. The last bin is at ``nyquist_frequency`` by the rule that places a
    bin on a band's bound (:func:`_frequency_interval_mask`), so a coordinate
    stored as float32 still has its Nyquist bin.

    ``kept`` limits the band to the span of the range and the cells of the
    bins ``frequency_range`` selects, whichever reaches further at each end.
    The cells are those of this uncropped grid. A crop would drop the part of
    the band that lies inside the range but in the cell of a bin just outside
    it, so a band inside the range integrates the same with and without the
    range.
    """
    midpoints = (frequencies[1:] + frequencies[:-1]) / 2
    lower = np.concatenate(
        ([frequencies[0] - (frequencies[1] - frequencies[0]) / 2], midpoints)
    )
    upper = np.concatenate(
        (midpoints, [frequencies[-1] + (frequencies[-1] - frequencies[-2]) / 2])
    )
    scale = np.ones(frequencies.shape)
    if frequencies[0] >= 0:
        lower = np.maximum(lower, 0.0)
    if frequencies[0] == 0.0:
        scale[0] = 2.0
    # The last bin and its neighbour are all the rule needs.
    if (
        nyquist_frequency is not None
        and _bins_on_bounds(frequencies[-2:], (nyquist_frequency,))[0][-1]
    ):
        upper[-1] = frequencies[-1]
        scale[-1] = 2.0
    if kept is not None:
        in_range, (range_low, range_high) = kept
        selected = np.flatnonzero(in_range)
        low = max(low, min(range_low, lower[selected[0]]))
        high = min(high, max(range_high, upper[selected[-1]]))
    weights: NDArray[np.floating] = scale * np.clip(
        np.minimum(upper, high) - np.maximum(lower, low), 0.0, None
    )
    return weights


# How far a step may be from a whole number of the smallest steps, in smallest
# steps, for the grid still to be read as an FFT's. Wide, because taking an FFT's
# bins for others integrates its last cell wrongly, while the reverse only
# refuses: bins rounded to a tenth of their spacing are still an FFT's.
_FFT_STEP_TOLERANCE = 0.1


def _may_be_fft_bins(frequencies: NDArray[np.floating]) -> bool:
    """Whether a frequency grid may hold an FFT's bins, the last its Nyquist bin.

    An FFT's bins are evenly spaced, and with some of them removed (line noise)
    every step between neighbours is a whole number of the smallest one. The
    steps of other grids, a wavelet transform's log-spaced frequencies say, are
    not. A few such frequencies can pass for an FFT's (10, 20, 40 and 80 Hz),
    and an FFT's bins thinned until no two neighbours are left can fail to.

    Parameters
    ----------
    frequencies : NDArray[floating], shape (n_frequencies,)
        Distinct frequencies, at least two.
    """
    steps = np.diff(np.sort(frequencies.astype(float)))
    # The mean of the single steps: one alone carries its bins' rounding.
    n_steps = steps / steps[steps < 1.5 * steps.min()].mean()
    return bool(np.all(np.abs(n_steps - np.round(n_steps)) <= _FFT_STEP_TOLERANCE))


def _refuse_bands_in_the_last_cell(
    frequencies: NDArray[np.floating],
    frequency_bands: Mapping[str, tuple[float, float]],
    *,
    kept: _KeptBins | None = None,
    source: str,
    remedy: str,
) -> None:
    """Refuse integral bands that take any of the last bin's cell, for a grid
    of which nothing says whether that bin is the Nyquist bin.

    The integral folds the cell of the Nyquist bin, which only an even FFT
    length has, so the last cell holds twice the band power for an even length
    that it holds for an odd one. A band whose bound lies on the cell's edge,
    by the rule that places a bin on a band's bound
    (:func:`_frequency_interval_mask`), takes none of it.

    Parameters
    ----------
    frequencies : NDArray[floating], shape (n_frequencies,)
        The grid, of at least two bins.
    frequency_bands : mapping of str to (float, float)
        Valid bands.
    kept : tuple, optional
        See :func:`_band_integration_weights`.
    source : str
        What records no Nyquist frequency, for the message.
    remedy : str
        What to do instead of ending the band below the cell, for the message.
    """
    spacing = float(frequencies[-1] - frequencies[-2])
    allowance = _GRID_SPACING_RTOL * spacing + 2 * float(_last_place(frequencies[-1]))
    reaching = [
        name
        for name, (low, high) in frequency_bands.items()
        if _band_integration_weights(frequencies, low, high, None, kept)[-1]
        > allowance + 2 * float(_last_place(high))
    ]
    if not reaching:
        return
    last_cell = float(frequencies[-2] + frequencies[-1]) / 2
    msg = (
        f"frequency_reduction='integral' cannot integrate "
        f"band{'s' if len(reaching) > 1 else ''} "
        f"{', '.join(repr(name) for name in reaching)}: the band reaches the cell "
        f"of the last frequency bin ({float(frequencies[-1])!r}), above "
        f"{last_cell!r}, and {source} no Nyquist frequency. The integral folds the "
        "cell of the Nyquist bin, which the last bin of an FFT is for an even "
        "length and is not for an odd one, so the cell holds twice the band power "
        "in one case that it holds in the other. "
        f"{remedy}, or end the band at or below {last_cell!r}."
    )
    raise ValueError(msg)


# On every result of the 3.x wrappers and each of its variables, which record
# their grid's Nyquist frequency whenever it is known.
_WRAPPER_RESULT_ATTR = "output_schema_version"


def _recorded_nyquist_frequency(attrs: Mapping[Any, Any]) -> float | None:
    """The Nyquist frequency recorded in a result's or variable's attributes."""
    nyquist_frequency = attrs.get("nyquist_frequency", attrs.get("mt_nyquist_frequency"))
    return None if nyquist_frequency is None else float(nyquist_frequency)


def _nyquist_frequency(
    attrs: Mapping[Any, Any], frequencies: NDArray[np.floating] | None
) -> float | None:
    """The Nyquist frequency of a one-sided spectrum, if known.

    ``attrs`` are a result's attributes and ``frequencies`` its grid as
    computed. A result records ``nyquist_frequency`` (or, from 2.x,
    ``mt_nyquist_frequency``) when its sampling rate or normalized grid is
    known, or its coefficients are two-sided, whose length places it; the
    grid has a bin there only for an even FFT length. A result of the 3.x
    wrappers without that record comes from one-sided coefficients of no
    known rate, and nothing says whether its last bin is the Nyquist bin
    (:func:`_require_known_last_cell` refuses the integrals that depend on
    it). Any other result without it says nothing about its grid, and one
    anchored at 0 is taken to be a complete one-sided spectrum whose last bin
    is Nyquist. Only the grid as computed can say so: cropping or decimating
    it makes an interior bin the last one, so pass the grid before either.
    """
    nyquist_frequency = _recorded_nyquist_frequency(attrs)
    if nyquist_frequency is not None:
        return nyquist_frequency
    if frequencies is None or _WRAPPER_RESULT_ATTR in attrs:
        return None
    if frequencies.ndim != 1 or frequencies.size < 2 or frequencies[0] != 0.0:
        return None
    return float(frequencies[-1])


# ``long_name`` of a spectral density integrated over a band.
_BAND_INTEGRAL_LONG_NAMES = {
    "power": "Band power",
    "cross_spectral_density": "Band cross-power",
}

# What a band value is, by reduction. A reduced variable's ``interpretation``
# and ``formula`` describe one frequency bin, so the reduction is named in
# them; its range, sign convention, quantity, and diagonal policy hold of the
# band values as they are (a mean or integral of values within a range stays
# within it, and a NaN or constant diagonal stays one).
_BAND_VALUE_DESCRIPTIONS = {
    "mean": "the mean over the band's frequency bins",
    "circular_mean": (
        "the circular mean (the angle of the mean unit phasor) over the band's frequency bins"
    ),
    "complex_mean": "the complex (vector) mean over the band's frequency bins",
    "integral": "the integral over the band",
}


# The reduced values' name while their coordinates are attached.
_REDUCED_VARIABLE = "<band-reduced values>"


class _BandBins(NamedTuple):
    """The bins one band reads and, for an integral, their weights.

    ``bins`` holds the indices of the bins on the grid; ``weights``, the width
    of each one's cell inside the band (see :func:`_band_integration_weights`),
    is ``None`` for a mean.
    """

    bins: NDArray[np.intp]
    weights: NDArray[np.floating] | None


def _validate_frequency_reduction(frequency_reduction: object) -> None:
    """Raise ``ValueError`` unless it names a band reduction."""
    if frequency_reduction not in ("mean", "integral"):
        msg = f"frequency_reduction must be 'mean' or 'integral', got {frequency_reduction!r}."
        raise ValueError(msg)


def _band_masks(
    frequencies: NDArray[np.floating],
    frequency_bands: Mapping[str, tuple[float, float]],
    *,
    frequency_reduction: str,
    kept: _KeptBins | None = None,
) -> list[tuple[NDArray[np.bool_], tuple[float, float]]]:
    """Validate a band request on a frequency grid; each band's bins and bounds.

    The one validation of ``frequency_bands`` and ``frequency_reduction`` for
    :func:`frequency_band_reduce`, the wrappers, and
    ``Connectivity.jackknife`` (an integral also needs
    :func:`_require_bin_widths`). Each band's bins are those
    :func:`_frequency_interval_mask` places in ``[low, high]``, both endpoints
    included, among the bins ``kept`` selects (every bin without it).

    Parameters
    ----------
    frequencies : NDArray[floating], shape (n_frequencies,)
        The grid the bands select from.
    frequency_bands : mapping of str to (float, float)
        Band names and their ``(low, high)`` bounds in the grid's units.
    frequency_reduction : {"mean", "integral"}
    kept : tuple, optional
        See :func:`_band_integration_weights`.

    Returns
    -------
    list of (NDArray[bool], (float, float))
        One ``(mask, bounds)`` per band, in the mapping's order: the mask has
        shape ``(n_frequencies,)``, and the bounds are as resolved by
        :func:`_frequency_interval_mask`.
    """
    _validate_frequency_reduction(frequency_reduction)
    if not isinstance(frequency_bands, Mapping) or len(frequency_bands) == 0:  # type: ignore[redundant-expr]  # user input
        msg = "frequency_bands must be a non-empty mapping of names to bounds."
        raise ValueError(msg)

    if frequencies.ndim != 1 or frequencies.size == 0:
        msg = "frequency must be a non-empty one-dimensional coordinate."
        raise ValueError(msg)
    if not np.all(np.isfinite(frequencies)):
        msg = "frequency must contain only finite values."
        raise ValueError(msg)
    if frequencies.size > 1 and not np.all(np.diff(frequencies) > 0):
        msg = "frequency must be strictly increasing for band reduction."
        raise ValueError(msg)

    band_names = list(frequency_bands)
    if len(set(band_names)) != len(band_names) or not all(
        isinstance(name, str) and name  # type: ignore[redundant-expr]  # user input
        for name in band_names
    ):
        msg = "band names must be unique, non-empty strings."
        raise ValueError(msg)

    in_range = np.ones(frequencies.shape, dtype=bool) if kept is None else kept[0]
    band_masks_and_bounds = []
    for name, bounds in frequency_bands.items():
        kept_mask, band_bounds = _frequency_interval_mask(
            f"Band {name!r}", bounds, frequencies[in_range]
        )
        mask = np.zeros(frequencies.shape, dtype=bool)
        mask[in_range] = kept_mask
        band_masks_and_bounds.append((mask, band_bounds))
    return band_masks_and_bounds


def _require_bin_widths(
    frequencies: NDArray[np.floating], frequency_reduction: str, kept: _KeptBins | None
) -> None:
    """Refuse an integral over a grid of one bin (of the bins ``kept`` selects).

    A bin's width is the distance to its neighbours.
    """
    n_bins = frequencies.size if kept is None else np.count_nonzero(kept[0])
    if frequency_reduction == "integral" and n_bins < 2:
        msg = (
            "frequency_reduction='integral' needs at least two frequency bins to "
            "know their widths."
        )
        raise ValueError(msg)


def _band_reduction(
    measure: str,
    frequency_reduction: str,
    *,
    circular: bool | None,
    units: object,
    is_complex: bool,
) -> str:
    """How a measure's bins combine into a band value: a key of
    ``_BAND_VALUE_DESCRIPTIONS``.

    An integral is defined only for the spectral densities ``power`` and
    ``cross_spectral_density``. A mean is circular for a phase
    (``coherence_phase`` or ``units == "rad"``, unless ``circular`` says
    otherwise), and complex (vector) for a complex measure.
    """
    if frequency_reduction == "integral":
        if measure not in _BAND_INTEGRAL_LONG_NAMES:
            msg = (
                "frequency_reduction='integral' is defined only for power and "
                "cross_spectral_density; use frequency_reduction='mean' for "
                f"{measure or 'this result'!r}."
            )
            raise ValueError(msg)
        return "integral"
    if circular if circular is not None else measure == "coherence_phase" or units == "rad":
        return "circular_mean"
    return "complex_mean" if is_complex else "mean"


def _reduce_band(
    values: NDArray[Any],
    axis: int,
    *,
    reduction: str,
    weights: NDArray[np.floating] | None,
) -> NDArray[Any]:
    """One band's value from its bins along ``axis``, which is removed.

    Parameters
    ----------
    values : NDArray, shape (..., n_band_bins, ...)
        The bins of :class:`_BandBins` ``bins``, on ``axis``.
    axis : int
    reduction : str
        From :func:`_band_reduction`.
    weights : NDArray[floating], shape (n_band_bins,), optional
        The integral weights, given exactly when ``reduction == "integral"``.

    Returns
    -------
    NDArray
        ``values`` without ``axis``. NaN wherever any of the band's bins is
        NaN: skipping it would reduce a different set of bins at each
        position.
    """
    # A NaN bin propagates through each reduction.
    if weights is not None:
        # The contraction ``xarray.dot`` makes, so labeled and array results agree.
        integral: NDArray[Any] = np.einsum(
            "...a,...a->...", np.moveaxis(values, axis, -1), weights
        )
        return integral
    if reduction == "circular_mean":
        # The angle of the mean unit phasor: phases near -pi and +pi do not
        # cancel toward 0.
        return np.angle(np.mean(np.exp(1j * values), axis=axis))
    return np.mean(values, axis=axis)


@dataclass(frozen=True)
class _BandReducer:
    """Replaces a frequency axis with a band axis: see :func:`_band_reducer`.

    ``bands`` are the bins each band reads (and an integral's weights),
    ``bounds`` each band's ``(low, high)`` as resolved, ``reduction`` a key of
    ``_BAND_VALUE_DESCRIPTIONS``, and ``n_frequencies`` the length of the grid
    the bands select from.
    """

    bands: tuple[_BandBins, ...]
    bounds: tuple[tuple[float, float], ...]
    reduction: str
    n_frequencies: int

    @property
    def bins(self) -> NDArray[np.intp]:
        """The bins of the grid any band reads, sorted."""
        return np.unique(np.concatenate([band.bins for band in self.bands]))

    def of_bins(self, bins: NDArray[np.intp]) -> "_BandReducer":
        """This reduction for values that hold only ``bins`` of the grid.

        ``bins`` are sorted and include every bin the bands read (:attr:`bins`).
        """
        return replace(
            self,
            bands=tuple(
                _BandBins(np.searchsorted(bins, band.bins), band.weights)
                for band in self.bands
            ),
            n_frequencies=bins.size,
        )

    def __call__(self, values: Any, axis: int) -> Any:
        """``values`` with its frequency axis ``axis`` replaced by the bands.

        Parameters
        ----------
        values : array, shape (..., n_frequencies, ...)
            A NumPy array, or one that NumPy functions dispatch on (dask).
        axis : int
            The frequency axis.

        Returns
        -------
        array, shape (..., n_bands, ...)
            The bands in the mapping's order, at ``axis``.
        """
        return np.stack(
            [
                _reduce_band(
                    np.take(values, bins, axis=axis),
                    axis,
                    reduction=self.reduction,
                    weights=weights,
                )
                for bins, weights in self.bands
            ],
            axis=axis,
        )


def _band_reducer(
    frequencies: NDArray[np.floating],
    frequency_bands: Mapping[str, tuple[float, float]],
    *,
    frequency_reduction: str,
    measure: str,
    units: object,
    nyquist_frequency: float | None,
    circular: bool | None = None,
    is_complex: bool = False,
    kept: _KeptBins | None = None,
) -> _BandReducer:
    """The band reduction of one measure on a frequency grid, validated.

    The one implementation of band reduction, for
    :func:`frequency_band_reduce`, the wrappers, and
    ``Connectivity.jackknife``: the request is checked by
    :func:`_band_masks`, :func:`_require_bin_widths` and
    :func:`_band_reduction` before anything is computed.

    Parameters
    ----------
    frequencies : NDArray[floating], shape (n_frequencies,)
        The grid of the measure's frequency axis.
    frequency_bands : mapping of str to (float, float)
    frequency_reduction : {"mean", "integral"}
    measure : str
        The measure's name, which decides whether it may be integrated and
        whether its mean is circular.
    units : object
        The measure's units (``"rad"`` makes a mean circular).
    nyquist_frequency : float or None
        See :func:`_band_integration_weights`.
    circular : bool, optional
        Overrides whether the mean is circular.
    is_complex : bool, default=False
        Whether the measure is complex (its mean is then a vector mean).
    kept : tuple, optional
        See :func:`_band_integration_weights`.
    """
    band_masks_and_bounds = _band_masks(
        frequencies, frequency_bands, frequency_reduction=frequency_reduction, kept=kept
    )
    _require_bin_widths(frequencies, frequency_reduction, kept)
    reduction = _band_reduction(
        measure, frequency_reduction, circular=circular, units=units, is_complex=is_complex
    )
    bands = []
    for mask, (low, high) in band_masks_and_bounds:
        if frequency_reduction == "integral":
            weights = _band_integration_weights(
                frequencies, low, high, nyquist_frequency, kept
            )
            # Bins inside the band count for validity even with zero weight (a
            # zero-width band), so an invalid bin is never read as zero.
            used = np.flatnonzero((weights > 0) | mask)
            bands.append(_BandBins(used, weights[used]))
        else:
            bands.append(_BandBins(np.flatnonzero(mask), None))
    return _BandReducer(
        bands=tuple(bands),
        bounds=tuple(bounds for _, bounds in band_masks_and_bounds),
        reduction=reduction,
        n_frequencies=frequencies.size,
    )


def _requests_two_sided_density(settings: Mapping[str, Any]) -> bool:
    """Whether measure ``settings`` ask ``power`` for its two-sided density.

    ``one_sided=False`` (validated as a bool, so ``np.False_`` counts): a band
    integral of that density at the non-negative frequencies is half the band
    power.
    """
    return "one_sided" in settings and not _validated_flag("one_sided", settings["one_sided"])


def _check_bands_of_delay(frequency_resolution: float, frequency_spacing: float) -> None:
    """Refuse ``frequency_bands`` for ``delay`` thinned by ``frequency_resolution``.

    For ``Connectivity.jackknife``, before any measure is computed. With a
    ``frequency_resolution`` wider than the ``frequency_spacing`` of its bins,
    ``delay`` keeps one bin per resolution of each pair's run of significant
    bins and leaves the bins between NaN, and a band with a NaN bin is NaN:
    every band of more than one bin would be. (The wrappers return those NaN
    bands, with the request's other measures.) A resolution of at most the
    spacing keeps every bin and is no different from none.
    """
    msg = (
        "frequency_bands cannot reduce delay computed with frequency_resolution="
        f"{frequency_resolution!r} on bins {frequency_spacing!r} apart: delay then "
        "keeps one bin per frequency_resolution and leaves the bins between them "
        "NaN, and a band with a NaN bin is NaN, so every band of more than one "
        "bin would be. Omit frequency_resolution to reduce delay to bands, or "
        "omit frequency_bands "
        "and summarize the bins delay keeps yourself (np.nanmean over the "
        "frequency axis, say)."
    )
    raise ValueError(msg)


def _frequency_reduced_message(operation: str, methods: Sequence[str]) -> str:
    """Why ``operation`` cannot act on ``methods``, which have no frequency axis.

    The opening the wrappers and ``Connectivity.jackknife`` share; each adds
    how to call it instead.
    """
    return (
        f"{operation} cannot be applied to {_listed(methods)}: these measures "
        "already reduce their frequency bins (every bin, or those of "
        "frequency_range) to one value, while frequency_bands and "
        "frequency_decimation act on the frequency axis of frequency-resolved "
        "measures. To summarize several bands, call once per band with "
        "frequency_range=(low, high)"
    )


def _measure_of(data: xr.DataArray) -> str:
    """The measure a result variable holds, by its record or its name."""
    return str(data.attrs.get("measure", "" if data.name is None else data.name))


def _require_known_last_cell(
    result: xr.DataArray | xr.Dataset,
    frequencies: NDArray[np.floating],
    frequency_bands: Mapping[str, tuple[float, float]],
    kept: _KeptBins | None,
    *,
    last_bin_may_be_nyquist: bool | None,
) -> None:
    """Refuse a band integral over the last bin's cell when nothing says
    whether that bin is the Nyquist bin.

    A variable of the 3.x wrappers records its Nyquist frequency whenever it
    is known; one without the record comes from one-sided coefficients of no
    known sampling rate, which give neither their FFT length nor anything else
    that tells an even length from an odd one (a real signal's coefficients
    are real at Nyquist, but can be real anywhere). A band that takes any of
    the last bin's cell is refused for it, and for a variable without
    attributes of its own in a Dataset of the wrappers that records none (it
    is integrated with the Dataset's answer, which has none to give). See
    :func:`_refuse_bands_in_the_last_cell`.

    ``last_bin_may_be_nyquist`` is whether the last bin can be an FFT's
    Nyquist bin, when the caller knows the grid as computed. When ``None``, a
    variable's own record of an evenly spaced grid says so, also after bins
    were selected from it, and otherwise its bins do.
    """
    if last_bin_may_be_nyquist is False:
        return
    variables = result.data_vars.values() if isinstance(result, xr.Dataset) else [result]

    def unknown(variable: xr.DataArray) -> bool:
        # The attributes that answer for the variable, as in _reduce_dataarray.
        answers_for_itself = (
            _WRAPPER_RESULT_ATTR in variable.attrs
            or _recorded_nyquist_frequency(variable.attrs) is not None
        )
        attrs = variable.attrs if answers_for_itself else result.attrs
        return (
            _WRAPPER_RESULT_ATTR in attrs
            and _recorded_nyquist_frequency(attrs) is None
            and (
                last_bin_may_be_nyquist is True
                or "frequency_bin_spacing" in attrs
                or _may_be_fft_bins(frequencies)
            )
        )

    if any("frequency" in variable.dims and unknown(variable) for variable in variables):
        _refuse_bands_in_the_last_cell(
            frequencies,
            frequency_bands,
            kept=kept,
            source="the result, computed from one-sided coefficients, records",
            remedy="Compute the result from the two-sided coefficients (np.fft.fft, "
            "with frequencies from np.fft.fftfreq); or, if you know the Nyquist "
            "frequency (half the sampling rate), compute it without frequency_bands "
            "and pass the DataArray's result.assign_attrs(nyquist_frequency=...) to "
            "frequency_band_reduce",
        )


def _reduce_frequency_bands(
    result: xr.DataArray | xr.Dataset,
    frequency_bands: Mapping[str, tuple[float, float]],
    *,
    frequency_reduction: Literal["mean", "integral"],
    circular: bool | None,
    nyquist_frequency: float | None,
    kept: _KeptBins | None = None,
    last_bin_may_be_nyquist: bool | None = None,
) -> xr.DataArray | xr.Dataset:
    """:func:`frequency_band_reduce` with the grid's Nyquist bin given.

    ``nyquist_frequency`` is the frequency of the one-sided spectrum's Nyquist
    bin, or ``None`` if the grid does not reach it or is not one-sided. A
    variable that records its own is integrated with that one (a Dataset
    assembled from result variables has no attributes of its own), and one of
    the 3.x wrappers that records none is never integrated with a guess: an
    integral that depends on its last bin is refused
    (:func:`_require_known_last_cell`).

    ``kept`` is given when ``result`` was left uncropped for an integral (see
    :func:`_band_integration_weights`). The bands are then bands of the kept
    bins, as after a crop: one containing none of them is refused.

    ``last_bin_may_be_nyquist`` is given by a caller that knows the grid as
    computed. When ``False`` (the wrappers' decimation dropped its last bin,
    or no FFT has its bins), the last bin is an ordinary one and no integral
    is refused for it.
    """
    if "frequency" not in result.dims:
        msg = "result must have a 'frequency' dimension."
        raise ValueError(msg)
    frequencies = np.asarray(result.coords["frequency"].values)
    # Validates the request once, before any warning and any reduction.
    _band_masks(
        frequencies, frequency_bands, frequency_reduction=frequency_reduction, kept=kept
    )
    if frequency_reduction == "integral":
        for variable in (
            result.data_vars.values() if isinstance(result, xr.Dataset) else [result]
        ):
            if "frequency" in variable.dims:
                # A measure without an integral is refused as such, whatever
                # its last bin is.
                _band_reduction(
                    _measure_of(variable),
                    frequency_reduction,
                    circular=circular,
                    units=variable.attrs.get("units"),
                    is_complex=np.iscomplexobj(variable),
                )
        _require_bin_widths(frequencies, frequency_reduction, kept)
        _require_known_last_cell(
            result,
            frequencies,
            frequency_bands,
            kept,
            last_bin_may_be_nyquist=last_bin_may_be_nyquist,
        )
    band_names = list(frequency_bands)
    discarded = [
        name
        for name in ("band", "band_lower", "band_upper", "valid_time_band")
        if name in result.coords
    ]
    if discarded:
        warnings.warn(
            f"Band reduction defines its own coordinates named {discarded}, so the "
            "result's existing ones (e.g. scalar recording coordinates carried "
            "from the input) are discarded. Rename them before reducing to keep "
            "them.",
            UserWarning,
            stacklevel=stacklevel_outside_package(),
        )
        # Discard them first: one left on a Dataset would take precedence over
        # the per-band coordinate of each reduced variable.
        result = result.drop_vars(discarded)
    _require_bin_widths(frequencies, frequency_reduction, kept)

    def _reduce_dataarray(data: xr.DataArray) -> xr.DataArray:
        measure = _measure_of(data)
        # A variable of the wrappers is integrated with the Nyquist frequency
        # it records, never with ``result``'s (without one, no band here takes
        # any of its last cell: see _require_known_last_cell); any other
        # variable with ``result``'s.
        own_nyquist = _recorded_nyquist_frequency(data.attrs)
        knows_its_grid = own_nyquist is not None or _WRAPPER_RESULT_ATTR in data.attrs
        reducer = _band_reducer(
            frequencies,
            frequency_bands,
            frequency_reduction=frequency_reduction,
            measure=measure,
            units=data.attrs.get("units"),
            nyquist_frequency=own_nyquist if knows_its_grid else nyquist_frequency,
            circular=circular,
            is_complex=np.iscomplexobj(data),
            kept=kept,
        )
        band = ("band", band_names, {"long_name": "Frequency band"})
        units = {
            key: value
            for key, value in data.coords["frequency"].attrs.items()
            if key == "units"
        }
        # Only the bins the bands read are selected, through xarray, before
        # the values are taken: a variable still on disk loads those alone.
        bins = reducer.bins
        if bins.size < reducer.n_frequencies:
            data = data.isel(frequency=bins)
            reducer = reducer.of_bins(bins)
        values = reducer(data.data, data.get_axis_num("frequency"))
        dims = tuple(
            "band" if dimension == "frequency" else dimension for dimension in data.dims
        )
        # The coordinates off the frequency axis keep their indexes this way; a
        # DataArray built from a mapping of them would index only the
        # dimension coordinates. (No coordinate has the frequency dimension
        # when the frequencies are positions.)
        reduced = (
            data.coords.to_dataset()
            .drop_dims("frequency", errors="ignore")
            .assign({_REDUCED_VARIABLE: (dims, values, dict(data.attrs))})[_REDUCED_VARIABLE]
        )
        reduced.name = data.name
        reduced = reduced.assign_coords(
            band=band,
            band_lower=(
                "band",
                [low for low, _ in reducer.bounds],
                {"long_name": "Lower edge of the frequency band", **units},
            ),
            band_upper=(
                "band",
                [high for _, high in reducer.bounds],
                {"long_name": "Upper edge of the frequency band", **units},
            ),
        )
        if "valid_time_frequency" in data.coords:
            # ``data`` and ``reducer`` hold the same bins.
            support = data.coords["valid_time_frequency"]
            reduced = reduced.assign_coords(
                valid_time_band=xr.concat(
                    [
                        support.isel(frequency=band_bins).all("frequency")
                        for band_bins, _ in reducer.bands
                    ],
                    dim="band",
                )
                # The same labeled band coordinate, so the merge keeps its attrs.
                .assign_coords(band=band)
                # Any surviving non-frequency axes (typically "time", but none
                # if the caller already selected a single time point) come
                # first; "band" is placed last without naming "time" explicitly.
                .transpose(..., "band")
                .assign_attrs(
                    long_name="Every bin of the band has full wavelet and smoothing support"
                )
            )
        description = _BAND_VALUE_DESCRIPTIONS[reducer.reduction]
        if "interpretation" in reduced.attrs:
            reduced.attrs["interpretation"] = (
                f"Each value is {description} of the per-frequency values. "
                f"{reduced.attrs['interpretation']}"
            )
        if "formula" in reduced.attrs:
            reduced.attrs["formula"] = f"{description} of {reduced.attrs['formula']}"
        if frequency_reduction == "integral":
            # Integrating a density over frequency removes its per-Hz unit; a
            # unit that does not end in /Hz cannot be converted, so it is dropped.
            reduced.attrs["long_name"] = _BAND_INTEGRAL_LONG_NAMES[measure]
            units = reduced.attrs.pop("units", None)
            if isinstance(units, str) and units.endswith("/Hz"):
                reduced.attrs["units"] = units.removesuffix("/Hz")
        reduced.attrs["frequency_bands_json"] = _canonical_json(frequency_bands)
        reduced.attrs["frequency_reduction"] = frequency_reduction
        return reduced

    if isinstance(result, xr.DataArray):
        return _reduce_dataarray(result)

    non_reducible_variables = sorted(
        str(name)
        for name, data in result.data_vars.items()
        if "frequency" in data.dims
        and (
            name == "global_coherence_vectors" or str(name).endswith(("_filters", "_patterns"))
        )
    )
    if non_reducible_variables:
        names = ", ".join(repr(name) for name in non_reducible_variables)
        msg = (
            "Frequency-band reduction is not defined for spatial filters, "
            "patterns, or component vectors because their sign/phase is "
            f"arbitrary at each frequency; offending variables: {names}. "
            "Select the scalar score variable from the Dataset and pass that "
            "DataArray to frequency_band_reduce, or keep the full "
            "frequency-resolved Dataset."
        )
        raise ValueError(msg)

    # The band record lives on each reduced variable (see _reduce_dataarray).
    # Start from the attrs and coordinates on no frequency axis, then re-add every
    # variable in its original order.
    return (
        result.drop_vars(list(result.data_vars))
        .drop_dims("frequency")
        .assign(
            {
                name: _reduce_dataarray(data) if "frequency" in data.dims else data
                for name, data in result.data_vars.items()
            }
        )
    )


def _with_frequency_attrs(
    result: xr.DataArray | xr.Dataset, **new_attrs: Any
) -> xr.DataArray | xr.Dataset:
    """Record frequency-operation provenance on each variable with a frequency axis.

    A Dataset may also hold frequency-reduced variables (phase_slope_index,
    group_delay) that the operation did not touch, so the record goes on the
    variables it describes, never on the Dataset as a whole.
    """
    if isinstance(result, xr.DataArray):
        return result.assign_attrs(new_attrs)
    return result.assign(
        {
            name: variable.assign_attrs(new_attrs)
            for name, variable in result.data_vars.items()
            if "frequency" in variable.dims
        }
    )


def _check_frequency_operations(
    methods: Sequence[str],
    connectivity_kwargs: Mapping[str, Any],
    *,
    frequency_decimation: int,
    frequency_bands: Mapping[str, tuple[float, float]] | None,
    frequency_reduction: Literal["mean", "integral"],
) -> None:
    """Reject the wrappers' frequency operations a request cannot honor.

    Runs before any measure is computed. ``frequency_range`` reaches the
    measures that consume an interval (``_FREQUENCY_RANGE_MEASURES``) as their
    own keyword, so it is a wrapper argument only. ``frequency_bands`` and ``frequency_decimation`` act on the
    frequency axis of frequency-resolved variables; ``phase_slope_index`` and
    ``group_delay`` have already reduced theirs over ``frequency_range``, so
    those variables are left as computed, never reduced a second time. A
    request in which every measure is frequency-reduced would be left entirely
    unchanged, so it is refused. So is ``frequency_reduction="integral"``
    without ``frequency_bands``, which would return the density unintegrated.
    """
    if "frequency_range" in connectivity_kwargs:
        msg = (
            "frequency_range was given inside connectivity_kwargs; pass "
            "frequency_range=(low, high) to the wrapper itself. It selects the bins "
            f"{_listed(_FREQUENCY_RANGE_MEASURES)} consume and crops every other "
            "measure to the same bins."
        )
        raise ValueError(msg)
    if not is_positive_integer(frequency_decimation):
        msg = "frequency_decimation must be a positive integer."
        raise ValueError(msg)
    _validate_frequency_reduction(frequency_reduction)
    if frequency_reduction == "integral" and frequency_bands is None:
        msg = (
            "frequency_reduction='integral' needs frequency_bands, the bands to "
            "integrate over: without them the result would be the density at each "
            "frequency, not integrated. Pass e.g. "
            "frequency_bands={'alpha': (8, 12)}, or drop frequency_reduction for "
            "the density."
        )
        raise ValueError(msg)
    if (frequency_bands is not None or frequency_decimation != 1) and all(
        _reduces_frequency(method) for method in methods
    ):
        operation = (
            "frequency_bands and frequency_decimation"
            if frequency_bands is not None and frequency_decimation != 1
            else "frequency_bands"
            if frequency_bands is not None
            else "frequency_decimation"
        )
        msg = _frequency_reduced_message(operation, methods) + (
            "; to combine fewer, independent bins, pass "
            "connectivity_kwargs={'frequency_resolution': ...}."
        )
        raise ValueError(msg)


def _crop_frequency_range(
    result: xr.DataArray | xr.Dataset, selection: _FrequencySelection
) -> xr.DataArray | xr.Dataset:
    """Cut a frequency-resolved result to the call's ``frequency_range``.

    ``selection`` is that range, resolved once on the full grid, which is the
    frequency axis of ``result``. Each frequency-resolved variable records
    ``selection.attrs()``, the interval record a measure that consumed the
    range writes for itself, so every variable the range applied to carries
    the same attributes.
    """
    return _with_frequency_attrs(result.isel(frequency=selection.index), **selection.attrs())


def _decimate_and_reduce_frequencies(
    result: xr.DataArray | xr.Dataset,
    *,
    frequency_decimation: int,
    frequency_bands: Mapping[str, tuple[float, float]] | None,
    frequency_reduction: Literal["mean", "integral"],
    nyquist_frequency: float | None,
    kept: _KeptBins | None = None,
) -> xr.DataArray | xr.Dataset:
    """Apply the wrappers' decimation and band reduction after the crop.

    ``nyquist_frequency`` is that of the grid as computed, before cropping
    (see :func:`_nyquist_frequency`). ``kept`` is given when ``result`` was
    left uncropped for an integral (see :func:`_band_integration_weights`).
    """
    selected = result
    first = 0
    last_bin_may_be_nyquist = None
    if "frequency" in result.dims and result.sizes["frequency"] > 1:
        last_bin_may_be_nyquist = _may_be_fft_bins(result.coords["frequency"].values)
    if kept is not None:
        # Decimation keeps every Nth bin from the first one in the range, as
        # after a crop, and here the bins on that lattice outside the range too.
        in_range, frequency_range = kept
        first = int(np.flatnonzero(in_range)[0]) % frequency_decimation
        kept = (in_range[first::frequency_decimation], frequency_range)
    if frequency_decimation != 1:
        if "frequency" in selected.dims:
            n_frequencies = selected.sizes["frequency"]
            if (n_frequencies - 1 - first) % frequency_decimation:
                last_bin_may_be_nyquist = False
        selected = _with_frequency_attrs(
            selected.isel(frequency=slice(first, None, frequency_decimation)),
            frequency_decimation=int(frequency_decimation),
        )

    if frequency_bands is not None:
        selected = _reduce_frequency_bands(
            selected,
            frequency_bands,
            frequency_reduction=frequency_reduction,
            circular=None,
            nyquist_frequency=nyquist_frequency,
            kept=kept,
            last_bin_may_be_nyquist=last_bin_may_be_nyquist,
        )
    return _with_frequency_grid_metadata(selected)
