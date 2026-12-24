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
    _bins_on_bounds,
    _frequency_interval_mask,
    _FrequencySelection,
    _on_bound_allowance,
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
    doubled. The last cell never extends past ``nyquist_frequency``, as half
    the last spacing can where the bin before the last was removed. The last
    bin is at ``nyquist_frequency`` by the rule that places a bin on a band's
    bound (:func:`_frequency_interval_mask`), so a coordinate stored as float32
    still has its Nyquist bin.

    ``kept`` limits the band to the span of the range and the cells of the
    bins ``frequency_range`` selects, whichever reaches further at each end.
    The cells are those of this uncropped grid. A crop would drop the part of
    the band that lies inside the range but in the cell of a bin just outside
    it, so a band inside the range integrates the same with and without the
    range.
    """
    stored = frequencies
    # An integer grid's sums and differences can overflow its dtype.
    frequencies = frequencies.astype(float)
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
    if nyquist_frequency is not None:
        if _bins_on_bounds(stored[-2:], (nyquist_frequency,))[0][-1]:
            upper[-1] = frequencies[-1]
            scale[-1] = 2.0
        elif nyquist_frequency > frequencies[-1]:
            upper[-1] = min(upper[-1], nyquist_frequency)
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


def _possible_nyquist_frequencies(
    frequencies: NDArray[np.floating], bin_spacing: float | None = None
) -> tuple[float, float] | None:
    """The Nyquist frequencies an even and an odd FFT length give a grid.

    On the last bin for an even length, and half a bin spacing above it for an
    odd one. ``None`` for a grid that cannot hold an FFT's bins.

    An FFT's bins are evenly spaced, and with some of them removed (line noise)
    every step between neighbours is a whole number of the smallest one. The
    steps of other grids, a wavelet transform's log-spaced frequencies say, are
    not. A few such frequencies can pass for an FFT's (10, 20, 40 and 80 Hz),
    and an FFT's bins thinned until no two neighbours are left, or rounded to
    more than a tenth of their spacing, can fail to.

    Parameters
    ----------
    frequencies : NDArray[floating], shape (n_frequencies,)
        Increasing frequencies, at least two.
    bin_spacing : float, optional
        The spacing recorded when the grid was even. It outlasts a selection of
        the bins, which can leave no two neighbours to show it.
    """
    steps = np.diff(frequencies.astype(float))
    # The mean of the single steps: one alone carries its bins' rounding.
    spacing = float(steps[steps < 1.5 * steps.min()].mean())
    if bin_spacing is None:
        n_steps = steps / spacing
        if np.any(np.abs(n_steps - np.round(n_steps)) > _FFT_STEP_TOLERANCE):
            return None
    else:
        # No step is below the spacing, unless the coordinate's units have
        # changed since it was recorded.
        spacing = min(spacing, float(bin_spacing))
    last = float(frequencies[-1])
    return last, last + spacing / 2


def _refuse_bands_in_the_last_cell(
    frequencies: NDArray[np.floating],
    frequency_bands: Mapping[str, tuple[float, float]],
    *,
    computed_frequencies: NDArray[np.floating],
    bin_spacing: float | None = None,
    kept: _KeptBins | None = None,
    source: str,
    remedy: str,
) -> None:
    """Refuse integral bands whose value depends on the parity of the FFT
    length, for a grid of which nothing says it and that may hold an FFT's bins.

    The Nyquist frequency is on the last computed bin for an even length, whose
    cell then ends at the bin and is folded (counted twice), and half a bin
    above it for an odd one, whose cell ends there and is counted once. On an
    evenly spaced grid a band that takes all of the cell or none of it holds
    the same power either way, and one that cuts it does not, unless only by
    the rounding that places a bin on a band's bound
    (:func:`_frequency_interval_mask`). Where the bins before the last one are
    removed or decimated, its cell is wider below it than above, and all of it
    holds a different power too.

    Parameters
    ----------
    frequencies : NDArray[floating], shape (n_frequencies,)
        The grid, of at least two bins.
    frequency_bands : mapping of str to (float, float)
        Valid bands.
    computed_frequencies : NDArray[floating]
        The grid before any decimation, whose last bin and spacing place the
        Nyquist frequency.
    bin_spacing : float, optional
        See :func:`_possible_nyquist_frequencies`.
    kept : tuple, optional
        See :func:`_band_integration_weights`.
    source : str
        What records no Nyquist frequency, for the message.
    remedy : str
        What to do instead of ending the band below the cell, for the message.
    """
    possible = _possible_nyquist_frequencies(computed_frequencies, bin_spacing)
    if possible is None:
        return
    before_last, last = (float(frequency) for frequency in frequencies[-2:])
    lower, upper = (before_last + last) / 2, last + (last - before_last) / 2

    def depends(low: float, high: float) -> bool:
        # A bound beyond the cell does not cut it, however coarse its rounding.
        low, high = max(low, before_last), min(high, upper)
        even, odd = (
            _band_integration_weights(frequencies, low, high, nyquist_frequency, kept)[-1]
            for nyquist_frequency in possible
        )
        allowance = max(
            _on_bound_allowance(last - before_last, frequencies[-1], bound)
            for bound in (low, high)
        )
        return bool(abs(even - odd) > allowance)

    dependent = [name for name, bounds in frequency_bands.items() if depends(*bounds)]
    if not dependent:
        return
    all_of_it = (
        ""
        if depends(lower, upper)
        else f" or all of it (starts at or below {lower!r} and ends at or above {upper!r})"
    )
    msg = (
        f"frequency_reduction='integral' cannot integrate "
        f"band{'s' if len(dependent) > 1 else ''} "
        f"{', '.join(repr(name) for name in dependent)}: the band takes power from the "
        f"cell of the last frequency bin ({last!r}), from {lower!r} to {upper!r}, "
        f"and {source} no Nyquist frequency. That is {possible[0]!r} for an even FFT "
        f"length and {possible[1]!r} for an odd one, and the band's power in the cell "
        f"differs between the two, by up to a factor of two. {remedy}, or choose a "
        f"band that takes none of the cell (ends at or below {lower!r}){all_of_it}."
    )
    raise ValueError(msg)


# On every result of the 3.x wrappers and each of its variables, which record
# their grid's Nyquist frequency whenever it is known.
_WRAPPER_RESULT_ATTR = "output_schema_version"


def _recorded_nyquist_frequency(attrs: Mapping[Any, Any]) -> float | None:
    """The Nyquist frequency recorded in a result's or variable's attributes."""
    nyquist_frequency = attrs.get("nyquist_frequency", attrs.get("mt_nyquist_frequency"))
    return None if nyquist_frequency is None else float(nyquist_frequency)


def _nyquist_of_variable(
    variable: xr.DataArray,
    result: xr.DataArray | xr.Dataset,
    frequencies: NDArray[np.floating],
) -> float | None:
    """The Nyquist frequency of the one-sided spectrum ``variable`` holds, if known.

    A result records ``nyquist_frequency`` (or, from 2.x,
    ``mt_nyquist_frequency``) when its sampling rate or normalized grid is
    known, or its coefficients are two-sided, whose length places it; the grid
    has a bin there only for an even FFT length. A variable without a record
    has that of ``result``, whose ``frequency`` coordinate it shares.

    Without either, a result of the 3.x wrappers comes from one-sided
    coefficients of no known rate, and its Nyquist frequency is unknown. Any
    other says nothing about its grid, and one anchored at 0 is taken to be a
    complete one-sided spectrum whose last bin is Nyquist.
    """
    for attrs in (variable.attrs, result.attrs):
        nyquist_frequency = _recorded_nyquist_frequency(attrs)
        if nyquist_frequency is not None:
            return nyquist_frequency
    if _WRAPPER_RESULT_ATTR in {**result.attrs, **variable.attrs} or frequencies[0] != 0.0:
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
    ``Connectivity.jackknife``. Each band's bins are those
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
    # A bin's width is the distance to its neighbours.
    if frequency_reduction == "integral" and np.count_nonzero(in_range) < 2:
        msg = (
            "frequency_reduction='integral' needs at least two frequency bins to "
            "know their widths."
        )
        raise ValueError(msg)
    return band_masks_and_bounds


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

    def phase_concentration(
        self, phases: NDArray[np.floating], axis: int
    ) -> NDArray[np.floating]:
        """Mean resultant length of each band's phases, in ``[0, 1]``.

        1 where a band's phases are equal and near 0 where they are spread
        around the circle. ``phases`` are in radians, on this reduction's grid
        along ``axis``, which the bands replace.
        """
        return np.stack(
            [
                np.abs(np.exp(1j * np.take(phases, band.bins, axis=axis)).mean(axis))
                for band in self.bands
            ],
            axis=axis,
        )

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
    :func:`_band_masks` and :func:`_band_reduction` before anything is computed.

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


def _delay_bands_message(frequency_resolution: float, frequency_spacing: float) -> str:
    """Why ``frequency_bands`` cannot reduce ``delay`` thinned by ``frequency_resolution``.

    The refusal of ``Connectivity.jackknife``. With a
    ``frequency_resolution`` wider than the ``frequency_spacing`` of its bins,
    ``delay`` keeps one bin per resolution of each pair's run of significant
    bins and leaves the bins between NaN, and a band with a NaN bin is NaN:
    every band of more than one bin would be. (The wrappers return those NaN
    bands, with the request's other measures.) A resolution of at most the
    spacing keeps every bin and is no different from none.
    """
    return (
        "frequency_bands cannot reduce delay computed with frequency_resolution="
        f"{frequency_resolution!r} on bins {frequency_spacing!r} apart: delay then "
        "keeps one bin per frequency_resolution and leaves the bins between them "
        "NaN, and a band with a NaN bin is NaN, so every band of more than one "
        "bin would be. Omit frequency_resolution to reduce delay to bands, or "
        "omit frequency_bands and summarize the bins delay keeps yourself "
        "(np.nanmean over the frequency axis, say)."
    )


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


def _check_integral(
    result: xr.DataArray | xr.Dataset,
    frequencies: NDArray[np.floating],
    frequency_bands: Mapping[str, tuple[float, float]],
    *,
    kept: _KeptBins | None,
    computed_frequencies: NDArray[np.floating],
) -> None:
    """Refuse integrals that are undefined, or that the grid leaves unknown.

    First a measure without an integral, whatever its last bin is; then a
    recorded Nyquist frequency below the last bin; then a band whose value
    depends on whether the last bin is the Nyquist bin, for a variable of
    which nothing says so (:func:`_nyquist_of_variable`,
    :func:`_refuse_bands_in_the_last_cell`).

    The parameters are those of :func:`_reduce_frequency_bands`.
    """
    variables = [
        variable
        for variable in (
            result.data_vars.values() if isinstance(result, xr.Dataset) else [result]
        )
        if "frequency" in variable.dims
    ]
    for variable in variables:
        # Only a mean depends on the units and the dtype.
        _band_reduction(
            _measure_of(variable), "integral", circular=None, units=None, is_complex=False
        )
    before_last, last = (float(frequency) for frequency in frequencies[-2:])
    for variable in variables:
        nyquist_frequency = _nyquist_of_variable(variable, result, frequencies)
        attrs = {**result.attrs, **variable.attrs}
        if nyquist_frequency is not None:
            # Not ``<``, which a NaN would pass.
            if not nyquist_frequency >= last - _FFT_STEP_TOLERANCE * (last - before_last):
                msg = (
                    f"The result records nyquist_frequency={nyquist_frequency!r}, but its "
                    f"last frequency bin is {last!r}, and no bin lies above the Nyquist "
                    "frequency. Record half the sampling rate, in the units of the "
                    "frequency coordinate: result.assign_attrs(nyquist_frequency=...)."
                )
                raise ValueError(msg)
        elif _WRAPPER_RESULT_ATTR in attrs:
            _refuse_bands_in_the_last_cell(
                frequencies,
                frequency_bands,
                computed_frequencies=computed_frequencies,
                bin_spacing=attrs.get("frequency_bin_spacing"),
                kept=kept,
                source="the result (computed from one-sided coefficients) records",
                remedy="Compute it from the two-sided coefficients (np.fft.fft, with "
                "frequencies from np.fft.fftfreq); or compute it without "
                "frequency_bands and frequency_range, record its Nyquist frequency with "
                "result.assign_attrs(nyquist_frequency=...) (its last bin for an even "
                "FFT length, half a bin above that for an odd one), and pass that to "
                "frequency_band_reduce",
            )


def _reduce_frequency_bands(
    result: xr.DataArray | xr.Dataset,
    frequency_bands: Mapping[str, tuple[float, float]],
    *,
    frequency_reduction: Literal["mean", "integral"],
    circular: bool | None,
    kept: _KeptBins | None = None,
    computed_frequencies: NDArray[np.floating] | None = None,
) -> xr.DataArray | xr.Dataset:
    """:func:`frequency_band_reduce`, also for a grid the wrappers cut.

    ``kept`` is given when ``result`` was left uncropped for an integral (see
    :func:`_band_integration_weights`). The bands are then bands of the kept
    bins, as after a crop: one containing none of them is refused.

    ``computed_frequencies`` is the grid before the wrappers decimated it, by
    default that of ``result``. Its last bin and spacing place the Nyquist
    frequency.
    """
    if "frequency" not in result.dims:
        msg = "result must have a 'frequency' dimension."
        raise ValueError(msg)
    frequencies = np.asarray(result.coords["frequency"].values)
    # Validates the request once, before any warning and any reduction.
    _band_masks(
        frequencies, frequency_bands, frequency_reduction=frequency_reduction, kept=kept
    )
    non_reducible_variables = sorted(
        str(name)
        for name, data in (result.data_vars.items() if isinstance(result, xr.Dataset) else ())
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
    if frequency_reduction == "integral":
        _check_integral(
            result,
            frequencies,
            frequency_bands,
            kept=kept,
            computed_frequencies=(
                frequencies if computed_frequencies is None else computed_frequencies
            ),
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

    def _reduce_dataarray(data: xr.DataArray) -> xr.DataArray:
        measure = _measure_of(data)
        # Unknown only where no band depends on it: see _check_integral.
        nyquist_frequency = _nyquist_of_variable(data, result, frequencies)
        reducer = _band_reducer(
            frequencies,
            frequency_bands,
            frequency_reduction=frequency_reduction,
            measure=measure,
            units=data.attrs.get("units"),
            nyquist_frequency=nyquist_frequency,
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
    kept: _KeptBins | None = None,
) -> xr.DataArray | xr.Dataset:
    """Apply the wrappers' decimation and band reduction after the crop.

    ``kept`` is given when ``result`` was left uncropped for an integral (see
    :func:`_band_integration_weights`).
    """
    selected = result
    first = 0
    if kept is not None:
        # Decimation keeps every Nth bin from the first one in the range, as
        # after a crop, and here the bins on that lattice outside the range too.
        in_range, frequency_range = kept
        first = int(np.flatnonzero(in_range)[0]) % frequency_decimation
        kept = (in_range[first::frequency_decimation], frequency_range)
    if frequency_decimation != 1:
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
            kept=kept,
            computed_frequencies=result.coords["frequency"].values,
        )
    return _with_frequency_grid_metadata(selected)
