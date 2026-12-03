"""NetCDF-safe provenance attributes recorded on the wrapper's results."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr

from spectral_connectivity._backend import ON_GPU
from spectral_connectivity.connectivity import Connectivity, _uniform_grid_spacing
from spectral_connectivity.utils import summarized_if_large, to_numpy


def _json_compatible(value: Any) -> Any:
    """Convert provenance values to deterministic, JSON-compatible objects.

    JSON-native values convert deterministically. NumPy arrays/scalars and
    Python sequences are normalized to their JSON value representation, so
    container and dtype distinctions are not retained. Mappings with non-string
    keys use a tagged item-list representation so unlike keys such as ``1`` and
    ``"1"`` cannot collide. Any other object is recorded on a best-effort basis
    as ``{"python_type", "repr"}``; that ``repr`` is not guaranteed stable
    across runs because it may embed a memory address.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if np.isfinite(value):
            return value
        return {"nonfinite_float": repr(value)}
    if isinstance(value, np.generic):
        return _json_compatible(value.item())
    if isinstance(value, np.ndarray):
        # Host-convert via the util so a device-backed array is never moved by
        # an implicit ``np.asarray``/``tolist`` transfer.
        return _json_compatible(to_numpy(value).tolist())
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return {key: _json_compatible(item) for key, item in sorted(value.items())}
        converted_items = [
            [_json_compatible(key), _json_compatible(item)] for key, item in value.items()
        ]
        # Keys are already JSON-compatible; sort by their canonical form so the
        # serialization contract lives in one place (``_canonical_json``).
        converted_items.sort(key=lambda pair: _canonical_json(pair[0]))
        return {"python_type": "mapping", "items": converted_items}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_compatible(item) for item in value]
    return {
        "python_type": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": repr(value),
    }


def _canonical_json(value: Any) -> str:
    """Serialize provenance as stable JSON suitable for a NetCDF attribute."""
    return json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _netcdf_provenance_value(value: Any) -> Any:
    """Return a NetCDF-safe scalar, using JSON for structured values.

    Non-finite floats are encoded as JSON too, so the ``arg_<key>`` view matches
    the ``measure_kwargs_json`` record rather than storing a bare ``NaN``/``inf``
    that not every NetCDF engine round-trips cleanly. Booleans become 0/1
    integers: netCDF4 and h5netcdf reject boolean attributes, and NetCDF3
    silently turns them into int8.
    """
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return _canonical_json(value)
    if isinstance(value, (str, int, float, np.integer, np.floating)):
        return value
    return _canonical_json(value)


def _store_provenance_item(attrs: dict[str, Any], prefix: str, key: Any, value: Any) -> None:
    """Record ``value`` under ``<prefix><key>`` as a NetCDF-safe attribute.

    A scalar is stored as-is; a structured or non-finite value is stored as a
    canonical JSON string under ``<prefix><key>_json`` so a consumer knows to
    ``json.loads`` it (mirrors the ``arg_<key>`` / ``arg_<key>_json`` split).
    Raises ``ValueError`` on a name collision (e.g. a structured ``x`` and a
    scalar ``x_json`` both mapping to ``<prefix>x_json``) rather than silently
    overwriting the earlier value; ``measure_kwargs_json`` remains the canonical
    full record.
    """
    netcdf_value = _netcdf_provenance_value(value)
    if isinstance(netcdf_value, str) and not isinstance(value, str):
        attr_name = f"{prefix}{key}_json"
    else:
        attr_name = f"{prefix}{key}"
    if attr_name in attrs:
        msg = (
            f"Provenance attribute {attr_name!r} is assigned twice; two keys "
            f"(one of them {key!r}) collide under the {prefix!r} namespace. "
            "Rename the offending argument."
        )
        raise ValueError(msg)
    attrs[attr_name] = netcdf_value


def _package_version() -> str:
    """Return the installed spectral_connectivity version (or ``"unknown"``)."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("spectral_connectivity")
    except (PackageNotFoundError, ImportError):
        # Package not installed / metadata unavailable; a genuinely unexpected
        # error is left to surface rather than being masked as "unknown".
        return "unknown"


_LEGACY_MULTITAPER_FIELDS = frozenset(
    {
        "detrend_type",
        "is_low_bias",
        "sampling_frequency",
        "start_time",
        "time_halfbandwidth_product",
        "n_fft_samples",
        "n_signals",
        "n_tapers",
        "n_time_samples_per_step",
        "n_time_samples_per_window",
        "n_trials",
        "time_window_duration",
        "time_window_step",
        "frequency_resolution",
        "nyquist_frequency",
    }
)

# Transform facts recorded as attributes in their own right; the remaining
# common facts come from the Connectivity object.
_COMMON_TRANSFORM_FIELDS = frozenset(
    {
        "transform",
        "sampling_frequency",
        "n_trials",
        "n_signals",
        "frequency_coordinate",
        "time_coordinate",
        "nyquist_frequency",
        "spectral_bandwidth",
        "spectral_bandwidth_definition",
        "spectral_bandwidth_units",
        "frequency_units",
    }
)
# Transform settings that affect how, not what, is computed.
_EXECUTION_FIELDS = frozenset({"fft_workers"})
# Recorded by Multitaper only for its 2.x ``mt_*`` copy; ``spectral_bandwidth``
# is the qualified schema fact.
_LEGACY_ONLY_FIELDS = frozenset({"frequency_resolution"})


def _shared_provenance_attrs(
    connectivity: Connectivity,
    transform_metadata: Mapping[str, Any],
    input_attrs: Mapping[Any, Any] | None = None,
) -> dict[str, Any]:
    """Provenance shared by every measure computed from one transform.

    Common facts are attributes in their own right, on the Dataset and each
    measure variable. Remaining native settings live in one JSON record
    separating estimator and execution settings; ``frequency_resolution`` is
    recorded only as the qualified ``spectral_bandwidth``. Only the scalar
    ``mt_*`` fields released in 2.0.1 are retained as compatibility copies.
    """
    attrs: dict[str, Any] = {
        key: _netcdf_provenance_value(value)
        for key, value in transform_metadata.items()
        if key in _COMMON_TRANSFORM_FIELDS and value is not None
    }
    if "sampling_frequency" in attrs:
        # Band integration reads the Nyquist frequency, which a known sampling
        # rate determines even when the transform's record omits it.
        attrs.setdefault("nyquist_frequency", attrs["sampling_frequency"] / 2)
    n_fft_samples = len(connectivity._frequencies)
    if (
        "nyquist_frequency" not in attrs
        and not connectivity._is_one_sided
        and n_fft_samples > 1
    ):
        # No rate is known, but two-sided coefficients give their FFT length,
        # which places Nyquist on their grid: on the last non-negative bin for
        # an even length, and half a bin above it for an odd one. One-sided
        # coefficients give neither a length nor a rate, and their result
        # records no Nyquist frequency (see ``_require_known_last_cell``).
        top = float(connectivity.frequencies[-1])
        attrs["nyquist_frequency"] = (
            top if n_fft_samples % 2 == 0 else top * n_fft_samples / (n_fft_samples - 1)
        )
    attrs.update(
        package="spectral_connectivity",
        package_version=_package_version(),
        output_schema_version=1,
        backend="gpu" if ON_GPU else "cpu",
        expectation_type=connectivity.expectation_type,
        n_signals=connectivity.n_signals,
        time_bins_are_independent=int(connectivity.time_bins_are_independent),
        is_exact_spectrum=int(connectivity.is_exact_spectrum),
    )
    if not connectivity.is_exact_spectrum:
        # An exact spectrum's observations are the columns of one factor of it,
        # not samples: neither their count nor their independence is a fact.
        attrs.update(
            n_observations=connectivity.n_observations,
            observations_are_independent=int(connectivity.observations_are_independent),
            observations_are_time_segments=int(connectivity.observations_are_time_segments),
        )
    estimator = {
        key: value
        for key, value in transform_metadata.items()
        if key not in _COMMON_TRANSFORM_FIELDS | _EXECUTION_FIELDS | _LEGACY_ONLY_FIELDS
    }
    execution = {
        key: value for key, value in transform_metadata.items() if key in _EXECUTION_FIELDS
    }
    attrs["transform_parameters_json"] = _canonical_json(
        {"estimator": estimator, "execution": execution}
    )
    if transform_metadata.get("transform") == "multitaper":
        # A field the transform's metadata omits (e.g. trimmed by a subclass)
        # gets no compatibility copy.
        for key in sorted(_LEGACY_MULTITAPER_FIELDS & transform_metadata.keys()):
            value = transform_metadata[key]
            if isinstance(value, np.ndarray) and value.ndim == 0:
                value = value.item()
            attrs["mt_" + key] = _netcdf_provenance_value("None" if value is None else value)
    # A single fixed key is both collision-proof and a valid NetCDF attribute
    # name. Flattening arbitrary user keys would make unlike keys such as 1 and
    # "1" collide, make a structured ``x`` collide with a literal ``x_json``,
    # and let characters such as "/" create an invalid NetCDF attribute name.
    if input_attrs:
        attrs["input_attrs_json"] = _canonical_json(
            {key: summarized_if_large(value) for key, value in input_attrs.items()}
        )
    return attrs


def _with_frequency_grid_metadata(
    result: xr.DataArray | xr.Dataset,
) -> xr.DataArray | xr.Dataset:
    """Describe each returned frequency grid, clearing stale spacing after reduction."""
    grid: dict[str, Any] = {}
    if "frequency" in result.dims:
        frequency = result.coords["frequency"]
        # The definition of a uniform grid the adjacent-bin measures use.
        spacing = _uniform_grid_spacing(frequency.values)
        if spacing is not None and spacing > 0:
            grid["frequency_bin_spacing"] = spacing
            units = result.attrs.get("frequency_units", frequency.attrs.get("units"))
            if units is not None:
                grid["frequency_bin_spacing_units"] = units

    def grid_attrs(data: xr.DataArray | xr.Dataset) -> dict[str, Any]:
        attrs = {
            key: value
            for key, value in data.attrs.items()
            if key not in {"frequency_bin_spacing", "frequency_bin_spacing_units"}
        }
        if "frequency" in data.dims:
            attrs.update(grid)
        return attrs

    updated = result.copy(deep=False)
    updated.attrs = grid_attrs(result)
    if isinstance(result, xr.Dataset):
        for name, variable in result.data_vars.items():
            updated[name].attrs = grid_attrs(variable)
    return updated
