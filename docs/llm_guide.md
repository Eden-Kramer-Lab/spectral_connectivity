# Guide for AI coding assistants

This page is for AI coding assistants (and the people prompting them) writing
code that uses `spectral_connectivity`. It covers the one workflow to use, the
conventions that are easy to get wrong, and where to look things up. Every code
block runs as a doctest in the test suite (`tests/test_cookbook.py`).

## The workflow

Use `multitaper_connectivity`. It takes the time series and returns a labeled
`xarray` object; you do not need `Multitaper` or `Connectivity` unless you need
something the wrapper does not expose.

- Input shape is `(n_time_samples, n_trials, n_signals)`, or
  `(n_time_samples, n_signals)` for a single trial. An `xarray.DataArray` with
  named dimensions also works.
- `sampling_frequency` is in Hz. All durations are in seconds.
- One `method` name returns a `DataArray`; a list of names, or no `method`,
  returns a `Dataset` with one variable per measure.

```python
>>> import numpy as np
>>> from spectral_connectivity import list_measures, multitaper_connectivity
>>> rng = np.random.default_rng(0)
>>> leader = rng.standard_normal((1003, 20))
>>> # Signal "b" is signal "a" delayed by 3 samples (6 ms at 500 Hz), plus noise.
>>> time_series = np.stack([leader[3:], leader[:-3]], axis=-1)
>>> time_series += 0.5 * rng.standard_normal(time_series.shape)
>>> time_series.shape  # (n_time_samples, n_trials, n_signals)
(1000, 20, 2)
>>> coherence = multitaper_connectivity(
...     time_series,
...     sampling_frequency=500,
...     method="magnitude_squared_coherence",
...     signal_names=["a", "b"],
... )
>>> coherence.dims
('time', 'frequency', 'source', 'target')
>>> bool(coherence.sel(source="a", target="b").mean() > 0.5)
True

```

## Find measures with `list_measures()`

Do not guess method names: `list_measures()` returns one `MeasureInfo` per
valid `method`, with what its values mean.

```python
>>> granger = next(
...     m for m in list_measures() if m.name == "pairwise_spectral_granger_prediction"
... )
>>> granger.value_range, granger.units, granger.dims
((0.0, inf), '1', ('time', 'frequency', 'source', 'target'))
>>> granger.is_directed
True
>>> [m.name for m in list_measures(directed=True)][:3]
['pairwise_spectral_granger_prediction', 'directed_phase_lag_index', 'subset_pairwise_spectral_granger_prediction']

```

`interpretation` says how to read the values, and
[Connectivity Metric Ranges](CONNECTIVITY_METRIC_RANGES.md) tabulates all of
it. An unknown name raises an error listing the closest valid names.

## Direction

In the wrapper's results, `result.sel(source="a", target="b")` is always the
influence of `a` on `b`, and for phase measures, positive means `a` leads `b`.

```python
>>> granger = multitaper_connectivity(
...     time_series,
...     sampling_frequency=500,
...     method="pairwise_spectral_granger_prediction",
...     signal_names=["a", "b"],
... ).mean("frequency")
>>> bool(granger.sel(source="a", target="b") > granger.sel(source="b", target="a"))
True

```

The lower-level `Connectivity` methods return plain arrays in the same order:
`result[..., i, j]` is `i -> j` for every directed measure, and for
`directed_phase_lag_index`, `phase_slope_index`, `delay`, and `group_delay` a
positive `result[..., i, j]` (above 0.5 for the directed phase lag index)
means `i` leads `j`.

Prefer the wrapper's labeled results so you never index these by hand.

## Choosing parameters

- `time_window_duration` defaults to the whole recording (one window). Set it,
  and `time_window_step`, for a time-resolved result.
- The common settings `time_window_duration`, `time_window_step`,
  `time_halfbandwidth_product`, `n_tapers`, and `detrend_type` are named
  arguments of `multitaper_connectivity`. Put any other `Multitaper` setting in
  `transform_kwargs={...}` and measure settings in `connectivity_kwargs={...}`;
  a misspelled key raises instead of being ignored. Passing those as plain
  keyword arguments is the deprecated 2.x form. The working precision `dtype`
  and the directed measures' `minimum_phase_tolerance` and
  `minimum_phase_max_iterations` are named arguments of every wrapper.
- Multitaper frequency resolution is the full DPSS concentration bandwidth,
  `2 * time_halfbandwidth_product / time_window_duration` Hz. It describes
  spectral smoothing; FFT bin spacing also depends on the FFT length and
  zero-padding. There are `2 * time_halfbandwidth_product - 1` requested tapers
  (rounded down). Low-bias filtering drops any requested taper whose spectral
  concentration is at or below 0.9, with a warning, and `n_tapers` reports the
  count used: a larger `n_tapers` needs a larger `time_halfbandwidth_product`.
- `suggest_parameters` picks these from the sampling rate, recording length,
  and the resolution you need:

```python
>>> from spectral_connectivity import suggest_parameters
>>> parameters = suggest_parameters(
...     sampling_frequency=500, signal_duration=10.0, frequency_resolution=2.0
... )
>>> parameters["time_window_duration"], parameters["time_halfbandwidth_product"]
(3.0, 3.0)
>>> parameters["n_tapers"]
5

```

## Pitfalls

- **Read the scientific pitfalls first.** [Choosing a measure](choosing_a_measure.md)
  says which measure answers which question, and its
  [Pitfalls](choosing_a_measure.md#pitfalls) cover the mistakes common to
  every measure.
- **Use the shared result schema.** Common attrs include `transform`,
  `sampling_frequency` when known, `n_observations`, independence flags,
  `is_exact_spectrum`, and `output_schema_version=1`. Remaining settings are in
  `transform_parameters_json`, with `estimator`/`execution` records. The 15
  released `mt_*` attributes are compatibility copies scheduled for removal
  in 4.0. Multitaper's `frequency_resolution` property and helper names remain
  supported. See the [schema reference](cookbook.md#result-schema-and-transform-bandwidth).
- **Rate-adjusting spike-field coherence.** Call
  `statistics.coherence_rate_adjustment` with `Connectivity.power()` of the
  spike train and `is_one_sided=True` (that spectrum is one-sided), the spikes
  given to the transform as counts per sample, and
  `dt = 1 / sampling_frequency`. Leave out 0 Hz (and, with the default mean
  removal, the bins within a taper bandwidth of it); the Nyquist bin is valid
  only with a two-sided spectrum.
  For a two-sided spectrum
  (`Connectivity.power(one_sided=False)`; the wrappers do not return one) pass
  `is_one_sided=False`. Omitting the keyword warns and assumes one-sided.
- **Partial coherence with few trials.** With at most about 2.5 trials x
  tapers per signal pass `connectivity_kwargs={"shrinkage": "auto"}` and
  report `Connectivity.partial_coherence_shrinkage()`, which the wrapper does
  not return; with more, leave `shrinkage` unset.
- **Group measures need labels.** Pass `group_labels=...` (one label per
  signal, e.g. `["CA1", "CA1", "PFC"]`) directly to `multitaper_connectivity`
  or `fourier_connectivity` for `canonical_coherence`,
  `blockwise_spectral_granger_prediction`, and the other `group_pairwise` and
  `multivariate_components` measures. The labels reach only the measures that
  take them, so one call may mix group and pairwise measures.
- **Band summaries.** Use `frequency_bands={"theta": (4, 8)}` rather than
  averaging frequency bins by hand: phase measures get a circular mean and
  complex measures a complex mean.
- **Intervals for band statistics leave out trials.** Pass the bands to
  `Connectivity.jackknife(method, leave_out="trial", frequency_bands=...)`,
  which reduces every leave-one-out replicate to the bands before forming the
  interval. Do not average a per-frequency jackknife over a band:
  `leave_out="observation"` leaves out tapers (segments, for `Welch`), and
  tapers' coefficients are correlated across nearby frequencies, so the band
  interval is too narrow (see the Notes of `Connectivity.jackknife`), and
  `frequency_bands` refuses it (as `phase_slope_index` does with 3 or more
  trials). For band means of coherence, `phase_locking_value`,
  `partial_coherence` and spectral Granger pass
  `interval_center="bias_corrected"`; keep the default for power, phase and
  `imaginary_coherence`, and at single frequencies. A band interval that excludes 0 is not
  evidence of coupling: use `Connectivity.surrogate_test`.
  For another statistic over frequencies that changes smoothly with the data
  (a difference, ratio or slope; not a maximum or the frequency of a peak,
  whose intervals can be far too narrow without a warning), compute it from the replicates of
  `leave_out="trial"` (`keep_replicates=True`) and pass them to
  `statistics.jackknife_confidence_interval`. Leaving out trials needs at
  least 3. `JackknifeResult.leave_out_unit` says what the replicates left out
  (`"trial"`, `"taper"` or `"segment"`), and where artifacts drop a trial from
  some bins, `replicate_is_valid` marks the replicates that count in each bin
  (for a statistic of several bins, pass the elementwise OR of their masks,
  and check that each bin has at least 3).

  ```python
  >>> from spectral_connectivity import Connectivity, Multitaper
  >>> banded = Connectivity.from_transform(
  ...     Multitaper(time_series, sampling_frequency=500, time_halfbandwidth_product=2)
  ... ).jackknife(
  ...     "magnitude_squared_coherence", leave_out="trial", frequency_bands={"theta": (4, 8)},
  ...     interval_center="bias_corrected", keep_replicates=True,
  ... )
  >>> banded.estimate.shape  # (n_time_windows, n_bands, n_signals, n_signals)
  (1, 1, 2, 2)
  >>> banded.replicates.shape[0]  # one replicate per trial
  20
  >>> banded.frequency_bands, banded.leave_out_unit
  ({'theta': (4, 8)}, 'trial')

  ```
- **Other transforms.** For a `Welch`, `ShortTimeFourierTransform`,
  `MorletWavelet`, or your own transform, call
  `spectral_connectivity.connectivity_to_xarray(transform,
  ["power", "magnitude_squared_coherence"], frequency_bands=...)` rather than
  looping over measures and calling `frequency_band_reduce`: it takes a list of
  measures and the same frequency options as `multitaper_connectivity`.
- **Frequency ranges include both endpoints.** `frequency_range=(8, 12)` keeps
  the bins at 8 and 12 Hz. Pass it to the wrapper itself, also for
  `phase_slope_index`, `group_delay`, and `delay`, which then consume only
  those bins. Their old `frequencies_of_interest` excluded the edges and is
  deprecated; do not write new code with it.
- **Avoid the deprecated 2.x spellings** in new code: use
  `magnitude_squared_coherence` (not `coherence_magnitude`, and index default
  results by the new name), `Connectivity.from_transform` (not
  `from_multitaper`), `power_confidence_intervals(n_observations=...,
  confidence_level=...)` (not `n_tapers=` or `ci=`),
  `suggest_parameters(frequency_resolution=...)` (not
  `desired_freq_resolution=`), and
  the `transform_kwargs`/`connectivity_kwargs` mappings for advanced
  settings. Each old form still works through 3.x with a
  `DeprecationWarning`.
- **Artifacts and NaN.** Do not let NaN reach the transform: pass
  `transform_kwargs={"artifact_samples": "nonfinite"}`, or a boolean mask that
  is `True` at the artifacts, the samples to leave out (invert a mask of valid
  samples with `~`). A trial's window touching an artifact is dropped whole,
  so use windows that fit between artifacts, or see the recipe for
  `"artifact_handling": "missing_data_tapers"`. The outputs mark what is kept:
  `Multitaper.valid_windows`, `Multitaper.n_kept_tapers`, and
  `Connectivity.n_valid_observations`, the per-bin counts to give the
  statistics functions instead of `n_observations`; a bin keeping too few
  (fewer than 2 for coherence, none for power) is NaN in their results. See
  the [recipe](cookbook.md#leave-out-artifacts-and-missing-samples).

  ```python
  >>> with_gap = time_series.copy()
  >>> with_gap[500:520, 3] = np.nan  # an artifact in trial 3
  >>> multitaper_connectivity(
  ...     with_gap, sampling_frequency=500, time_window_duration=0.5,
  ...     method="pairwise_phase_consistency",
  ...     transform_kwargs={"artifact_samples": "nonfinite"},
  ... ).sizes["time"]
  4

  ```
- **GPU.** Set `SPECTRAL_CONNECTIVITY_ENABLE_GPU=true` *before* importing the
  package; setting it later has no effect.

```python
>>> bands = multitaper_connectivity(
...     time_series,
...     sampling_frequency=500,
...     method=["magnitude_squared_coherence", "coherence_phase"],
...     signal_names=["a", "b"],
...     frequency_bands={"theta": (4, 8), "gamma": (30, 50)},
... )
>>> bands.coherence_phase.dims
('time', 'band', 'source', 'target')
>>> bool(bands.coherence_phase.sel(band="gamma", source="a", target="b") > 0)
True

```

## Uncertainty

`Connectivity.jackknife(method, leave_out=...)` returns a bias-corrected
estimate, standard error, and confidence interval. `leave_out` has no default.
For recordings of several trials (at least 3) pass `"trial"`, which leaves out
one whole trial at a time, so the interval includes the variability between
trials:

```python
>>> from spectral_connectivity import Connectivity, Multitaper
>>> connectivity = Connectivity.from_transform(
...     Multitaper(time_series, sampling_frequency=500, time_halfbandwidth_product=2)
... )
>>> result = connectivity.jackknife("magnitude_squared_coherence", leave_out="trial")
>>> result.estimate.shape == result.standard_error.shape
True
>>> result.n_replicates  # one per trial
20

```

For a single trial pass `"observation"`, which leaves out one taper at a time.
Do not use it for several trials that may differ: it treats the tapers of one
trial as independent draws from one shared spectrum, so its interval is too
narrow.

```python
>>> one_trial = Connectivity.from_transform(
...     Multitaper(time_series[:, :1], sampling_frequency=500, time_halfbandwidth_product=2)
... )
>>> by_taper = one_trial.jackknife("magnitude_squared_coherence", leave_out="observation")
>>> by_taper.n_replicates  # one per taper
3

```

For an interval on a band value, pass `frequency_bands` to the same call
with `leave_out="trial"` (see the pitfall above).

For significance, `Connectivity.surrogate_test(method, kind=...)` compares the
measure with its values on surrogate data. `kind` sets the null hypothesis:

| Question | `kind` | Needs | A shared stimulus-locked response |
| --- | --- | --- | --- |
| Do the signals covary from trial to trial? | `"trial_shuffle"` | 2+ trials | stays in the null |
| Are the signals independent at all? | `"phase_rotation"` | 2+ trials (or averaged non-overlapping time windows), the half bandwidth | is rejected |
| Is there more than zero-lag mixing? | `"conjugation"` | 2+ trials (or averaged non-overlapping time windows) | is rejected if lagged |

Report `fwer_p_value` (family-wise over every frequency and pair by default);
`p_value` is uncorrected:

```python
>>> tested = connectivity.surrogate_test(
...     "magnitude_squared_coherence", kind="trial_shuffle", n_surrogates=99, random_state=0
... )
>>> tested.fwer_p_value.shape == tested.estimate.shape
True
>>> tested.alternative  # "auto" resolved for this measure
'greater'

```

## Where to look next

- `help(spectral_connectivity.multitaper_connectivity)` for every wrapper
  option (frequency cropping, decimation, `xarray` input dimensions).
- Each `Connectivity` measure's docstring has a runnable example.
- `help(spectral_connectivity.SpectralTransform)` for the interface a custom
  transform needs to work with `Connectivity.from_transform`.
- `help(spectral_connectivity.VARSpectrum)` for the exact connectivity of a
  VAR model (label it with `connectivity_to_xarray`, not
  `multitaper_connectivity`; see the
  [cookbook recipe](cookbook.md#exact-connectivity-of-a-var-model)).
- The [Cookbook](cookbook.md) has recipes for common tasks.
