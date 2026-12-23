"""Monte Carlo size of surrogate_test when artifact_samples leave windows few trials.

Independent white-noise signals (2 signals, 10 trials, 3 one-second windows at
100 Hz, NW=2 so 3 tapers and a 2 Hz half bandwidth). ``artifact_samples``
drops trial windows so that window 0 keeps 1 trial and the others keep 2 or
10. Each dataset is a separate ``surrogate_test`` call, because the family
spans the windows and the windows share each trial's draw.

The exact size of a Monte Carlo test with 19 surrogates at these alphas is
alpha itself (``20 * alpha`` is an integer) for rotation. For conjugation it
is up to 0.001 less, as the 2**9 = 512 distinct surrogates of 10 trials can
tie with the estimate; every limit (five standard errors) is above 0.02.
"""

import warnings

import numpy as np
import pytest

from spectral_connectivity import Connectivity, Multitaper
from tests._monte_carlo import replicate_mean_and_limit

SAMPLING_FREQUENCY = 100
WINDOW = 100  # samples per 1 s window
N_TRIALS = 10
N_SURROGATES = 19
N_DATASETS = 400
ALPHAS = np.array([0.05, 0.25, 0.5])
# Frequencies at least two bandwidths apart, away from 0 Hz and Nyquist.
TEST_FREQUENCIES = [10, 20, 30, 40]
# (kind, measure, trials kept in each window)
ROTATION = ("phase_rotation", "magnitude_squared_coherence", (1, 2, 10))
CONJUGATION = ("conjugation", "imaginary_coherence", (1, 10, 10))


def _artifact_samples(kept_per_window):
    artifacts = np.zeros((len(kept_per_window) * WINDOW, N_TRIALS), dtype=bool)
    for window, n_kept in enumerate(kept_per_window):
        artifacts[window * WINDOW + 10, n_kept:] = True
    return artifacts


def _simulate(kind, measure, kept_per_window, n_datasets=N_DATASETS):
    """Per dataset: whether the family (windows other than 0) rejects at each
    alpha, and the fraction of TEST_FREQUENCIES rejected uncorrected in each
    window, at each alpha. Shapes (n_datasets, n_alphas) and (n_datasets,
    n_windows, n_alphas)."""
    artifacts = _artifact_samples(kept_per_window)
    family_rejects, element_rejects = [], []
    for seed in range(n_datasets):
        rng = np.random.default_rng(seed)
        signals = rng.standard_normal((artifacts.shape[0], N_TRIALS, 2))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "artifact_samples drops", UserWarning)
            warnings.filterwarnings(
                "ignore", ".*observation_weights leave fewer than 2", UserWarning
            )
            multitaper = Multitaper(
                signals,
                sampling_frequency=SAMPLING_FREQUENCY,
                time_window_duration=1.0,
                time_halfbandwidth_product=2,
                artifact_samples=artifacts,
            )
            result = Connectivity.from_transform(multitaper).surrogate_test(
                measure,
                kind=kind,
                n_surrogates=N_SURROGATES,
                random_state=10**6 + seed,
            )
        fwer = result.fwer_p_value[1:, ..., 0, 1]
        family_rejects.append(np.nanmin(fwer) <= ALPHAS)
        p_value = result.p_value[:, TEST_FREQUENCIES, 0, 1]
        element_rejects.append((p_value[..., np.newaxis] <= ALPHAS).mean(axis=1))
    return np.array(family_rejects, dtype=float), np.array(element_rejects)


def _assert_size(rejects, alphas=ALPHAS):
    """``rejects`` ``(n_datasets, n_alphas)`` average to ``alphas``."""
    for alpha, replicates in zip(alphas, rejects.T, strict=True):
        rate, limit = replicate_mean_and_limit(replicates)
        assert abs(rate - alpha) < limit, f"{alpha=}: rate {rate}, limit {limit}"


@pytest.mark.slow
@pytest.mark.parametrize("design", [ROTATION, CONJUGATION], ids=lambda design: design[0])
def test_size_with_a_single_trial_window(design):
    """A window with one kept trial is unchanged by rotating or conjugating
    that trial; left in the family, its observed maximum floors every surrogate
    maximum and the family-wise rate falls far below alpha. Excluded, the
    family of the other windows holds its size, and so does each element of
    those windows, including the one keeping 2 trials under rotation."""
    family_rejects, element_rejects = _simulate(*design)
    _assert_size(family_rejects)
    for window in (1, 2):
        _assert_size(element_rejects[:, window])


@pytest.mark.parametrize("design", [ROTATION, CONJUGATION], ids=lambda design: design[0])
def test_planted_single_trial_window_in_the_family_is_caught(monkeypatch, design):
    """With window 0 left in the family, the family-wise rate is at most a few
    percent at every alpha: outside the full simulation's limits at 0.25 and
    0.5 (at 0.05 the limit is as wide as alpha)."""
    mask_single_unit_bins = Connectivity._mask_single_unit_bins

    def keep_single_unit_bins(self, kind, method, unit_axes, estimate, tested, kwargs):
        _, units = mask_single_unit_bins(
            self, kind, method, unit_axes, estimate, tested, kwargs
        )
        return tested, units

    monkeypatch.setattr(Connectivity, "_mask_single_unit_bins", keep_single_unit_bins)
    with warnings.catch_warnings():
        # Window 0 is now tested with its single unit.
        warnings.filterwarnings("ignore", ".*distinct surrogates", UserWarning)
        family_rejects, _ = _simulate(*design, n_datasets=100)
    rates = family_rejects.mean(axis=0)
    full_limits = 5 * np.sqrt(ALPHAS * (1 - ALPHAS) / N_DATASETS)
    np.testing.assert_array_less(rates[1:], (ALPHAS - full_limits)[1:])
