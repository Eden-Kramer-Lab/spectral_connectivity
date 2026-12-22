"""Monte Carlo size of surrogate_test when artifact_samples leave windows few trials.

Independent white-noise signals (2 signals, 10 trials, 3 one-second windows at
100 Hz, NW=2 so 3 tapers and a 2 Hz half bandwidth). ``artifact_samples``
drops trial windows so that window 0 keeps 1 trial and the others keep 2 or
10. Each dataset is a separate ``surrogate_test`` call, because the family
spans the windows and the windows share each trial's draw. Limits are five
standard errors of the replicate mean; the exact size of a Monte Carlo test
with 39 surrogates at these alphas is alpha itself (``40 * alpha`` is an
integer).
"""

import warnings

import numpy as np
import pytest

from spectral_connectivity import Connectivity, Multitaper

SAMPLING_FREQUENCY = 100
WINDOW = 100  # samples per 1 s window
N_TRIALS = 10
N_SURROGATES = 39
N_DATASETS = 1000
ALPHAS = np.array([0.05, 0.25, 0.5])
# Frequencies at least two bandwidths apart, away from 0 Hz and Nyquist.
TEST_FREQUENCIES = [10, 20, 30, 40]
# Family-wise rejection rates at ALPHAS of the designs below with the
# single-trial window left in the family (measured with this module's
# settings before the fix: 1000 datasets, 39 surrogates).
ROTATION_DEFECT_RATE = np.array([0.004, 0.010, 0.012])
CONJUGATION_DEFECT_RATE = np.array([0.0, 0.0, 0.0])


def _artifact_samples(kept_per_window):
    artifacts = np.zeros((len(kept_per_window) * WINDOW, N_TRIALS), dtype=bool)
    for window, n_kept in enumerate(kept_per_window):
        artifacts[window * WINDOW + 10, n_kept:] = True
    return artifacts


def _simulate(kind, measure, kept_per_window):
    """Per dataset: whether the family (windows other than 0) rejects at each
    alpha, and the fraction of TEST_FREQUENCIES rejected uncorrected in each
    window, at each alpha. Shapes (N_DATASETS, n_alphas) and (N_DATASETS,
    n_windows, n_alphas)."""
    artifacts = _artifact_samples(kept_per_window)
    family_rejects, element_rejects = [], []
    for seed in range(N_DATASETS):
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


def _limit(rejects):
    return 5 * rejects.std(axis=0, ddof=1) / np.sqrt(rejects.shape[0])


@pytest.fixture(scope="module")
def rotation():
    # Window 0 keeps 1 trial, window 1 keeps 2, window 2 keeps all 10.
    return _simulate("phase_rotation", "magnitude_squared_coherence", (1, 2, 10))


@pytest.fixture(scope="module")
def conjugation():
    # Window 0 keeps 1 trial; windows 1 and 2 keep all 10.
    return _simulate("conjugation", "imaginary_coherence", (1, 10, 10))


def test_rotation_family_wise_size_with_a_single_trial_window(rotation):
    """A window with one kept trial is invariant under whole-trial rotation;
    left in the family, its observed maximum floors every surrogate maximum
    and the family-wise rate falls far below alpha. Excluded, the family of
    the other windows holds its size."""
    family_rejects, _ = rotation
    rate, limit = family_rejects.mean(axis=0), _limit(family_rejects)
    np.testing.assert_array_less(np.abs(rate - ALPHAS), limit)
    # With window 0 in the family, this design rejected ROTATION_DEFECT_RATE
    # (measured once): outside the limits at every alpha.
    np.testing.assert_array_less(ROTATION_DEFECT_RATE, ALPHAS - limit)


def test_rotation_windows_with_two_or_more_trials_hold_their_size(rotation):
    """Per element, a window keeping 2 trials, and one keeping 10, hold alpha
    under rotation, whose surrogates are continuous even for 2 trials."""
    _, element_rejects = rotation
    for window in (1, 2):
        rejects = element_rejects[:, window]
        np.testing.assert_array_less(np.abs(rejects.mean(axis=0) - ALPHAS), _limit(rejects))


def test_conjugation_family_wise_size_with_a_single_trial_window(conjugation):
    """As for rotation: conjugating the only kept trial of window 0 conjugates
    its whole spectrum, which leaves imaginary_coherence unchanged."""
    family_rejects, element_rejects = conjugation
    rate, limit = family_rejects.mean(axis=0), _limit(family_rejects)
    np.testing.assert_array_less(np.abs(rate - ALPHAS), limit)
    np.testing.assert_array_less(CONJUGATION_DEFECT_RATE, ALPHAS - limit)
    for window in (1, 2):
        rejects = element_rejects[:, window]
        np.testing.assert_array_less(np.abs(rejects.mean(axis=0) - ALPHAS), _limit(rejects))
