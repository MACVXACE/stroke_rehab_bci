"""Offline checks of the DCD-RLS filter and CSP on synthetic signals. Nothing here is an accuracy estimate."""
import numpy as np
import pytest

from src.adaptive_filtering import _HAVE_NUMBA, DCDRLSFilter, clean_trial
from src.feature_extraction import CustomCSP


def contaminated_trial(n_channels=4, n_times=2000, lag=1, seed=0):
    """Clean noise plus a reference signal delayed by `lag` samples and scaled per channel."""
    rng = np.random.default_rng(seed)
    clean = rng.normal(size=(n_channels, n_times))
    ref = 10.0 * rng.normal(size=(1, n_times))
    gains = np.linspace(0.5, 2.0, n_channels)
    artifact = np.zeros_like(clean)
    artifact[:, lag:] = gains[:, None] * ref[0, :-lag]
    return clean, ref, clean + artifact, gains


def test_filter_recovers_lag_and_gain():
    _, ref, noisy, gains = contaminated_trial(lag=1)
    for channel, gain in enumerate(gains):
        f = DCDRLSFilter(n_ref=1, taps_per_ref=3)
        for t in range(noisy.shape[1]):
            f.step(ref[:, t], noisy[channel, t])
        np.testing.assert_allclose(f.w, [0.0, gain, 0.0], atol=0.05)


def test_cleaning_removes_the_artifact():
    clean, ref, noisy, _ = contaminated_trial()
    cleaned = clean_trial(noisy, ref, use_numba=False)
    before = np.mean((noisy - clean) ** 2)
    after = np.mean((cleaned - clean) ** 2)
    assert after < 0.01 * before


def test_batched_filter_matches_single_channel_filters():
    _, ref, noisy, _ = contaminated_trial(n_times=500)
    batched = clean_trial(noisy, ref, use_numba=False)
    for channel in range(noisy.shape[0]):
        f = DCDRLSFilter(n_ref=1, taps_per_ref=3)
        single = [f.step(ref[:, t], noisy[channel, t]) for t in range(noisy.shape[1])]
        np.testing.assert_allclose(batched[channel], single, rtol=0, atol=1e-9)


@pytest.mark.skipif(not _HAVE_NUMBA, reason="numba not installed")
def test_numba_matches_pure_python():
    _, ref, noisy, _ = contaminated_trial(n_times=500)
    np.testing.assert_allclose(clean_trial(noisy, ref, use_numba=True),
                               clean_trial(noisy, ref, use_numba=False), rtol=0, atol=1e-9)


def test_cleaning_is_causal():
    _, ref, noisy, _ = contaminated_trial(n_times=500)
    changed, changed_ref = noisy.copy(), ref.copy()
    changed[:, 300:] = 1e3
    changed_ref[:, 300:] = -1e3
    np.testing.assert_array_equal(clean_trial(noisy, ref)[:, :300],
                                  clean_trial(changed, changed_ref)[:, :300])


def two_class_trials(n_trials=40, n_channels=6, n_times=400, seed=0):
    """Class 0 has extra variance along one random direction, class 1 along an orthogonal one."""
    rng = np.random.default_rng(seed)
    directions = np.linalg.qr(rng.normal(size=(n_channels, 2)))[0]
    y = np.arange(n_trials) % 2
    X = rng.normal(size=(n_trials, n_channels, n_times))
    for i, label in enumerate(y):
        X[i] += np.outer(directions[:, label], 4.0 * rng.normal(size=n_times))
    return X, y, directions


def test_csp_finds_the_planted_directions():
    X, y, directions = two_class_trials()
    csp = CustomCSP(n_components=2).fit(X, y)
    for spatial_filter, direction in zip(csp.filters_, directions.T):
        cosine = abs(spatial_filter @ direction) / np.linalg.norm(spatial_filter)
        assert cosine > 0.95
    assert csp.eigenvalues_[0] > 0.8 and csp.eigenvalues_[1] < 0.2


def test_csp_features_separate_held_out_trials():
    X, y, _ = two_class_trials()
    features = CustomCSP(n_components=2).fit(X[:20], y[:20]).transform(X[20:])
    predicted = (features[:, 1] > features[:, 0]).astype(int)
    np.testing.assert_array_equal(predicted, y[20:])


def test_csp_flat_trial_gives_finite_features():
    X, y, _ = two_class_trials()
    features = CustomCSP(n_components=4).fit(X, y).transform(np.zeros((1, X.shape[1], X.shape[2])))
    assert np.isfinite(features).all()
