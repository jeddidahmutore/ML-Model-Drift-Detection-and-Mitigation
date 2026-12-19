import numpy as np
import pandas as pd

from driftguard.detectors import PSI_ALERT, PageHinkley, chi2_test, feature_drift, ks_test, psi


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    b = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, b) < 0.02


def test_psi_flags_a_large_shift():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0, 1, 5000))
    b = pd.Series(rng.normal(1.5, 1, 5000))
    assert psi(a, b) > PSI_ALERT


def test_ks_detects_shift_and_ignores_noise():
    rng = np.random.default_rng(2)
    a = pd.Series(rng.normal(0, 1, 3000))
    assert ks_test(a, pd.Series(rng.normal(0, 1, 3000)))[1] > 0.01
    assert ks_test(a, pd.Series(rng.normal(0.5, 1, 3000)))[1] < 1e-6


def test_chi2_on_categories_with_a_new_level():
    a = pd.Series(["a"] * 500 + ["b"] * 500)
    b = pd.Series(["a"] * 300 + ["b"] * 300 + ["c"] * 400)
    stat, p = chi2_test(a, b)
    assert stat > 0 and p < 1e-6


def test_feature_drift_reports_kind_and_severity():
    a = pd.Series(["x", "y"] * 500)
    result = feature_drift(a, a, "segment")
    assert result.kind == "categorical" and result.severity == "ok"


def test_page_hinkley_raises_on_sustained_increase():
    detector = PageHinkley(threshold=0.08)
    stable = [detector.update(0.01) for _ in range(5)]
    assert not any(stable)
    assert any(detector.update(0.15) for _ in range(3))
