"""Statistical drift detectors.

Feature (data) drift compares a production batch with the reference data:

* Population Stability Index (PSI), the standard in credit risk,
* Kolmogorov Smirnov test for numeric features,
* Jensen Shannon distance for any binned distribution,
* chi square test for categorical features.

Concept drift is watched on the model's error stream with the Page Hinkley test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

EPS = 1e-6

# Industry rule of thumb for PSI.
PSI_WARNING = 0.10
PSI_ALERT = 0.25


def _numeric_bins(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    """Quantile bin edges from the reference data, open at both ends."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def binned_distributions(reference: pd.Series, current: pd.Series, bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return matching probability vectors for reference and current data."""
    if pd.api.types.is_numeric_dtype(reference):
        edges = _numeric_bins(reference.to_numpy(dtype=float), bins)
        ref_counts = np.histogram(reference, bins=edges)[0]
        cur_counts = np.histogram(current, bins=edges)[0]
    else:
        categories = sorted(set(reference.unique()) | set(current.unique()))
        ref_counts = reference.value_counts().reindex(categories, fill_value=0).to_numpy()
        cur_counts = current.value_counts().reindex(categories, fill_value=0).to_numpy()
    ref_p = ref_counts / max(ref_counts.sum(), 1)
    cur_p = cur_counts / max(cur_counts.sum(), 1)
    return ref_p, cur_p


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. Above 0.25 is a significant shift."""
    ref_p, cur_p = binned_distributions(reference, current, bins)
    ref_p = np.clip(ref_p, EPS, None)
    cur_p = np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def js_distance(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Jensen Shannon distance in [0, 1] (base 2)."""
    ref_p, cur_p = binned_distributions(reference, current, bins)
    return float(jensenshannon(ref_p, cur_p, base=2))


def ks_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Two sample Kolmogorov Smirnov statistic and p value."""
    result = stats.ks_2samp(reference, current)
    return float(result.statistic), float(result.pvalue)


def chi2_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Chi square test of homogeneity for a categorical feature."""
    categories = sorted(set(reference.unique()) | set(current.unique()))
    table = np.vstack([
        reference.value_counts().reindex(categories, fill_value=0).to_numpy(),
        current.value_counts().reindex(categories, fill_value=0).to_numpy(),
    ])
    table = table[:, table.sum(axis=0) > 0]
    stat, pvalue, _, _ = stats.chi2_contingency(table)
    return float(stat), float(pvalue)


@dataclass
class FeatureDrift:
    feature: str
    kind: str
    psi: float
    js: float
    statistic: float
    p_value: float
    test: str

    @property
    def severity(self) -> str:
        if self.psi >= PSI_ALERT:
            return "alert"
        if self.psi >= PSI_WARNING:
            return "warning"
        return "ok"


def feature_drift(reference: pd.Series, current: pd.Series, feature: str) -> FeatureDrift:
    """Run every relevant test for one feature."""
    numeric = pd.api.types.is_numeric_dtype(reference)
    stat, pvalue = ks_test(reference, current) if numeric else chi2_test(reference, current)
    return FeatureDrift(
        feature=feature,
        kind="numeric" if numeric else "categorical",
        psi=psi(reference, current),
        js=js_distance(reference, current),
        statistic=stat,
        p_value=pvalue,
        test="KS" if numeric else "chi2",
    )


@dataclass
class PageHinkley:
    """Page Hinkley change detector for a stream of model errors.

    Raises an alarm when the cumulative deviation of the mean error rises
    more than ``threshold`` above its running minimum.
    """

    delta: float = 0.005
    threshold: float = 0.08
    min_samples: int = 2
    _n: int = 0
    _mean: float = 0.0
    _cum: float = 0.0
    _min: float = 0.0
    history: list[float] = field(default_factory=list)

    def update(self, value: float) -> bool:
        self._n += 1
        self._mean += (value - self._mean) / self._n
        self._cum += value - self._mean - self.delta
        self._min = min(self._min, self._cum)
        stat = self._cum - self._min
        self.history.append(stat)
        return self._n >= self.min_samples and stat > self.threshold

    def reset(self) -> None:
        self._n, self._mean, self._cum, self._min = 0, 0.0, 0.0, 0.0
