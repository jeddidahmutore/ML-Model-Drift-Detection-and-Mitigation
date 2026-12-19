"""Monitor a stream of batches for data drift and performance decay."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .data import FEATURES
from .detectors import PSI_ALERT, FeatureDrift, PageHinkley, feature_drift


@dataclass
class BatchReport:
    month: int
    features: list[FeatureDrift]
    auc: float | None = None
    concept_alarm: bool = False

    @property
    def drifted(self) -> list[str]:
        return [f.feature for f in self.features if f.severity == "alert"]

    @property
    def max_psi(self) -> float:
        return max(f.psi for f in self.features)

    @property
    def data_alarm(self) -> bool:
        return self.max_psi >= PSI_ALERT

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "month": self.month, "feature": f.feature, "kind": f.kind, "psi": f.psi, "js": f.js,
            "test": f.test, "statistic": f.statistic, "p_value": f.p_value, "severity": f.severity,
        } for f in self.features])


@dataclass
class DriftMonitor:
    """Compares each batch with a reference window.

    ``baseline_auc`` is the model's AUC on held out reference data. The
    Page Hinkley test watches the AUC drop below that baseline, which is
    how concept drift shows up once labels arrive.
    """

    reference: pd.DataFrame
    baseline_auc: float | None = None
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    detector: PageHinkley = field(default_factory=PageHinkley)

    def check(self, batch: pd.DataFrame, month: int, batch_auc: float | None = None) -> BatchReport:
        drifts = [feature_drift(self.reference[f], batch[f], f) for f in self.features]
        alarm = False
        if batch_auc is not None and self.baseline_auc is not None:
            alarm = self.detector.update(max(self.baseline_auc - batch_auc, 0.0))
        return BatchReport(month=month, features=drifts, auc=batch_auc, concept_alarm=alarm)

    def rebase(self, reference: pd.DataFrame, baseline_auc: float) -> None:
        """Adopt a new reference after retraining."""
        self.reference = reference
        self.baseline_auc = baseline_auc
        self.detector.reset()
