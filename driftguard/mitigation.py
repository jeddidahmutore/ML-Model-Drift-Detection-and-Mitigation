"""Mitigation strategies, replayed month by month on a stream.

Labels for month t arrive at the end of that month, so a model is scored on
month t before it can learn from it. Each strategy decides when to retrain:

* static: never retrain (the baseline most teams start with),
* periodic: retrain every ``period`` months on a sliding window,
* drift_triggered: retrain only when a data or concept alarm fires,
* weighted: like drift_triggered, but recent months get more sample weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import model as m
from .monitor import BatchReport, DriftMonitor

STRATEGIES = ["static", "periodic", "drift_triggered", "weighted"]


@dataclass
class StrategyResult:
    strategy: str
    aucs: list[float]
    retrain_months: list[int]
    reports: list[BatchReport] = field(default_factory=list)

    @property
    def mean_auc(self) -> float:
        return float(np.mean(self.aucs))

    @property
    def retrains(self) -> int:
        return len(self.retrain_months)


def _baseline(data: pd.DataFrame, seed: int):
    train_df, hold = train_test_split(data, test_size=0.25, random_state=seed, stratify=data[m.TARGET])
    model = m.train(train_df, seed)
    return model, m.auc(model, hold)


def run_strategy(strategy: str, reference: pd.DataFrame, batches: list[pd.DataFrame], window: int = 3,
                 period: int = 3, seed: int = 7) -> StrategyResult:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")

    model, base_auc = _baseline(reference, seed)
    monitor = DriftMonitor(reference=reference, baseline_auc=base_auc)
    seen: list[pd.DataFrame] = []
    aucs, retrains, reports = [], [], []

    for month, batch in enumerate(batches):
        score = m.auc(model, batch)
        report = monitor.check(batch, month, score)
        aucs.append(score)
        reports.append(report)
        seen.append(batch)

        due = (
            (strategy == "periodic" and (month + 1) % period == 0)
            or (strategy in ("drift_triggered", "weighted") and (report.data_alarm or report.concept_alarm))
        )
        if not due:
            continue

        recent = pd.concat(seen[-window:], ignore_index=True)
        weights = None
        if strategy == "weighted":
            ages = np.concatenate([np.full(len(b), len(seen[-window:]) - i - 1) for i, b in enumerate(seen[-window:])])
            weights = 0.5 ** ages  # each older month counts half as much
        model = m.train(recent, seed, sample_weight=weights)
        _, new_base = _baseline(recent, seed)
        monitor.rebase(recent, new_base)
        retrains.append(month)

    return StrategyResult(strategy, aucs, retrains, reports)


def compare(reference: pd.DataFrame, batches: list[pd.DataFrame], **kwargs) -> dict[str, StrategyResult]:
    return {s: run_strategy(s, reference, batches, **kwargs) for s in STRATEGIES}
