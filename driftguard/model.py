"""Credit default model: a scikit learn pipeline with preprocessing."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET


def build_model(seed: int = 7) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def train(data: pd.DataFrame, seed: int = 7, sample_weight=None) -> Pipeline:
    model = build_model(seed)
    kwargs = {"clf__sample_weight": sample_weight} if sample_weight is not None else {}
    model.fit(data[FEATURES], data[TARGET], **kwargs)
    return model


def auc(model: Pipeline, data: pd.DataFrame) -> float:
    return float(roc_auc_score(data[TARGET], model.predict_proba(data[FEATURES])[:, 1]))
