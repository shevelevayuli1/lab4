"""Эксперимент с ансамблем или полносвязной нейронной сетью."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from grader_contracts.ensembles import EnsembleInput, EnsembleResult

def _to_binary_target(y: np.ndarray) -> np.ndarray:
    """Приводит целевую переменную к бинарному виду 0 и 1."""
    y_flat = np.asarray(y).ravel()
    unique_vals = np.unique(y_flat)
    if set(unique_vals.tolist()) == {1, 2}:
        # 1 = хороший клиент, 2 = плохой клиент
        return (y_flat == 2).astype(int)
    if len(unique_vals) == 2:
        return (y_flat == unique_vals[-1]).astype(int)
    return y_flat.astype(int)

def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучите выбранную модель и верните вероятности, метки и метрики на test."""
    X_train = np.asarray(data.train_features)
    y_train = _to_binary_target(data.train_target)
    X_test = np.asarray(data.test_features)
    y_test = _to_binary_target(data.test_target)

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=150,
                    max_leaf_nodes=15,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=data.random_seed,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y_test, probabilities))
    accuracy = float(accuracy_score(y_test, predictions))
    precision = float(precision_score(y_test, predictions, zero_division=0))
    recall = float(recall_score(y_test, predictions, zero_division=0))
    f1 = float(f1_score(y_test, predictions, zero_division=0))

    return EnsembleResult(
        model_name="HistGradientBoostingClassifier (lr=0.05, max_leaf_nodes=15)",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=roc_auc,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
    )
