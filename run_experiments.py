"""Скрипт для запуска экспериментов на german.csv и сохранения experiment_results.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42

def _to_binary_target(y_raw: np.ndarray) -> np.ndarray:
    y_flat = np.asarray(y_raw).ravel()
    unique_set = set(np.unique(y_flat).tolist())
    if unique_set == {1, 2}:
        return (y_flat == 2).astype(int)
    if unique_set == {0, 1}:
        return y_flat.astype(int)
    sorted_vals = sorted(unique_set)
    return (y_flat == sorted_vals[-1]).astype(int)

def load_german_dataset(csv_path: Path):
    df = pd.read_csv(csv_path, sep=";")
    target_col = "Creditability"
    X = df.drop(columns=[target_col])
    y = _to_binary_target(df[target_col].to_numpy())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    return X_train, X_test, y_train, y_test

def evaluate_model(name: str, estimator, X_train, y_train, X_test, y_test) -> dict:
    """Обучает модель только на train и считает метрики на test."""
    estimator.fit(X_train, y_train)
    probs = estimator.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    return {
        "model_name": name,
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
    }

def main() -> None:
    csv_path = Path(__file__).resolve().parent / "german.csv"
    X_train, X_test, y_train, y_test = load_german_dataset(csv_path)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    et = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    hgb = Pipeline(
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
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    mlp = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    alpha=1.0,
                    max_iter=500,
                    early_stopping=True,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    voting = VotingClassifier(
        estimators=[("hgb", hgb), ("rf", rf), ("mlp", mlp)],
        voting="soft",
    )

    candidates = [
        ("RandomForestClassifier (n_estimators=200, max_depth=8)", rf),
        ("ExtraTreesClassifier (n_estimators=200, max_depth=10)", et),
        ("HistGradientBoostingClassifier (lr=0.05, max_leaf_nodes=15)", hgb),
        ("MLPClassifier ((64, 32), alpha=1.0, early_stopping=True)", mlp),
        ("VotingClassifier (soft: HGB + RF + MLP)", voting),
    ]

    results = []
    for label, est in candidates:
        res = evaluate_model(label, est, X_train, y_train, X_test, y_test)
        results.append(res)
        print(
            f"{res['model_name']} | "
            f"ROC-AUC: {res['roc_auc']:.4f} | "
            f"Acc: {res['accuracy']:.4f} | "
            f"Prec: {res['precision']:.4f} | "
            f"Rec: {res['recall']:.4f} | "
            f"F1: {res['f1']:.4f}"
        )

    best_model = max(results, key=lambda item: item["roc_auc"])
    output_payload = {
        "random_seed": RANDOM_SEED,
        "test_size": 0.2,
        "selected_model": best_model["model_name"],
        "selected_metrics": best_model,
        "all_experiments": results,
    }

    out_path = Path(__file__).resolve().parent / "experiment_results.json"
    out_path.write_text(
        json.dumps(output_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nСохранено в {out_path.name}. Лучшая модель по ROC-AUC: {best_model['model_name']}")

if __name__ == "__main__":
    main()
