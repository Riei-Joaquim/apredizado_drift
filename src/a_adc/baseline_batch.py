"""E4: baseline em batch no estilo SPEAR (ref. 76 do artigo), para a Tabela 9 e as Figs. 14-15.

O artigo diz só que o SPEAR é um *super learner* com "default parameters" e "10s rolling
windows"; os learners de base não são descritos (risco R8). Aproximação:

- features: valores atuais + média, desvio, mínimo e máximo numa janela móvel de 10 s
  (só com o passado, dentro de cada arquivo de origem), a partir do parquet sem filtros;
- modelo: ``StackingClassifier`` com RF, ExtraTrees, HistGradientBoosting, kNN e regressão
  logística, meta-learner logístico, todos com parâmetros padrão (kNN e LR com padronização);
- avaliação: holdout estratificado 70/30 por artefato; F1 e Recall da classe anômala (F1A, RecallA).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from a_adc.datasets import PROCESSED

WINDOW = "10s"
STATS = ("mean", "std", "min", "max")


def rolling_features(df: pd.DataFrame, window: str = WINDOW) -> pd.DataFrame:
    """Valores atuais + estatísticas da janela móvel (passado, inclusive t) por arquivo de origem."""
    feats = [c for c in df.columns if c not in ("label", "source", "time")]
    X = df[feats].apply(pd.to_numeric, errors="coerce").astype(float)
    parts = []
    for _, idx in df.groupby("source", sort=False).indices.items():
        block = X.iloc[idx].set_axis(pd.DatetimeIndex(df["time"].iloc[idx]))
        roll = block.rolling(window)
        stats = [getattr(roll, s)().add_suffix(f"_{s}") for s in STATS]
        parts.append(pd.concat([block, *stats], axis=1).set_axis(X.index[idx]))
    return pd.concat(parts).loc[X.index]


def make_model(n_jobs: int = 1, seed: int = 1):
    from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                                  RandomForestClassifier, StackingClassifier)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def scaled(m):
        return make_pipeline(SimpleImputer(), StandardScaler(), m)

    base = [
        ("rf", make_pipeline(SimpleImputer(), RandomForestClassifier(random_state=seed, n_jobs=n_jobs))),
        ("et", make_pipeline(SimpleImputer(), ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs))),
        ("hgb", HistGradientBoostingClassifier(random_state=seed)),
        ("knn", scaled(KNeighborsClassifier(n_jobs=n_jobs))),
        ("lr", scaled(LogisticRegression(max_iter=1000))),
    ]
    return StackingClassifier(base, final_estimator=LogisticRegression(max_iter=1000), n_jobs=n_jobs)


def evaluate_artefact(name: str, n_jobs: int = 1, seed: int = 1, test_size: float = 0.3) -> dict:
    """Holdout estratificado num artefato do aNomalies; devolve matriz de confusão e F1A/RecallA."""
    from sklearn.metrics import confusion_matrix, f1_score, recall_score
    from sklearn.model_selection import train_test_split

    df = pd.read_parquet(PROCESSED / "raw" / f"{name}.parquet")
    X, y = rolling_features(df), df["label"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    t0 = time.perf_counter()
    model = make_model(n_jobs, seed).fit(Xtr, ytr)
    pred = model.predict(Xte)
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    return {"dataset": name, "n_train": len(ytr), "n_test": len(yte), "features": X.shape[1],
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
            "f1_a": f1_score(yte, pred, pos_label=1), "recall_a": recall_score(yte, pred, pos_label=1),
            "f1_w": f1_score(yte, pred, average="weighted"), "recall_w": recall_score(yte, pred, average="weighted"),
            "fit_predict_s": time.perf_counter() - t0}


def overall(rows: list[dict]) -> dict:
    """F1A/RecallA "overall": soma das matrizes de confusão dos artefatos."""
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    return {"f1_a": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "recall_a": rec}


def features_preview(name: str) -> np.ndarray:
    """Colunas geradas (para inspeção)."""
    return rolling_features(pd.read_parquet(PROCESSED / "raw" / f"{name}.parquet").head(50)).columns.to_numpy()
