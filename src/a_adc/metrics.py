"""Fase 4: métricas a partir da matriz de confusão (classe 0 = normal, 1 = anomalia).

"Não classificado" (votos vazios ou todos zero) é guardado à parte, por classe verdadeira,
para permitir as duas convenções:

- ``"weka"`` (padrão): não classificados ficam fora da matriz de confusão, como no WEKA,
  de onde vêm os termos "MCCw" e "Unclassified" das Tabelas 4, 5 e 8 do artigo;
- ``"moa"``: não classificados contam como previstos na classe 0, como faz o
  ``BasicClassificationPerformanceEvaluator`` do MOA/CapyMOA.

Em ambas, as porcentagens correto/incorreto/não classificado são sobre todas as instâncias.
Divisões 0/0: MCC, precisão, recall e F1 valem 0 (como no scikit-learn); κ vale NaN.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

CLASSES = (0, 1)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(matriz k×k só com os classificados [verdadeiro, previsto], não classificados por classe).

    ``y_pred`` usa -1 para "não classificado".
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    ok = y_pred >= 0
    cm = np.bincount(y_true[ok] * n_classes + y_pred[ok], minlength=n_classes * n_classes)
    unc = np.bincount(y_true[~ok], minlength=n_classes)
    return cm.reshape(n_classes, n_classes), unc


def apply_convention(cm: np.ndarray, unclassified: np.ndarray, convention: str = "weka") -> np.ndarray:
    if convention == "weka":
        return cm
    if convention == "moa":
        out = cm.copy()
        out[:, 0] += unclassified
        return out
    raise ValueError(f"convenção desconhecida: {convention}")


def _div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = float((cm.sum(0) * cm.sum(1)).sum()) / n**2
    return float((po - pe) / (1 - pe)) if pe != 1 else float("nan")


def mcc(cm: np.ndarray) -> float:
    """MCC multiclasse (Gorodkin); no caso binário é o MCC usual."""
    n = cm.sum()
    c = np.trace(cm)
    t, p = cm.sum(1).astype(float), cm.sum(0).astype(float)
    den = np.sqrt((n**2 - (p**2).sum()) * (n**2 - (t**2).sum()))
    return _div(c * n - (t * p).sum(), den)


def per_class(cm: np.ndarray) -> dict[int, dict[str, float]]:
    """Precisão, recall, F1 e MCC um-contra-todos de cada classe, com o suporte."""
    n = cm.sum()
    out = {}
    for k in range(len(cm)):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        tn = n - tp - fp - fn
        prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
        den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        out[k] = {
            "precision": prec,
            "recall": rec,
            "f1": _div(2 * prec * rec, prec + rec),
            "mcc": _div(float(tp) * tn - float(fp) * fn, den),
            "support": int(cm[k, :].sum()),
        }
    return out


def weighted(pc: dict[int, dict[str, float]], key: str) -> float:
    """Média ponderada pelo suporte (a linha "Weighted Avg." do WEKA)."""
    total = sum(v["support"] for v in pc.values())
    return _div(sum(v[key] * v["support"] for v in pc.values()), total)


def summarize(cm: np.ndarray, unclassified: np.ndarray, convention: str = "weka") -> dict[str, float]:
    """Todas as métricas do plano para uma matriz de confusão."""
    n_all = int(cm.sum() + unclassified.sum())
    correct = int(np.trace(cm))
    m = apply_convention(cm, unclassified, convention)
    pc = per_class(m)
    out: dict[str, float] = {
        "instances": n_all,
        "unclassified_pct": 100 * _div(unclassified.sum(), n_all),
        "incorrect_pct": 100 * _div(cm.sum() - correct, n_all),
        "correct_pct": 100 * _div(correct, n_all),
        "kappa": kappa(m),
        "mcc": mcc(m),
        "mccw": weighted(pc, "mcc"),
    }
    for k, v in pc.items():
        for key in ("precision", "recall", "f1", "mcc"):
            out[f"{key}_{k}"] = v[key]
    for key in ("precision", "recall", "f1"):
        out[f"{key}_w"] = weighted(pc, key)
    return out


def aggregate(results: Sequence[tuple[np.ndarray, np.ndarray]], mode: str = "sum",
              convention: str = "weka") -> dict[str, float]:
    """Agregação "overall" de vários streams (Tabelas 4 e 5 do aNomalies).

    ``"sum"``: soma as matrizes de confusão e calcula as métricas uma vez;
    ``"mean"``: calcula as métricas por stream e tira a média (ignorando NaN).
    """
    if mode == "sum":
        cm = sum(r[0] for r in results)
        unc = sum(r[1] for r in results)
        return summarize(cm, unc, convention)
    if mode == "mean":
        rows = [summarize(cm, unc, convention) for cm, unc in results]
        return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    raise ValueError(f"modo desconhecido: {mode}")


def windowed(y_true: np.ndarray, y_pred: np.ndarray, size: int = 10_000) -> Iterable[dict]:
    """Uma linha por janela de ``size`` instâncias, com a matriz e as métricas da janela."""
    for start in range(0, len(y_true), size):
        end = min(start + size, len(y_true))
        cm, unc = confusion(y_true[start:end], y_pred[start:end])
        yield {"start": start, "end": end, "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]),
               "tp": int(cm[1, 1]), "unc_0": int(unc[0]), "unc_1": int(unc[1]), **summarize(cm, unc)}
