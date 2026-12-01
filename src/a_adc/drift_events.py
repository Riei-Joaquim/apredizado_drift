"""Proposta, Q3: os alarmes de drift coincidem com os ataques? (PLANO_PROPOSTA.md, "Métricas").

Entrada: os eventos por árvore gravados pelo :class:`a_adc.evaluate.TreeEventLogger` (instância,
árvore, tipo) e os rótulos do stream. Tudo aqui é numpy puro, exceto :func:`probe`, que passa um
fluxo de erros já salvo por um detector do MOA isolado (os "detectores-sonda").

Convenções:
- instâncias indexadas a partir de 0; um bloco de ataque é ``[start, end)``;
- um alarme é *detecção* do ataque i se cair em ``[sᵢ, eᵢ + τ)``; fora de todas essas janelas é
  *alarme falso*;
- HAI a 1 Hz: 3 600 instâncias = 1 hora.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DRIFT, WARNING = 1, 0


def attack_blocks(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Blocos contíguos de rótulo 1: (inícios, fins exclusivos)."""
    d = np.diff(np.r_[0, np.asarray(y, dtype=np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def alarms_any(event_t: np.ndarray, event_kind: np.ndarray) -> np.ndarray:
    """Alarme do ensemble, definição principal: instâncias em que ≥ 1 árvore sinaliza drift."""
    return np.unique(np.asarray(event_t)[np.asarray(event_kind) == DRIFT])


def alarms_consensus(event_t: np.ndarray, event_kind: np.ndarray, n: int, k: int = 5, w: int = 10) -> np.ndarray:
    """Definição secundária: ≥ ``k`` drifts (somando as árvores) numa janela de ``w`` instâncias.

    O alarme é a borda de subida: a primeira instância em que a contagem da janela
    ``(t − w, t]`` chega a ``k``; volta a armar quando a contagem cai abaixo de ``k``.
    """
    t = np.asarray(event_t)[np.asarray(event_kind) == DRIFT]
    per = np.bincount(t, minlength=n)[:n]
    c = np.cumsum(per)
    window = c - np.r_[np.zeros(w, c.dtype), c[:-w]] if n > w else c
    on = window >= k
    return np.flatnonzero(on & ~np.r_[False, on[:-1]])


def window_mask(starts: np.ndarray, ends: np.ndarray, n: int, tau: int) -> np.ndarray:
    """Máscara das instâncias dentro de alguma janela ``[sᵢ, eᵢ + τ)``."""
    m = np.zeros(n + 1, np.int32)
    np.add.at(m, starts, 1)
    np.add.at(m, np.minimum(ends + tau, n), -1)
    return np.cumsum(m[:n]) > 0


@dataclass
class Q3Result:
    n_alarms: int
    detected: np.ndarray
    """Por ataque: houve alarme em [s, e + τ)?"""
    delay_start: np.ndarray
    """Por ataque: 1º alarme em [s, e + τ) menos s (NaN se não detectado)."""
    delay_end: np.ndarray
    """Por ataque: 1º alarme em [e, e + τ) menos e (NaN se nenhum): reação ao fim do ataque."""
    false_alarms: int
    normal_instances: int
    inside_fraction: float
    """Fração dos alarmes dentro das janelas de ataque."""

    def summary(self, per_hour: float = 3600.0) -> dict[str, float]:
        d = self.delay_start[self.detected]
        return {"alarms": self.n_alarms, "attacks": len(self.detected),
                "attack_recall": float(self.detected.mean()) if len(self.detected) else float("nan"),
                "delay_median": float(np.median(d)) if len(d) else float("nan"),
                "delay_q1": float(np.percentile(d, 25)) if len(d) else float("nan"),
                "delay_q3": float(np.percentile(d, 75)) if len(d) else float("nan"),
                # reação ao fim do ataque: alarme em [e, e + τ) (só existe com τ > 0)
                "end_recall": float((~np.isnan(self.delay_end)).mean()) if len(self.delay_end) else float("nan"),
                "delay_end_median": float(np.nanmedian(self.delay_end))
                if (~np.isnan(self.delay_end)).any() else float("nan"),
                "false_alarms": self.false_alarms,
                "false_alarms_per_hour": self.false_alarms / (self.normal_instances / per_hour)
                if self.normal_instances else float("nan"),
                "false_alarms_per_1000": 1000 * self.false_alarms / self.normal_instances
                if self.normal_instances else float("nan"),
                "inside_fraction": self.inside_fraction}


def match(alarms: np.ndarray, y: np.ndarray, tau: int = 60) -> Q3Result:
    """Casa os alarmes com os blocos de ataque de ``y`` (tolerância ``tau`` depois do fim)."""
    alarms = np.sort(np.asarray(alarms, dtype=np.int64))
    n = len(y)
    starts, ends = attack_blocks(y)
    inside = window_mask(starts, ends, n, tau)
    detected = np.zeros(len(starts), bool)
    delay_start = np.full(len(starts), np.nan)
    delay_end = np.full(len(starts), np.nan)
    for i, (s, e) in enumerate(zip(starts, ends)):
        j = np.searchsorted(alarms, s)
        if j < len(alarms) and alarms[j] < e + tau:
            detected[i] = True
            delay_start[i] = alarms[j] - s
        j = np.searchsorted(alarms, e)
        if j < len(alarms) and alarms[j] < e + tau:
            delay_end[i] = alarms[j] - e
    in_alarm = inside[alarms] if len(alarms) else np.zeros(0, bool)
    return Q3Result(n_alarms=len(alarms), detected=detected, delay_start=delay_start, delay_end=delay_end,
                    false_alarms=int((~in_alarm).sum()), normal_instances=int((~inside).sum()),
                    inside_fraction=float(in_alarm.mean()) if len(alarms) else float("nan"))


def chance_test(alarms: np.ndarray, y: np.ndarray, tau: int = 60, n_shifts: int = 1000,
                seed: int = 0) -> dict[str, float]:
    """H3: a fração de alarmes dentro dos ataques é maior que ao acaso?

    O acaso é o mesmo trem de alarmes deslocado circularmente por um valor uniforme em
    [1, n − 1], o que preserva o agrupamento dos alarmes. p-valor = (1 + nº de deslocamentos
    com fração ≥ a observada) / (1 + n_shifts).
    """
    alarms = np.asarray(alarms, dtype=np.int64)
    n = len(y)
    starts, ends = attack_blocks(y)
    inside = window_mask(starts, ends, n, tau)
    if len(alarms) == 0:
        return {"observed": float("nan"), "expected": float(inside.mean()), "p_value": float("nan")}
    obs = inside[alarms].mean()
    shifts = np.random.default_rng(seed).integers(1, n, n_shifts)
    null = np.array([inside[(alarms + s) % n].mean() for s in shifts])
    return {"observed": float(obs), "expected": float(null.mean()), "coverage": float(inside.mean()),
            "p_value": float((1 + (null >= obs).sum()) / (1 + n_shifts))}


def errors_of(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Fluxo de erros 0/1 de um run salvo; não classificado (−1) conta como erro."""
    return (np.asarray(y_pred) != np.asarray(y_true)).astype(np.float64)


def probe(errors: np.ndarray, detector_cli: str, reset_after_change: bool = True) -> dict[str, np.ndarray]:
    """Detector-sonda: passa um fluxo de erros 0/1 por um detector do MOA isolado.

    Compara os detectores na mesma entrada, sem a realimentação de dentro do ARF (lá, o drift
    reinicia a árvore e muda os erros seguintes). Como no ARF, o detector é reiniciado depois de
    cada mudança. Devolve as instâncias com ``drift`` e com ``warning`` (zona de warning do próprio
    detector, quando ele a tem).
    """
    import capymoa  # noqa: F401  (inicia a JVM)
    from jpype import JClass

    det = JClass("moa.options.ClassOption").cliStringToObject(
        detector_cli, JClass("moa.classifiers.core.driftdetection.ChangeDetector"), None)
    det.prepareForUse()
    drifts, warnings = [], []
    for t, e in enumerate(np.asarray(errors, dtype=float)):
        det.input(float(e))
        if det.getChange():
            drifts.append(t)
            if reset_after_change:
                det.resetLearning()
        elif det.getWarningZone():
            warnings.append(t)
    return {"drift": np.array(drifts, np.int64), "warning": np.array(warnings, np.int64)}
