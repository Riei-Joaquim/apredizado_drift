"""Filtros online da Fase 2, na ordem da Fig. 6: imputação e depois z-score incremental.

Os dois são causais: a saída da instância t depende só das instâncias 1..t. Por isso
aplicá-los uma vez ao stream inteiro (:func:`preprocess`) dá o mesmo resultado que
aplicá-los instância a instância antes de cada ``predict``/``train``. Os testes em
``tests/test_preprocess.py`` verificam isso.

A seleção de atributos ("conhecimento especialista") é feita nos loaders de
:mod:`a_adc.datasets`, que mantêm só os sensores e atuadores.

Convenção das matrizes: float, nominais como índice do valor, NaN = faltante
(o layout de :meth:`a_adc.datasets.StreamData.to_matrix`).
"""
from __future__ import annotations

import numpy as np

from a_adc.datasets import StreamData


class OnlineImputer:
    """Imputa faltantes com estatísticas dos valores *observados antes* de t.

    Numéricos recebem a média corrente e nominais a moda corrente (empate: menor índice).
    Sem nenhuma observação anterior, o valor continua faltante aqui; o
    :class:`OnlinePreprocessor` o preenche com um valor neutro no fim da cadeia.
    Valores imputados não entram nas estatísticas.
    """

    def __init__(self, nominal_mask: np.ndarray, cardinalities: dict[int, int] | None = None):
        self.nominal = np.asarray(nominal_mask, dtype=bool)
        self.numeric = ~self.nominal
        n = len(self.nominal)
        self.count = np.zeros(n)
        self.mean = np.zeros(n)
        self.nom_idx = np.flatnonzero(self.nominal)
        card = cardinalities or {}
        self.freq = {j: np.zeros(card.get(j, 2)) for j in self.nom_idx}

    def update_transform(self, x: np.ndarray) -> np.ndarray:
        out = x.copy()
        miss = np.isnan(x)
        if miss.any():
            fill = miss & self.numeric & (self.count > 0)
            out[fill] = self.mean[fill]
            for j in self.nom_idx:
                if miss[j] and self.freq[j].sum() > 0:
                    out[j] = float(np.argmax(self.freq[j]))
        obs = ~miss
        num = obs & self.numeric
        self.count[num] += 1
        self.mean[num] += (x[num] - self.mean[num]) / self.count[num]
        for j in self.nom_idx:
            if obs[j]:
                k = int(x[j])
                if k >= len(self.freq[j]):
                    self.freq[j] = np.pad(self.freq[j], (0, k + 1 - len(self.freq[j])))
                self.freq[j][k] += 1
        return out


class OnlineZScore:
    """Z-score com média e variância de Welford sobre 1..t (inclui a instância atual).

    Usa o desvio-padrão populacional; desvio 0 (atributo constante até agora) dá z = 0.
    Nominais e faltantes passam inalterados.
    """

    def __init__(self, nominal_mask: np.ndarray):
        self.numeric = ~np.asarray(nominal_mask, dtype=bool)
        n = len(self.numeric)
        self.count = np.zeros(n)
        self.mean = np.zeros(n)
        self.m2 = np.zeros(n)

    def update_transform(self, x: np.ndarray) -> np.ndarray:
        out = x.copy()
        m = self.numeric & ~np.isnan(x)
        self.count[m] += 1
        delta = x[m] - self.mean[m]
        self.mean[m] += delta / self.count[m]
        self.m2[m] += delta * (x[m] - self.mean[m])
        std = np.sqrt(self.m2[m] / self.count[m])
        z = np.zeros_like(std)
        pos = std > 0
        z[pos] = (x[m][pos] - self.mean[m][pos]) / std[pos]
        out[m] = z
        return out


class OnlinePreprocessor:
    """Cadeia da Fig. 6: :class:`OnlineImputer` seguido de :class:`OnlineZScore`.

    O que continua faltante (sem nenhuma observação anterior, só no início do stream)
    recebe um valor neutro: 0 nos numéricos (a média, em unidades de z) e a primeira
    categoria nos nominais. Sem isso, um NaN que chega ao MOA envenena learners que não
    tratam faltantes: o Perceptron do RS_HAT_P passa a votar NaN para sempre (Fase 4).
    """

    def __init__(self, nominal_mask: np.ndarray, cardinalities: dict[int, int] | None = None,
                 scale: bool = True):
        self.imputer = OnlineImputer(nominal_mask, cardinalities)
        self.zscore = OnlineZScore(nominal_mask) if scale else None

    def update_transform(self, x: np.ndarray) -> np.ndarray:
        out = self.imputer.update_transform(x)
        if self.zscore is not None:
            out = self.zscore.update_transform(out)
        out[np.isnan(out)] = 0.0
        return out

    def transform_stream(self, M: np.ndarray) -> np.ndarray:
        """Aplica a cadeia linha a linha, em ordem; equivale a filtrar cada instância ao chegar."""
        out = np.empty_like(M, dtype=float)
        for t in range(len(M)):
            out[t] = self.update_transform(M[t])
        return out


def preprocess(sd: StreamData, scale: bool = True) -> StreamData:
    """Stream filtrado (imputação e z-score online), pronto para gravar em ARFF.

    ``scale=False`` pula o z-score (variante ``noscale``, E7d).
    """
    mask = sd.nominal_mask
    card = {j: len(sd.nominal[c]) for j, c in enumerate(sd.X.columns) if c in sd.nominal}
    M = OnlinePreprocessor(mask, card, scale).transform_stream(sd.to_matrix())
    return sd.with_matrix(M)
