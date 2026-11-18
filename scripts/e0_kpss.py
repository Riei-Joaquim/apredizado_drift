"""E0: teste KPSS no comportamento normal do aNomalies (§4.1 do artigo).

O artigo afirma que o comportamento normal é estacionário em torno de uma tendência
determinística (KPSS com ``regression='ct'``, p > 0,05). Testa cada atributo que varia no
``normal`` (antes dos filtros), na ordem das instâncias. Atenção: o p-valor do statsmodels é
interpolado numa tabela e fica limitado ao intervalo [0,01; 0,10].

Uso:  uv run python scripts/e0_kpss.py
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd
from statsmodels.tsa.stattools import kpss

from a_adc.datasets import PROCESSED, ROOT

OUT = ROOT / "results" / "e0_kpss.csv"


def main() -> int:
    df = pd.read_parquet(PROCESSED / "raw" / "anomalies_normal.parquet")
    feats = [c for c in df.columns if c not in ("label", "source", "time")]
    rows = []
    for c in feats:
        x = pd.to_numeric(df[c], errors="coerce").ffill().bfill()
        if x.nunique() < 2:
            continue  # constante: KPSS não se aplica
        for reg in ("ct", "c"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                stat, p, lags, crit = kpss(x.to_numpy(), regression=reg, nlags="auto")
            bounded = any("p-value" in str(m.message) for m in w)
            rows.append({"attribute": c, "regression": reg, "statistic": stat, "p_value": p,
                         "p_bounded": bounded, "lags": lags, "crit_5pct": crit["5%"],
                         "stationary_5pct": p > 0.05, "n": len(x)})
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
