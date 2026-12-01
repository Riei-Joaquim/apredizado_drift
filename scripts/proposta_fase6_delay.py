"""Proposta, Fase 6: extensão E-delay (decisão D4; PLANO_PROPOSTA.md).

Com rótulo atrasado em ``d`` instâncias, o modelo prevê na hora, mas só treina (e o detector só vê
o erro) ``d`` instâncias depois. Mede o efeito sobre o MCC, o κ_T e a coincidência dos alarmes
com os ataques, para ``orig``, ``none`` e ``eddm``, seed 1, d ∈ {0, 60, 600}. O d = 0 vem da grade
instrumentada das Fases 3-5.

Os instantes dos alarmes já estão no tempo do stream (o registro soma o atraso). Um detector que
reage ao erro só pode alarmar ``d`` instâncias depois do fato, então o Q3 usa τ = 60 e também
τ = d + 60 (a mesma folga, contada a partir de quando o rótulo chega).

Uso: uv run python scripts/proposta_fase6_delay.py   ->  results/proposta/fase6/delay_*.csv
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from a_adc import drift_events as D
from a_adc.datasets import ROOT

RUNS = ROOT / "results" / "proposta" / "runs"
OUT = ROOT / "results" / "proposta" / "fase6"
VARIANTS = ("orig", "none", "eddm")
DELAYS = (0, 60, 600)
FIELDS = ["mcc", "kappa", "kappa_m", "kappa_t", "recall_1", "f1_1", "unclassified_pct", "ev_drifts"]


def stem(v: str, d: int) -> str:
    return f"{v}__s1" + (f"__d{d}" if d else "")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240, "display.max_columns", 30)
    rows, q3 = [], []
    for ds in ("wdt", "hai"):
        for v in VARIANTS:
            for d in DELAYS:
                j, z = RUNS / ds / f"{stem(v, d)}.json", RUNS / ds / f"{stem(v, d)}.npz"
                if not j.exists():
                    print(f"  falta {j.relative_to(ROOT)}")
                    continue
                r = json.loads(j.read_text(encoding="utf-8"))
                rows.append({"dataset": ds, "variant": v, "delay": d, **{f: r.get(f) for f in FIELDS}})
                a = np.load(z)
                y = a["y_true"]
                alarms = D.alarms_any(a["ev_t"], a["ev_kind"])
                for tau in sorted({0, 60, d + 60}):
                    m = D.match(alarms, y, tau)
                    ch = D.chance_test(alarms, y, tau, n_shifts=1000, seed=1) if len(alarms) else {"p_value": np.nan}
                    q3.append({"dataset": ds, "variant": v, "delay": d, "tau": tau,
                               "tau_rel": "d+60" if tau == d + 60 and d else ("0" if tau == 0 else "60"),
                               **m.summary(), "chance_p": ch["p_value"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "delay_runs.csv", index=False)
    base = df[df["delay"] == 0].set_index(["dataset", "variant"])["mcc"]
    df["delta_mcc_vs_d0"] = df["mcc"] - df.set_index(["dataset", "variant"]).index.map(base)
    print("== 1. Classificação por atraso de rótulo (seed 1)")
    print(df.round(4).to_string(index=False))

    q = pd.DataFrame(q3)
    q.to_csv(OUT / "delay_q3.csv", index=False)
    cols = ["dataset", "variant", "delay", "tau", "alarms", "attack_recall", "delay_median", "end_recall",
            "delay_end_median", "false_alarms_per_hour", "false_alarms_per_1000", "inside_fraction", "chance_p"]
    print("\n== 2. Q3 por atraso de rótulo (alarme any)")
    print(q[cols].round(3).to_string(index=False))
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
