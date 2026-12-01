"""Proposta, Fase 5: Confirmação no HAI 20.07 e no HAI 23.05 (PLANO_PROPOSTA.md).

1. Q1 (H1a, H1b): Δ_s = MCC(variante) − MCC(orig), pareado por seed, em cada HAI, com a regra fixada.
   Os alternativos que só rodaram com a seed 1 (transferência, D3) entram sem veredito.
2. H1c: drifts e memória do ARF por variante.
3. Q2: MCC e Kappa-M no 23.05 contra o 20.07 ("mantém" se |Δ| < 0,01) e o ranking das configurações
   no WDT, no HAI 20.07 e no HAI 23.05.
4. Q3 por variante nos dois HAI (alarmes "any" e "k5_w10", τ ∈ {0, 60, 300}, teste contra o acaso),
   e por bloco de ataque no 23.05. Os ataques a pontos internos (P9) vêm de
   ``results/proposta/fase5/hai2305_internal_blocks.csv`` (coluna ``block``, índice 0-based), se existir.
5. Custo: tempo e vazão do passe dedicado (``results/proposta/cost``) e memória da grade instrumentada.

Uso: uv run python scripts/proposta_fase5.py   ->  results/proposta/fase5/*.csv
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from a_adc import drift_events as D
from a_adc.datasets import ROOT
from proposta_fase4 import RUNS, VARIANTS, paired, records, summary  # scripts/ está no sys.path

OUT = ROOT / "results" / "proposta" / "fase5"
COST = ROOT / "results" / "proposta" / "cost"
HAIS = ("hai", "hai2305")
TOL_Q2 = 0.01


def q1(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = records(dataset)
    df = df[df["variant"].isin(VARIANTS)]
    if "orig" not in set(df["variant"]):
        return df, pd.DataFrame()
    pv = paired(df)
    if not pv.empty:
        pv.loc[pv["seeds"] < 2, "verdict"] = "só seed 1: indicativo, sem veredito"
    pv.insert(0, "dataset", dataset)
    return df, pv


def q2(runs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = {d: summary(r) for d, r in runs.items()}
    common = [v for v in VARIANTS if v in s["hai"].index and v in s["hai2305"].index]
    rows = []
    for v in common:
        a, b = s["hai"].loc[v], s["hai2305"].loc[v]
        rows.append({"variant": v, "mcc_hai": a["mcc"], "mcc_hai2305": b["mcc"], "delta_mcc": b["mcc"] - a["mcc"],
                     "kappa_m_hai": a["kappa_m"], "kappa_m_hai2305": b["kappa_m"],
                     "delta_kappa_m": b["kappa_m"] - a["kappa_m"],
                     "recall_hai": a["recall_1"], "recall_hai2305": b["recall_1"],
                     "mantem": abs(b["mcc"] - a["mcc"]) < TOL_Q2})
    # ranking: no WDT pelas 10 seeds; nos HAI pela média das seeds disponíveis; e só a seed 1 (todas as
    # configurações do HAI 20.07 rodaram com ela, D3)
    rank = {}
    for d, r in runs.items():
        rank[f"{d} (média)"] = s[d]["mcc"]
        rank[f"{d} (seed 1)"] = r[r["seed"] == 1].set_index("variant")["mcc"]
    rk = pd.DataFrame(rank).reindex([v for v in VARIANTS])
    for c in list(rk.columns):
        rk[c.replace("(", "rank (")] = rk[c].rank(ascending=False)
    return pd.DataFrame(rows), rk


def q3(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, blocks = [], []
    for v in VARIANTS:
        for p in sorted((RUNS / dataset).glob(f"{v}__s*.npz")):
            if "__d" in p.stem or ".noagent" in p.stem:
                continue
            seed = int(p.stem.rsplit("__s", 1)[1])
            a = np.load(p)
            y, n = a["y_true"], len(a["y_true"])
            for rule, alarms in (("any", D.alarms_any(a["ev_t"], a["ev_kind"])),
                                 ("k5_w10", D.alarms_consensus(a["ev_t"], a["ev_kind"], n, 5, 10))):
                for tau in (0, 60, 300):
                    m = D.match(alarms, y, tau)
                    ch = D.chance_test(alarms, y, tau, n_shifts=1000, seed=seed) if len(alarms) else \
                        {"expected": np.nan, "p_value": np.nan}
                    rows.append({"dataset": dataset, "variant": v, "seed": seed, "alarm_rule": rule, "tau": tau,
                                 **m.summary(), "chance_expected": ch["expected"], "chance_p": ch["p_value"]})
                    if tau == 60:
                        s, e = D.attack_blocks(y)
                        for i in range(len(s)):
                            blocks.append({"dataset": dataset, "variant": v, "seed": seed, "alarm_rule": rule,
                                           "block": i, "start": int(s[i]), "length": int(e[i] - s[i]),
                                           "detected": bool(m.detected[i]), "delay_start": m.delay_start[i],
                                           "delay_end": m.delay_end[i]})
    return pd.DataFrame(rows), pd.DataFrame(blocks)


def block_recall(dataset: str, internal: set[int]) -> pd.DataFrame:
    """Por bloco de ataque: fração prevista como ataque e o 1º acerto (instâncias desde o início)."""
    rows = []
    for v in (*VARIANTS, "NoChange"):
        for p in sorted((RUNS / dataset).glob(f"{v}__s*.npz")):
            if "__d" in p.stem:
                continue
            a = np.load(p)
            y, yp = a["y_true"], a["y_pred"]
            s, e = D.attack_blocks(y)
            for i in range(len(s)):
                hit = np.flatnonzero(yp[s[i]:e[i]] == 1)
                rows.append({"variant": v, "seed": int(p.stem.rsplit("__s", 1)[1]), "block": i,
                             "internal": i in internal, "length": int(e[i] - s[i]),
                             "recall": float((yp[s[i]:e[i]] == 1).mean()),
                             "first_hit": float(hit[0]) if len(hit) else np.nan})
    return pd.DataFrame(rows)


def cost() -> pd.DataFrame:
    rows = []
    for d in ("wdt", "hai"):
        for p in sorted((COST / d).glob("*__s1.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            rows.append({"dataset": d, "variant": p.stem.rsplit("__s", 1)[0], "cpu_s": r.get("cpu_s"),
                         "wall_s": r.get("wall_s"),
                         "inst_per_s": r["instances"] / r["wall_s"] if r.get("wall_s") else None})
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240, "display.max_columns", 30)
    runs, q1s = {}, []
    for d in HAIS:
        runs[d], pv = q1(d)
        q1s.append(pv)
    runs["wdt"] = records("wdt")
    runs["wdt"] = runs["wdt"][runs["wdt"]["variant"].isin(VARIANTS)]
    q1df = pd.concat(q1s, ignore_index=True)
    q1df.to_csv(OUT / "q1_paired.csv", index=False)
    print("== 1. Q1: Δ MCC pareado contra o orig")
    print(q1df.round(4).to_string(index=False))

    print("\n== 2. Médias por variante (H1c: drifts e memória)")
    for d in HAIS:
        if runs[d].empty:
            continue
        s = summary(runs[d])
        s.to_csv(OUT / f"{d}_summary.csv")
        print(f"-- {d}")
        print(s.round(4).to_string())

    if runs["hai2305"].empty:
        print("\n(HAI 23.05 ainda sem runs do ARF)")
        return 0
    q2df, rank = q2(runs)
    q2df.to_csv(OUT / "q2_hai_vs_hai2305.csv", index=False)
    rank.to_csv(OUT / "q2_ranking.csv")
    print("\n== 3. Q2: HAI 23.05 contra HAI 20.07")
    print(q2df.round(4).to_string(index=False))
    print(rank.round(4).to_string())

    allq, allb = [], []
    for d in HAIS:
        q, b = q3(d)
        allq.append(q)
        allb.append(b)
    q, b = pd.concat(allq, ignore_index=True), pd.concat(allb, ignore_index=True)
    q.to_csv(OUT / "q3.csv", index=False)
    b.to_csv(OUT / "q3_blocks.csv", index=False)
    cols = ["alarms", "attack_recall", "delay_median", "end_recall", "delay_end_median", "false_alarms_per_hour",
            "inside_fraction", "chance_p"]
    qs = q.groupby(["dataset", "alarm_rule", "tau", "variant"])[cols].mean()
    qs.to_csv(OUT / "q3_summary.csv")
    print("\n== 4. Q3 (média entre seeds)")
    print(qs.loc[(slice(None), slice(None), [0, 60]), :].round(3).to_string())

    internal = OUT / "hai2305_internal_blocks.csv"
    if internal.exists():
        ids = set(pd.read_csv(internal)["block"])
        bb = b[(b["dataset"] == "hai2305") & (b["alarm_rule"] == "any")].copy()
        bb["internal"] = bb["block"].isin(ids)
        p9 = bb.groupby(["variant", "internal"]).agg(blocks=("block", "nunique"), recall=("detected", "mean"),
                                                     delay_start=("delay_start", "median"),
                                                     delay_end=("delay_end", "median"))
        p9.to_csv(OUT / "q3_p9_internal.csv")
        print("\n== 4b. P9: ataques a pontos internos (HAI 23.05, any, τ = 60)")
        print(p9.round(3).to_string())
        br = block_recall("hai2305", ids)
        br.to_csv(OUT / "q2_p9_block_recall.csv", index=False)
        g = br.groupby(["variant", "internal"]).agg(blocks=("block", "nunique"), recall=("recall", "mean"),
                                                    first_hit_median=("first_hit", "median"),
                                                    missed=("recall", lambda r: (r == 0).mean()))
        print("\n== 4c. P9: recall de classificação por bloco (o modelo reconhece os ataques internos?)")
        print(g.round(3).to_string())
    else:
        print(f"\n(P9: sem {internal.relative_to(ROOT)}; o resultado por bloco está em q3_blocks.csv)")

    c = cost()
    if not c.empty:
        c.to_csv(OUT / "cost.csv", index=False)
        print("\n== 5. Custo (passe dedicado, 1 worker, sem instrumentação)")
        print(c.round(2).to_string(index=False))
    else:
        print("\n(custo: passe dedicado ainda não rodou)")
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
