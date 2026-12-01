"""Proposta, Fase 3: análise da Referência instrumentada (PLANO_PROPOSTA.md).

1. Reprodução: os runs instrumentados do ``orig`` (e o ``none`` com seed 1 no HAI) reproduzem,
   instância por instância, os runs da replicação.
2. L2: o ``arf_only`` (sem o RebalanceStream) dá as mesmas previsões que o ``orig``.
3. H1a: o ``none`` contra o ``orig``, pareado por seed, com a regra fixada no plano
   (|média de Δ| ≥ 0,005 e o mesmo sinal em todas as seeds).
4. Baselines triviais: sanidade do Kappa-T e do Kappa-M.
5. Q3 do ``orig``: alarmes contra os blocos de ataque (duas definições de alarme, τ ∈ {0, 60, 300})
   e o teste contra o acaso.

Uso: uv run python scripts/proposta_fase3.py   ->  results/proposta/fase3/*.csv
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from a_adc import drift_events as D
from a_adc.datasets import ROOT

RUNS = ROOT / "results" / "proposta" / "runs"
REP = ROOT / "results" / "runs"
OUT = ROOT / "results" / "proposta" / "fase3"
DATASETS = ("wdt", "hai")
RULE = 0.005


def load(dataset, label, seed, base=RUNS):
    stem = base / dataset / f"{label}__s{seed}"
    if not stem.with_suffix(".json").exists():
        return None, None
    return json.loads(stem.with_suffix(".json").read_text(encoding="utf-8")), np.load(stem.with_suffix(".npz"))


def seeds_of(dataset, label):
    return sorted(int(p.stem.split("__s")[1]) for p in (RUNS / dataset).glob(f"{label}__s*.json") if "__d" not in p.stem)


def reproduction():
    rows = []
    for d in DATASETS:
        for label, ref in (("orig", "RS_ARF_HDDM_A"), ("none", "RS_ARF_HDDM_A_u")):
            for s in seeds_of(d, label):
                _, a = load(d, label, s)
                _, b = load(d, ref, s, REP)
                if b is None:
                    continue
                rows.append({"dataset": d, "variant": label, "seed": s, "replication_run": f"{ref}__s{s}",
                             "different_predictions": int((a["y_pred"] != b["y_pred"]).sum())})
    for d in DATASETS:
        _, a = load(d, "arf_only", 1)
        _, b = load(d, "orig", 1)
        if a is not None and b is not None:
            rows.append({"dataset": d, "variant": "arf_only", "seed": 1, "replication_run": "orig__s1 (proposta)",
                         "different_predictions": int((a["y_pred"] != b["y_pred"]).sum())})
    return pd.DataFrame(rows)


METRICS = ["mcc", "f1_1", "recall_1", "kappa", "kappa_m", "kappa_t", "unclassified_pct", "ev_drifts",
           "mem_arf_bytes_max", "cpu_s"]


def h1a():
    runs, verdicts = [], []
    for d in DATASETS:
        for s in sorted(set(seeds_of(d, "orig")) & set(seeds_of(d, "none"))):
            o, _ = load(d, "orig", s)
            n, _ = load(d, "none", s)
            runs.append({"dataset": d, "seed": s, **{f"orig_{m}": o.get(m) for m in METRICS},
                         **{f"none_{m}": n.get(m) for m in METRICS}, "delta_mcc": n["mcc"] - o["mcc"]})
    df = pd.DataFrame(runs)
    for d, g in df.groupby("dataset"):
        delta = g["delta_mcc"].to_numpy()
        same_sign = bool((delta > 0).all() or (delta < 0).all())
        relevant = abs(delta.mean()) >= RULE and same_sign
        verdicts.append({"dataset": d, "seeds": len(g), "mcc_orig_mean": g["orig_mcc"].mean(),
                         "mcc_orig_sd": g["orig_mcc"].std(ddof=1), "mcc_none_mean": g["none_mcc"].mean(),
                         "mcc_none_sd": g["none_mcc"].std(ddof=1), "delta_mean": delta.mean(),
                         "delta_sd": delta.std(ddof=1), "delta_min": delta.min(), "delta_max": delta.max(),
                         "same_sign": same_sign,
                         "verdict": "efeito relevante" if relevant else "sem diferença detectável",
                         "drifts_orig_mean": g["orig_ev_drifts"].mean()})
    return df, pd.DataFrame(verdicts)


def baselines():
    rows = []
    for d in ("wdt", "hai", "hai2305"):
        for label in ("NoChange", "MajorityClass"):
            r, _ = load(d, label, 1)
            if r is not None:
                rows.append({"dataset": d, "learner": label, **{k: r[k] for k in
                             ("mcc", "kappa", "kappa_m", "kappa_t", "acc_majority", "acc_nochange",
                              "unclassified_pct", "correct_pct")}})
    return pd.DataFrame(rows)


def q3():
    rows = []
    for d in DATASETS:
        for s in seeds_of(d, "orig"):
            _, a = load(d, "orig", s)
            y, n = a["y_true"], len(a["y_true"])
            for rule, alarms in (("any", D.alarms_any(a["ev_t"], a["ev_kind"])),
                                 ("k5_w10", D.alarms_consensus(a["ev_t"], a["ev_kind"], n, 5, 10))):
                for tau in (0, 60, 300):
                    summ = D.match(alarms, y, tau).summary()
                    chance = D.chance_test(alarms, y, tau, n_shifts=1000, seed=s)
                    rows.append({"dataset": d, "seed": s, "alarm_rule": rule, "tau": tau, **summ,
                                 "chance_expected": chance["expected"], "chance_p": chance["p_value"]})
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    rep = reproduction()
    rep.to_csv(OUT / "reproduction.csv", index=False)
    print("== 1-2. Reprodução da replicação e arf_only (nº de previsões diferentes)")
    print(rep.to_string(index=False))
    runs, verdict = h1a()
    runs.to_csv(OUT / "h1a_runs.csv", index=False)
    verdict.to_csv(OUT / "h1a_verdict.csv", index=False)
    print("\n== 3. H1a: none − orig (MCC), pareado por seed")
    print(verdict.round(4).to_string(index=False))
    print(runs[["dataset", "seed", "orig_mcc", "none_mcc", "delta_mcc", "orig_kappa_m", "none_kappa_m",
                "orig_kappa_t", "orig_ev_drifts", "orig_cpu_s", "none_cpu_s"]].round(4).to_string(index=False))
    base = baselines()
    base.to_csv(OUT / "baselines.csv", index=False)
    print("\n== 4. Baselines triviais")
    print(base.round(4).to_string(index=False))
    q = q3()
    q.to_csv(OUT / "q3_orig.csv", index=False)
    print("\n== 5. Q3 do orig (média entre seeds)")
    cols = ["alarms", "attack_recall", "delay_median", "end_recall", "delay_end_median", "false_alarms_per_hour",
            "inside_fraction", "chance_expected", "chance_p"]
    print(q.groupby(["dataset", "alarm_rule", "tau"])[cols].mean().round(4).to_string())
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
