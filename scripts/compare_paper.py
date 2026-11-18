"""Compara os resultados da Fase 5 (results/runs.parquet) com as tabelas do artigo.

Gera results/comparison.csv (uma linha por métrica) e imprime as tabelas lado a lado.
A comparação principal usa a seed 1 (configuração do artigo, R6); as seeds 2–5 dão média ± desvio.

Uso: uv run python scripts/compare_paper.py [--variants]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from a_adc.experiments import RESULTS
# Valores publicados e agregação "overall": fonte única em a_adc.report.
from a_adc.report import E2, E3, E6, T2, T4, T5, T7, T8, T9, T10, TOL, overall


def seeds_of(runs, dataset, label, moa="capymoa"):
    return sorted(runs[(runs.dataset == dataset) & (runs.label == label) & (runs.moa == moa)].seed.unique())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", action="store_true", help="também E1b, E7a e E7c")
    args = ap.parse_args()
    runs = pd.read_parquet(RESULTS / "runs.parquet")
    base = runs[runs.moa == "capymoa"]
    anomalies = sorted(d for d in base.dataset.unique() if d.startswith("anomalies_") and "@" not in d)
    rows = []

    def add(table, dataset, label, metric, ours, paper, extra=None):
        d = ours - paper
        rows.append({"table": table, "dataset": dataset, "learner": label, "metric": metric, "ours_s1": ours,
                     "paper": paper, "delta": d, "ok": abs(d) <= TOL if metric not in ("unclassified_pct",
                     "incorrect_pct", "correct_pct") else abs(d) <= 1.0, **(extra or {})})

    # Tabelas 4 e 5: aNomalies "overall", nas duas agregações (R7).
    for label in T2:
        for mode in ("sum", "mean"):
            s1 = overall(base, anomalies, label, 1, mode)
            if s1 is None:
                continue
            per_seed = [o for s in seeds_of(base, anomalies[0], label) if (o := overall(base, anomalies, label, s, mode))]
            k = [o["kappa"] for o in per_seed]
            extra = {"agg": mode, "seeds_mean": np.mean(k), "seeds_sd": np.std(k, ddof=1) if len(k) > 1 else 0.0}
            add("T4", "anomalies", label, "kappa", s1["kappa"], T4[label][0], extra)
            add("T4", "anomalies", label, "mccw", s1["mccw"], T4[label][1], {"agg": mode})
            for metric, paper in zip(("unclassified_pct", "incorrect_pct", "correct_pct"), T5[label]):
                add("T5", "anomalies", label, metric, s1[metric], paper, {"agg": mode})
            if label in T9:
                add("T9", "anomalies", label, "f1_1", s1["f1_1"], T9[label][0], {"agg": mode})
                add("T9", "anomalies", label, "recall_1", s1["recall_1"], T9[label][1], {"agg": mode})

    # Tabelas 7, 8 e 10: WDT e HAI.
    for ds in ("wdt", "hai"):
        for label in E2:
            sel = base[(base.dataset == ds) & (base.label == label)]
            s1 = sel[sel.seed == 1]
            if s1.empty:
                continue
            r = s1.iloc[0]
            extra = {"seeds_mean": sel.kappa.mean(), "seeds_sd": sel.kappa.std(ddof=1) if len(sel) > 1 else 0.0}
            add("T7", ds, label, "kappa", r.kappa, T7[ds][label][0], extra)
            add("T7", ds, label, "mccw", r.mccw, T7[ds][label][1])
            for metric, paper in zip(("unclassified_pct", "incorrect_pct", "correct_pct"), T8[ds][label]):
                add("T8", ds, label, metric, r[metric], paper)
            if ds == "wdt" and label in T10:
                for metric, paper in T10[label].items():
                    add("T10", ds, label, metric, r[metric], paper)

    # E3 (tuning no HAI) e E6 (SAMkNN).
    for label, ref in E3.items():
        r = base[(base.dataset == "hai") & (base.label == label) & (base.seed == 1)]
        if not r.empty:
            for metric, paper in ref.items():
                add("E3", "hai", label, metric, r.iloc[0][metric], paper)
    for ds, paper in E6.items():
        r = base[(base.dataset == ds) & (base.label == "SAMkNN") & (base.seed == 1)]
        if not r.empty:
            add("E6", ds, "SAMkNN", "mcc", r.iloc[0].mcc, paper)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "comparison.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    fmt = out.copy()
    for c in ("ours_s1", "paper", "delta", "seeds_mean", "seeds_sd"):
        if c in fmt:
            fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    print(fmt.fillna("").to_string(index=False))

    if args.variants:
        print("\n== Variantes (seed 1, kappa) ==")
        e3 = runs[(runs.dataset == "hai") & runs.label.str.startswith("RS_ARF_HDDM_A")]
        print("E3 + E7c_hai (HAI):")
        print(e3[["label", "moa", "seed", "kappa", "mccw", "incorrect_pct", "unclassified_pct"]]
              .sort_values(["moa", "label", "seed"]).to_string(index=False))
        for label in T2:
            b = overall(base, anomalies, label, 1, "sum")
            nos = overall(runs, [f"{d}@nosetpoints" for d in anomalies], label, 1, "sum")
            print(f"E1b {label:18s} base k={b['kappa']:.4f}  sem setpoints k={nos['kappa']:.4f}" if b and nos else "")
        print("\nE7d (15 artefatos, soma das matrizes): kappa / % incorreto")
        for label in ["RS_HAT_P", "RS_HAT_ADWIN", "DDM_NB_HDDM_A"]:
            cells = []
            for v in ["", "@numeric", "@noscale", "@numeric+noscale"]:
                o = overall(base, [a + v for a in anomalies], label, 1, "sum")
                cells.append(f"{v or 'base'}={o['kappa']:.4f}/{o['incorrect_pct']:.3f}" if o else f"{v}=—")
            print(f"  {label:16s} " + "  ".join(cells) + f"  | artigo {T4[label][0]:.4f}/{T5[label][1]:.3f}")
        trio = ["anomalies_hits_1", "anomalies_plastic_bag", "anomalies_second_blocked"]
        for label in T2:
            b = overall(base, trio, label, 1, "sum")
            num = overall(runs, [f"{d}@numeric" for d in trio], label, 1, "sum")
            old = overall(runs, trio, label, 1, "sum", moa="2021.07")
            w = {k: runs[(runs.dataset == d) & (runs.label == label) & (runs.seed == 1) & (runs.moa == m)].kappa
                 for k, d, m in (("wdt", "wdt", "capymoa"), ("wdt@numeric", "wdt@numeric", "capymoa"), ("wdt_2021", "wdt", "2021.07"))}
            w = {k: (v.iloc[0] if len(v) else float("nan")) for k, v in w.items()}
            print(f"E7 {label:18s} 3 artefatos: base={b['kappa']:.4f} numeric={num['kappa']:.4f} moa2021={old['kappa']:.4f} | "
                  f"WDT: base={w['wdt']:.4f} numeric={w['wdt@numeric']:.4f} moa2021={w['wdt_2021']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
