"""Proposta, Fase 4: Exploração no WDT e no aNomalies (PLANO_PROPOSTA.md).

WDT (seeds 1-10):
1. Δ_s = MCC(variante) − MCC(orig), pareado por seed, e o veredito pela regra fixada no plano
   (|média de Δ| ≥ 0,005 e o mesmo sinal em todas as seeds).
2. Seleção dos 2 melhores entre os 4 alternativos (adwin, hddm_w, ph, eddm): maior MCC médio; se os
   quatro ficarem a menos de 0,005 entre si, o com mais drifts e o com menos (diversidade).
3. Q3 de cada variante: alarmes "any" e "k5_w10", τ ∈ {0, 60, 300}, e o teste contra o acaso.

aNomalies (seeds 1-3, 15 artefatos; D5 rejeitada pela equipe):
4. Por seed, o MCC médio dos 14 artefatos com ataque; Δ pareado e a mesma regra. Não decide a seleção.
5. Q3 sem fim de ataque: detecção e atraso a partir da emenda (início do bloco), alarmes falsos por
   1 000 instâncias no trecho normal; o artefato ``normal`` dá a taxa de alarmes pura.
6. Baselines triviais por artefato.

Uso: uv run python scripts/proposta_fase4.py   ->  results/proposta/fase4/*.csv
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from a_adc import drift_events as D
from a_adc.datasets import ROOT

RUNS = ROOT / "results" / "proposta" / "runs"
OUT = ROOT / "results" / "proposta" / "fase4"
RULE = 0.005
VARIANTS = ["orig", "none", "adwin", "hddm_w", "ph", "eddm", "hddm_a_warn"]
ALTERNATIVES = ["adwin", "hddm_w", "ph", "eddm"]
FIELDS = ["mcc", "f1_1", "recall_1", "kappa", "kappa_m", "kappa_t", "unclassified_pct", "ev_drifts",
          "ev_warnings", "mem_arf_bytes_max", "cpu_s"]


def records(dataset: str) -> pd.DataFrame:
    rows = []
    for p in sorted((RUNS / dataset).glob("*__s*.json")):
        if "__d" in p.stem or ".noagent" in p.stem or ".tmp" in p.stem:
            continue
        label, seed = p.stem.rsplit("__s", 1)
        r = json.loads(p.read_text(encoding="utf-8"))
        row = {"dataset": dataset, "variant": label, "seed": int(seed), **{f: r.get(f) for f in FIELDS}}
        # medir estourou o heap (HAI 23.05): o máximo é só limite inferior (-1 se nunca mediu)
        row["mem_oom_at"] = r.get("mem_oom_at", -1)
        if row["mem_arf_bytes_max"] is not None and row["mem_arf_bytes_max"] < 0:
            row["mem_arf_bytes_max"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(delta: np.ndarray) -> dict:
    same_sign = bool((delta > 0).all() or (delta < 0).all())
    return {"delta_mean": delta.mean(), "delta_sd": delta.std(ddof=1) if len(delta) > 1 else np.nan,
            "delta_min": delta.min(), "delta_max": delta.max(), "same_sign": same_sign,
            "verdict": "efeito relevante" if abs(delta.mean()) >= RULE and same_sign else "sem diferença detectável"}


def paired(df: pd.DataFrame, value: str = "mcc") -> pd.DataFrame:
    """Δ de cada variante contra o orig, pareado por seed, com o veredito."""
    wide = df.pivot(index="seed", columns="variant", values=value)
    out = []
    for v in VARIANTS[1:]:
        if v not in wide:
            continue
        pair = wide[["orig", v]].dropna()
        out.append({"variant": v, "seeds": len(pair), f"{value}_orig": pair["orig"].mean(),
                    f"{value}_variant": pair[v].mean(), f"{value}_variant_sd": pair[v].std(ddof=1),
                    **verdict((pair[v] - pair["orig"]).to_numpy())})
    return pd.DataFrame(out)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("variant")
    s = g[["mcc", "f1_1", "recall_1", "kappa_m", "kappa_t", "unclassified_pct", "ev_drifts", "ev_warnings",
           "mem_arf_bytes_max", "cpu_s"]].mean()
    s["mcc_sd"] = g["mcc"].std(ddof=1)
    s["ev_drifts_sd"] = g["ev_drifts"].std(ddof=1)
    s["mem_arf_mb"] = s.pop("mem_arf_bytes_max") / 1e6
    s["seeds"] = g.size()
    return s.reindex([v for v in VARIANTS if v in s.index])


def select(s: pd.DataFrame) -> tuple[list[str], str]:
    alt = s.loc[[a for a in ALTERNATIVES if a in s.index]]
    if len(alt) < len(ALTERNATIVES):
        return [], f"faltam alternativos: {sorted(set(ALTERNATIVES) - set(alt.index))}"
    spread = alt["mcc"].max() - alt["mcc"].min()
    if spread < RULE:
        pick = [alt["ev_drifts"].idxmax(), alt["ev_drifts"].idxmin()]
        return pick, f"empate (amplitude do MCC médio {spread:.4f} < {RULE}): diversidade, mais e menos drifts"
    pick = alt["mcc"].sort_values(ascending=False).index[:2].tolist()
    return pick, f"maior MCC médio (amplitude {spread:.4f} ≥ {RULE})"


def q3_wdt() -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        for p in sorted((RUNS / "wdt").glob(f"{v}__s*.npz")):
            if "__d" in p.stem or ".noagent" in p.stem:
                continue
            seed = int(p.stem.rsplit("__s", 1)[1])
            a = np.load(p)
            y, n = a["y_true"], len(a["y_true"])
            for rule, alarms in (("any", D.alarms_any(a["ev_t"], a["ev_kind"])),
                                 ("k5_w10", D.alarms_consensus(a["ev_t"], a["ev_kind"], n, 5, 10))):
                for tau in (0, 60, 300):
                    summ = D.match(alarms, y, tau).summary()
                    ch = D.chance_test(alarms, y, tau, n_shifts=1000, seed=seed) if len(alarms) else \
                        {"expected": np.nan, "p_value": np.nan}
                    rows.append({"variant": v, "seed": seed, "alarm_rule": rule, "tau": tau, **summ,
                                 "chance_expected": ch["expected"], "chance_p": ch["p_value"]})
    return pd.DataFrame(rows)


def anomalies() -> tuple[pd.DataFrame, pd.DataFrame]:
    dirs = sorted(p for p in RUNS.glob("anomalies_*") if "@" not in p.name)
    runs = pd.concat([records(p.name) for p in dirs], ignore_index=True) if dirs else pd.DataFrame()
    q = []
    for p in dirs:
        for v in VARIANTS:
            for f in sorted(p.glob(f"{v}__s*.npz")):
                if ".noagent" in f.stem:
                    continue
                a = np.load(f)
                y, n = a["y_true"], len(a["y_true"])
                for rule, alarms in (("any", D.alarms_any(a["ev_t"], a["ev_kind"])),
                                     ("k5_w10", D.alarms_consensus(a["ev_t"], a["ev_kind"], n, 5, 10))):
                    # um bloco só, da emenda até o fim do stream: τ não muda nada
                    summ = D.match(alarms, y, tau=0).summary()
                    s, _ = D.attack_blocks(y)
                    splice = int(s[0]) if len(s) else n
                    q.append({"artefact": p.name.removeprefix("anomalies_"), "variant": v,
                              "seed": int(f.stem.rsplit("__s", 1)[1]), "alarm_rule": rule, "splice": splice,
                              "n": n, "alarms": summ["alarms"],
                              "detected": summ["attack_recall"] if len(s) else np.nan,
                              "delay": summ["delay_median"] if len(s) else np.nan,
                              "alarms_after_splice": int((alarms >= splice).sum()),
                              "false_alarms": summ["false_alarms"],
                              "false_alarms_per_1000": summ["false_alarms_per_1000"]})
    return runs, pd.DataFrame(q)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240, "display.max_columns", 30)

    # ---------------------------------------------------------------- WDT
    wdt = records("wdt")
    wdt = wdt[wdt["variant"].isin(VARIANTS)]
    wdt.to_csv(OUT / "wdt_runs.csv", index=False)
    s = summary(wdt)
    s.to_csv(OUT / "wdt_summary.csv")
    print("== 1. WDT: média entre seeds")
    print(s.round(4).to_string())
    pv = paired(wdt)
    pv.to_csv(OUT / "wdt_paired.csv", index=False)
    print("\n== 1. WDT: Δ MCC pareado contra o orig")
    print(pv.round(4).to_string(index=False))
    for metric in ("kappa_m", "ev_drifts"):
        paired(wdt, metric).to_csv(OUT / f"wdt_paired_{metric}.csv", index=False)
    pick, why = select(s)
    (OUT / "selection.json").write_text(json.dumps({"selected": pick, "reason": why}, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"\n== 2. Seleção: {pick}  ({why})")

    q = q3_wdt()
    q.to_csv(OUT / "wdt_q3.csv", index=False)
    cols = ["alarms", "attack_recall", "delay_median", "end_recall", "delay_end_median", "false_alarms_per_1000",
            "inside_fraction", "chance_p"]
    qs = q.groupby(["alarm_rule", "tau", "variant"])[cols].mean()
    qs.to_csv(OUT / "wdt_q3_summary.csv")
    print("\n== 3. WDT: Q3 (média entre seeds)")
    print(qs.round(3).to_string())

    # ---------------------------------------------------------------- aNomalies
    runs, qa = anomalies()
    if runs.empty:
        print("\n(aNomalies: nenhum run ainda)")
        return 0
    runs.to_csv(OUT / "anomalies_runs.csv", index=False)
    attack = runs[(runs["dataset"] != "anomalies_normal") & runs["variant"].isin(VARIANTS)]
    per_seed = attack.groupby(["variant", "seed"], as_index=False).agg(
        mcc=("mcc", "mean"), kappa_m=("kappa_m", "mean"), ev_drifts=("ev_drifts", "sum"),
        artefacts=("dataset", "nunique"))
    per_seed.to_csv(OUT / "anomalies_per_seed.csv", index=False)
    pa = paired(per_seed)
    pa.to_csv(OUT / "anomalies_paired.csv", index=False)
    print("\n== 4. aNomalies: MCC médio dos artefatos com ataque, Δ pareado contra o orig")
    print(per_seed.groupby("variant")[["mcc", "kappa_m", "ev_drifts", "artefacts"]].mean()
          .reindex(VARIANTS).round(5).to_string())
    print(pa.round(5).to_string(index=False))
    art = attack.pivot_table(index="dataset", columns="variant", values="mcc", aggfunc="mean")
    art = art.reindex(columns=[v for v in VARIANTS if v in art.columns])
    art.to_csv(OUT / "anomalies_mcc_by_artefact.csv")
    print("\nMCC médio por artefato:")
    print(art.round(5).to_string())
    mem = runs[runs["variant"].isin(VARIANTS)].groupby("variant")[["ev_drifts", "mem_arf_bytes_max"]].mean()
    mem["mem_arf_mb"] = mem.pop("mem_arf_bytes_max") / 1e6
    mem.reindex(VARIANTS).to_csv(OUT / "anomalies_drifts_memory.csv")
    print("\nDrifts e memória (média por artefato e seed):")
    print(mem.reindex(VARIANTS).round(2).to_string())

    qa.to_csv(OUT / "anomalies_q3.csv", index=False)
    att = qa[qa["artefact"] != "normal"]
    qsum = att.groupby(["alarm_rule", "variant"])[["detected", "delay", "alarms_after_splice",
                                                   "false_alarms_per_1000"]].median()
    normal = qa[qa["artefact"] == "normal"].groupby(["alarm_rule", "variant"])["alarms"].mean() \
        / qa[qa["artefact"] == "normal"]["n"].iloc[0] * 1000 if (qa["artefact"] == "normal").any() else None
    if normal is not None:
        qsum["normal_alarms_per_1000"] = normal
    qsum.to_csv(OUT / "anomalies_q3_summary.csv")
    print("\n== 5. aNomalies: Q3 (mediana entre artefatos com ataque e seeds; o 'normal' à parte)")
    print(qsum.round(3).to_string())

    base = runs[runs["variant"].isin(["NoChange", "MajorityClass"])]
    if not base.empty:
        b = base.pivot_table(index="dataset", columns="variant", values=["mcc", "kappa_m", "kappa_t"])
        b.to_csv(OUT / "anomalies_baselines.csv")
        print("\n== 6. aNomalies: baselines triviais")
        print(b.round(4).to_string())
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
