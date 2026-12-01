"""Proposta: monta o site do relatório (results/proposta/site/index.html).

Lê só results/proposta/ (runs instrumentados e os CSV das análises das Fases 3-6), junta tudo num
JSON e o injeta no template ``site/template.html`` (marcador ``/*__DATA__*/null``). Nada roda o MOA.

Uso: uv run python scripts/proposta_site.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from a_adc import drift_events as D
from a_adc.datasets import ROOT

P = ROOT / "results" / "proposta"
RUNS = P / "runs"
SITE = P / "site"
VARS = ["orig", "hddm_a_warn", "adwin", "hddm_w", "ph", "eddm", "none"]
BASE = ["NoChange", "MajorityClass"]
FIELDS = ["mcc", "kappa", "kappa_m", "kappa_t", "recall_1", "f1_1", "unclassified_pct", "ev_drifts",
          "mem_arf_bytes_max"]


def clean(o):
    """NaN/inf -> None e tipos numpy -> nativos, para o JSON."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def records(dataset: str) -> pd.DataFrame:
    rows = []
    for p in sorted((RUNS / dataset).glob("*__s*.json")):
        if "__d" in p.stem or ".tmp" in p.stem or ".noagent" in p.stem:
            continue
        v, s = p.stem.rsplit("__s", 1)
        r = json.loads(p.read_text(encoding="utf-8"))
        row = {"dataset": dataset, "variant": v, "seed": int(s), **{f: r.get(f) for f in FIELDS}}
        m = row["mem_arf_bytes_max"]
        row["mem_mb"] = m / 1e6 if m is not None and m > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(delta: np.ndarray) -> str:
    if len(delta) < 2:
        return "indicativo (1 seed)"
    same = bool((delta > 0).all() or (delta < 0).all())
    return "efeito relevante" if abs(delta.mean()) >= 0.005 and same else "sem diferença detectável"


def q3_internal(dataset: str) -> pd.DataFrame:
    if dataset == "wdt":
        q = pd.read_csv(P / "fase4" / "wdt_q3_summary.csv")
        q["fa"] = q["false_alarms_per_1000"]
    else:
        q = pd.read_csv(P / "fase5" / "q3_summary.csv")
        q = q[q["dataset"] == dataset].copy()
        q["fa"] = q["false_alarms_per_hour"]
    return q[q["alarm_rule"] == "any"]


def master() -> list[dict]:
    rows = []
    cost = pd.read_csv(P / "fase5" / "cost.csv").set_index(["dataset", "variant"])
    for ds in ("wdt", "hai", "hai2305"):
        r = records(ds)
        wide = r.pivot(index="seed", columns="variant", values="mcc")
        q = q3_internal(ds)
        for v in VARS + BASE:
            sub = r[r["variant"] == v]
            if sub.empty:
                continue
            row = {"dataset": ds, "variant": v, "kind": "baseline" if v in BASE else "arf", "seeds": len(sub),
                   "mcc": sub["mcc"].mean(), "mcc_sd": sub["mcc"].std(ddof=1) if len(sub) > 1 else None,
                   "kappa_m": sub["kappa_m"].mean(), "kappa_t": sub["kappa_t"].mean(),
                   "recall": sub["recall_1"].mean(), "f1": sub["f1_1"].mean(),
                   "unclassified_pct": sub["unclassified_pct"].mean()}
            if v in VARS:
                row.update({"drifts": sub["ev_drifts"].mean(), "mem_mb": sub["mem_mb"].mean()})
                if v != "orig" and "orig" in wide:
                    d = (wide[v] - wide["orig"]).dropna().to_numpy()
                    row.update({"delta": d.mean(), "delta_min": d.min(), "delta_max": d.max(), "verdict": verdict(d)})
                for tau, pre in ((60, "q3"), (0, "q3_0")):
                    t = q[(q["variant"] == v) & (q["tau"] == tau)]
                    if len(t):
                        t = t.iloc[0]
                        row[f"{pre}_recall"] = t["attack_recall"]
                        if tau == 60:
                            row.update({"q3_delay_start": t["delay_median"], "q3_delay_end": t["delay_end_median"],
                                        "q3_fa": t["fa"], "q3_p": t["chance_p"], "q3_alarms": t["alarms"]})
                if (ds, v) in cost.index:
                    row.update({"cost_wall_s": cost.loc[(ds, v), "wall_s"], "cost_inst_s": cost.loc[(ds, v), "inst_per_s"]})
            rows.append(row)
    # aNomalies: MCC médio dos 14 artefatos com ataque, por seed
    arts = sorted(p.name for p in RUNS.glob("anomalies_*") if p.name != "anomalies_normal")
    a = pd.concat([records(x) for x in arts], ignore_index=True)
    per_seed = a.groupby(["variant", "seed"])[["mcc", "kappa_m", "kappa_t", "recall_1", "f1_1", "ev_drifts", "mem_mb",
                                               "unclassified_pct"]].mean().reset_index()
    wide = per_seed.pivot(index="seed", columns="variant", values="mcc")
    aq = pd.read_csv(P / "fase4" / "anomalies_q3_summary.csv")
    aq = aq[aq["alarm_rule"] == "any"].set_index("variant")
    for v in VARS + BASE:
        sub = per_seed[per_seed["variant"] == v]
        if sub.empty:
            continue
        row = {"dataset": "anomalies", "variant": v, "kind": "baseline" if v in BASE else "arf", "seeds": len(sub),
               "mcc": sub["mcc"].mean(), "mcc_sd": sub["mcc"].std(ddof=1) if len(sub) > 1 else None,
               "kappa_m": sub["kappa_m"].mean(), "kappa_t": sub["kappa_t"].mean(), "recall": sub["recall_1"].mean(),
               "f1": sub["f1_1"].mean(), "unclassified_pct": sub["unclassified_pct"].mean()}
        if v in VARS:
            row.update({"drifts": sub["ev_drifts"].mean(), "mem_mb": sub["mem_mb"].mean()})
            if v != "orig":
                d = (wide[v] - wide["orig"]).dropna().to_numpy()
                row.update({"delta": d.mean(), "delta_min": d.min(), "delta_max": d.max(), "verdict": verdict(d)})
            if v in aq.index:
                row["anom_detected"] = aq.loc[v, "detected"]
                row["anom_fa_1000"] = aq.loc[v, "false_alarms_per_1000"]
        rows.append(row)
    return rows


def q1_deltas() -> dict:
    out = {}
    for ds in ("wdt", "hai", "hai2305"):
        r = records(ds)
        wide = r.pivot(index="seed", columns="variant", values="mcc")
        out[ds] = {v: (wide[v] - wide["orig"]).dropna().tolist() for v in VARS if v in wide and v != "orig"}
    return out


def edges(dataset: str, lo: int = -60, hi: int = 300, ebin: int = 5, abin: int = 10) -> dict:
    """Erro do `none` e fração de ataques com alarme (orig, eddm), alinhados ao início e ao fim."""
    k = np.arange(lo, hi)

    def aligned(n, values, at):
        idx = at[:, None] + k[None, :]
        ok = (idx >= 0) & (idx < n)
        return np.where(ok, values[np.clip(idx, 0, n - 1)], np.nan)

    err = {"start": [], "end": []}
    for p in sorted((RUNS / dataset).glob("none__s*.npz")):
        a = np.load(p)
        y = a["y_true"]
        s, e = D.attack_blocks(y)
        ee = D.errors_of(y, a["y_pred"])
        for key, at in (("start", s), ("end", e)):
            err[key].append(np.nanmean(aligned(len(y), ee, at), axis=0))
    alarm = {v: {"start": [], "end": []} for v in ("orig", "eddm")}
    for v in alarm:
        for p in sorted((RUNS / dataset).glob(f"{v}__s*.npz")):
            if "__d" in p.stem:
                continue
            a = np.load(p)
            y = a["y_true"]
            s, e = D.attack_blocks(y)
            on = np.zeros(len(y))
            on[D.alarms_any(a["ev_t"], a["ev_kind"])] = 1
            for key, at in (("start", s), ("end", e)):
                hit = np.nan_to_num(aligned(len(y), on, at)).reshape(len(at), -1, abin).max(axis=2)
                alarm[v][key].append(hit.mean(axis=0))
    nb = (hi - lo) // ebin
    out = {"lo": lo, "hi": hi, "ebin": ebin, "abin": abin, "blocks": int(len(D.attack_blocks(y)[0]))}
    for key in ("start", "end"):
        m = np.mean(err[key], axis=0)
        out[f"err_{key}"] = (100 * m.reshape(nb, ebin).mean(axis=1)).tolist()
        for v in alarm:
            out[f"alarm_{v}_{key}"] = (100 * np.mean(alarm[v][key], axis=0)).tolist()
    return out


def main() -> int:
    SITE.mkdir(parents=True, exist_ok=True)
    sonda = pd.read_csv(P / "fase6" / "sonda_summary.csv")
    sonda = sonda[(sonda["source"] == "none") & (sonda["tau"].isin([0, 60]))]
    prof = pd.read_csv(P / "fase6" / "error_profile.csv")
    prof = prof[prof["source"] == "none"].groupby("dataset").mean(numeric_only=True).drop(columns="seed")
    p9 = pd.read_csv(P / "fase5" / "q2_p9_block_recall.csv")
    p9 = p9.groupby(["variant", "internal"]).agg(recall=("recall", "mean"), first_hit=("first_hit", "median")).reset_index()
    p9a = pd.read_csv(P / "fase5" / "q3_p9_internal.csv")
    data = {
        "master": master(),
        "q1": q1_deltas(),
        "q2": pd.read_csv(P / "fase5" / "q2_hai_vs_hai2305.csv").to_dict("records"),
        "ranking": pd.read_csv(P / "fase5" / "q2_ranking.csv").rename(columns={"Unnamed: 0": "variant"}).to_dict("records"),
        "edges": {d: edges(d) for d in ("hai", "hai2305")},
        "sonda": sonda.to_dict("records"),
        "profile": prof.reset_index().to_dict("records"),
        "delay": pd.read_csv(P / "fase6" / "delay_runs.csv").to_dict("records"),
        "delay_q3": pd.read_csv(P / "fase6" / "delay_q3.csv").to_dict("records"),
        "p9": p9.to_dict("records"),
        "p9_alarm": p9a.to_dict("records"),
        "internal_blocks": pd.read_csv(P / "fase5" / "hai2305_internal_blocks.csv").to_dict("records"),
        "fase3_q3": pd.read_csv(P / "fase3" / "q3_orig.csv").groupby(["dataset", "alarm_rule", "tau"])
        .mean(numeric_only=True).drop(columns="seed").reset_index().to_dict("records"),
    }
    js = json.dumps(clean(data), ensure_ascii=False, separators=(",", ":"))
    (SITE / "data.json").write_text(js, encoding="utf-8")
    tpl = SITE / "template.html"
    if tpl.exists():
        html = tpl.read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
        (SITE / "index.html").write_text(html, encoding="utf-8")
    print(f"data.json: {len(js) / 1024:.0f} KB -> {SITE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
