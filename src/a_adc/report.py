"""Fase 6: tabelas "artigo vs. nosso" e figuras 11–15 a partir de ``results/``.

Tudo aqui lê só os resultados já gravados (``runs.parquet``, os CSV do E0/E4/E5 e o
manifesto); nada roda o MOA. Os notebooks ``notebooks/02_tables.ipynb`` e
``03_figures.ipynb`` e o ``scripts/make_report.py`` chamam estas funções.

A comparação principal usa a **seed 1** (a configuração do artigo, R6); as seeds 2–5 dão
média ± desvio. Tolerância de replicação: |Δ| ≤ 0,01 (Verificação 4 do plano).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from a_adc import datasets as ds
from a_adc import metrics as M

RESULTS = ds.ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
TOL = 0.01

T2 = ["RS_ARF_HDDM_A", "FIHTE_ARF_HDDM_A", "RS_HAT_ADWIN", "RS_HAT_P", "RS_TAC_ARF_ADWIN", "DDM_NB_HDDM_A"]
E2 = ["RS_ARF_HDDM_A", "FIHTE_ARF_HDDM_A", "RS_TAC_ARF_ADWIN", "DDM_NB_HDDM_A"]

# ---------------------------------------------------------------- valores publicados
T4 = {"RS_ARF_HDDM_A": (0.9986, 0.999), "FIHTE_ARF_HDDM_A": (0.9987, 0.999), "RS_HAT_ADWIN": (0.9739, 0.975),
      "RS_HAT_P": (0.2445, 0.287), "RS_TAC_ARF_ADWIN": (0.9980, 0.998), "DDM_NB_HDDM_A": (0.9988, 0.9988)}
"""Tabela 4: (κ, MCCw) "overall" no aNomalies."""
T5 = {"RS_ARF_HDDM_A": (0.001343, 0.003371, 99.995307), "FIHTE_ARF_HDDM_A": (0.001400, 0.003000, 99.995643),
      "RS_HAT_ADWIN": (0.005200, 0.060836, 99.93396), "RS_HAT_P": (0.000657, 13.792786, 86.206529),
      "RS_TAC_ARF_ADWIN": (0.001500, 0.005914, 99.99269), "DDM_NB_HDDM_A": (0.002810, 0.002760, 99.99440)}
"""Tabela 5: % (não classificado, incorreto, correto) no aNomalies."""
T7 = {"wdt": {"RS_ARF_HDDM_A": (0.9332, 0.933), "FIHTE_ARF_HDDM_A": (0.9332, 0.949),
              "RS_TAC_ARF_ADWIN": (0.9486, 0.949), "DDM_NB_HDDM_A": (0.9245, 0.925)},
      "hai": {"RS_ARF_HDDM_A": (0.9809, 0.981), "FIHTE_ARF_HDDM_A": (0.9809, 0.981),
              "RS_TAC_ARF_ADWIN": (0.9862, 0.986), "DDM_NB_HDDM_A": (0.9845, 0.985)}}
"""Tabela 7: (κ, MCCw). O MCCw 0,949 do FIHTE no WDT parece erro de digitação (κ = 0,9332)."""
T8 = {"wdt": {"RS_ARF_HDDM_A": (0.51, 1.79, 97.69), "FIHTE_ARF_HDDM_A": (0.51, 1.79, 97.70),
              "RS_TAC_ARF_ADWIN": (0.54, 1.38, 98.08), "DDM_NB_HDDM_A": (1.62, 1.92, 96.46)},
      "hai": {"RS_ARF_HDDM_A": (0.62, 0.07, 99.32), "FIHTE_ARF_HDDM_A": (0.62, 0.07, 99.32),
              "RS_TAC_ARF_ADWIN": (0.28, 0.05, 99.67), "DDM_NB_HDDM_A": (0.39, 0.05, 99.56)}}
"""Tabela 8: % (não classificado, incorreto, correto) no WDT e no HAI."""
T9 = {"SPEAR (batch)": (0.990, 0.990), "RS_ARF_HDDM_A": (0.999, 0.997), "FIHTE_ARF_HDDM_A": (0.999, 0.998),
      "DDM_NB_HDDM_A": (0.998, 0.996)}
"""Tabela 9: (F1A, RecallA) "overall" no aNomalies."""
T10 = {"RS_ARF_HDDM_A": {"recall_0": 0.987, "f1_0": 0.989, "recall_1": 0.953, "f1_1": 0.944, "recall_w": 0.982, "f1_w": 0.982},
       "FIHTE_ARF_HDDM_A": {"recall_0": 0.987, "f1_0": 0.989, "recall_1": 0.953, "f1_1": 0.944, "recall_w": 0.982, "f1_w": 0.982},
       "RS_TAC_ARF_ADWIN": {"recall_0": 0.989, "f1_0": 0.992, "recall_1": 0.972, "f1_1": 0.957, "recall_w": 0.986, "f1_w": 0.986}}
"""Tabela 10: recall e F1 por classe no WDT (0 = normal, 1 = anomalia, w = média ponderada)."""
E3 = {"RS_ARF_HDDM_A": {"mccw": 0.981, "incorrect_pct": 0.07},
      "RS_ARF_HDDM_A_m10_s100": {"mccw": 0.987, "incorrect_pct": 0.0474}}
"""§4–5: tuning do RS_ARF_HDDM_A no HAI (``-m 60`` → ``-m 10``)."""
E6 = {"wdt": 0.959, "hai": 0.989}
"""§5.1: MCC do SAMkNN."""


# ---------------------------------------------------------------- carga e agregação
def load_runs() -> pd.DataFrame:
    return pd.read_parquet(RESULTS / "runs.parquet")


def manifest() -> dict:
    return json.loads((ds.ROOT / "data" / "processed_manifest.json").read_text(encoding="utf-8"))


def anomalies_artefacts(runs: pd.DataFrame) -> list[str]:
    """Os 15 artefatos do aNomalies (sem variantes)."""
    return sorted(d for d in runs.dataset.unique() if d.startswith("anomalies_") and "@" not in d)


def _cm(row) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=np.int64),
            np.array([row.unc_0, row.unc_1], dtype=np.int64))


def overall(runs: pd.DataFrame, datasets: list[str], label: str, seed: int = 1, mode: str = "sum",
            moa: str = "capymoa") -> dict | None:
    """Agregação "overall" (soma das matrizes, como no artigo; R7) de vários streams."""
    sel = runs[(runs.label == label) & (runs.seed == seed) & (runs.moa == moa) & runs.dataset.isin(datasets)]
    if len(sel) != len(datasets):
        return None
    return M.aggregate([_cm(r) for r in sel.itertuples()], mode)


def _seeds(runs, dataset, label, moa="capymoa") -> list[int]:
    return sorted(runs[(runs.dataset == dataset) & (runs.label == label) & (runs.moa == moa)].seed.unique())


def _run(runs, dataset, label, seed=1, moa="capymoa") -> pd.Series | None:
    sel = runs[(runs.dataset == dataset) & (runs.label == label) & (runs.seed == seed) & (runs.moa == moa)]
    return None if sel.empty else sel.iloc[0]


def _ok(delta: float, tol: float = TOL) -> str:
    return "sim" if abs(delta) <= tol else "não"


# ---------------------------------------------------------------- tabelas
def table4(runs: pd.DataFrame) -> pd.DataFrame:
    arts = anomalies_artefacts(runs)
    rows = []
    for label in T2:
        o = overall(runs, arts, label)
        ks = [overall(runs, arts, label, s)["kappa"] for s in _seeds(runs, arts[0], label)]
        k, m = T4[label]
        rows.append({"learner": label, "κ nosso": o["kappa"], "κ artigo": k, "Δκ": o["kappa"] - k,
                     "MCCw nosso": o["mccw"], "MCCw artigo": m, "ΔMCCw": o["mccw"] - m,
                     "κ seeds (média)": np.mean(ks), "κ seeds (dp)": np.std(ks, ddof=1) if len(ks) > 1 else 0.0,
                     "nº seeds": len(ks), "replica": _ok(max(abs(o["kappa"] - k), abs(o["mccw"] - m)))})
    return pd.DataFrame(rows)


def table5(runs: pd.DataFrame) -> pd.DataFrame:
    arts = anomalies_artefacts(runs)
    rows = []
    for label in T2:
        o = overall(runs, arts, label)
        u, i, c = T5[label]
        rows.append({"learner": label, "% não class. nosso": o["unclassified_pct"], "% não class. artigo": u,
                     "% incorreto nosso": o["incorrect_pct"], "% incorreto artigo": i,
                     "% correto nosso": o["correct_pct"], "% correto artigo": c})
    return pd.DataFrame(rows)


def table7(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d in ("wdt", "hai"):
        for label in E2:
            r = _run(runs, d, label)
            allk = runs[(runs.dataset == d) & (runs.label == label) & (runs.moa == "capymoa")].kappa
            k, m = T7[d][label]
            rows.append({"dataset": d.upper(), "learner": label, "κ nosso": r.kappa, "κ artigo": k,
                         "Δκ": r.kappa - k, "MCCw nosso": r.mccw, "MCCw artigo": m, "ΔMCCw": r.mccw - m,
                         "κ seeds (média)": allk.mean(), "κ seeds (dp)": allk.std(ddof=1) if len(allk) > 1 else 0.0,
                         "nº seeds": len(allk), "replica": _ok(r.kappa - k)})
    return pd.DataFrame(rows)


def table8(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d in ("wdt", "hai"):
        for label in E2:
            r = _run(runs, d, label)
            u, i, c = T8[d][label]
            rows.append({"dataset": d.upper(), "learner": label,
                         "% não class. nosso": r.unclassified_pct, "% não class. artigo": u,
                         "% incorreto nosso": r.incorrect_pct, "% incorreto artigo": i,
                         "% correto nosso": r.correct_pct, "% correto artigo": c})
    return pd.DataFrame(rows)


def e4_overall() -> dict:
    """F1A e RecallA "overall" do baseline em batch (soma das matrizes dos artefatos)."""
    e4 = pd.read_csv(RESULTS / "e4_baseline_batch.csv")
    tn, fp, fn, tp = (int(e4[c].sum()) for c in ("tn", "fp", "fn", "tp"))
    rec = tp / (tp + fn)
    prec = tp / (tp + fp)
    return {"f1_1": 2 * prec * rec / (prec + rec), "recall_1": rec}


def table9(runs: pd.DataFrame) -> pd.DataFrame:
    arts = anomalies_artefacts(runs)
    rows = []
    for label, (f, r) in T9.items():
        o = e4_overall() if label.startswith("SPEAR") else overall(runs, arts, label)
        rows.append({"classificador": label, "F1A nosso": o["f1_1"], "F1A artigo": f, "ΔF1A": o["f1_1"] - f,
                     "RecallA nosso": o["recall_1"], "RecallA artigo": r, "ΔRecallA": o["recall_1"] - r,
                     "replica": _ok(max(abs(o["f1_1"] - f), abs(o["recall_1"] - r)))})
    return pd.DataFrame(rows)


def table10(runs: pd.DataFrame) -> pd.DataFrame:
    names = {"recall_0": "Recall normal", "f1_0": "F1 normal", "recall_1": "Recall anomalia",
             "f1_1": "F1 anomalia", "recall_w": "Recall ponderado", "f1_w": "F1 ponderado"}
    rows = []
    for label, ref in T10.items():
        r = _run(runs, "wdt", label)
        for key, paper in ref.items():
            rows.append({"learner": label, "métrica": names[key], "nosso": r[key], "artigo": paper,
                         "Δ": r[key] - paper, "replica": _ok(r[key] - paper)})
    return pd.DataFrame(rows)


def table_e3(runs: pd.DataFrame) -> pd.DataFrame:
    """Grade do tuning no HAI (κ, seed 1): linhas -m, colunas -s; mais as variantes -u/-q e o MOA 2021.07."""
    rows = []
    for m in (10, 20, 30, 40, 50, 60):
        row = {"-m": m}
        for s in (10, 50, 100):
            label = "RS_ARF_HDDM_A" if (m, s) == (60, 100) else f"RS_ARF_HDDM_A_m{m}_s{s}"
            r = _run(runs, "hai", label)
            row[f"-s {s}"] = r.kappa if r is not None else np.nan
        old_label = {60: "RS_ARF_HDDM_A", 10: "RS_ARF_HDDM_A_m10_s100"}.get(m)
        r21 = _run(runs, "hai", old_label, moa="2021.07") if old_label else None
        row["-s 100, MOA 2021.07"] = r21.kappa if r21 is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def table_e3_flags(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, desc in (("RS_ARF_HDDM_A", "padrão (-m 60 -s 100)"), ("RS_ARF_HDDM_A_u", "-u (sem detecção de drift)"),
                        ("RS_ARF_HDDM_A_q", "-q (sem background learner)"), ("RS_ARF_HDDM_A_uq", "-u -q")):
        r = _run(runs, "hai", label)
        rows.append({"variante": desc, "κ": r.kappa, "% incorreto": r.incorrect_pct,
                     "% não class.": r.unclassified_pct, "drifts": r.det_drifts})
    return pd.DataFrame(rows)


def table_e3_paper(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for moa in ("capymoa", "2021.07"):
        for label, ref in E3.items():
            r = _run(runs, "hai", label, moa=moa)
            rows.append({"MOA": "2024.07 (CapyMOA)" if moa == "capymoa" else "2021.07",
                         "-m": 10 if "m10" in label else 60, "MCCw nosso": r.mccw, "MCCw artigo": ref["mccw"],
                         "ΔMCCw": r.mccw - ref["mccw"], "% incorreto nosso": r.incorrect_pct,
                         "% incorreto artigo": ref["incorrect_pct"]})
    return pd.DataFrame(rows)


def table_e6(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d, paper in E6.items():
        r = _run(runs, d, "SAMkNN")
        rows.append({"dataset": d.upper(), "MCC nosso": r.mcc, "MCC artigo": paper, "Δ": r.mcc - paper,
                     "vazão (inst/s)": r.throughput_ips, "replica": _ok(r.mcc - paper)})
    return pd.DataFrame(rows)


def table_sensitivity(runs: pd.DataFrame) -> pd.DataFrame:
    """E1b, E7a, E7c e E7d: κ "overall" (seed 1) de cada learner em cada variante."""
    arts = anomalies_artefacts(runs)
    trio = [f"anomalies_{a}" for a in ds.E7_ANOMALIES]
    rows = []
    for label in T2:
        row = {"learner": label, "aNomalies (15)": overall(runs, arts, label)["kappa"]}
        o = overall(runs, [f"{a}@nosetpoints" for a in arts], label)
        row["E1b sem setpoints"] = o["kappa"] if o else np.nan
        for v, col in (("@numeric", "E7d bits numéricos"), ("@noscale", "E7d sem z-score"),
                       ("@numeric+noscale", "E7d numéricos sem z-score")):
            o = overall(runs, [a + v for a in arts], label)
            row[col] = o["kappa"] if o else np.nan
        row["3 artefatos"] = overall(runs, trio, label)["kappa"]
        row["E7c 3 artefatos MOA 2021.07"] = overall(runs, trio, label, moa="2021.07")["kappa"]
        for col, d, moa in (("WDT", "wdt", "capymoa"), ("E7a WDT numérico", "wdt@numeric", "capymoa"),
                            ("E7c WDT MOA 2021.07", "wdt", "2021.07")):
            r = _run(runs, d, label, moa=moa)
            row[col] = r.kappa if r is not None else np.nan
        row["artigo (aNomalies)"] = T4[label][0]
        rows.append(row)
    return pd.DataFrame(rows)


BASELINES = ["NoChange", "MajorityClass"]


def table_e8(runs: pd.DataFrame) -> pd.DataFrame:
    """E8: baselines triviais vs. learners do A-ADC (seed 1).

    No aNomalies cada artefato é o ``normal`` seguido de um único bloco de anomalia (uma só
    troca de rótulo), então o ``NoChange`` (repete o rótulo anterior) erra uma vez por artefato.
    """
    arts = anomalies_artefacts(runs)
    rows = []
    for label in BASELINES + T2:
        o = overall(runs, arts, label)
        if o is None:
            continue
        sel = runs[(runs.label == label) & (runs.seed == 1) & (runs.moa == "capymoa") & runs.dataset.isin(arts)]
        row = {"classificador": label, "κ aNomalies": o["kappa"], "F1A aNomalies": o["f1_1"],
               "RecallA aNomalies": o["recall_1"], "FN aNomalies": int(sel.fn.sum()), "FP aNomalies": int(sel.fp.sum())}
        for d in ("wdt", "hai"):
            r = _run(runs, d, label)
            row[f"κ {d.upper()}"] = r.kappa if r is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def table_e0() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "e0_kpss.csv")


def table_e4() -> pd.DataFrame:
    e4 = pd.read_csv(RESULTS / "e4_baseline_batch.csv")
    return e4[["dataset", "n_train", "n_test", "f1_a", "recall_a", "f1_w", "fit_predict_s"]]


def table_e5() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "e5_stream_to_offline.csv")


def all_tables(runs: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    runs = load_runs() if runs is None else runs
    return {"t4_anomalies_kappa_mccw": table4(runs), "t5_anomalies_rates": table5(runs),
            "t7_wdt_hai_kappa_mccw": table7(runs), "t8_wdt_hai_rates": table8(runs),
            "t9_spear_vs_aadc": table9(runs), "t10_wdt_recall_f1": table10(runs),
            "e3_tuning_grid": table_e3(runs), "e3_tuning_flags": table_e3_flags(runs),
            "e3_vs_paper": table_e3_paper(runs), "e6_samknn": table_e6(runs),
            "e7_sensitivity": table_sensitivity(runs), "e8_trivial_baselines": table_e8(runs), "e0_kpss": table_e0(), "e4_spear_batch": table_e4(),
            "e5_stream_to_offline": table_e5()}


# ---------------------------------------------------------------- markdown
def _fmt(v, digits: int) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "sim" if v else "não"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", ".")
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "—"
        return f"{v:.{digits}f}".replace(".", ",")
    return str(v)


def to_markdown(df: pd.DataFrame, digits: int = 4, signed: tuple[str, ...] = ("Δ",)) -> str:
    """Tabela Markdown com vírgula decimal; colunas que começam com ``Δ`` saem com sinal."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    lines = [head, sep]
    for _, row in df.iterrows():
        cells = []
        for c, v in row.items():
            s = _fmt(v, digits)
            if str(c).startswith(signed) and isinstance(v, (float, np.floating)) and not np.isnan(v):
                s = f"{v:+.{digits}f}".replace(".", ",")
            cells.append(s)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_tables(tables: dict[str, pd.DataFrame]) -> list[Path]:
    TABLES.mkdir(parents=True, exist_ok=True)
    out = []
    for name, df in tables.items():
        df.to_csv(TABLES / f"{name}.csv", index=False)
        p = TABLES / f"{name}.md"
        p.write_text(to_markdown(df) + "\n", encoding="utf-8")
        out.append(p)
    return out


# ---------------------------------------------------------------- figuras
# Paleta categórica de referência (skill dataviz), 3 primeiros slots: validados em todos os
# pares, no modo claro (ΔE CVD ≥ 9,2). O aqua fica abaixo de 3:1 de contraste, então toda
# figura tem legenda, marcadores de formas diferentes e a tabela correspondente.
SURFACE = "#fcfcfb"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 9, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def _num(v: float, digits: int) -> str:
    return f"{v:.{digits}f}".replace(".", ",")


def _comma(axis, digits: int | None = None):
    """Rótulos do eixo com vírgula decimal (o relatório é em português)."""
    from matplotlib.ticker import FuncFormatter

    def f(v, _):
        s = f"{v:.{digits}f}" if digits is not None else f"{v:g}"
        return s.replace(".", ",")

    axis.set_major_formatter(FuncFormatter(f))


def _short(d: str) -> str:
    return d.removeprefix("anomalies_")


def _save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    p = FIGURES / f"{name}.png"
    fig.savefig(p)
    return p


def fig11(runs: pd.DataFrame):
    """Fig. 11: MCCw por artefato do aNomalies × learner, com a % de anomalias (mapa de calor)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    _style()
    man = manifest()
    arts = [a for a in anomalies_artefacts(runs) if man[a]["anomalies"] > 0]  # normal: MCC indefinido
    arts.sort(key=lambda a: man[a]["prevalence_pct"])
    data = np.array([[_run(runs, a, label).mccw for label in T2] for a in arts])
    lo = np.floor(data.min() * 100) / 100
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.grid(False)
    im = ax.imshow(data, cmap=cmap, vmin=lo, vmax=1.0, aspect="auto")
    for i in range(len(arts)):
        for j in range(len(T2)):
            v = data[i, j]
            ax.text(j, i, _num(v, 3), ha="center", va="center", fontsize=8,
                    color="white" if (v - lo) / (1 - lo) > 0.55 else INK)
    ax.set_xticks(range(len(T2)), [t.replace("_", "_\n", 1) for t in T2], fontsize=8)
    ax.set_yticks(range(len(arts)), [f"{_short(a)}  ({_num(man[a]['prevalence_pct'], 1)} % anom.)"
                                     for a in arts], fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("MCCw (seed 1)")
    _comma(cb.ax.yaxis, 3)
    ax.set_title("Fig. 11 — MCCw por artefato do aNomalies (ordenado pela % de anomalias)")
    fig.text(0.01, -0.01, "O artefato normal (sem anomalias, MCC indefinido) fica de fora. "
             "FIHTE e RS_ARF dão previsões idênticas.", fontsize=7.5, color=INK2)
    return _save(fig, "fig11_anomalies_mccw"), fig


def _hbars(ax, labels, series: list[tuple[str, np.ndarray, str]], fmt="{:.3f}"):
    n = len(series)
    h = 0.8 / n
    y = np.arange(len(labels))
    for k, (name, vals, color) in enumerate(series):
        pos = y - 0.4 + h * (k + 0.5)
        ax.barh(pos, vals, height=h - 0.04, color=color, label=name, zorder=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def fig12(runs: pd.DataFrame):
    """Fig. 12: % de não classificados e de incorretos por artefato (RS_ARF = FIHTE)."""
    import matplotlib.pyplot as plt

    _style()
    man = manifest()
    arts = sorted(anomalies_artefacts(runs), key=lambda a: man[a]["prevalence_pct"])
    unc = np.array([_run(runs, a, "RS_ARF_HDDM_A").unclassified_pct for a in arts])
    inc = np.array([_run(runs, a, "RS_ARF_HDDM_A").incorrect_pct for a in arts])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    _hbars(ax, [_short(a) for a in arts], [("% não classificado", unc, S1), ("% incorreto", inc, S2)])
    ax.set_xlabel("% das instâncias do artefato")
    _comma(ax.xaxis, 4)
    ax.legend(loc="lower right")
    ax.set_title("Fig. 12 — Não classificados e incorretos por artefato\nRS_ARF_HDDM_A e FIHTE_ARF_HDDM_A (idênticos)")
    return _save(fig, "fig12_anomalies_rates"), fig


def fig13(runs: pd.DataFrame):
    """Fig. 13: MCCw dos dois melhores (RS_ARF = FIHTE) nos 3 datasets: nosso (seeds) vs. artigo."""
    import matplotlib.pyplot as plt

    _style()
    arts = anomalies_artefacts(runs)
    names = ["aNomalies", "WDT", "HAI"]
    ours, lo, hi, paper = [], [], [], []
    for name in names:
        if name == "aNomalies":
            vals = [overall(runs, arts, "RS_ARF_HDDM_A", s)["mccw"] for s in _seeds(runs, arts[0], "RS_ARF_HDDM_A")]
            s1 = overall(runs, arts, "RS_ARF_HDDM_A")["mccw"]
            ref = T4["RS_ARF_HDDM_A"][1]
        else:
            d = name.lower()
            sel = runs[(runs.dataset == d) & (runs.label == "RS_ARF_HDDM_A") & (runs.moa == "capymoa")]
            vals, s1, ref = list(sel.mccw), _run(runs, d, "RS_ARF_HDDM_A").mccw, T7[d]["RS_ARF_HDDM_A"][1]
        ours.append(s1), lo.append(min(vals)), hi.append(max(vals)), paper.append(ref)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(names))
    ax.hlines(y, lo, hi, color=S1, linewidth=2, alpha=0.45, zorder=2, label="nosso, seeds 1–5 (mín.–máx.)")
    ax.scatter(ours, y, s=60, color=S1, marker="o", zorder=4, edgecolor=SURFACE, linewidth=1.5, label="nosso, seed 1")
    ax.scatter(paper, y, s=70, color=S2, marker="D", zorder=4, edgecolor=SURFACE, linewidth=1.5, label="artigo")
    for yi, o, p, h in zip(y, ours, paper, hi):
        ax.annotate(f"Δ {o - p:+.4f}".replace(".", ","), (max(o, p, h), yi), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK2)
    _comma(ax.xaxis, 2)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.925, 1.006)
    ax.set_xlabel("MCCw")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Fig. 13 — MCCw do RS_ARF_HDDM_A (= FIHTE) nos três datasets")
    return _save(fig, "fig13_mccw_datasets"), fig


def _fig_spear(runs: pd.DataFrame, metric: str, paper_metric: str, title: str, name: str):
    import matplotlib.pyplot as plt

    _style()
    e4 = pd.read_csv(RESULTS / "e4_baseline_batch.csv").set_index("dataset")
    arts = [a for a in anomalies_artefacts(runs) if a in e4.index]
    arts.sort(key=lambda a: e4.loc[a, paper_metric])
    series = [("SPEAR (batch, E4)", [e4.loc[a, paper_metric] for a in arts], S2, "D"),
              ("RS_ARF_HDDM_A = FIHTE", [_run(runs, a, "RS_ARF_HDDM_A")[metric] for a in arts], S1, "o"),
              ("DDM_NB_HDDM_A", [_run(runs, a, "DDM_NB_HDDM_A")[metric] for a in arts], S3, "s")]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    y = np.arange(len(arts))
    for k, (lab, vals, color, mk) in enumerate(series):
        ax.scatter(vals, y + (k - 1) * 0.18, s=42, color=color, marker=mk, label=lab, zorder=4,
                   edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(y, [_short(a) for a in arts])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"{title.split(' ')[0]} da classe anomalia (holdout 30 % no batch; prequencial no A-ADC)")
    _comma(ax.xaxis, 3)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"{title} por artefato do aNomalies")
    return _save(fig, name), fig


def fig14(runs):
    return _fig_spear(runs, "f1_1", "f1_a", "F1A — Fig. 14: SPEAR vs. A-ADC", "fig14_spear_f1a")


def fig15(runs):
    return _fig_spear(runs, "recall_1", "recall_a", "RecallA — Fig. 15: SPEAR vs. A-ADC", "fig15_spear_recalla")


def fig_e7d(runs: pd.DataFrame):
    """Extra: κ do RS_HAT_P no aNomalies conforme a representação da entrada (E7a/E7d)."""
    import matplotlib.pyplot as plt

    _style()
    arts = anomalies_artefacts(runs)
    variants = [("bits nominais + z-score\n(nosso padrão)", ""), ("bits numéricos\n+ z-score", "@numeric"),
                ("bits nominais\nsem z-score", "@noscale"), ("bits numéricos\nsem z-score", "@numeric+noscale")]
    vals = [overall(runs, [a + v for a in arts], "RS_HAT_P")["kappa"] for _, v in variants]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(variants))
    ax.bar(x, vals, width=0.55, color=S1, zorder=3)
    for xi, v in zip(x, vals):
        ax.annotate(f"{v:.3f}".replace(".", ","), (xi, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.axhline(T4["RS_HAT_P"][0], color=S2, linewidth=2, linestyle="--", zorder=4)
    ax.annotate("artigo: 0,2445", (len(variants) - 0.6, T4["RS_HAT_P"][0]), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    ax.set_xticks(x, [v for v, _ in variants], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.08)
    _comma(ax.yaxis, 1)
    ax.set_ylabel("κ overall (15 artefatos, seed 1)")
    ax.set_title("RS_HAT_P: sensibilidade à representação da entrada (E7d)")
    return _save(fig, "fig_e7d_rs_hat_p"), fig


def fig_e3(runs: pd.DataFrame):
    """Extra: κ da grade do tuning (E3) no HAI, com o alvo do artigo."""
    import matplotlib.pyplot as plt

    _style()
    t = table_e3(runs)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for (col, color, mk) in (("-s 10", S3, "s"), ("-s 50", S2, "D"), ("-s 100", S1, "o")):
        ax.plot(t["-m"], t[col], color=color, marker=mk, linewidth=2, markersize=6, label=f"{col} árvores",
                zorder=3, markeredgecolor=SURFACE)
    m21 = t.dropna(subset=["-s 100, MOA 2021.07"])
    ax.scatter(m21["-m"], m21["-s 100, MOA 2021.07"], s=70, facecolor=SURFACE, edgecolor=S1, linewidth=2,
               zorder=4, label="-s 100, MOA 2021.07")
    ax.axhline(0.987, color=INK2, linewidth=1, linestyle="--")
    ax.annotate("artigo, -m 10: MCCw 0,987", (10, 0.987), xytext=(2, 4), textcoords="offset points", fontsize=8,
                color=INK2)
    ax.set_xlabel("-m (mFeaturesPerTreeSize, % dos 59 atributos)")
    ax.set_ylabel("κ (≈ MCCw) no HAI, seed 1")
    _comma(ax.yaxis, 3)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=8, ncols=4)
    ax.set_title("E3 — tuning do RS_ARF_HDDM_A no HAI")
    return _save(fig, "fig_e3_tuning"), fig


def all_figures(runs: pd.DataFrame | None = None) -> list[Path]:
    import matplotlib.pyplot as plt

    runs = load_runs() if runs is None else runs
    out = []
    for f in (fig11, fig12, fig13, fig14, fig15, fig_e7d, fig_e3):
        p, fig = f(runs)
        plt.close(fig)
        out.append(p)
    return out
