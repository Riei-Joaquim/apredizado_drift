"""Proposta, Fase 6: Q3 com os detectores-sonda (PLANO_PROPOSTA.md, "Métricas do detector", decisão D6).

O fluxo de erros 0/1 do ensemble, já salvo no ``.npz`` de cada run, passa por cada detector **isolado**,
fora do modelo. Assim os 5 detectores são comparados na mesma entrada, sem a realimentação de dentro
do ARF (lá, o drift reinicia a árvore e muda os erros seguintes).

Fontes do fluxo de erros:
- ``none``: o ARF sem detector, ou seja, sem nenhuma realimentação (fonte principal);
- ``orig``: o ARF com HDDM_A, o modelo do artigo (para ver se a fonte muda a conclusão).

Para cada (dataset, fonte, seed, detector): alarmes, recall dos ataques, atraso ao início e ao fim,
alarmes falsos e o teste contra o acaso, com τ ∈ {0, 60, 300}. Também mede onde o erro do modelo
se concentra (início do ataque, meio, fim, normal), que é o confundidor declarado do Q3.

Uso: uv run python scripts/proposta_fase6_sonda.py   ->  results/proposta/fase6/sonda_*.csv
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from a_adc import drift_events as D
from a_adc.datasets import ROOT
from a_adc.learners import DETECTORS

RUNS = ROOT / "results" / "proposta" / "runs"
OUT = ROOT / "results" / "proposta" / "fase6"
CACHE = OUT / "sonda"
DATASETS = ("wdt", "hai", "hai2305")
SOURCES = ("none", "orig")
TAUS = (0, 60, 300)
EDGE = 60  # instâncias contadas como "início" e "fim" do ataque no perfil de erro


def streams(dataset: str):
    for src in SOURCES:
        for p in sorted((RUNS / dataset).glob(f"{src}__s*.npz")):
            if "__d" in p.stem:
                continue
            a = np.load(p)
            yield src, int(p.stem.rsplit("__s", 1)[1]), a["y_true"], D.errors_of(a["y_true"], a["y_pred"])


def probe_cached(dataset: str, src: str, seed: int, det: str, errors: np.ndarray) -> np.ndarray:
    f = CACHE / dataset / f"{src}__s{seed}__{det}.npy"
    if f.exists():
        return np.load(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    alarms = D.probe(errors, DETECTORS[det])["drift"]
    np.save(f, alarms)
    return alarms


def error_profile(y: np.ndarray, err: np.ndarray) -> dict[str, float]:
    """Taxa de erro no início do ataque, no meio, logo após o fim e no trecho normal."""
    n = len(y)
    s, e = D.attack_blocks(y)
    start = D.window_mask(s, np.minimum(s + EDGE, e), n, 0)
    after = D.window_mask(e, e, n, EDGE)
    attack = y.astype(bool)
    middle = attack & ~start
    normal = ~attack & ~after
    out = {}
    for name, m in (("start", start), ("middle", middle), ("after_end", after), ("normal", normal)):
        out[f"err_{name}"] = float(err[m].mean()) if m.any() else float("nan")
        out[f"share_{name}"] = float(err[m].sum() / err.sum()) if err.sum() else float("nan")
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240, "display.max_columns", 30)
    rows, prof = [], []
    t0 = time.time()
    for d in DATASETS:
        for src, seed, y, err in streams(d):
            prof.append({"dataset": d, "source": src, "seed": seed, **error_profile(y, err)})
            for det in DETECTORS:
                alarms = probe_cached(d, src, seed, det, err)
                for tau in TAUS:
                    m = D.match(alarms, y, tau)
                    ch = D.chance_test(alarms, y, tau, n_shifts=1000, seed=seed) if len(alarms) else \
                        {"expected": np.nan, "p_value": np.nan}
                    rows.append({"dataset": d, "source": src, "seed": seed, "detector": det, "tau": tau,
                                 **m.summary(), "chance_expected": ch["expected"], "chance_p": ch["p_value"]})
            print(f"  {d} {src} s{seed}  [{time.time() - t0:.0f} s]", flush=True)

    q = pd.DataFrame(rows)
    q.to_csv(OUT / "sonda.csv", index=False)
    cols = ["alarms", "attack_recall", "delay_median", "end_recall", "delay_end_median", "false_alarms_per_hour",
            "false_alarms_per_1000", "inside_fraction", "chance_p"]
    qs = q.groupby(["dataset", "source", "tau", "detector"])[cols].mean()
    qs["seeds"] = q.groupby(["dataset", "source", "tau", "detector"]).size()
    qs.to_csv(OUT / "sonda_summary.csv")
    print("\n== 1. Detectores-sonda (média entre seeds)")
    print(qs.loc[(slice(None), slice(None), [0, 60]), :].round(3).to_string())

    # compromisso: um ponto por detector (τ = 60, fonte none) -> atraso mediano × alarmes falsos
    tr = qs.xs(("none", 60), level=("source", "tau"))[["delay_median", "attack_recall", "false_alarms_per_hour",
                                                       "false_alarms_per_1000"]]
    tr.to_csv(OUT / "sonda_tradeoff.csv")
    print("\n== 2. Compromisso (fonte none, τ = 60)")
    print(tr.round(3).to_string())

    p = pd.DataFrame(prof)
    p.to_csv(OUT / "error_profile.csv", index=False)
    print(f"\n== 3. Onde o modelo erra (taxa de erro e fração dos erros; início = {EDGE} primeiras instâncias "
          f"do ataque, fim = {EDGE} após)")
    print(p.groupby(["dataset", "source"]).mean(numeric_only=True).drop(columns="seed").round(4).to_string())
    print(f"\n-> {OUT.relative_to(ROOT)}  [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
