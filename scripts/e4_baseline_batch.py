"""E4: baseline em batch estilo SPEAR nos 14 artefatos com anomalia do aNomalies (Tabela 9).

Uso:  uv run python scripts/e4_baseline_batch.py [--n-jobs 4] [--only anomalies_hits_1 ...]
Rode com a máquina livre (sem a grade da Fase 5) para usar todos os núcleos.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from a_adc.baseline_batch import evaluate_artefact, overall
from a_adc.datasets import ANOMALIES_ANOMALY_FILES, ROOT

OUT = ROOT / "results" / "e4_baseline_batch.csv"
PAPER_SPEAR = {"f1_a": 0.990, "recall_a": 0.990}  # Tabela 9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    names = args.only or [f"anomalies_{a}" for a in ANOMALIES_ANOMALY_FILES]
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    for name in names:
        if not done.empty and name in set(done["dataset"]):
            continue
        r = evaluate_artefact(name, n_jobs=args.n_jobs)
        rows.append(r)
        pd.DataFrame(rows).to_csv(OUT, index=False)  # salva a cada artefato (retomável)
        print(f"{name:28s} F1A={r['f1_a']:.4f} RecallA={r['recall_a']:.4f} [{r['fit_predict_s']:.0f}s]", flush=True)
    ov = overall(rows)
    print(f"\noverall (soma das matrizes): F1A={ov['f1_a']:.4f} RecallA={ov['recall_a']:.4f} "
          f"| artigo SPEAR: F1A={PAPER_SPEAR['f1_a']} RecallA={PAPER_SPEAR['recall_a']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
