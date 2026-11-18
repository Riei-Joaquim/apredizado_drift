"""E5: custo de tempo e integridade do Stream_to_offline (§4.4 e §5.2 do artigo).

Para cada (dataset, learner), alterna execuções sem e com a gravação em ARFF (``--repeats``
vezes cada) e compara o tempo de relógio; confere o nº de linhas e o SHA-256 da seção @data
da cópia contra o ARFF de origem. Rode com a máquina livre (sem a grade da Fase 5).

Uso:  uv run python scripts/e5_stream_to_offline.py [--repeats 3]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

import pandas as pd

from a_adc.datasets import PROCESSED, ROOT
from a_adc.evaluate import prequential
from a_adc.stream_to_offline import data_section_sha256

OUT = ROOT / "results" / "e5_stream_to_offline.csv"
CASES = [("wdt", "RS_ARF_HDDM_A"), ("anomalies_plastic_bag", "RS_ARF_HDDM_A"),
         ("anomalies_plastic_bag", "DDM_NB_HDDM_A"), ("hai", "DDM_NB_HDDM_A")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for dataset, learner in CASES:
            src_hash, src_n = data_section_sha256(PROCESSED / f"{dataset}.arff")
            off, on, ok = [], [], True
            for rep in range(args.repeats):
                off.append(prequential(dataset, learner).wall_s)
                copy = Path(tmp) / f"{dataset}_{rep}.arff"
                on.append(prequential(dataset, learner, offline_path=copy).wall_s)
                h, n = data_section_sha256(copy)
                ok &= (h == src_hash and n == src_n)
                copy.unlink()
            row = {"dataset": dataset, "learner": learner, "instances": src_n, "repeats": args.repeats,
                   "wall_off_s": statistics.median(off), "wall_on_s": statistics.median(on),
                   "overhead_pct": 100 * (statistics.median(on) / statistics.median(off) - 1),
                   "integrity_ok": ok}
            rows.append(row)
            print(f"{dataset:24s} {learner:15s} sem={row['wall_off_s']:7.1f}s com={row['wall_on_s']:7.1f}s "
                  f"overhead={row['overhead_pct']:+5.1f}% integridade={'OK' if ok else 'FALHOU'}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0 if all(r["integrity_ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
