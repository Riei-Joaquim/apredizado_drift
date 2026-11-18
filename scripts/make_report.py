"""Fase 6: gera as tabelas (results/tables/*.md e .csv) e as figuras (results/figures/*.png).

Lê só os resultados já gravados; rode antes ``run_experiments.py collect``.
Uso: uv run python scripts/make_report.py
"""
from __future__ import annotations

import sys

from a_adc import report as R


def main() -> int:
    runs = R.load_runs()
    for p in R.write_tables(R.all_tables(runs)):
        print("tabela:", p.relative_to(R.RESULTS.parent))
    for p in R.all_figures(runs):
        print("figura:", p.relative_to(R.RESULTS.parent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
