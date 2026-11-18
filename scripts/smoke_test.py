"""Verificação 1 do plano: smoke test dos learners com o loop prequencial da Fase 4.

1. Os 6 learners da Tabela 2 nas primeiras 20 000 instâncias de um artefato do aNomalies
   (todas normais: só checa que executa e que as métricas ficam no intervalo).
2. Os learners do E2 e o SAMkNN no WDT inteiro, com seed 1 (= configuração do artigo),
   com uma primeira comparação com a Tabela 7 e a vazão (instâncias/s).

Uso:  uv run python scripts/smoke_test.py
"""
from __future__ import annotations

import math
import sys

from a_adc.evaluate import prequential
from a_adc.learners import E1_LEARNERS, E2_LEARNERS

# Tabela 7 do artigo, WDT, mFeaturesMode = 60: (κ, MCCw).
PAPER_WDT = {
    "RS_ARF_HDDM_A": (0.9332, 0.933),
    "FIHTE_ARF_HDDM_A": (0.9332, 0.949),
    "RS_TAC_ARF_ADWIN": (0.9486, 0.949),
    "DDM_NB_HDDM_A": (0.9245, 0.925),
}


def in_range(m: dict) -> bool:
    keys = ("kappa", "mcc", "mccw")
    return all(math.isnan(m[k]) or -1 <= m[k] <= 1 for k in keys)


def main() -> int:
    ok = True
    print("== aNomalies (anomalies_hits_1), primeiras 20 000 instâncias")
    for name in E1_LEARNERS:
        r = prequential("anomalies_hits_1", name, max_instances=20_000)
        m = r.metrics()
        ok &= in_range(m) and r.n == 20_000
        print(f"   {name:18s} correct={m['correct_pct']:7.3f}% unclassified={m['unclassified_pct']:.4f}% "
              f"mcc={m['mcc']:.3f} [{r.n / r.wall_s:6.0f} inst/s] {'OK' if in_range(m) else 'FORA DO INTERVALO'}")

    print("\n== WDT completo, seed 1 (comparação com a Tabela 7)")
    print(f"   {'learner':18s} {'κ':>7s} {'artigo':>7s} {'Δκ':>7s} {'MCCw':>7s} {'artigo':>7s} {'ΔMCCw':>7s}  inst/s  detecções")
    for name in [*E2_LEARNERS, "SAMkNN"]:
        r = prequential("wdt", name, seed=1)
        m = r.metrics()
        ok &= in_range(m)
        pk, pm = PAPER_WDT.get(name, (math.nan, math.nan))
        print(f"   {name:18s} {m['kappa']:7.4f} {pk:7.4f} {m['kappa'] - pk:+7.4f} {m['mccw']:7.4f} {pm:7.3f} "
              f"{m['mccw'] - pm:+7.4f} {r.n / r.wall_s:7.0f}  {r.detections}")
    print(f"\n{'TUDO OK' if ok else 'FALHOU'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
