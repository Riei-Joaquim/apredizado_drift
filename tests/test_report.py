"""Fase 6: tabelas do relatório."""
import numpy as np
import pandas as pd
import pytest

from a_adc import report as R

pytestmark = pytest.mark.skipif(not (R.RESULTS / "runs.parquet").exists(), reason="sem results/runs.parquet")


def test_markdown_uses_decimal_comma_and_signed_deltas():
    df = pd.DataFrame({"learner": ["x"], "κ": [0.98765], "Δκ": [0.0012], "n": [1234]})
    md = R.to_markdown(df)
    assert "| x | 0,9877 | +0,0012 | 1.234 |" in md


def test_overall_is_sum_of_confusion_matrices():
    runs = R.load_runs()
    arts = R.anomalies_artefacts(runs)
    assert len(arts) == 15
    sel = runs[(runs.label == "RS_ARF_HDDM_A") & (runs.seed == 1) & (runs.moa == "capymoa") & runs.dataset.isin(arts)]
    o = R.overall(runs, arts, "RS_ARF_HDDM_A")
    n = int(sel[["tn", "fp", "fn", "tp", "unc_0", "unc_1"]].to_numpy().sum())
    assert o["correct_pct"] == pytest.approx(100 * (sel.tn.sum() + sel.tp.sum()) / n)


def test_tables_cover_every_paper_row():
    runs = R.load_runs()
    t = R.all_tables(runs)
    assert list(t["t4_anomalies_kappa_mccw"].learner) == R.T2
    assert len(t["t7_wdt_hai_kappa_mccw"]) == 8 and len(t["t8_wdt_hai_rates"]) == 8
    assert len(t["t10_wdt_recall_f1"]) == 18
    assert not t["t4_anomalies_kappa_mccw"][["κ nosso", "MCCw nosso"]].isna().any().any()
    # FIHTE e RS_ARF dão as mesmas previsões (o RebalanceStream fica no modelo base)
    t4 = t["t4_anomalies_kappa_mccw"].set_index("learner")
    assert t4.loc["FIHTE_ARF_HDDM_A", "κ nosso"] == t4.loc["RS_ARF_HDDM_A", "κ nosso"]


def test_e4_overall_matches_confusion_sums():
    e4 = pd.read_csv(R.RESULTS / "e4_baseline_batch.csv")
    o = R.e4_overall()
    assert o["recall_1"] == pytest.approx(e4.tp.sum() / (e4.tp.sum() + e4.fn.sum()))
    assert 0 < o["f1_1"] <= 1 and np.isfinite(o["f1_1"])
