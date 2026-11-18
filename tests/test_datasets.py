"""Loaders contra a Tabela 3 do artigo (exige os dados em data/raw)."""
import numpy as np
import pytest

from a_adc import datasets as ds

pytestmark = pytest.mark.skipif(not (ds.RAW / "hai").exists(), reason="data/raw ausente")


def test_anomalies_extremes_match_table3():
    normal = ds.load_anomalies("normal")
    assert normal.n == 134_224 and normal.y.sum() == 0  # artigo: 134 225
    spoof = ds.load_anomalies("spoofing")
    assert spoof.n == 189_048
    assert spoof.X.shape[1] == 14
    assert set(spoof.nominal) == {"s2d_1", "s2d_2", "s2d_3", "s2d_4", "s3p_1", "s3p_2"}


def test_anomalies_labels_follow_source_file():
    sd = ds.load_anomalies("plastic_bag")
    assert sd.y.sum() == (sd.source == "plastic_bag").sum() == 53_143
    assert sd.prevalence == pytest.approx(0.2836, abs=1e-4)
    first_anomaly = int(np.argmax(sd.y))
    assert (sd.y[:first_anomaly] == 0).all() and (sd.y[first_anomaly:] == 1).all()


def test_wdt_matches_table3():
    sd = ds.load_wdt()
    assert sd.n == 9206 and sd.X.shape[1] == 40
    assert round(100 * sd.prevalence, 2) == 15.85
    assert len(sd.nominal) == 28
    assert not sd.X.isna().any().any()


def test_hai_matches_table3_except_row_count():
    sd = ds.load_hai()
    assert sd.X.shape[1] == 59 and sd.n == 995_400  # artigo: 999 000
    assert 100 * sd.prevalence == pytest.approx(1.83, abs=0.01)
    assert list(dict.fromkeys(sd.source)) == ds.HAI_FILES
