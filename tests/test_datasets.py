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


@pytest.mark.skipif(not (ds.RAW / "hai" / "hai-23.05").exists(), reason="HAI 23.05 ausente")
def test_hai2305_matches_documentation():
    """Proposta, Q2: 6 arquivos em ordem, 86 atributos, 52 ataques (14 + 38), treinos sem ataque."""
    sd = ds.load_hai2305()
    assert sd.X.shape == (1_180_800, 86)
    assert int(sd.y.sum()) == 11_384
    starts = np.flatnonzero(np.diff(np.r_[0, sd.y]) == 1)
    assert len(starts) == 52
    assert list(dict.fromkeys(sd.source)) == ds.HAI2305_FILES
    assert all(sd.y[sd.source == f].sum() == 0 for f in ds.HAI2305_FILES if "train" in f)
    assert (np.diff(sd.time.astype("datetime64[s]").astype(np.int64)) >= 1).all()
    # primeiro ataque oficial do test1 (summary_label1.txt, [1]): 2022-08-12 16:25:04
    assert str(sd.time[starts[0]])[:19].replace("T", " ") == "2022-08-12 16:25:04"


@pytest.mark.skipif(not (ds.PROCESSED / "hai2305.arff").exists(), reason="hai2305 não processado")
def test_hai2305_processed_is_read_by_moa():
    import json

    from capymoa.stream import ARFFStream

    man = json.loads((ds.ROOT / "data" / "processed_manifest.json").read_text(encoding="utf-8"))["hai2305"]
    assert man["instances"] == 1_180_800 and man["anomalies"] == 11_384 and man["missing_after_imputation"] == 0
    stream = ARFFStream(str(ds.PROCESSED / "hai2305.arff"))
    assert stream.get_schema().get_num_attributes() == 86
    first = [stream.next_instance() for _ in range(3)]
    assert all(np.isfinite(i.x).all() for i in first)
