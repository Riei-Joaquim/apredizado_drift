"""E5: o ARFF gravado conforme as instâncias chegam é idêntico ao de origem."""
import pytest

from a_adc.datasets import PROCESSED
from a_adc.evaluate import prequential
from a_adc.stream_to_offline import data_section_sha256

pytestmark = pytest.mark.skipif(not (PROCESSED / "wdt.arff").exists(), reason="data/processed ausente")


@pytest.mark.parametrize("dataset", ["wdt", "anomalies_wet_sensor"])
def test_offline_copy_matches_source(tmp_path, dataset):
    out = tmp_path / f"{dataset}.arff"
    r = prequential(dataset, "DDM_NB_HDDM_A", offline_path=out)
    src_hash, src_n = data_section_sha256(PROCESSED / f"{dataset}.arff")
    got_hash, got_n = data_section_sha256(out)
    assert got_n == src_n == r.n
    assert got_hash == src_hash


def test_offline_copy_is_readable_by_moa(tmp_path):
    from capymoa.stream import ARFFStream

    out = tmp_path / "wdt.arff"
    prequential("wdt", "DDM_NB_HDDM_A", max_instances=500, offline_path=out)
    s = ARFFStream(str(out))
    n = 0
    while s.has_more_instances():
        s.next_instance()
        n += 1
    assert n == 500
