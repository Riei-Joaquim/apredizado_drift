"""Fase 4: métricas e loop prequencial (Verificação 2 do plano)."""
import numpy as np
import pytest
from sklearn import metrics as skm

from a_adc import metrics as M
from a_adc.datasets import PROCESSED

RNG = np.random.default_rng(1)
needs_data = pytest.mark.skipif(not (PROCESSED / "wdt.arff").exists(), reason="data/processed ausente")


def _random_preds(n=5000, p1=0.2, acc=0.85, unc=0.01):
    y = (RNG.random(n) < p1).astype(np.int8)
    pred = np.where(RNG.random(n) < acc, y, 1 - y).astype(np.int8)
    pred[RNG.random(n) < unc] = -1
    return y, pred


def test_metrics_match_sklearn_on_classified_instances():
    y, pred = _random_preds()
    ok = pred >= 0
    cm, unc = M.confusion(y, pred)
    s = M.summarize(cm, unc)
    yt, yp = y[ok], pred[ok]
    assert s["kappa"] == pytest.approx(skm.cohen_kappa_score(yt, yp))
    assert s["mcc"] == pytest.approx(skm.matthews_corrcoef(yt, yp))
    for k in (0, 1):
        assert s[f"precision_{k}"] == pytest.approx(skm.precision_score(yt, yp, pos_label=k))
        assert s[f"recall_{k}"] == pytest.approx(skm.recall_score(yt, yp, pos_label=k))
        assert s[f"f1_{k}"] == pytest.approx(skm.f1_score(yt, yp, pos_label=k))
    for key in ("precision", "recall", "f1"):
        fn = getattr(skm, f"{key}_score")
        assert s[f"{key}_w"] == pytest.approx(fn(yt, yp, average="weighted"))


def test_mccw_equals_mcc_in_binary_case():
    y, pred = _random_preds()
    s = M.summarize(*M.confusion(y, pred))
    assert s["mccw"] == pytest.approx(s["mcc"])
    assert s["mcc_0"] == pytest.approx(s["mcc_1"]) == pytest.approx(s["mcc"])


def test_unclassified_conventions():
    y, pred = _random_preds(unc=0.05)
    cm, unc = M.confusion(y, pred)
    weka, moa = M.summarize(cm, unc, "weka"), M.summarize(cm, unc, "moa")
    assert weka["correct_pct"] + weka["incorrect_pct"] + weka["unclassified_pct"] == pytest.approx(100)
    assert weka["unclassified_pct"] == pytest.approx(100 * np.mean(pred < 0))
    moa_pred = np.where(pred < 0, 0, pred)  # MOA: não classificado -> classe 0
    assert moa["kappa"] == pytest.approx(skm.cohen_kappa_score(y, moa_pred))


def test_degenerate_cases():
    cm = np.array([[100, 0], [0, 0]])  # só a classe normal, tudo certo
    s = M.summarize(cm, np.zeros(2, int))
    assert s["mcc"] == 0.0 and np.isnan(s["kappa"]) and s["correct_pct"] == 100


def test_aggregate_sum_and_mean():
    parts = [M.confusion(*_random_preds(n=2000, p1=p)) for p in (0.01, 0.3)]
    total = M.summarize(parts[0][0] + parts[1][0], parts[0][1] + parts[1][1])
    assert M.aggregate(parts, "sum") == pytest.approx(total)
    mean = M.aggregate(parts, "mean")
    assert mean["mcc"] == pytest.approx(np.mean([M.summarize(*p)["mcc"] for p in parts]))


def test_windows_add_up_to_total():
    y, pred = _random_preds(n=25_000)
    w = list(M.windowed(y, pred, 10_000))
    assert [r["end"] - r["start"] for r in w] == [10_000, 10_000, 5_000]
    cm, unc = M.confusion(y, pred)
    assert sum(r["tp"] for r in w) == cm[1, 1] and sum(r["unc_0"] + r["unc_1"] for r in w) == unc.sum()


@needs_data
def test_majority_class_gives_zero_mcc_and_kappa():
    from a_adc.evaluate import prequential

    r = prequential("wdt", "functions.MajorityClass")
    m = r.metrics()
    assert m["mcc"] == pytest.approx(0, abs=1e-9) and m["kappa"] == pytest.approx(0, abs=1e-9)


@needs_data
def test_kappa_matches_moa_evaluator():
    """κ (convenção MOA) igual ao BasicClassificationPerformanceEvaluator do MOA."""
    from capymoa.evaluation import ClassificationEvaluator
    from capymoa.stream import ARFFStream

    from a_adc.evaluate import prequential

    r = prequential("wdt", "RS_HAT_ADWIN")
    ev = ClassificationEvaluator(schema=ARFFStream(str(PROCESSED / "wdt.arff")).get_schema())
    for t, p in zip(r.y_true, r.y_pred):
        ev.update(int(t), None if p < 0 else int(p))
    assert r.metrics("moa")["kappa"] * 100 == pytest.approx(ev.kappa(), abs=1e-9)
    assert r.n == 9206


@needs_data
@pytest.mark.parametrize("learner,keys", [
    ("DDM_NB_HDDM_A", {"drifts", "warnings", "training_instances"}),
    ("RS_ARF_HDDM_A", {"rs_model_in_use", "drifts", "warnings", "training_instances"}),
    ("RS_HAT_ADWIN", {"rs_model_in_use", "alternate_trees", "training_instances"}),
])
def test_detection_counts_are_collected(learner, keys):
    from a_adc.evaluate import prequential

    r = prequential("wdt", learner, max_instances=6000)
    assert keys <= set(r.detections)
    assert r.to_record()["learner"] == learner
