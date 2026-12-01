"""Proposta, Fase 2: instrumentação (eventos, memória, rótulo atrasado) e métricas novas."""
import numpy as np
import pytest

from a_adc import drift_events as D
from a_adc import metrics as M
from a_adc.datasets import PROCESSED, ROOT

WDT = PROCESSED / "wdt.arff"
REF = ROOT / "results" / "runs" / "wdt" / "RS_ARF_HDDM_A__s1.npz"


# ---------------------------------------------------------------- métricas
def test_temporal_kappas_match_moa_evaluator():
    """Kappa-M e Kappa-Temporal iguais aos do BasicClassificationPerformanceEvaluator do MOA."""
    import capymoa  # noqa: F401
    from capymoa.evaluation import ClassificationEvaluator
    from capymoa.stream.generator import SEA

    rng = np.random.default_rng(0)
    y = np.repeat(rng.integers(0, 2, 80), rng.integers(1, 40, 80))  # blocos: dependência temporal
    p = np.where(rng.random(len(y)) < 0.2, 1 - y, y)
    p[rng.random(len(y)) < 0.05] = -1
    ev = ClassificationEvaluator(schema=SEA().get_schema())
    for t, q in zip(y, p):
        ev.update(int(t), None if q < 0 else int(q))
    ours = M.temporal_kappas(y, p, "moa")
    assert ours["kappa_m"] == pytest.approx(ev.kappa_m() / 100, abs=1e-12)
    assert ours["kappa_t"] == pytest.approx(ev.kappa_t() / 100, abs=1e-12)


def test_trivial_baselines_have_zero_kappa():
    y = np.repeat([0, 1, 0, 1, 1, 0], [50, 5, 30, 2, 8, 40])
    maj, nc = M.trivial_correct(y)
    assert M.temporal_kappas(y, np.r_[0, y[:-1]])["kappa_t"] == pytest.approx(0)
    majority = np.cumsum(np.eye(2, dtype=int)[y], axis=0).argmax(1)
    assert M.temporal_kappas(y, majority)["kappa_m"] == pytest.approx(0)
    assert nc.mean() == pytest.approx(1 - 4 / len(y))  # 4 trocas (os blocos de 2 e 8 são um só)


# ---------------------------------------------------------------- drift_events
def test_blocks_matching_and_false_alarms():
    y = np.zeros(1000, np.int8)
    y[100:150] = 1
    y[500:520] = 1
    s, e = D.attack_blocks(y)
    assert s.tolist() == [100, 500] and e.tolist() == [150, 520]
    r = D.match(np.array([110, 170, 300, 525, 900]), y, tau=30)
    assert r.detected.tolist() == [True, True]
    assert r.delay_start.tolist() == [10, 25]          # 525 cai em [500, 520 + 30)
    assert r.delay_end.tolist() == [20, 5]              # 170 cai em [150, 150 + 30): reage ao fim
    assert r.false_alarms == 2                          # 300 e 900
    assert r.normal_instances == 1000 - (80 + 50)
    assert r.inside_fraction == pytest.approx(3 / 5)


def test_alarm_definitions():
    t = np.array([5, 5, 6, 40, 41, 41, 42, 43, 90])
    kind = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1])
    assert D.alarms_any(t, kind).tolist() == [5, 6, 40, 41, 42, 90]
    # ≥ 3 drifts numa janela de 5: chega a 3 em t = 6 e de novo em t = 41
    assert D.alarms_consensus(t, kind, 100, k=3, w=5).tolist() == [6, 41]


def test_chance_test_separates_aligned_from_random_alarms():
    # Espaçamento irregular, como no HAI: com ataques periódicos, deslocar o trem de alarmes por
    # um múltiplo do período também alinha tudo, e o p-valor não cai abaixo da cobertura.
    y = np.zeros(20_000, np.int8)
    for s in (700, 2100, 2900, 5400, 6000, 8800, 11_300, 12_100, 15_500, 18_200):
        y[s:s + 100] = 1
    s, _ = D.attack_blocks(y)
    aligned = D.chance_test(s + 5, y, tau=0, n_shifts=500)
    assert aligned["observed"] == 1 and aligned["p_value"] < 0.01
    rnd = np.sort(np.random.default_rng(1).choice(20_000, 50, replace=False))
    assert D.chance_test(rnd, y, tau=0, n_shifts=500)["p_value"] > 0.05


def test_probe_detects_step_in_error_rate():
    errors = np.r_[np.zeros(3000), (np.random.default_rng(0).random(3000) < 0.5).astype(float)]
    out = D.probe(errors, "ADWINChangeDetector")
    assert len(out["drift"]) and 3000 <= out["drift"][0] < 3300
    assert (out["drift"] >= 3000).all()


# ---------------------------------------------------------------- prequential instrumentado
@pytest.mark.skipif(not (WDT.exists() and REF.exists()), reason="WDT processado ou run da replicação ausente")
def test_instrumentation_does_not_change_predictions():
    """Registro de eventos e memória ligados: previsões idênticas às da replicação (Fase 0, C)."""
    from a_adc import learners as L
    from a_adc.evaluate import prequential

    r = prequential("wdt", L.PROPOSAL_VARIANTS["orig"], seed=1, drift_log_every=10, memory_every=500)
    ref = np.load(REF)
    assert np.array_equal(r.y_pred, ref["y_pred"])
    assert len(r.events["t"]) and not r.events["ambiguous"].any()
    assert int((r.events["kind"] == 1).sum()) == int(r.detections["drifts"])
    assert (np.diff(r.events["t"]) >= 0).all() and r.events["t"].max() < r.n
    assert len(r.memory["t"]) == r.n // 500 and (r.memory["arf_bytes"] > 0).all()
    rec = r.to_record()
    assert rec["ev_drifts"] == rec["det_drifts"] and rec["kappa_t"] < 0


@pytest.mark.skipif(not WDT.exists(), reason="WDT processado ausente")
@pytest.mark.parametrize("delay", [0, 3, 25])
def test_label_delay_trains_on_the_right_instance(delay):
    """O NoChange prevê o rótulo do último exemplo treinado: com atraso d, prevê y[t − d − 1]."""
    from a_adc.evaluate import prequential

    r = prequential("wdt", "functions.NoChange", seed=1, max_instances=3000, label_delay=delay)
    t = np.arange(delay + 1, r.n)
    assert np.array_equal(r.y_pred[t], r.y_true[t - delay - 1])
    assert r.to_record()["label_delay"] == delay
