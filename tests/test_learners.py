"""Fase 3: learners da Tabela 2 (instanciação, seeds e flags do E3)."""
import numpy as np
import pytest

from a_adc import learners as L

RANDOMIZED = ["RS_TAC_ARF_ADWIN", "RS_ARF_HDDM_A", "RS_HAT_P", "FIHTE_ARF_HDDM_A"]
DETERMINISTIC = ["RS_HAT_ADWIN", "DDM_NB_HDDM_A"]


def _stream():
    from capymoa.stream.generator import SEA

    return SEA(instance_random_seed=7)


def _probs(clf, n=1500):
    stream = _stream()
    out = []
    for _ in range(n):
        inst = stream.next_instance()
        p = clf.predict_proba(inst)
        out.append(np.nan if p is None or len(p) < 2 else float(p[1]))
        clf.train(inst)
    return np.array(out)


def _make(name, seed):
    return L.make_learner(name, _stream().get_schema(), seed=seed)


def test_table2_has_the_six_learners():
    assert list(L.TABLE2) == ["RS_TAC_ARF_ADWIN", "RS_ARF_HDDM_A", "RS_HAT_ADWIN", "RS_HAT_P",
                              "FIHTE_ARF_HDDM_A", "DDM_NB_HDDM_A"]
    assert set(L.E2_LEARNERS) <= set(L.TABLE2)


@pytest.mark.parametrize("name", list(L.LEARNERS))
def test_cli_is_kept_literally(name):
    clf = _make(name, 1)
    assert L.cli_of(clf) == L.LEARNERS[name]
    assert clf.spec.cli == L.LEARNERS[name] and clf.spec.seed == 1


def test_seed1_equals_moa_defaults():
    """Sem seed na Tabela 2, o artigo usou os defaults do MOA; seed=1 deve reproduzi-los."""
    from capymoa.base import MOAClassifier
    from jpype import JClass

    cli = L.TABLE2["RS_ARF_HDDM_A"]
    obj = JClass("moa.options.ClassOption").cliStringToObject(cli, JClass("moa.classifiers.Classifier"), None)
    plain = MOAClassifier(obj, schema=_stream().get_schema(), random_seed=1)
    np.testing.assert_array_equal(_probs(plain), _probs(_make("RS_ARF_HDDM_A", 1)))


@pytest.mark.parametrize("name", RANDOMIZED)
def test_seed_reaches_nested_learners(name):
    a, a2, b = _probs(_make(name, 1)), _probs(_make(name, 1)), _probs(_make(name, 2))
    np.testing.assert_array_equal(a, a2)  # reprodutível
    assert not np.allclose(a, b, equal_nan=True)  # a seed chega ao componente aleatório aninhado


@pytest.mark.parametrize("name", DETERMINISTIC)
def test_deterministic_learners_ignore_seed(name):
    np.testing.assert_array_equal(_probs(_make(name, 1)), _probs(_make(name, 2)))


def test_e3_builder_defaults_match_table2_semantics():
    default = L.rs_arf_hddm_a()
    a = _probs(L.make_learner(default, _stream().get_schema(), 1))
    b = _probs(_make("RS_ARF_HDDM_A", 1))
    np.testing.assert_array_equal(a, b)  # -m 60 -s 100 são os defaults do ARF


def test_e3_flags_are_applied():
    clf = L.make_learner(L.rs_arf_hddm_a(m=30, s=10, disable_drift=True, disable_background=True),
                         _stream().get_schema(), 1)
    cli = L.cli_of(clf)
    for flag in ("-s 10", "-m 30", "-u", "-q"):
        assert flag in cli


def test_rs_arf_reproduces_table2_and_variants():
    """Proposta: rs_arf() é a string da Tabela 2; as variantes trocam só o detector."""
    assert L.rs_arf() == L.TABLE2["RS_ARF_HDDM_A"]
    assert L.rs_arf(None).endswith("-x HDDM_A_Test -p HDDM_A_Test -u)")
    assert L.rs_arf("ADWINChangeDetector").endswith("-x ADWINChangeDetector -p ADWINChangeDetector)")
    assert "-p (HDDM_A_Test -d 0.005)" in L.PROPOSAL_VARIANTS["hddm_a_warn"]
    assert L.PROPOSAL_VARIANTS["arf_only"].startswith("meta.AdaptiveRandomForest ")
    base = L.TABLE2["RS_ARF_HDDM_A"].split(" -x ")[0]
    assert all(v.split(" -x ")[0] == base for k, v in L.PROPOSAL_VARIANTS.items() if k != "arf_only")
