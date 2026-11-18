"""Filtros online: corretude e ausência de vazamento (Verificação 3 do plano)."""
import numpy as np
import pandas as pd
import pytest

from a_adc.datasets import StreamData, to_schema, write_arff
from a_adc.preprocess import OnlineImputer, OnlinePreprocessor, OnlineZScore, preprocess

RNG = np.random.default_rng(0)


def _matrix(n=400, d=6, nominal=(4, 5), miss=0.1):
    M = RNG.normal(10, 3, size=(n, d)) * np.arange(1, d + 1)
    for j in nominal:
        M[:, j] = RNG.integers(0, 3, size=n)
    M[RNG.random((n, d)) < miss] = np.nan
    mask = np.zeros(d, bool)
    mask[list(nominal)] = True
    return M, mask


def test_zscore_matches_expanding_statistics():
    x = RNG.normal(5, 2, size=500)
    f = OnlineZScore(np.array([False]))
    got = np.array([f.update_transform(np.array([v]))[0] for v in x])
    assert got[0] == 0.0  # primeira instância: desvio 0 -> z = 0
    s = pd.Series(x)
    mean, std = s.expanding().mean(), s.expanding().std(ddof=0)
    expected = ((s - mean) / std).fillna(0).to_numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)


def test_imputer_uses_only_past_observed_values():
    imp = OnlineImputer(np.array([False, True]), {1: 3})
    rows = [[1.0, 2], [3.0, 2], [np.nan, np.nan], [10.0, 0], [np.nan, np.nan]]
    out = [imp.update_transform(np.array(r, dtype=float)) for r in rows]
    assert out[2][0] == pytest.approx(2.0) and out[2][1] == 2  # média de 1 e 3; moda = 2
    assert out[4][0] == pytest.approx(14 / 3) and out[4][1] == 2  # imputados não entram na média


def test_imputer_leaves_missing_without_history():
    imp = OnlineImputer(np.array([False, True]))
    out = imp.update_transform(np.array([np.nan, np.nan]))
    assert np.isnan(out).all()


@pytest.mark.parametrize("t", [0, 1, 57, 398])
def test_no_leakage_future_shuffle(t):
    M, mask = _matrix()
    base = OnlinePreprocessor(mask).transform_stream(M)
    M2 = M.copy()
    M2[t + 1:] = RNG.permutation(M2[t + 1:])
    fut = M2[t + 1:]
    fut[:, ~mask] += RNG.normal(0, 100, size=fut[:, ~mask].shape)  # o futuro numérico muda totalmente
    fut[:, mask] = (fut[:, mask] + 1) % 3  # e os nominais trocam de categoria
    other = OnlinePreprocessor(mask).transform_stream(M2)
    np.testing.assert_array_equal(base[: t + 1], other[: t + 1])


def test_preprocessor_never_emits_nan():
    """NaN no MOA envenena o Perceptron do RS_HAT_P (votos NaN para sempre)."""
    M, mask = _matrix(miss=0.3)
    M[0] = np.nan  # primeira instância sem nenhum histórico
    out = OnlinePreprocessor(mask).transform_stream(M)
    assert not np.isnan(out).any()
    assert (out[0] == 0).all()  # valor neutro: média em z (numéricos), 1ª categoria (nominais)


def test_nominals_pass_through_after_imputation():
    M, mask = _matrix()
    out = OnlinePreprocessor(mask).transform_stream(M)
    obs = ~np.isnan(M[:, mask])
    np.testing.assert_array_equal(out[:, mask][obs], M[:, mask][obs])


def _toy() -> StreamData:
    X = pd.DataFrame({
        "a": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
        "b": ["true", "false", np.nan, "true", "true", "false"],
        "c": [7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
    })
    return StreamData("toy", X, np.array([0, 0, 1, 0, 1, 0], np.int8), {"b": ["false", "true"]})


def test_matrix_roundtrip_keeps_nominal_labels():
    sd = _toy()
    back = sd.with_matrix(sd.to_matrix())
    pd.testing.assert_frame_equal(back.X.astype(object), sd.X.astype(object))


def test_arff_is_read_by_moa_with_same_values(tmp_path):
    from capymoa.stream import ARFFStream

    sd = preprocess(_toy())
    path = tmp_path / "toy.arff"
    write_arff(sd, path)
    stream = ARFFStream(str(path))
    assert str(stream.get_schema()) == str(to_schema(sd))
    expected = sd.to_matrix()
    for t in range(sd.n):
        inst = stream.next_instance()
        np.testing.assert_allclose(inst.x, expected[t], rtol=1e-9)
        assert inst.y_index == sd.y[t]
    assert not stream.has_more_instances()


def test_noscale_only_imputes():
    """Variante ``noscale`` (E7d): sem z-score, os observados passam intactos e só os faltantes mudam."""
    M, mask = _matrix()
    out = OnlinePreprocessor(mask, scale=False).transform_stream(M)
    obs = ~np.isnan(M)
    np.testing.assert_array_equal(out[obs], M[obs])
    assert not np.isnan(out).any()
    ref = OnlineImputer(mask).update_transform
    imputed = np.array([ref(row) for row in M])
    has = ~np.isnan(imputed)
    np.testing.assert_array_equal(out[has], imputed[has])


def test_variant_parts_combine():
    from a_adc.datasets import VARIANTS, variant_parts

    assert variant_parts("anomalies_x@numeric+noscale") == {"numeric", "noscale"}
    assert variant_parts("wdt") == set()
    assert {"numeric", "noscale"} <= set(VARIANTS)
