"""E4: features de janela móvel e super learner (amostra pequena)."""
import numpy as np
import pandas as pd
import pytest

from a_adc.baseline_batch import make_model, overall, rolling_features
from a_adc.datasets import PROCESSED

PARQUET = PROCESSED / "raw" / "anomalies_wet_sensor.parquet"
pytestmark = pytest.mark.skipif(not PARQUET.exists(), reason="data/processed ausente")


def _sample():
    df = pd.read_parquet(PARQUET)
    return pd.concat([df.iloc[:1500], df[df["label"] == 1].iloc[:500]])  # normal + anomalia


def test_rolling_features_are_causal_and_per_source():
    df = _sample()
    X = rolling_features(df)
    assert X.shape == (len(df), 14 * 5)
    t = 1200
    np.testing.assert_array_equal(rolling_features(df.iloc[: t + 1]).iloc[-1].fillna(-9).to_numpy(),
                                  X.iloc[t].fillna(-9).to_numpy())
    first_anomaly = len(df) - 500  # a janela recomeça no arquivo de anomalia
    assert np.isnan(X.iloc[first_anomaly]["s4u_std"])


def test_super_learner_fits_and_predicts():
    df = _sample()
    model = make_model().fit(rolling_features(df), df["label"])
    assert set(np.unique(model.predict(rolling_features(df)))) <= {0, 1}


def test_overall_sums_confusion_matrices():
    rows = [{"tp": 9, "fp": 1, "fn": 1}, {"tp": 1, "fp": 0, "fn": 9}]
    assert overall(rows)["recall_a"] == pytest.approx(10 / 20)
