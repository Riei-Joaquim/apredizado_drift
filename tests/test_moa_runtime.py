"""E7c: troca para o MOA 2021.07 (classpath em camadas). Roda em subprocessos: uma JVM por processo."""
import os
import subprocess
import sys

import pytest

from a_adc.datasets import ROOT

JAR = ROOT / "moa-release-2021.07.0" / "lib" / "moa.jar"
pytestmark = pytest.mark.skipif(not JAR.exists(), reason="MOA 2021.07 não baixado")

CODE = """
import a_adc, capymoa
from a_adc.moa_runtime import moa_version, class_origin
print(moa_version())
for c in ["moa.classifiers.meta.AdaptiveRandomForest", "moa.classifiers.meta.imbalanced.RebalanceStream",
          "moa.classifiers.core.driftdetection.HDDM_A_Test", "moa.streams.ArffFileStream", "weka.core.Utils"]:
    print("2021" if "moa-release-2021.07.0" in class_origin(c) else "OUTRO", c)
"""


def _run(env_jar):
    env = {**os.environ, "CAPYMOA_JVM_ARGS": "-Xmx512m"}
    env.pop("A_ADC_MOA_JAR", None)
    if env_jar:
        env["A_ADC_MOA_JAR"] = str(env_jar)
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.split("\n")


def test_moa_2021_supplies_all_learner_classes():
    lines = _run(JAR)
    assert lines[0] == "2021.07.0"
    assert all(line.startswith("2021") for line in lines[1:] if line)


def test_default_is_capymoa_moa():
    assert _run(None)[0].startswith("2024.07")


@pytest.mark.parametrize("env_jar", [None, JAR], ids=["capymoa", "2021.07"])
def test_sizeof_agent_measures_deep(env_jar):
    """Sem o agente o SizeOf devolve 0 e o limite -m das árvores não é aplicado."""
    env = {**os.environ, "CAPYMOA_JVM_ARGS": "-Xmx512m"}
    env.pop("A_ADC_MOA_JAR", None)
    if env_jar:
        env["A_ADC_MOA_JAR"] = str(env_jar)
    code = "import a_adc, capymoa; from a_adc.moa_runtime import sizeof_agent_active as f; print(f())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "True"
    assert "instrumentation" not in out.stderr
