"""Escolha da versão do MOA (E7c): o MOA do CapyMOA (2024.07) ou o 2021.07 do artigo.

O CapyMOA 0.15 importa classes que não existem no MOA 2021.07 (ex.: o pacote
``moa.classifiers.predictioninterval``), então não basta trocar o JAR. Montamos um classpath
em camadas: primeiro o ``moa.jar`` 2021.07 (o manifesto dele puxa as dependências da mesma
pasta, inclusive o Weka 3.9.2), depois o JAR do CapyMOA só como reserva. A JVM usa a primeira
classe que encontra, então todas as classes que existem no 2021.07 (learners, detectores,
leitor de ARFF, parser de opções) vêm dele; do JAR novo vêm só as classes que o 2021.07 não
tem, usadas pelo CapyMOA na importação e não pelos learners da Tabela 2.

Precisa ser chamado **antes** de importar o ``capymoa`` (que inicia a JVM).

Agente SizeOf
-------------
O ``HoeffdingTree`` (base do ARF e do HAT) mede o próprio tamanho a cada ``-e`` de peso de
treino (``SizeOf``) e, se passar de ``-m`` (32 MB), desativa as folhas menos promissoras. Sem o
``-javaagent:sizeofag`` (que o ``moa.bat`` do MOA usa), o ``SizeOf`` devolve 0 e esse limite
nunca é aplicado; no Java 17, além do agente, é preciso abrir os pacotes do ``java.base`` à
reflexão, senão as coleções (ex.: ``AutoExpandVector``, que guarda os filhos dos nós) são
medidas rasas, e a árvore sai bem menor do que é. ``enable_sizeof_agent`` faz as duas coisas.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ENV = "A_ADC_MOA_JAR"
AGENT_JAR = Path(__file__).resolve().parents[2] / "lib" / "sizeofag-1.0.4.jar"
"""Mesmo arquivo de ``moa-release-2021.07.0/lib`` (com.github.fracpete:sizeofag:1.0.4)."""
AGENT_SHA256 = "081a430339e9345159d9ffeb87bf73691b93d25a1961c58d03d341e83488e7b3"
# Pacotes do java.base que o grafo de objetos dos modelos alcança; no Java 8 (o do artigo) não
# havia módulos, então abrir todos reproduz a medição de lá.
OPEN_PACKAGES = ["java.lang", "java.lang.ref", "java.util", "java.util.concurrent",
                 "java.util.concurrent.atomic", "java.util.concurrent.locks", "java.io", "java.math",
                 "java.text", "java.nio", "java.net"]
CAPYMOA_DEFAULT_JVM_ARGS = "-Xmx8g -Xss10M"


def enable_sizeof_agent() -> None:
    """Acrescenta o agente SizeOf e os ``--add-opens`` aos argumentos da JVM do CapyMOA.

    Também põe a pasta ``bin`` do JDK no PATH: a ``instrument.dll`` do agente depende de DLLs
    de lá, que o JPype (que carrega só a ``jvm.dll``) não encontra sozinho.
    """
    import jpype

    if "capymoa" in sys.modules or jpype.isJVMStarted():
        return  # tarde demais; sizeof_agent_active() acusa
    args = os.environ.get("CAPYMOA_JVM_ARGS", CAPYMOA_DEFAULT_JVM_ARGS)
    if "-javaagent:" not in args:
        if " " in str(AGENT_JAR):
            raise RuntimeError(f"o CapyMOA separa os argumentos por espaço: {AGENT_JAR}")
        opens = " ".join(f"--add-opens=java.base/{p}=ALL-UNNAMED" for p in OPEN_PACKAGES)
        os.environ["CAPYMOA_JVM_ARGS"] = f"{args} -javaagent:{AGENT_JAR} {opens}"
    java_bin = str(Path(jpype.getDefaultJVMPath()).parents[1])  # <jdk>/bin/server/jvm.dll
    if java_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = java_bin + os.pathsep + os.environ.get("PATH", "")


def sizeof_agent_active() -> bool:
    """True se o ``SizeOf`` mede de verdade (agente carregado e coleções acessíveis)."""
    import capymoa  # noqa: F401  (inicia a JVM, se ainda não iniciou)
    from jpype import JClass

    lst = JClass("java.util.ArrayList")()
    for i in range(100):
        lst.add(JClass("java.lang.Double")(float(i)))
    return int(JClass("moa.core.SizeOf").fullSizeOf(lst)) > 100 * 16


def capymoa_jar() -> Path:
    """JAR embutido no CapyMOA, localizado sem importar o pacote (o que iniciaria a JVM)."""
    spec = importlib.util.find_spec("capymoa")
    return Path(spec.submodule_search_locations[0]) / "jar" / "moa.jar"


def use_moa_jar(jar: str | Path) -> None:
    """Usa ``jar`` (ex.: moa-release-2021.07.0/lib/moa.jar) à frente do MOA do CapyMOA."""
    import jpype

    jar = Path(jar).resolve()
    if not jar.is_file():
        raise FileNotFoundError(jar)
    if "capymoa" in sys.modules or jpype.isJVMStarted():
        raise RuntimeError("use_moa_jar precisa ser chamado antes de importar o capymoa")
    jpype.addClassPath(str(jar))
    jpype.addClassPath(str(capymoa_jar()))
    os.environ["CAPYMOA_MOA_JAR"] = str(jar)


def configure_from_env() -> None:
    """Aplica ``A_ADC_MOA_JAR`` se a variável estiver definida (sem ela, nada muda)."""
    jar = os.environ.get(ENV)
    if jar and "capymoa" not in sys.modules:
        use_moa_jar(jar)


def class_origin(java_class: str) -> str:
    """De qual JAR a classe foi carregada (para conferir a versão em uso)."""
    from jpype import JClass

    return str(JClass(java_class).class_.getProtectionDomain().getCodeSource().getLocation())


def moa_version() -> str:
    """Versão do MOA que fornece os learners (lida do JAR de onde vem o ARF)."""
    import zipfile
    from urllib.parse import unquote, urlparse

    loc = class_origin("moa.classifiers.meta.AdaptiveRandomForest")
    path = unquote(urlparse(loc).path).lstrip("/") if loc.startswith("file:") else loc
    with zipfile.ZipFile(path) as z:
        props = z.read("META-INF/maven/nz.ac.waikato.cms.moa/moa/pom.properties").decode()
    return next(l.split("=", 1)[1] for l in props.splitlines() if l.startswith("version="))
