"""Fase 0, passo 3: teste de compatibilidade da Tabela 2 com o MOA embutido no CapyMOA.

Para cada string CLI da Tabela 2 (usada literalmente, sem adaptação):
  1. o MOA faz o parse da string; opção ou classe desconhecida gera erro;
  2. o learner é envolvido em capymoa.base.MOAClassifier;
  3. roda um prequencial curto (test-then-train) num stream sintético SEA;
  4. imprime a string resolvida pelo MOA (com todos os defaults), para comparar
     com a semântica do MOA 2021.07.

Uso:  uv run python scripts/check_moa_compat.py [--n 5000] [--help-options]
Precisa do JAVA_HOME apontando para um JDK >= 11.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

# Strings da Tabela 2 / §5.1 do artigo, como estão no PLANO_REPLICACAO.md (Fase 3).
TABLE2 = {
    "RS_TAC_ARF_ADWIN": "meta.imbalanced.RebalanceStream -l (meta.TemporallyAugmentedClassifier -l "
    "(meta.AdaptiveRandomForest -x (ADWINChangeDetector -a 0.001) -p (ADWINChangeDetector -a 0.01)))",
    "RS_ARF_HDDM_A": "meta.imbalanced.RebalanceStream -l (meta.AdaptiveRandomForest -l "
    "(ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) -x HDDM_A_Test -p HDDM_A_Test)",
    "RS_HAT_ADWIN": "meta.imbalanced.RebalanceStream -l (trees.HoeffdingAdaptiveTree -e 100000 -z)",
    "RS_HAT_P": "meta.imbalanced.RebalanceStream -l (trees.HoeffdingAdaptiveTreeClassifLeaves "
    "-a functions.Perceptron -e 100000 -z)",
    "FIHTE_ARF_HDDM_A": "moa.learners.featureanalysis.FeatureImportanceHoeffdingTreeEnsemble -l "
    "(meta.AdaptiveRandomForest -l (ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) -x HDDM_A_Test -p HDDM_A_Test)",
    "DDM_NB_HDDM_A": "drift.DriftDetectionMethodClassifier -d HDDM_A_Test",
    "SAMkNN (sec. 5.1)": "lazy.SAMkNN",
}

# Opções usadas no tuning do E3 (ARF: -m, -s, -u, -q), testadas numa variante.
E3_VARIANT = (
    "E3 variant (-m 30 -s 50 -u -q)",
    "meta.imbalanced.RebalanceStream -l (meta.AdaptiveRandomForest -l "
    "(ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) -x HDDM_A_Test -p HDDM_A_Test -m 30 -s 50 -u -q)",
)

# Classes cujas opções vale inspecionar contra a documentação do MOA 2021.07.
HELP_CLASSES = [
    "moa.classifiers.meta.imbalanced.RebalanceStream",
    "moa.classifiers.meta.TemporallyAugmentedClassifier",
    "moa.classifiers.meta.AdaptiveRandomForest",
    "moa.classifiers.trees.ARFHoeffdingTree",
    "moa.classifiers.trees.HoeffdingAdaptiveTree",
    "moa.classifiers.trees.HoeffdingAdaptiveTreeClassifLeaves",
    "moa.learners.featureanalysis.FeatureImportanceHoeffdingTreeEnsemble",
    "moa.classifiers.drift.DriftDetectionMethodClassifier",
    "moa.classifiers.core.driftdetection.HDDM_A_Test",
    "moa.classifiers.core.driftdetection.ADWINChangeDetector",
]


def moa_version() -> str:
    import zipfile
    from capymoa.env import capymoa_moa_jar

    with zipfile.ZipFile(capymoa_moa_jar()) as z:
        props = z.read("META-INF/maven/nz.ac.waikato.cms.moa/moa/pom.properties").decode()
    return next(l.split("=", 1)[1] for l in props.splitlines() if l.startswith("version="))


def build(cli: str, schema, seed: int):
    from jpype import JClass
    from capymoa.base import MOAClassifier

    ClassOption = JClass("moa.options.ClassOption")
    Classifier = JClass("moa.classifiers.Classifier")
    learner = ClassOption.cliStringToObject(cli, Classifier, None)
    clf = MOAClassifier(learner, schema=schema, CLI=None, random_seed=seed)
    resolved = str(ClassOption.stripPackagePrefix(learner.getClass().getName(), Classifier))
    opts = str(learner.getOptions().getAsCLIString())
    return clf, f"{resolved} {opts}".strip()


def prequential(clf, n: int, seed: int):
    from capymoa.stream.generator import SEA

    stream = SEA(instance_random_seed=seed)
    correct = unclassified = 0
    t0 = time.perf_counter()
    for i in range(n):
        inst = stream.next_instance()
        votes = clf.predict_proba(inst)
        if votes is None or len(votes) == 0 or not any(v > 0 for v in votes):
            unclassified += 1
        elif int(max(range(len(votes)), key=lambda k: votes[k])) == inst.y_index:
            correct += 1
        clf.train(inst)
    return correct / n, unclassified, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="instâncias no prequencial de fumaça")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--help-options", action="store_true", help="imprime as opções de cada classe")
    args = ap.parse_args()

    import capymoa
    from capymoa.stream.generator import SEA

    print(f"capymoa {capymoa.__version__} | MOA {moa_version()}\n")
    schema = SEA().get_schema()

    failures = 0
    for name, cli in [*TABLE2.items(), E3_VARIANT]:
        print(f"== {name}\n   in : {cli}")
        try:
            clf, resolved = build(cli, schema, args.seed)
            acc, unc, secs = prequential(clf, args.n, args.seed)
            print(f"   out: {resolved}")
            print(f"   OK  acc={acc:.4f} unclassified={unc} time={secs:.1f}s")
            if name.startswith("FIHTE"):
                # O FIHTE so serve ao artigo se produzir importancias (MDI) com o ARF interno.
                # No SEA, attrib3 e ruido: deve receber a menor importancia.
                fi = list(clf.moa_learner.getFeatureImportances(True))
                ok = all(v == v for v in fi) and fi[2] < min(fi[0], fi[1])
                print(f"   MDI importances={[round(v, 4) for v in fi]} -> {'OK' if ok else 'FAIL'}")
                failures += not ok
            print()
        except Exception as e:  # noqa: BLE001 - queremos relatar qualquer falha
            failures += 1
            print(f"   FAIL {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)
            print()

    if args.help_options:
        from jpype import JClass

        for c in HELP_CLASSES:
            print(f"\n######## {c}\n{JClass(c)().getOptions().getHelpString()}")

    print(f"{len(TABLE2) + 1 - failures}/{len(TABLE2) + 1} configuracoes OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
