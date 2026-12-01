"""Fase 3: fábrica dos learners com as strings CLI da Tabela 2 (e §5.1), usadas literalmente.

Instanciação (validada na Fase 0): o parâmetro ``CLI`` do ``MOAClassifier`` só aceita
opções, então a string completa é convertida com ``ClassOption.cliStringToObject`` e o
objeto resultante é envolvido no ``MOAClassifier``.

Seeds: o ``MOAClassifier`` só chama ``setRandomSeed`` no learner de fora. Nos wrappers da
Tabela 2 (RebalanceStream, FIHTE, TAC) os componentes aleatórios (ARF, Perceptron...) são
aninhados e ficariam sempre com o default do MOA (1). :func:`make_learner` propaga a seed
para todos os classificadores aninhados. Como a Tabela 2 não traz seed, o artigo rodou com
os defaults: ``seed=1`` reproduz exatamente essa configuração; as outras seeds medem a
variância.
"""
from __future__ import annotations

from dataclasses import dataclass

# Strings da Tabela 2 do artigo; "200,000" virou 200000.
TABLE2: dict[str, str] = {
    "RS_TAC_ARF_ADWIN": (
        "meta.imbalanced.RebalanceStream -l (meta.TemporallyAugmentedClassifier -l "
        "(meta.AdaptiveRandomForest -x (ADWINChangeDetector -a 0.001) -p (ADWINChangeDetector -a 0.01)))"
    ),
    "RS_ARF_HDDM_A": (
        "meta.imbalanced.RebalanceStream -l (meta.AdaptiveRandomForest -l "
        "(ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) -x HDDM_A_Test -p HDDM_A_Test)"
    ),
    "RS_HAT_ADWIN": "meta.imbalanced.RebalanceStream -l (trees.HoeffdingAdaptiveTree -e 100000 -z)",
    "RS_HAT_P": (
        "meta.imbalanced.RebalanceStream -l (trees.HoeffdingAdaptiveTreeClassifLeaves "
        "-a functions.Perceptron -e 100000 -z)"
    ),
    "FIHTE_ARF_HDDM_A": (
        "moa.learners.featureanalysis.FeatureImportanceHoeffdingTreeEnsemble -l "
        "(meta.AdaptiveRandomForest -l (ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) "
        "-x HDDM_A_Test -p HDDM_A_Test)"
    ),
    "DDM_NB_HDDM_A": "drift.DriftDetectionMethodClassifier -d HDDM_A_Test",
}
# Experimento preliminar da §5.1.
EXTRA: dict[str, str] = {"SAMkNN": "lazy.SAMkNN"}
LEARNERS: dict[str, str] = {**TABLE2, **EXTRA}

# Grupos usados nos experimentos (Fase 5).
E1_LEARNERS = list(TABLE2)  # aNomalies: os 6
E2_LEARNERS = ["RS_ARF_HDDM_A", "FIHTE_ARF_HDDM_A", "RS_TAC_ARF_ADWIN", "DDM_NB_HDDM_A"]  # WDT e HAI


def rs_arf_hddm_a(m: int = 60, s: int = 100, disable_drift: bool = False,
                  disable_background: bool = False) -> str:
    """CLI do RS_ARF_HDDM_A com os hiperparâmetros do tuning do E3.

    ``m``: mFeaturesPerTreeSize (``-m``, modo percentual, o default ``-o``); ``s``: nº de
    árvores (``-s``); ``disable_drift``: ``-u``; ``disable_background``: ``-q``
    (disableBackgroundLearner, que na prática desliga o uso do warning).
    Com os defaults, a string é equivalente à da Tabela 2.
    """
    flags = f" -m {m} -s {s}" + (" -u" if disable_drift else "") + (" -q" if disable_background else "")
    return (
        "meta.imbalanced.RebalanceStream -l (meta.AdaptiveRandomForest -l "
        f"(ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) -x HDDM_A_Test -p HDDM_A_Test{flags})"
    )


# ------------------------------------------------------------------ proposta (PLANO_PROPOSTA.md)
ARF_TREE = "ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z"
DETECTORS: dict[str, str] = {
    "hddm_a": "HDDM_A_Test",
    "adwin": "ADWINChangeDetector",
    "hddm_w": "HDDM_W_Test",
    "ph": "PageHinkleyDM",
    "eddm": "EDDM",
}
"""Detectores da proposta, com os parâmetros padrão do MOA (decisão D7)."""


def rs_arf(detector: str | None = "HDDM_A_Test", warning: str | None = None, rebalance: bool = True) -> str:
    """CLI do RS_ARF da Tabela 2 com outro detector de drift.

    ``detector``: CLI do detector de drift (``-x``); ``None`` desliga a detecção (``-u``, que
    também desliga o warning). ``warning``: CLI do detector de warning (``-p``); ``None`` usa o
    mesmo do drift, como a Tabela 2 faz com o HDDM_A (L3). ``rebalance=False`` tira o
    RebalanceStream (variante ``arf_only``, L2). ``rs_arf()`` é a string da Tabela 2.
    """
    def opt(cli: str) -> str:
        return cli if " " not in cli else f"({cli})"

    if detector is None:
        det = "-x HDDM_A_Test -p HDDM_A_Test -u"
    else:
        det = f"-x {opt(detector)} -p {opt(warning or detector)}"
    arf = f"meta.AdaptiveRandomForest -l ({ARF_TREE}) {det}"
    return f"meta.imbalanced.RebalanceStream -l ({arf})" if rebalance else arf


PROPOSAL_VARIANTS: dict[str, str] = {
    "orig": rs_arf(),
    "none": rs_arf(None),
    **{k: rs_arf(v) for k, v in DETECTORS.items() if k != "hddm_a"},
    "hddm_a_warn": rs_arf("HDDM_A_Test", warning="HDDM_A_Test -d 0.005"),
    "arf_only": rs_arf(rebalance=False),
}
"""As variantes do desenho experimental da proposta (tabela "Variantes" do plano)."""
BASELINES: dict[str, str] = {"NoChange": "functions.NoChange", "MajorityClass": "functions.MajorityClass"}


@dataclass(frozen=True)
class LearnerSpec:
    name: str
    cli: str
    seed: int


def resolve(name_or_cli: str) -> tuple[str, str]:
    """Nome da Tabela 2/§5.1 -> (nome, CLI); uma CLI arbitrária -> (CLI, CLI)."""
    if name_or_cli in LEARNERS:
        return name_or_cli, LEARNERS[name_or_cli]
    return name_or_cli, name_or_cli


def _nested_classifiers(obj):
    """Todos os classificadores aninhados em ClassOptions (recursivo, sem o próprio ``obj``)."""
    from jpype import JClass

    Classifier = JClass("moa.classifiers.Classifier")
    ClassOption = JClass("moa.options.ClassOption")
    found = []
    for opt in obj.getOptions().getOptionArray():
        if isinstance(opt, ClassOption):
            inner = opt.getPreMaterializedObject()
            if isinstance(inner, Classifier):
                found.append(inner)
                found.extend(_nested_classifiers(inner))
    return found


def build_moa_object(cli: str, seed: int):
    """Objeto Java do learner a partir da CLI completa, com a seed em todos os níveis."""
    from jpype import JClass

    ClassOption = JClass("moa.options.ClassOption")
    Classifier = JClass("moa.classifiers.Classifier")
    learner = ClassOption.cliStringToObject(cli, Classifier, None)
    for inner in _nested_classifiers(learner):
        inner.setRandomSeed(seed)
    return learner


def make_learner(name_or_cli: str, schema, seed: int = 1):
    """``MOAClassifier`` pronto para o loop prequencial.

    ``name_or_cli``: chave de :data:`LEARNERS` ou uma CLI completa (ex.: :func:`rs_arf_hddm_a`).
    ``seed=1`` equivale aos defaults do MOA, isto é, à configuração do artigo.
    """
    from capymoa.base import MOAClassifier

    name, cli = resolve(name_or_cli)
    clf = MOAClassifier(build_moa_object(cli, seed), schema=schema, random_seed=seed)
    clf.spec = LearnerSpec(name, cli, seed)
    return clf


def cli_of(clf) -> str:
    """CLI efetiva (com os defaults resolvidos pelo MOA), para registrar nos resultados."""
    from jpype import JClass

    learner = clf.moa_learner
    Classifier = JClass("moa.classifiers.Classifier")
    ClassOption = JClass("moa.options.ClassOption")
    name = str(ClassOption.stripPackagePrefix(learner.getClass().getName(), Classifier))
    return f"{name} {learner.getOptions().getAsCLIString()}".strip()
