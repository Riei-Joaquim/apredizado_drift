"""Fase 4: avaliação prequencial (test-then-train) sobre os ARFF de data/processed.

Para cada instância: ``predict_proba`` → registra a previsão (−1 = não classificado:
votos vazios, não finitos ou todos zero) → ``train``. Guarda as previsões de todas as
instâncias (int8), o que permite recalcular qualquer métrica, janela ou convenção depois.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from a_adc import metrics as M
from a_adc.datasets import PROCESSED
from a_adc.learners import cli_of, make_learner

WINDOW = 10_000


@dataclass
class RunResult:
    dataset: str
    learner: str
    cli: str
    seed: int
    y_true: np.ndarray
    y_pred: np.ndarray
    """Classe prevista por instância; −1 = não classificado."""
    wall_s: float
    cpu_s: float
    detections: dict[str, float] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.y_true)

    def confusion(self) -> tuple[np.ndarray, np.ndarray]:
        return M.confusion(self.y_true, self.y_pred)

    def metrics(self, convention: str = "weka") -> dict[str, float]:
        cm, unc = self.confusion()
        return M.summarize(cm, unc, convention)

    def windows(self, size: int = WINDOW) -> pd.DataFrame:
        return pd.DataFrame(M.windowed(self.y_true, self.y_pred, size))

    def to_record(self) -> dict:
        """Uma linha para a tabela de resultados (Fase 5)."""
        cm, unc = self.confusion()
        rec = {"dataset": self.dataset, "learner": self.learner, "seed": self.seed, "cli": self.cli,
               "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
               "unc_0": int(unc[0]), "unc_1": int(unc[1]),
               "wall_s": self.wall_s, "cpu_s": self.cpu_s,
               "throughput_ips": self.n / self.wall_s if self.wall_s else float("nan")}
        rec.update(self.metrics("weka"))
        rec["kappa_moa"] = self.metrics("moa")["kappa"]
        rec.update({f"det_{k}": v for k, v in self.detections.items()})
        return rec


def arff_path(dataset: str) -> Path:
    path = PROCESSED / f"{dataset}.arff"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe; rode scripts/build_datasets.py")
    return path


def prequential(dataset: str, learner: str, seed: int = 1, max_instances: int | None = None,
                progress: bool = False, path: Path | None = None,
                offline_path: Path | None = None) -> RunResult:
    """Avaliação prequencial de ``learner`` (nome da Tabela 2 ou CLI) em ``dataset``.

    Com ``offline_path``, cada instância também é gravada em ARFF ao chegar (E5).
    """
    from capymoa.stream import ARFFStream

    stream = ARFFStream(str(path or arff_path(dataset)))
    clf = make_learner(learner, stream.get_schema(), seed=seed)
    writer = None
    if offline_path is not None:
        from a_adc.stream_to_offline import OfflineWriter

        writer = OfflineWriter(offline_path, stream.get_schema())
    y_true, y_pred = [], []
    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=max_instances, desc=f"{dataset}/{clf.spec.name}/s{seed}", unit="inst",
                   mininterval=5, leave=False)
    w0, c0 = time.perf_counter(), time.process_time()
    while stream.has_more_instances() and (max_instances is None or len(y_true) < max_instances):
        inst = stream.next_instance()
        if writer is not None:
            writer.write(inst)
        p = clf.predict_proba(inst)
        y_pred.append(-1 if p is None else int(np.argmax(p)))
        y_true.append(inst.y_index)
        clf.train(inst)
        if bar is not None:
            bar.update()
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    if writer is not None:
        writer.close()
    if bar is not None:
        bar.close()
    return RunResult(dataset, clf.spec.name, cli_of(clf), seed, np.array(y_true, np.int8),
                     np.array(y_pred, np.int8), wall, cpu, detections(clf.moa_learner))


# ------------------------------------------------------------------ contagem de detecções
def _field(obj, name: str):
    """Lê um campo Java (inclusive protected) por reflexão, subindo a hierarquia."""
    c = obj.getClass()
    while c is not None:
        try:
            f = c.getDeclaredField(name)
        except Exception:  # NoSuchFieldException
            c = c.getSuperclass()
            continue
        f.setAccessible(True)
        return f.get(obj)
    raise AttributeError(name)


def detections(learner) -> dict[str, float]:
    """Warnings, drifts e afins do modelo efetivo, seguindo os wrappers da Tabela 2.

    RebalanceStream → ``learner`` (o modelo que vota; ``rs_model_in_use`` diz qual dos 4 é);
    TAC → ``baseLearner``; FIHTE → ``ensemble``; ARF: soma por árvore; HAT: árvores
    alternativas; DDM: ``changeDetected``/``warningDetected``. ``training_instances`` é o peso
    de treino visto pelo modelo mais interno (o DDM_NB recomeça a cada drift).
    """
    out: dict[str, float] = {}
    obj = learner
    while obj is not None:
        name = str(obj.getClass().getSimpleName())
        if name == "RebalanceStream":
            out["rs_model_in_use"] = float(_field(obj, "modelInUse"))
            obj = _field(obj, "learner")
        elif name == "TemporallyAugmentedClassifier":
            obj = _field(obj, "baseLearner")
        elif name == "FeatureImportanceHoeffdingTreeEnsemble":
            obj = _field(obj, "ensemble")
        elif name == "DriftDetectionMethodClassifier":
            out["drifts"] = float(_field(obj, "changeDetected"))
            out["warnings"] = float(_field(obj, "warningDetected"))
            obj = _field(obj, "classifier")
        elif name == "AdaptiveRandomForest":
            ens = _field(obj, "ensemble")
            members = list(ens) if ens is not None else []
            out["drifts"] = float(sum(int(_field(m, "numberOfDriftsDetected")) for m in members))
            out["warnings"] = float(sum(int(_field(m, "numberOfWarningsDetected")) for m in members))
            out["training_instances"] = float(_field(obj, "trainingWeightSeenByModel"))
            break
        elif name in ("HoeffdingAdaptiveTree", "HoeffdingAdaptiveTreeClassifLeaves"):
            out["alternate_trees"] = float(_field(obj, "alternateTrees"))
            out["pruned_alternate_trees"] = float(_field(obj, "prunedAlternateTrees"))
            out["switched_alternate_trees"] = float(_field(obj, "switchedAlternateTrees"))
            out["training_instances"] = float(_field(obj, "trainingWeightSeenByModel"))
            break
        else:
            try:
                out["training_instances"] = float(_field(obj, "trainingWeightSeenByModel"))
            except AttributeError:
                pass
            break
    return out
