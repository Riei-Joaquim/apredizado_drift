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
    label_delay: int = 0
    events: dict[str, np.ndarray] | None = None
    """Eventos por árvore (proposta, Q3): ``t``, ``tree``, ``kind`` (1 = drift, 0 = warning), ``ambiguous``."""
    memory: dict[str, np.ndarray] | None = None
    """Amostras de memória: ``t``, ``arf_bytes``, ``rs_batch`` (instâncias guardadas no RebalanceStream)."""
    memory_final: dict[str, float] = field(default_factory=dict)

    def arrays(self) -> dict[str, np.ndarray]:
        """Tudo o que vai para o ``.npz``."""
        out = {"y_true": self.y_true, "y_pred": self.y_pred}
        for prefix, d in (("ev_", self.events), ("mem_", self.memory)):
            out.update({prefix + k: v for k, v in (d or {}).items()})
        return out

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
        tk = M.temporal_kappas(self.y_true, self.y_pred, "weka")
        rec.update({"kappa_m": tk["kappa_m"], "kappa_t": tk["kappa_t"], "acc_majority": tk["acc_majority"],
                    "acc_nochange": tk["acc_nochange"], "label_delay": self.label_delay})
        if self.events is not None:
            kind = self.events["kind"]
            rec.update({"ev_drifts": int((kind == 1).sum()), "ev_warnings": int((kind == 0).sum()),
                        "ev_ambiguous": int(self.events["ambiguous"].sum())})
        if self.memory is not None and len(self.memory["t"]):
            b = self.memory["arf_bytes"]
            ok = b[b >= 0]  # -1: medir estourou o heap; o máximo vira um limite inferior
            rec.update({"mem_arf_bytes_max": int(ok.max()) if len(ok) else -1,
                        "mem_arf_bytes_last": int(b[-1]),
                        "mem_unmeasured": int((b < 0).sum()),
                        "mem_rs_batch_max": int(self.memory["rs_batch"].max())})
        rec.update({f"mem_{k}": v for k, v in self.memory_final.items()})
        return rec


def arff_path(dataset: str) -> Path:
    path = PROCESSED / f"{dataset}.arff"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe; rode scripts/build_datasets.py")
    return path


def prequential(dataset: str, learner: str, seed: int = 1, max_instances: int | None = None,
                progress: bool = False, path: Path | None = None,
                offline_path: Path | None = None, drift_log_every: int | None = None,
                memory_every: int | None = None, label_delay: int = 0) -> RunResult:
    """Avaliação prequencial de ``learner`` (nome da Tabela 2 ou CLI) em ``dataset``.

    Com ``offline_path``, cada instância também é gravada em ARFF ao chegar (E5).

    Proposta (PLANO_PROPOSTA.md, Fases 0 e 2):

    - ``drift_log_every=k``: registra os drifts e warnings de cada árvore do ARF, consultando a
      cada ``k`` instâncias (:class:`TreeEventLogger`; ``k = 10`` foi escolhido na Fase 0);
    - ``memory_every=n``: mede o ARF (``measureByteSize``) e o nº de instâncias guardadas pelo
      RebalanceStream a cada ``n`` instâncias; o RebalanceStream inteiro só no fim;
    - ``label_delay=d``: rótulo atrasado (extensão E-delay). Na instância t o modelo prevê
      x_t e treina com (x_{t−d}, y_{t−d}); as últimas d instâncias não chegam a treinar.
      Com d = 0 é o prequencial de sempre (test-then-train).
    """
    from collections import deque

    from capymoa.stream import ARFFStream

    stream = ARFFStream(str(path or arff_path(dataset)))
    clf = make_learner(learner, stream.get_schema(), seed=seed)
    writer = None
    if offline_path is not None:
        from a_adc.stream_to_offline import OfflineWriter

        writer = OfflineWriter(offline_path, stream.get_schema())
    logger = None
    if drift_log_every and find_arf(clf.moa_learner) is not None:
        logger = TreeEventLogger(clf.moa_learner, drift_log_every, label_delay)
    sampler = MemorySampler(clf.moa_learner) if memory_every else None
    pending: deque = deque()
    y_true, y_pred = [], []
    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=max_instances, desc=f"{dataset}/{clf.spec.name}/s{seed}", unit="inst",
                   mininterval=5, leave=False)
    w0, c0 = time.perf_counter(), time.process_time()
    t = 0
    while stream.has_more_instances() and (max_instances is None or t < max_instances):
        inst = stream.next_instance()
        if writer is not None:
            writer.write(inst)
        p = clf.predict_proba(inst)
        y_pred.append(-1 if p is None else int(np.argmax(p)))
        y_true.append(inst.y_index)
        pending.append(inst)
        if len(pending) > label_delay:
            clf.train(pending.popleft())
        if logger is not None:
            logger.poll(t)
        if sampler is not None and (t + 1) % memory_every == 0:
            sampler.sample(t)
        if bar is not None:
            bar.update()
        t += 1
    if logger is not None:
        logger.poll(t - 1, force=True)
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    if writer is not None:
        writer.close()
    if bar is not None:
        bar.close()
    return RunResult(dataset, clf.spec.name, cli_of(clf), seed, np.array(y_true, np.int8),
                     np.array(y_pred, np.int8), wall, cpu, detections(clf.moa_learner), label_delay,
                     logger.arrays() if logger else None, sampler.arrays() if sampler else None,
                     sampler.final() if sampler else {})


# ------------------------------------------------------------------ eventos e memória (proposta)
def find_arf(learner):
    """O ARF efetivo, desembrulhando o RebalanceStream (que fica no modelo base; L2); senão None."""
    obj = learner
    while str(obj.getClass().getSimpleName()) == "RebalanceStream":
        obj = _field(obj, "learner")
    return obj if str(obj.getClass().getSimpleName()) == "AdaptiveRandomForest" else None


class TreeEventLogger:
    """Drifts e warnings de cada árvore do ARF, lidos a cada ``every`` instâncias (Fase 0, item C).

    Cada árvore (``ARFBaseLearner``) guarda contadores e a instância do último evento
    (``lastDriftOn``/``lastWarningOn``, no ``instancesSeen`` do ARF, que começa em 1). Quando um
    contador muda entre duas consultas, o instante exato do evento é ``last*On − 1`` no índice de
    treino; somando o ``label_delay``, vira o índice do stream em que o alarme foi dado. Se a mesma
    árvore disparar mais de uma vez entre consultas, só o último instante é conhecido e o evento
    fica ``ambiguous`` (na Fase 0, com every = 10, nenhum foi).
    """

    def __init__(self, learner, every: int = 10, label_delay: int = 0):
        from jpype import JClass

        self.learner, self.every, self.delay = learner, every, label_delay
        base = JClass("moa.classifiers.meta.AdaptiveRandomForest$ARFBaseLearner").class_
        self.f_nd = base.getDeclaredField("numberOfDriftsDetected")
        self.f_nw = base.getDeclaredField("numberOfWarningsDetected")
        self.f_nd.setAccessible(True)
        self.f_nw.setAccessible(True)
        self.nd = self.nw = None
        self.rows: list[tuple[int, int, int, bool]] = []

    def poll(self, t: int, force: bool = False):
        if not force and (t + 1) % self.every:
            return
        arf = find_arf(self.learner)
        ens = _field(arf, "ensemble") if arf is not None else None
        if ens is None:
            return
        members = list(ens)
        if self.nd is None:
            self.nd, self.nw = [0] * len(members), [0] * len(members)
        for i, m in enumerate(members):
            nd, nw = self.f_nd.getInt(m), self.f_nw.getInt(m)
            if nd != self.nd[i]:
                self.rows.append((int(m.lastDriftOn) - 1 + self.delay, i, 1, nd - self.nd[i] > 1))
                self.nd[i] = nd
            if nw != self.nw[i]:
                self.rows.append((int(m.lastWarningOn) - 1 + self.delay, i, 0, nw - self.nw[i] > 1))
                self.nw[i] = nw

    def arrays(self) -> dict[str, np.ndarray]:
        rows = sorted(self.rows)
        return {"t": np.array([r[0] for r in rows], np.int64), "tree": np.array([r[1] for r in rows], np.int16),
                "kind": np.array([r[2] for r in rows], np.int8), "ambiguous": np.array([r[3] for r in rows], bool)}


class MemorySampler:
    """Tamanho do ARF e das listas do RebalanceStream ao longo do run (Fase 0, item D)."""

    def __init__(self, learner):
        from jpype import JClass

        self.learner = learner
        self.runtime = JClass("java.lang.Runtime").getRuntime()
        self.t, self.arf_bytes, self.rs_batch, self.heap_max = [], [], [], 0
        self.oom_at = None  # 1ª instância em que medir estourou o heap (HAI 23.05, Fase 5)

    def _heap(self) -> int:
        return int(self.runtime.totalMemory() - self.runtime.freeMemory())

    def sample(self, t: int):
        arf = find_arf(self.learner)
        target = arf if arf is not None else self.learner
        self.t.append(t)
        self.arf_bytes.append(self._measure(target, t))
        rs = self.learner if str(self.learner.getClass().getSimpleName()) == "RebalanceStream" else None
        self.rs_batch.append(int(_field(rs, "batch").size()) if rs is not None else 0)
        self.heap_max = max(self.heap_max, self._heap())

    def arrays(self) -> dict[str, np.ndarray]:
        return {"t": np.array(self.t, np.int64), "arf_bytes": np.array(self.arf_bytes, np.int64),
                "rs_batch": np.array(self.rs_batch, np.int64)}

    def _measure(self, obj, t: int) -> int:
        """Bytes do objeto, ou -1 se medir não couber no heap.

        O SizeOf percorre o grafo inteiro e precisa de heap extra: no HAI 23.05 os modelos grandes (none,
        ph, orig) estouram aqui e não no aprendizado. Depois da 1ª falha não mede mais (cada tentativa gasta
        o heap até estourar de novo), e as predições e os drifts do run são preservados.
        """
        if self.oom_at is not None:
            return -1
        try:
            return int(obj.measureByteSize())
        except Exception as e:  # java.lang.OutOfMemoryError chega como exceção do JPype
            if "OutOfMemoryError" not in repr(e):
                raise
            self.oom_at = t
            return -1

    def final(self) -> dict[str, float]:
        return {"learner_bytes_final": self._measure(self.learner, -1),
                "jvm_heap_max_mb": max(self.heap_max, self._heap()) / 2**20,
                "oom_at": -1 if self.oom_at is None else int(self.oom_at)}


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
