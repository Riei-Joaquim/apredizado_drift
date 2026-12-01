"""Proposta, Fase 0: verificações rápidas antes de instrumentar (PLANO_PROPOSTA.md).

  A. detectores: as variantes da proposta e os baselines instanciam e rodam; um SEA com drift
     abrupto conhecido (instância 10 000) mostra se cada detector dispara depois dele. Também
     imprime os parâmetros efetivos de cada detector.
  B. warning:    o ``hddm_a_warn`` no WDT (seed 1) produz warnings antes dos drifts? Só contagens
     e defasagens; o MCC não é olhado (é dado da Exploração).
  C. overhead:   protótipo do registro de eventos por árvore, consultado a cada k ∈ {1, 10, 100}
     instâncias no WDT: custo de CPU, previsões idênticas às da replicação e eventos
     reconstruídos iguais aos de k = 1.
  D. memória:    custo de ``measureByteSize()`` no ARF ao longo das primeiras 100 000 instâncias
     do HAI 20.07.

Uso: uv run python scripts/proposta_fase0.py [A B C D]   (sem argumentos: todas)
Saída: results/proposta/fase0.json
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter

import numpy as np

from a_adc import learners as L
from a_adc.datasets import ROOT

OUT = ROOT / "results" / "proposta"


# ---------------------------------------------------------------- protótipo do registro
def _field(obj, name):
    from a_adc.evaluate import _field as f

    return f(obj, name)


def find_arf(learner):
    """O ARF efetivo: desembrulha o RebalanceStream (que fica no modelo base; L2)."""
    obj = learner
    while str(obj.getClass().getSimpleName()) == "RebalanceStream":
        obj = _field(obj, "learner")
    return obj if str(obj.getClass().getSimpleName()) == "AdaptiveRandomForest" else None


class TreeEventLogger:
    """Eventos de drift e warning por árvore do ARF, lidos a cada ``every`` instâncias.

    Cada árvore (``ARFBaseLearner``) guarda contadores e a instância do último evento
    (``lastDriftOn``/``lastWarningOn``, em ``instancesSeen`` do ARF). Comparando os contadores
    entre duas consultas, o instante exato sai do ``last*On``. Se a mesma árvore disparar mais de
    uma vez entre consultas, só o último instante é conhecido: o evento fica marcado ``ambiguous``.
    """

    def __init__(self, learner, every: int = 1):
        from jpype import JClass

        self.learner, self.every = learner, every
        base = JClass("moa.classifiers.meta.AdaptiveRandomForest$ARFBaseLearner").class_
        self.f_nd = base.getDeclaredField("numberOfDriftsDetected")
        self.f_nw = base.getDeclaredField("numberOfWarningsDetected")
        self.f_nd.setAccessible(True)
        self.f_nw.setAccessible(True)
        self.nd = self.nw = None
        self.events: list[tuple[int, int, str, int, bool]] = []
        """(instância do stream, árvore, "drift"/"warning", ``last*On`` cru, ambíguo)."""
        self.offset = None  # stream_index − instancesSeen, medido com every = 1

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
                self._add(t, i, "drift", int(m.lastDriftOn), nd - self.nd[i])
                self.nd[i] = nd
            if nw != self.nw[i]:
                self._add(t, i, "warning", int(m.lastWarningOn), nw - self.nw[i])
                self.nw[i] = nw

    def _add(self, t, tree, kind, last_on, count):
        if self.every == 1 and self.offset is None:
            self.offset = t - last_on
        self.events.append((t, tree, kind, last_on, count > 1))

    def exact(self, offset: int) -> list[tuple[int, int, str]]:
        """Eventos com o instante exato no índice do stream (``last*On`` + offset)."""
        return sorted((last + offset, tree, kind) for _, tree, kind, last, _ in self.events)

    def totals(self) -> dict[str, int]:
        return {"drifts": sum(self.nd or []), "warnings": sum(self.nw or [])}


# ---------------------------------------------------------------- utilidades
def _run_stream(stream, clf, n=None, logger=None):
    y_true, y_pred = [], []
    c0 = time.process_time()
    t = 0
    while stream.has_more_instances() and (n is None or t < n):
        inst = stream.next_instance()
        p = clf.predict_proba(inst)
        y_pred.append(-1 if p is None else int(np.argmax(p)))
        y_true.append(inst.y_index)
        clf.train(inst)
        if logger is not None:
            logger.poll(t)
        t += 1
    if logger is not None:
        logger.poll(t - 1, force=True)
    return np.array(y_true), np.array(y_pred), time.process_time() - c0


def _detector_options(cli: str) -> dict[str, str]:
    """Parâmetros efetivos (com os padrões) do detector de uma CLI."""
    from jpype import JClass

    obj = JClass("moa.options.ClassOption").cliStringToObject(
        cli, JClass("moa.classifiers.core.driftdetection.ChangeDetector"), None)
    return {str(o.getName()): str(o.getValueAsCLIString()) for o in obj.getOptions().getOptionArray()}


# ---------------------------------------------------------------- A
def check_detectors(n=20_000, drift_at=10_000):
    from capymoa.stream.drift import AbruptDrift, DriftStream
    from capymoa.stream.generator import SEA

    out = {"detector_defaults": {k: _detector_options(v) for k, v in L.DETECTORS.items()},
           "hddm_a_warn_warning": _detector_options("HDDM_A_Test -d 0.005"), "variants": {}}
    for k, v in out["detector_defaults"].items():
        print(f"  {k:7s} {v}")
    for name, cli in {**L.PROPOSAL_VARIANTS, **L.BASELINES}.items():
        stream = DriftStream(stream=[SEA(function=1), AbruptDrift(position=drift_at), SEA(function=4)])
        clf = L.make_learner(cli, stream.get_schema(), seed=1)
        log = TreeEventLogger(clf.moa_learner, every=1) if find_arf(clf.moa_learner) is not None else None
        y, p, cpu = _run_stream(stream, clf, n, log)
        rec = {"cli": L.cli_of(clf), "acc_before": float((p[:drift_at] == y[:drift_at]).mean()),
               "acc_after": float((p[drift_at:] == y[drift_at:]).mean()), "cpu_s": cpu}
        if log is not None:
            drifts = [t for t, _, kind, _, _ in log.events if kind == "drift"]
            after = [t for t in drifts if t >= drift_at]
            rec.update(log.totals())
            rec.update({"drifts_before": len(drifts) - len(after), "drifts_after": len(after),
                        "first_drift_after": (min(after) - drift_at) if after else None,
                        "trees_with_drift_after": len({tr for t, tr, kind, _, _ in log.events
                                                        if kind == "drift" and t >= drift_at}),
                        "offset": log.offset})
        out["variants"][name] = rec
        print(f"  {name:13s} acc antes={rec['acc_before']:.3f} depois={rec['acc_after']:.3f} "
              + (f"drifts antes/depois={rec['drifts_before']}/{rec['drifts_after']} "
                 f"(árvores {rec['trees_with_drift_after']}) 1º após o drift=+{rec['first_drift_after']} "
                 f"warnings={rec['warnings']} offset={rec['offset']}" if log else "(sem detector interno)")
              + f" [{cpu:.1f}s]", flush=True)
    return out


# ---------------------------------------------------------------- B
def check_warning(dataset="wdt"):
    from a_adc.evaluate import arff_path
    from capymoa.stream import ARFFStream

    out = {}
    for name in ("orig", "hddm_a_warn"):
        stream = ARFFStream(str(arff_path(dataset)))
        clf = L.make_learner(L.PROPOSAL_VARIANTS[name], stream.get_schema(), seed=1)
        log = TreeEventLogger(clf.moa_learner, every=1)
        _run_stream(stream, clf, logger=log)
        # Na mesma instância o ARF testa o warning antes do drift: ordenar warning < drift.
        ev = sorted(((t, tr, kind) for t, tr, kind, _, _ in log.events), key=lambda e: (e[0], e[1], e[2] == "drift"))
        lags, preceded, last_w, last_d = [], 0, {}, {}
        for t, tr, kind in ev:
            if kind == "warning":
                last_w[tr] = t
            else:
                w = last_w.get(tr)
                if w is not None and w >= last_d.get(tr, -1):
                    preceded += 1
                    lags.append(t - w)
                last_d[tr] = t
        n_d = sum(1 for e in ev if e[2] == "drift")
        rec = {**log.totals(), "drifts_preceded_by_warning": preceded,
               "lag_warning_to_drift": {"zero": sum(1 for x in lags if x == 0), "positive": sum(1 for x in lags if x > 0),
                                         "median_positive": float(np.median([x for x in lags if x > 0])) if any(lags) else None}}
        out[name] = rec
        print(f"  {name:12s} warnings={rec['warnings']} drifts={rec['drifts']} drifts com warning antes={preceded}/{n_d} "
              f"defasagem 0={rec['lag_warning_to_drift']['zero']} >0={rec['lag_warning_to_drift']['positive']} "
              f"(mediana {rec['lag_warning_to_drift']['median_positive']})", flush=True)
    return out


# ---------------------------------------------------------------- C
def check_overhead(dataset="wdt"):
    from a_adc.evaluate import arff_path
    from capymoa.stream import ARFFStream

    ref = np.load(ROOT / "results" / "runs" / dataset / "RS_ARF_HDDM_A__s1.npz")
    out, logs = {"runs": []}, {}
    for every in (None, None, 1, 10, 100, None):  # o 1º sem registro aquece o JIT e é descartado
        stream = ARFFStream(str(arff_path(dataset)))
        clf = L.make_learner(L.PROPOSAL_VARIANTS["orig"], stream.get_schema(), seed=1)
        log = TreeEventLogger(clf.moa_learner, every) if every else None
        y, p, cpu = _run_stream(stream, clf, logger=log)
        same = bool(np.array_equal(p, ref["y_pred"]) and np.array_equal(y, ref["y_true"]))
        out["runs"].append({"every": every, "cpu_s": cpu, "identical_to_replication": same})
        if log:
            logs[every] = log
        print(f"  k={every or '—':>4} cpu={cpu:6.1f}s idêntico à replicação={same}"
              + (f" eventos={len(log.events)} ambíguos={sum(e[4] for e in log.events)}" if log else ""), flush=True)
    base = np.mean([r["cpu_s"] for r in out["runs"][1:] if r["every"] is None])
    for r in out["runs"]:
        r["overhead_pct"] = 100 * (r["cpu_s"] / base - 1)
    off = logs[1].offset
    exact1 = logs[1].exact(off)
    seq1 = sorted((t, tr, kind) for t, tr, kind, _, _ in logs[1].events)
    out["offset"] = off
    out["k1_last_on_matches_poll"] = exact1 == seq1
    for k in (10, 100):
        out[f"k{k}_matches_k1"] = logs[k].exact(off) == exact1
        out[f"k{k}_ambiguous"] = int(sum(e[4] for e in logs[k].events))
    print(f"  offset={off} | k=1: last*On bate com a consulta={out['k1_last_on_matches_poll']} | "
          f"k=10 igual a k=1: {out['k10_matches_k1']} (ambíguos {out['k10_ambiguous']}) | "
          f"k=100 igual a k=1: {out['k100_matches_k1']} (ambíguos {out['k100_ambiguous']})")
    print("  overhead: " + ", ".join(f"k={r['every']}: {r['overhead_pct']:+.1f}%" for r in out["runs"][2:] if r["every"]))
    return out


# ---------------------------------------------------------------- D
def check_memory(dataset="wdt", checkpoints=(1_000, 3_000, 6_000, 9_206)):
    """No HAI as primeiras ~300 000 instâncias são do train1 (só a classe normal) e as árvores
    não crescem; o WDT tem ataques do começo ao fim, então mede árvores de verdade."""
    from a_adc.evaluate import arff_path
    from capymoa.stream import ARFFStream
    from jpype import JClass

    stream = ARFFStream(str(arff_path(dataset)))
    clf = L.make_learner(L.PROPOSAL_VARIANTS["orig"], stream.get_schema(), seed=1)
    rt = JClass("java.lang.Runtime").getRuntime()
    out, t = [], 0
    c0 = time.process_time()
    for cp in checkpoints:
        while t < cp:
            inst = stream.next_instance()
            clf.predict_proba(inst)
            clf.train(inst)
            t += 1
        train_cpu = time.process_time() - c0
        arf = find_arf(clf.moa_learner)
        m0 = time.perf_counter()
        size_arf = int(arf.measureByteSize())
        dt_arf = time.perf_counter() - m0
        m0 = time.perf_counter()
        size_all = int(clf.moa_learner.measureByteSize())
        dt_all = time.perf_counter() - m0
        heap = (rt.totalMemory() - rt.freeMemory()) / 2**20
        rs = clf.moa_learner
        buf = {b: int(_field(rs, b).size()) for b in ("batch", "batchMinority", "batchMajority")}
        rec = {"instances": cp, "train_cpu_s": train_cpu, "arf_bytes": size_arf, "arf_measure_s": dt_arf,
               "learner_bytes": size_all, "learner_measure_s": dt_all, "jvm_heap_used_mb": heap,
               "rs_buffers": buf}
        out.append(rec)
        print(f"  {cp:>7} inst: ARF {size_arf / 2**20:7.1f} MB em {dt_arf:5.2f}s | RebalanceStream inteiro "
              f"{size_all / 2**20:7.1f} MB em {dt_all:5.2f}s | listas do RS {buf} | heap {heap:6.0f} MB | "
              f"treino {train_cpu:6.0f}s CPU", flush=True)
    return out


def main() -> int:
    steps = sys.argv[1:] or ["A", "B", "C", "D"]
    import a_adc  # noqa: F401  (agente SizeOf antes da JVM)
    import capymoa  # noqa: F401
    from a_adc.moa_runtime import moa_version, sizeof_agent_active

    print(f"MOA {moa_version()} | agente SizeOf ativo: {sizeof_agent_active()}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fase0.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for step, fn, title in (("A", check_detectors, "A. detectores no SEA com drift abrupto em 10 000"),
                            ("B", check_warning, "B. warning antes do drift (WDT, seed 1)"),
                            ("C", check_overhead, "C. custo do registro de eventos (WDT, orig, seed 1)"),
                            ("D", check_memory, "D. custo do measureByteSize (HAI 20.07, orig, seed 1)")):
        if step in steps:
            print(f"\n== {title}")
            res[step] = fn()
            path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"\n-> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
