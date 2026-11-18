"""Fase 5: expansão da grade de experimentos, execução de um job e coleta dos resultados.

Cada job é (dataset, learner, seed) e grava em ``results/runs/<dataset>/<rótulo>__s<seed>``:
``.npz`` (rótulos e previsões de todas as instâncias) e ``.json`` (metadados e métricas).
Jobs iguais em experimentos diferentes rodam uma vez só; um job com ``.json`` já gravado
é pulado, o que permite interromper e retomar.
"""
from __future__ import annotations

import fnmatch
import json
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from a_adc import datasets as ds
from a_adc import learners as L

RESULTS = ds.ROOT / "results"
RUNS = RESULTS / "runs"

# Custo relativo (segundos por instância, medido na Fase 4) para ordenar os jobs do mais longo
# para o mais curto e estimar a duração.
COST = {"RS_TAC_ARF_ADWIN": 1 / 800, "RS_ARF_HDDM_A": 1 / 1000, "FIHTE_ARF_HDDM_A": 1 / 1100,
        "RS_HAT_ADWIN": 1 / 13_000, "RS_HAT_P": 1 / 17_000, "DDM_NB_HDDM_A": 1 / 14_000, "SAMkNN": 1 / 500}


@dataclass
class Job:
    dataset: str
    label: str
    """Nome da Tabela 2 ou rótulo da variante do E3 (ex.: ``RS_ARF_HDDM_A_m10_s50``)."""
    cli: str
    seed: int
    experiments: list[str] = field(default_factory=list)
    cost: float = 0.0
    moa: str = ""
    """Versão alternativa do MOA (ex.: ``"2021.07"``, E7c); vazio = MOA do CapyMOA."""
    moa_jar: str = ""

    @property
    def key(self) -> tuple[str, str, int, str]:
        return (self.dataset, self.cli, self.seed, self.moa)

    @property
    def stem(self) -> Path:
        suffix = f"__moa{self.moa}" if self.moa else ""
        return RUNS / self.dataset / f"{self.label}__s{self.seed}{suffix}"

    @property
    def done(self) -> bool:
        """Concluído com o agente SizeOf ativo (runs anteriores a ele são refeitos; moa_runtime)."""
        path = self.stem.with_suffix(".json")
        return path.exists() and json.loads(path.read_text(encoding="utf-8")).get("sizeof_agent", False)


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _datasets(patterns: list[str]) -> list[str]:
    out = []
    for pat in patterns:
        pool = ds.VARIANT_STREAMS if "@" in pat else ds.ALL_STREAMS
        hits = [d for d in pool if fnmatch.fnmatchcase(d, pat)]
        if not hits:
            raise ValueError(f"padrão sem datasets: {pat}")
        out += [h for h in hits if h not in out]
    return out


def _learners(spec, groups: dict) -> list[tuple[str, str]]:
    names = groups[spec] if isinstance(spec, str) else spec
    return [(n, L.LEARNERS[n]) for n in names]


def _e3_learners(exp: dict) -> list[tuple[str, str]]:
    out = []
    for m in exp["grid"]["m"]:
        for s in exp["grid"]["s"]:
            label = "RS_ARF_HDDM_A" if (m, s) == (60, 100) else f"RS_ARF_HDDM_A_m{m}_s{s}"
            out.append((label, L.TABLE2["RS_ARF_HDDM_A"] if label == "RS_ARF_HDDM_A" else L.rs_arf_hddm_a(m, s)))
    for flags in exp.get("flags", []):
        label = "RS_ARF_HDDM_A_" + "".join(flags)
        out.append((label, L.rs_arf_hddm_a(disable_drift="u" in flags, disable_background="q" in flags)))
    return out


def expand(cfg: dict, only: list[str] | None = None) -> list[Job]:
    """Todos os jobs da configuração, sem repetição, do mais caro para o mais barato."""
    manifest = json.loads((ds.ROOT / "data" / "processed_manifest.json").read_text(encoding="utf-8"))
    groups = cfg.get("learner_groups", {})
    jobs: dict[tuple, Job] = {}
    for exp_id, exp in cfg["experiments"].items():
        if only and exp_id not in only:
            continue
        learners = _e3_learners(exp) if "grid" in exp else _learners(exp["learners"], groups)
        seeds = exp.get("seeds", cfg["seeds"])
        moa = str(exp.get("moa", ""))
        moa_jar = str(ds.ROOT / cfg["moa_jars"][moa]) if moa else ""
        for dataset in _datasets(exp["datasets"]):
            n = manifest[dataset]["instances"]
            for label, cli in learners:
                base = "RS_ARF_HDDM_A" if label.startswith("RS_ARF_HDDM_A") else label
                job_seeds = [1] if base in cfg.get("deterministic", []) else seeds
                scale = int(label.rsplit("_s", 1)[1]) / 100 if label.startswith("RS_ARF_HDDM_A_m") else 1.0
                for seed in job_seeds:
                    job = Job(dataset, label, cli, seed, cost=n * COST.get(base, 1 / 1000) * scale,
                              moa=moa, moa_jar=moa_jar)
                    job = jobs.setdefault(job.key, job)
                    if exp_id not in job.experiments:
                        job.experiments.append(exp_id)
    return sorted(jobs.values(), key=lambda j: -j.cost)


def run_job(job: Job) -> dict:
    """Executa um job e grava ``.npz`` + ``.json`` (escrita atômica). Roda num processo próprio."""
    if job.moa:  # antes de qualquer import do capymoa neste processo
        from a_adc.moa_runtime import use_moa_jar

        use_moa_jar(job.moa_jar)
    from a_adc.evaluate import prequential
    from a_adc.moa_runtime import moa_version, sizeof_agent_active

    job.stem.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        if not sizeof_agent_active():  # sem ele o limite -m das árvores não vale (moa_runtime)
            raise RuntimeError("agente SizeOf inativo: o limite de memória das árvores não seria aplicado")
        r = prequential(job.dataset, job.cli, seed=job.seed)
    except Exception:
        err = traceback.format_exc()
        (job.stem.parent / f"{job.stem.name}.failed.txt").write_text(err, encoding="utf-8")
        return {"job": asdict(job), "ok": False, "error": err.splitlines()[-1]}
    (job.stem.parent / f"{job.stem.name}.failed.txt").unlink(missing_ok=True)  # falha antiga
    for ext in (".json", ".npz"):  # run antigo, sem o agente SizeOf: guardado para comparação
        old = job.stem.with_suffix(ext)
        if old.exists():
            os.replace(old, job.stem.parent / f"{job.stem.name}.noagent{ext}")
    tmp = job.stem.parent / f"{job.stem.name}.tmp.npz"
    np.savez_compressed(tmp, y_true=r.y_true, y_pred=r.y_pred)
    os.replace(tmp, job.stem.with_suffix(".npz"))
    rec = r.to_record()
    rec.update({"label": job.label, "experiments": job.experiments, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_s": time.time() - t0, "moa_version": moa_version(), "sizeof_agent": True})
    tmpj = job.stem.parent / f"{job.stem.name}.tmp.json"
    tmpj.write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    os.replace(tmpj, job.stem.with_suffix(".json"))
    return {"job": asdict(job), "ok": True, "wall_s": r.wall_s, "kappa": rec["kappa"], "mcc": rec["mcc"]}


def collect(cfg: dict, window: int = 10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Junta os runs concluídos: uma linha por run e uma linha por janela de ``window``."""
    from a_adc import metrics as M

    rows, wins = [], []
    for job in expand(cfg):
        if not job.done:
            continue
        rec = json.loads(job.stem.with_suffix(".json").read_text(encoding="utf-8"))
        rec["experiments"] = ",".join(job.experiments)
        rec["moa"] = job.moa or "capymoa"
        rows.append(rec)
        arr = np.load(job.stem.with_suffix(".npz"))
        for w in M.windowed(arr["y_true"], arr["y_pred"], window):
            wins.append({"dataset": job.dataset, "label": job.label, "seed": job.seed, "moa": job.moa, **w})
    return pd.DataFrame(rows), pd.DataFrame(wins)
