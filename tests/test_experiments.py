"""Fase 5: expansão da grade de experimentos."""
from collections import Counter

import pytest

from a_adc import datasets as ds
from a_adc import experiments as X
from a_adc import learners as L

pytestmark = pytest.mark.skipif(not (ds.ROOT / "data" / "processed_manifest.json").exists(),
                                reason="manifesto ausente")
CFG = X.load_config(ds.ROOT / "configs" / "experiments.yaml")


def test_job_counts_per_experiment():
    jobs = X.expand(CFG)
    per = Counter(e for j in jobs for e in j.experiments)
    # E1: 15 artefatos × (4 learners aleatórios × 5 seeds + 2 determinísticos × 1)
    assert per["E1"] == 15 * (4 * 5 + 2)
    assert per["E1b"] == 15 * 6
    assert per["E2"] == 2 * (3 * 5 + 1)
    assert per["E3"] == 6 * 3 + 3
    assert per["E6"] == 2


def test_jobs_are_unique_and_shared_across_experiments():
    jobs = X.expand(CFG)
    assert len({j.key for j in jobs}) == len(jobs)
    hai_arf = [j for j in jobs if j.dataset == "hai" and j.label == "RS_ARF_HDDM_A" and j.seed == 1]
    shared = [j for j in hai_arf if not j.moa]
    assert len(shared) == 1 and set(shared[0].experiments) == {"E2", "E3"}
    assert shared[0].cli == L.TABLE2["RS_ARF_HDDM_A"]
    old = [j for j in hai_arf if j.moa == "2021.07"]  # E7c: mesmo job, outra versão do MOA
    assert len(old) == 1 and old[0].stem != shared[0].stem and old[0].moa_jar.endswith("moa.jar")


def test_deterministic_learners_run_with_seed_1_only():
    jobs = X.expand(CFG, only=["E1"])
    seeds = {j.seed for j in jobs if j.label in CFG["deterministic"]}
    assert seeds == {1}


def test_dataset_patterns_keep_base_and_variants_apart():
    assert all("@" not in d for d in X._datasets(["anomalies_*"]))
    assert len(X._datasets(["anomalies_*"])) == 15
    assert all(d.endswith("@nosetpoints") for d in X._datasets(["anomalies_*@nosetpoints"]))


def test_jobs_sorted_by_cost():
    costs = [j.cost for j in X.expand(CFG)]
    assert costs == sorted(costs, reverse=True)


PROP = X.load_config(ds.ROOT / "configs" / "proposta.yaml")


def test_proposal_grid_shares_jobs_and_carries_instrumentation():
    jobs = X.expand(PROP)
    assert len({j.key for j in jobs}) == len(jobs)
    per = Counter(e for j in jobs for e in j.experiments)
    assert per["F4_explore"] == 7 * 10 and per["F3_ref_wdt"] == 2 * 10
    wdt_orig = [j for j in jobs if j.dataset == "wdt" and j.label == "orig" and not j.opts.get("label_delay")
                and j.runs_dir == "results/proposta/runs"]
    assert len(wdt_orig) == 10 and all(set(j.experiments) == {"F3_ref_wdt", "F4_explore"} for j in wdt_orig)
    # passe de custo: pasta própria e sem instrumentação, não se confunde com os runs instrumentados
    cost = [j for j in jobs if "F5_cost" in j.experiments]
    assert len(cost) == 2 * 7 and all(j.opts == {} and j.experiments == ["F5_cost"] for j in cost)
    assert all(j.stem.parent.parent == ds.ROOT / "results" / "proposta" / "cost" for j in cost)
    j = wdt_orig[0]
    assert j.cli == L.TABLE2["RS_ARF_HDDM_A"]
    assert j.opts == {"drift_log_every": 10, "memory_every": 500}
    assert j.stem.parent == ds.ROOT / "results" / "proposta" / "runs" / "wdt"
    hai = next(j for j in jobs if j.dataset == "hai" and j.label == "orig")
    assert hai.opts["memory_every"] == 10_000
    assert {j.seed for j in jobs if j.label == "NoChange"} == {1}  # determinístico


def test_label_delay_is_a_grid_dimension():
    delayed = [j for j in X.expand(PROP, only=["E_delay"])]
    assert sorted({j.opts["label_delay"] for j in delayed}) == [60, 600]
    assert all(j.stem.name.endswith(f"__d{j.opts['label_delay']}") for j in delayed)
    assert len(delayed) == 2 * 3 * 2  # 2 datasets × 3 variantes (orig, none, eddm) × 2 atrasos


def test_replication_stems_unchanged():
    job = next(j for j in X.expand(CFG, only=["E2"]) if j.dataset == "wdt" and j.label == "RS_ARF_HDDM_A")
    assert job.stem == ds.ROOT / "results" / "runs" / "wdt" / f"RS_ARF_HDDM_A__s{job.seed}"
    assert job.opts == {}
