"""Fase 5: executa a grade prequencial de configs/experiments.yaml em paralelo.

Cada job roda num processo novo (uma JVM por job, até ``workers`` ao mesmo tempo). Jobs já
concluídos são pulados, então dá para interromper (Ctrl+C) e rodar de novo para retomar.

Uso:
  uv run python scripts/run_experiments.py --config configs/experiments.yaml [--only E2 E3] [--dry-run]
  uv run python scripts/run_experiments.py --config configs/experiments.yaml collect
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from a_adc import experiments as X


def _fmt(sec: float) -> str:
    h, m = divmod(int(sec) // 60, 60)
    return f"{h}h{m:02d}"


def run(cfg: dict, only: list[str] | None, workers: int, dry: bool) -> int:
    jobs = X.expand(cfg, only)
    todo = [j for j in jobs if not j.done]
    total_cost = sum(j.cost for j in todo)
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} já concluídos, {len(todo)} a rodar; "
          f"custo estimado {_fmt(total_cost)} de CPU, ~{_fmt(total_cost / max(workers, 1))} com {workers} workers")
    per_exp = Counter(e for j in todo for e in j.experiments)
    print("   por experimento:", dict(per_exp))
    if dry or not todo:
        for j in todo[:15]:
            print(f"   {j.dataset:34s} {j.label:24s} s{j.seed}  ~{_fmt(j.cost)}  {j.experiments}")
        return 0

    os.environ["CAPYMOA_JVM_ARGS"] = cfg.get("jvm_args", "-Xmx2500m -Xss10M")
    ctx = mp.get_context("spawn")
    t0, done_cost, failed = time.time(), 0.0, 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        futures = {pool.submit(X.run_job, j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                res = fut.result()
            except Exception as e:  # processo morreu (ex.: falta de memória na JVM)
                res = {"ok": False, "error": repr(e)}
            done_cost += job.cost
            elapsed = time.time() - t0
            eta = elapsed / done_cost * (total_cost - done_cost) if done_cost else 0
            if res["ok"]:
                status = f"κ={res['kappa']:.4f} mcc={res['mcc']:.4f} [{_fmt(res['wall_s'])}]"
            else:
                failed += 1
                status = f"FALHOU: {res['error']}"
            print(f"[{i}/{len(todo)} {time.strftime('%H:%M')} ETA {_fmt(eta)}] {job.dataset} {job.label} "
                  f"s{job.seed}: {status}", flush=True)
    print(f"\nfim: {len(todo) - failed} ok, {failed} falhas, {_fmt(time.time() - t0)}")
    return 1 if failed else 0


def collect(cfg: dict) -> int:
    runs, wins = X.collect(cfg)
    X.RESULTS.mkdir(exist_ok=True)
    runs.to_parquet(X.RESULTS / "runs.parquet", index=False)
    wins.to_parquet(X.RESULTS / "windows.parquet", index=False)
    print(f"{len(runs)} runs -> results/runs.parquet; {len(wins)} janelas -> results/windows.parquet")
    return 0


def main() -> int:
    # Com a saída redirecionada para arquivo, o Windows usa cp1252 e o "κ" do progresso derruba o runner.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", default="run", choices=["run", "collect"])
    ap.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    ap.add_argument("--only", nargs="*", help="só estes experimentos (ex.: E1 E2)")
    ap.add_argument("--workers", type=int, help="sobrescreve 'workers' do config")
    ap.add_argument("--dry-run", action="store_true", help="só lista os jobs e a estimativa")
    ap.add_argument("--jvm-args", help="sobrescreve 'jvm_args' do config (ex.: heap maior no HAI 23.05)")
    args = ap.parse_args()
    cfg = X.load_config(args.config)
    if args.jvm_args:
        cfg["jvm_args"] = args.jvm_args
    if args.command == "collect":
        return collect(cfg)
    return run(cfg, args.only, args.workers or cfg.get("workers", 4), args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
