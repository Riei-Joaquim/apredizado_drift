"""Fase 2: gera data/processed a partir de data/raw.

Para cada stream (15 artefatos do aNomalies, WDT, HAI e as variantes do E1b/E7):
  data/processed/raw/<nome>.parquet  formato largo, em ordem, rotulado, *antes* dos filtros
                                     (EDA, KPSS do E0 e baseline em batch do E4);
  data/processed/<nome>.arff         depois da imputação e do z-score online (entrada do MOA).
O resumo, com SHA-256 dos ARFF, vai para data/processed_manifest.json (versionado).

Uso:  uv run python scripts/build_datasets.py [--only wdt hai anomalies_normal ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from a_adc import datasets as ds
from a_adc.preprocess import preprocess

MANIFEST = ds.ROOT / "data" / "processed_manifest.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(name: str) -> dict:
    t0 = time.perf_counter()
    sd = ds.load(name)
    raw = sd.X.assign(label=sd.y, source=sd.source, time=sd.time)
    (ds.PROCESSED / "raw").mkdir(parents=True, exist_ok=True)
    raw.to_parquet(ds.PROCESSED / "raw" / f"{name}.parquet", index=False)

    out = preprocess(sd, scale="noscale" not in ds.variant_parts(name))
    arff = ds.PROCESSED / f"{name}.arff"
    ds.write_arff(out, arff)
    missing_before = int(sd.X.isna().sum().sum())
    missing_after = int(out.X.isna().sum().sum())
    info = {
        "instances": sd.n,
        "attributes": sd.X.shape[1],
        "nominal_attributes": len(sd.nominal),
        "anomalies": int(sd.y.sum()),
        "prevalence_pct": round(100 * sd.prevalence, 4),
        "missing_before_imputation": missing_before,
        "missing_after_imputation": missing_after,
        "arff_sha256": sha256(arff),
    }
    print(f"{name:28s} n={sd.n:7d} attrs={sd.X.shape[1]:2d} (nom {len(sd.nominal):2d}) "
          f"anom={100 * sd.prevalence:6.2f}% missing {missing_before}->{missing_after} "
          f"[{time.perf_counter() - t0:5.1f}s]", flush=True)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    every = ds.ALL_STREAMS + ds.VARIANT_STREAMS
    ap.add_argument("--only", nargs="*", choices=every, help="gera só estes streams")
    ap.add_argument("--variants", action="store_true", help="gera só as variantes (E1b, E7)")
    ap.add_argument("--missing", action="store_true", help="só os que ainda não estão no manifesto")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    todo = args.only or (ds.VARIANT_STREAMS if args.variants else every)
    if args.missing:
        todo = [n for n in todo if n not in manifest]
    for name in todo:
        manifest[name] = build(name)
    ordered = {k: manifest[k] for k in every if k in manifest}
    MANIFEST.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nmanifesto: {MANIFEST.relative_to(ds.ROOT)}")
    return 0


if __name__ == "__main__":
    np.seterr(invalid="raise")
    sys.exit(main())
