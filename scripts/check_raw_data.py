"""Fase 1: confere os datasets brutos (data/raw) contra a Tabela 3 do artigo.

Como montar cada stream foi deduzido nesta verificação (o artigo não descreve):
- aNomalies: 15 arquivos oficiais (index.html do dataset). Uma instância = um
  timestamp único (os 10 registradores são lidos em instantes diferentes).
  Cada "artefato" = normal.csv seguido do arquivo de anomalia, o que reproduz
  o intervalo 134 225-189 048 e a prevalência 0,5 %-28 % da Tabela 3.
  O normal_short.csv não faz parte dos 15 e é ignorado.
- WDT: phy_norm + phy_att_1..3 = 9 206 linhas e 15,85 % de anomalias. O phy_att_4
  (2022, UTF-8 e vírgula) é de uma versão posterior do dataset e fica de fora.
- HAI 20.07: train1, test1, train2 e test2 em ordem temporal = 995 400 linhas
  (o artigo diz 999 000) e 1,84 % de ataques (o artigo diz 1,83 %).
- HAI 23.05 (proposta): os 6 arquivos em ordem temporal = 1 180 800 linhas, 86 atributos e 52
  ataques. Os rótulos dos testes são alinhados por posição (timestamps do label-test2 truncados
  ao minuto) e conferidos contra os inícios e fins dos summary_label*.txt.

Uso:  uv run python scripts/check_raw_data.py [--write-checksums]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CHECKSUMS = ROOT / "data" / "raw_checksums.sha256"

ANOMALIES_FILES = [  # os 15 do index.html oficial
    "normal", "plastic_bag", "blocked_1", "blocked_2", "poly_2", "poly_7", "wet_sensor",
    "second_blocked", "high_blocked", "DoS_attack", "spoofing", "bad_conection",
    "hits_1", "hits_2", "hits_3",
]
WDT_FILES = ["phy_norm", "phy_att_1", "phy_att_2", "phy_att_3"]
HAI_FILES = ["train1", "test1", "train2", "test2"]  # ordem temporal

failures: list[str] = []
used_files: list[Path] = []


def check(cond: bool, msg: str) -> None:
    print(f"   [{'OK' if cond else 'FAIL'}] {msg}")
    if not cond:
        failures.append(msg)


def read_wdt(path: Path) -> pd.DataFrame:
    with open(path, "rb") as fh:
        utf16 = fh.read(2) == b"\xff\xfe"
    df = pd.read_csv(path, sep="\t" if utf16 else ",", encoding="utf-16" if utf16 else "utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns={"Lable_n": "Label_n"})  # erro de digitação no phy_att_2


def anomalies() -> None:
    print("== aNomalies (Tabela 3: 15 artefatos, 134 225-189 048 instâncias, 0,5 %-28 % de anomalias)")
    logs = next(RAW.glob("anomalies/*/dataset/logs"))
    ts = {}
    for name in ANOMALIES_FILES:
        p = logs / f"{name}.csv"
        used_files.append(p)
        ts[name] = pd.read_csv(p, usecols=[0]).iloc[:, 0].str.strip().nunique()
    n0 = ts["normal"]
    sizes = {k: n0 + v for k, v in ts.items() if k != "normal"}
    prev = {k: 100 * ts[k] / sizes[k] for k in sizes}
    print(f"   normal = {n0} instâncias; normal + anomalia: {min(sizes.values())}-{max(sizes.values())}; "
          f"prevalência {min(prev.values()):.2f}%-{max(prev.values()):.2f}%")
    check(abs(n0 - 134_225) <= 1, f"menor artefato (normal) = {n0} ~ 134 225 (diferença de 1)")
    check(max(sizes.values()) == 189_048, f"maior artefato (normal + spoofing) = {max(sizes.values())} = 189 048")
    check(round(min(prev.values()), 1) == 0.5, f"menor prevalência = {min(prev.values()):.2f}% ~ 0,5 %")
    check(28 <= max(p for k, p in prev.items() if k != "spoofing") < 29,
          f"maior prevalência (plastic_bag) = {prev['plastic_bag']:.2f}% ~ 28 %")


def wdt() -> None:
    print("== WDT (Tabela 3: 9 206 instâncias, 40 atributos, 15,85 % de anomalias)")
    frames = []
    for name in WDT_FILES:
        p = RAW / "wdt" / "Physical dataset" / f"{name}.csv"
        used_files.append(p)
        frames.append(read_wdt(p))
    df = pd.concat(frames, ignore_index=True)
    feats = [c for c in df.columns if c not in ("Time", "Label", "Label_n")]
    prev = 100 * df["Label_n"].astype(int).mean()
    check(len(df) == 9206, f"linhas = {len(df)}")
    check(len(feats) == 40, f"atributos = {len(feats)}")
    check(round(prev, 2) == 15.85, f"anomalias = {prev:.2f}%")


def hai() -> None:
    print("== HAI 20.07 (Tabela 3: 999 000 instâncias, 59 atributos, 1,83 % de ataques)")
    frames = []
    for name in HAI_FILES:
        p = RAW / "hai" / "hai-20.07" / f"{name}.csv"
        used_files.append(p)
        frames.append(pd.read_csv(p, sep=";"))
    df = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(df["time"])
    feats = [c for c in df.columns if c != "time" and not c.startswith("attack")]
    prev = 100 * df["attack"].mean()
    check(t.is_monotonic_increasing and not t.duplicated().any(), "ordem temporal estrita train1 < test1 < train2 < test2")
    check(len(feats) == 59, f"atributos = {len(feats)}")
    check(len(df) == 995_400, f"linhas = {len(df)} (artigo: 999 000; diferença de 3 600 = 1 h a 1 Hz)")
    check(abs(prev - 1.83) < 0.01, f"ataques = {prev:.3f}%")


def hai2305() -> None:
    """Proposta (Q2). Referência: hai_dataset_technical_details.pdf v4.0, p. 1 e 30-32."""
    print("== HAI 23.05 (documentação: 86 tags, 4 treinos normais + 2 testes, 52 ataques = 14 + 38)")
    root = RAW / "hai" / "hai-23.05"
    files = ["hai-train1", "hai-test1", "hai-train2", "hai-test2", "hai-train3", "hai-train4"]
    frames, labels = [], {}
    for name in files:
        p = root / f"{name}.csv"
        used_files.append(p)
        frames.append(pd.read_csv(p))
    for name in ("label-test1", "label-test2"):
        p = root / f"{name}.csv"
        used_files.append(p)
        labels[name] = pd.read_csv(p)
    df = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(df["timestamp"])
    feats = [c for c in df.columns if c != "timestamp"]
    check(t.is_monotonic_increasing and not t.duplicated().any(),
          "ordem temporal estrita train1 < test1 < train2 < test2 < train3 < train4")
    check((t.diff().dt.total_seconds().dropna() >= 1).all(), "amostragem de 1 s (lacunas só entre arquivos)")
    check(len(feats) == 86, f"atributos = {len(feats)}")
    check(len(df) == 1_180_800, f"linhas = {len(df)}")
    # O label-test2.csv tem timestamps truncados ao minuto (ex.: "2022-08-17 0:00"): o alinhamento é
    # por posição, conferido pelo minuto de cada linha e pelos inícios e fins oficiais, ao segundo.
    blocks, anomalies = 0, 0
    for test, lab, summ in (("hai-test1", "label-test1", "summary_label1"), ("hai-test2", "label-test2", "summary_label2")):
        data = frames[files.index(test)]
        td, tl = pd.to_datetime(data["timestamp"]), pd.to_datetime(labels[lab]["timestamp"])
        same = len(td) == len(tl) and (td.dt.floor("min").values == tl.dt.floor("min").values).all()
        check(same, f"{lab}: um rótulo por linha do {test}, no mesmo minuto (alinhamento por posição)")
        y = labels[lab]["label"].to_numpy()
        d = np.diff(np.r_[0, y, 0])
        got = [(str(td.iloc[s]), str(td.iloc[e - 1])) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
        p = root / f"{summ}.txt"
        used_files.append(p)
        official = re.findall(r"\[\s*\d+\]\s+(\S+ \S+)\s+(\S+ \S+)", p.read_text(encoding="utf-8", errors="replace"))
        check(got == official, f"{lab}: os {len(got)} ataques começam e terminam no segundo listado no {p.name}")
        blocks += len(got)
        anomalies += int(y.sum())
    check(blocks == 52, f"blocos de ataque = {blocks} (documentação: 52; o summary_label2.txt diz 40, mas lista 38)")
    check(anomalies == 11_384, f"instâncias de ataque = {anomalies} ({100 * anomalies / len(df):.2f}% do stream)")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-checksums", action="store_true", help=f"grava {CHECKSUMS.relative_to(ROOT)}")
    args = ap.parse_args()

    anomalies()
    wdt()
    hai()
    hai2305()

    lines = [f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in used_files]
    if args.write_checksums:
        CHECKSUMS.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n{len(lines)} checksums gravados em {CHECKSUMS.relative_to(ROOT)}")
    elif CHECKSUMS.exists():
        expected = dict(reversed(l.split("  ", 1)) for l in CHECKSUMS.read_text(encoding="utf-8").splitlines() if l)
        got = dict(reversed(l.split("  ", 1)) for l in lines)
        known = [f for f in got if f in expected]
        new = [f for f in got if f not in expected]
        check(all(got[f] == expected[f] for f in known), f"SHA-256 dos {len(known)} arquivos já registrados conferem")
        check(not new, f"{len(new)} arquivo(s) sem checksum registrado"
              + (f" (rode com --write-checksums): {', '.join(Path(f).name for f in new)}" if new else ""))

    print(f"\n{'TUDO OK' if not failures else f'{len(failures)} FALHA(S)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
