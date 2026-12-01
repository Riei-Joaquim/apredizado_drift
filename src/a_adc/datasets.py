"""Loaders dos três datasets (Fase 2): formato largo, ordem temporal e rótulo binário.

Cada loader devolve um :class:`StreamData` *antes* dos filtros online (imputação e
z-score ficam em :mod:`a_adc.preprocess`). As decisões de montagem foram verificadas
contra a Tabela 3 do artigo; veja "Resultado da Fase 1" no PLANO_REPLICACAO.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

CLASS_VALUES = ["0", "1"]  # 0 = normal, 1 = anomalia

# --------------------------------------------------------------------------- aNomalies
ANOMALIES_NORMAL = "normal"
# Os 14 arquivos de anomalia, na ordem do index.html oficial. O normal_short.csv não faz parte.
ANOMALIES_ANOMALY_FILES = [
    "plastic_bag", "blocked_1", "blocked_2", "poly_2", "poly_7", "wet_sensor", "second_blocked",
    "high_blocked", "DoS_attack", "spoofing", "bad_conection", "hits_1", "hits_2", "hits_3",
]
# Os 15 artefatos da Tabela 3: o normal sozinho e normal + cada anomalia.
ANOMALIES_ARTEFACTS = [ANOMALIES_NORMAL, *ANOMALIES_ANOMALY_FILES]
_BIT = ["0", "1"]

# --------------------------------------------------------------------------- WDT / HAI
WDT_FILES = ["phy_norm", "phy_att_1", "phy_att_2", "phy_att_3"]  # sem o phy_att_4 (versão de 2022)
HAI_FILES = ["train1", "test1", "train2", "test2"]  # ordem temporal
HAI_DROP = ["time", "attack", "attack_P1", "attack_P2", "attack_P3"]
# HAI 23.05 (proposta, Q2): os 6 arquivos em ordem de timestamp. Os rótulos dos testes vêm
# em label-test{1,2}.csv; os treinos são o "Normal Dataset" da documentação (rótulo 0).
HAI2305_FILES = ["hai-train1", "hai-test1", "hai-train2", "hai-test2", "hai-train3", "hai-train4"]
HAI2305_LABELS = {"hai-test1": "label-test1", "hai-test2": "label-test2"}


@dataclass
class StreamData:
    """Um stream rotulado em ordem temporal, ainda sem os filtros online."""

    name: str
    X: pd.DataFrame
    """Atributos. Numéricos em float (NaN = faltante); nominais como str (NaN = faltante)."""
    y: np.ndarray
    """Rótulo binário (int8): 0 = normal, 1 = anomalia."""
    nominal: dict[str, list[str]] = field(default_factory=dict)
    """Valores possíveis de cada atributo nominal, na ordem do ARFF."""
    source: np.ndarray | None = None
    """Arquivo bruto de origem de cada instância (rastreabilidade)."""
    time: np.ndarray | None = None
    """Timestamp de cada instância (datetime64); usado pelo baseline em batch (E4)."""

    def __post_init__(self) -> None:
        if len(self.X) != len(self.y):
            raise ValueError(f"{self.name}: X tem {len(self.X)} linhas e y tem {len(self.y)}")
        unknown = set(self.nominal) - set(self.X.columns)
        if unknown:
            raise ValueError(f"{self.name}: atributos nominais inexistentes: {unknown}")

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def prevalence(self) -> float:
        return float(self.y.mean())

    @property
    def nominal_mask(self) -> np.ndarray:
        return np.array([c in self.nominal for c in self.X.columns])

    def to_matrix(self) -> np.ndarray:
        """Matriz float: numéricos como estão, nominais como índice do valor (NaN = faltante)."""
        cols = []
        for c in self.X.columns:
            if c in self.nominal:
                codes = pd.Categorical(self.X[c], categories=self.nominal[c]).codes.astype(float)
                codes[codes < 0] = np.nan
                cols.append(codes)
            else:
                cols.append(self.X[c].to_numpy(dtype=float))
        return np.column_stack(cols)

    def with_matrix(self, M: np.ndarray, name: str | None = None) -> StreamData:
        """Novo StreamData com os valores de ``M`` (mesmo layout de :meth:`to_matrix`)."""
        X = pd.DataFrame(M, columns=self.X.columns)
        for c, values in self.nominal.items():
            codes = X[c].to_numpy()
            lab = np.full(len(codes), np.nan, dtype=object)
            ok = ~np.isnan(codes)
            lab[ok] = np.asarray(values, dtype=object)[codes[ok].astype(int)]
            X[c] = lab
        return StreamData(name or self.name, X, self.y, dict(self.nominal), self.source, self.time)


# =========================================================================== aNomalies
def _anomalies_logs() -> Path:
    return next(RAW.glob("anomalies/*/dataset/logs"))


def _bit(v: pd.Series, b: int) -> pd.Series:
    out = pd.Series(np.nan, index=v.index, dtype=object)
    ok = v.notna()
    out[ok] = ((v[ok].to_numpy(dtype=np.int64) >> b) & 1).astype(str)
    return out


def anomalies_wide(file: str) -> pd.DataFrame:
    """Um arquivo de log (formato longo) em formato largo: uma linha por timestamp único.

    Cada registrador mantém o último valor lido (forward-fill dentro do arquivo); antes da
    primeira leitura ele fica faltante e é tratado pela imputação online. Os registradores
    2 e 3 são campos de bits e viram um atributo nominal por bit (notação s2d/s3p do artigo):
    reg 2 bits 0-3 = 4 boias discretas; reg 3 bits 6-7 = 2 bombas.
    """
    d = pd.read_csv(_anomalies_logs() / f"{file}.csv")
    ts = pd.to_datetime(d.iloc[:, 0].str.strip(), format="%m/%d/%Y %H:%M:%S.%f")
    d = d.assign(ts=ts)
    w = d.pivot(index="ts", columns="Register", values="Value").reindex(columns=range(1, 11)).ffill()
    for r, allowed in ((2, 0b1111), (3, 0b11000000)):
        bad = w[r].dropna().to_numpy(dtype=np.int64) & ~allowed
        if bad.any():
            raise ValueError(f"{file}: registrador {r} com bits inesperados")

    out = pd.DataFrame(index=w.index)
    out["s1"] = w[1]
    for b in range(4):
        out[f"s2d_{b + 1}"] = _bit(w[2], b)
    for k, b in enumerate((6, 7)):
        out[f"s3p_{k + 1}"] = _bit(w[3], b)
    out["s4u"] = w[4]
    for r in range(5, 11):
        out[f"s{r}"] = w[r]
    return out


def _spoofing_diff_labels(spoof: pd.DataFrame, normal: pd.DataFrame) -> np.ndarray:
    """1 onde o spoofing difere do normal no mesmo timestamp (variante ``difflabel``, E7b)."""
    ref = normal.reindex(spoof.index)
    a, b = spoof.astype(object), ref.astype(object)
    differ = ~((a == b) | (a.isna() & b.isna()))
    return differ.any(axis=1).to_numpy().astype(np.int8)


def load_anomalies(artefact: str, difflabel: bool = False) -> StreamData:
    """Artefato do aNomalies: ``normal`` sozinho, ou ``normal`` seguido do arquivo de anomalia.

    Os arquivos são concatenados (não ordenados por data: as anomalias foram gravadas em
    outros dias). Rótulo por arquivo de origem: 0 no normal, 1 em todo o arquivo de anomalia
    (inclusive no spoofing, que reaproveita os timestamps do normal). Com ``difflabel``
    (só spoofing), o rótulo é 1 apenas onde os valores diferem do normal.
    """
    if artefact not in ANOMALIES_ARTEFACTS:
        raise ValueError(f"artefato desconhecido: {artefact}; use um de {ANOMALIES_ARTEFACTS}")
    if difflabel and artefact != "spoofing":
        raise ValueError("a variante difflabel só existe para o spoofing")
    parts = [(ANOMALIES_NORMAL, 0)] + ([] if artefact == ANOMALIES_NORMAL else [(artefact, 1)])
    frames, ys, src, times = [], [], [], []
    wide = {}
    for file, label in parts:
        w = anomalies_wide(file)
        wide[file] = w
        frames.append(w.reset_index(drop=True))
        if difflabel and label == 1:
            ys.append(_spoofing_diff_labels(w, wide[ANOMALIES_NORMAL]))
        else:
            ys.append(np.full(len(w), label, dtype=np.int8))
        src.append(np.full(len(w), file, dtype=object))
        times.append(w.index.to_numpy())
    X = pd.concat(frames, ignore_index=True)
    nominal = {c: list(_BIT) for c in X.columns if c.startswith(("s2d_", "s3p_"))}
    for c in X.columns:
        if c not in nominal:
            X[c] = X[c].astype(float)
    name = f"anomalies_{artefact}" + ("@difflabel" if difflabel else "")
    return StreamData(name, X, np.concatenate(ys), nominal, np.concatenate(src), np.concatenate(times))


# =========================================================================== WDT
def _read_wdt(path: Path) -> pd.DataFrame:
    with open(path, "rb") as fh:
        utf16 = fh.read(2) == b"\xff\xfe"
    df = pd.read_csv(path, sep="\t" if utf16 else ",", encoding="utf-16" if utf16 else "utf-8-sig", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns={"Lable_n": "Label_n"})  # erro de digitação no phy_att_2


def load_wdt() -> StreamData:
    """Parte física do WDT: phy_norm + phy_att_1..3, ordenados por ``Time``.

    Remove ``Time`` e o rótulo textual ``Label``; o rótulo binário é ``Label_n``.
    Atributos true/false (bombas e válvulas) viram nominais {false,true}.
    """
    frames = []
    for name in WDT_FILES:
        df = _read_wdt(RAW / "wdt" / "Physical dataset" / f"{name}.csv")
        frames.append(df.assign(_src=name))
    df = pd.concat(frames, ignore_index=True)
    df = df.apply(lambda s: s.str.strip())
    df["Time"] = pd.to_datetime(df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

    y = df["Label_n"].astype(float).astype(np.int8).to_numpy()
    X = df.drop(columns=["Time", "Label", "Label_n", "_src"])
    nominal = {}
    for c in X.columns:
        low = X[c].str.lower()
        if low.isin(["true", "false"]).all():
            X[c] = low
            nominal[c] = ["false", "true"]
        else:
            X[c] = X[c].astype(float)
    return StreamData("wdt", X, y, nominal, df["_src"].to_numpy(dtype=object), df["Time"].to_numpy())


# =========================================================================== HAI
def load_hai() -> StreamData:
    """HAI 20.07: train1, test1, train2 e test2 em ordem temporal (995 400 linhas, 59 atributos).

    Remove ``time`` e os rótulos auxiliares ``attack_P1..P3``; o rótulo binário é ``attack``.
    """
    frames = []
    for name in HAI_FILES:
        df = pd.read_csv(RAW / "hai" / "hai-20.07" / f"{name}.csv", sep=";")
        frames.append(df.assign(_src=name))
    df = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(df["time"])
    if not (t.is_monotonic_increasing and not t.duplicated().any()):
        raise ValueError("HAI: arquivos fora de ordem temporal")
    y = df["attack"].astype(np.int8).to_numpy()
    X = df.drop(columns=[*HAI_DROP, "_src"]).astype(float)
    return StreamData("hai", X, y, {}, df["_src"].to_numpy(dtype=object), t.to_numpy())


def load_hai2305() -> StreamData:
    """HAI 23.05: os 6 arquivos em ordem de timestamp (1 180 800 linhas, 86 atributos, 52 ataques).

    Ordem: train1, test1, train2, test2, train3, train4 (sem sobreposição; amostragem de 1 s).
    Os rótulos dos testes são alinhados **por posição**: o ``label-test2.csv`` tem os timestamps
    truncados ao minuto (ex.: ``2022-08-17 0:00``), então a junção exata é impossível. O
    alinhamento é conferido linha a linha pelo minuto e foi validado na Fase 1 da proposta: os
    52 inícios e fins de ataque batem ao segundo com os ``summary_label*.txt`` oficiais.
    Os treinos recebem 0. Os 86 atributos ficam todos numéricos, inclusive os 20 constantes e os
    booleanos, como no HAI 20.07 (o "mesmo modelo" do Q2).
    """
    root = RAW / "hai" / "hai-23.05"
    frames = []
    for name in HAI2305_FILES:
        df = pd.read_csv(root / f"{name}.csv")
        if name in HAI2305_LABELS:
            lab = pd.read_csv(root / f"{HAI2305_LABELS[name]}.csv")
            same_minute = len(lab) == len(df) and (
                pd.to_datetime(lab["timestamp"]).dt.floor("min").to_numpy()
                == pd.to_datetime(df["timestamp"]).dt.floor("min").to_numpy()).all()
            if not same_minute:
                raise ValueError(f"HAI 23.05: rótulos de {name} não se alinham por posição com os dados")
            df["label"] = lab["label"].to_numpy()
        else:
            df["label"] = 0
        frames.append(df.assign(_src=name))
    df = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(df["timestamp"])
    if not (t.is_monotonic_increasing and not t.duplicated().any()):
        raise ValueError("HAI 23.05: arquivos fora de ordem temporal")
    y = df["label"].astype(np.int8).to_numpy()
    X = df.drop(columns=["timestamp", "label", "_src"]).astype(float)
    return StreamData("hai2305", X, y, {}, df["_src"].to_numpy(dtype=object), t.to_numpy())


# =========================================================================== variantes
SETPOINTS = ["s5", "s6", "s7", "s8", "s9", "s10"]


def _numeric_binaries(sd: StreamData) -> StreamData:
    """Atributos binários nominais viram numéricos 0/1 (variante ``numeric``, E7a)."""
    X = sd.X.copy()
    for c, values in sd.nominal.items():
        X[c] = pd.Categorical(X[c], categories=values).codes.astype(float)
        X.loc[X[c] < 0, c] = np.nan
    return StreamData(f"{sd.name}@numeric", X, sd.y, {}, sd.source, sd.time)


def _without_setpoints(sd: StreamData) -> StreamData:
    """aNomalies sem os registradores s5..s10, que vazam o rótulo (variante ``nosetpoints``, E1b)."""
    X = sd.X.drop(columns=SETPOINTS)
    nominal = {k: v for k, v in sd.nominal.items() if k in X.columns}
    return StreamData(f"{sd.name}@nosetpoints", X, sd.y, nominal, sd.source, sd.time)


VARIANTS = ("numeric", "nosetpoints", "difflabel", "noscale")


def variant_parts(name: str) -> set[str]:
    """Partes da variante de ``name`` (ex.: ``"x@numeric+noscale"`` → ``{"numeric", "noscale"}``)."""
    _, _, variant = name.partition("@")
    return set(variant.split("+")) if variant else set()


# =========================================================================== saída
def load(name: str) -> StreamData:
    """``wdt``, ``hai`` ou ``anomalies_<artefato>``, opcionalmente com ``@<variante>``.

    Variantes, combináveis com ``+``: ``numeric`` (binários como 0/1, E7a), ``nosetpoints``
    (aNomalies sem s5..s10, E1b), ``difflabel`` (spoofing rotulado só onde difere do normal,
    E7b) e ``noscale`` (sem o z-score; só a imputação, E7d). O ``noscale`` não muda os dados
    brutos, só o :func:`a_adc.preprocess.preprocess`.
    """
    base = name.partition("@")[0]
    parts = variant_parts(name)
    if parts - set(VARIANTS):
        raise ValueError(f"variante desconhecida: {name}; use partes de {VARIANTS}")
    if base == "wdt":
        sd = load_wdt()
    elif base == "hai":
        sd = load_hai()
    elif base == "hai2305":
        sd = load_hai2305()
    elif base.startswith("anomalies_"):
        sd = load_anomalies(base.removeprefix("anomalies_"), difflabel="difflabel" in parts)
    else:
        raise ValueError(f"dataset desconhecido: {name}")
    if "numeric" in parts:
        sd = _numeric_binaries(sd)
    if "nosetpoints" in parts:
        if not base.startswith("anomalies_"):
            raise ValueError("a variante nosetpoints só existe para o aNomalies")
        sd = _without_setpoints(sd)
    sd.name = name
    return sd


ALL_STREAMS = [f"anomalies_{a}" for a in ANOMALIES_ARTEFACTS] + ["wdt", "hai", "hai2305"]
# Variantes usadas nos experimentos E1b e E7 (veja configs/experiments.yaml).
E7_ANOMALIES = ["hits_1", "plastic_bag", "second_blocked"]
VARIANT_STREAMS = (
    [f"anomalies_{a}@nosetpoints" for a in ANOMALIES_ARTEFACTS]
    + [f"anomalies_{a}@numeric" for a in E7_ANOMALIES] + ["wdt@numeric"]
    + ["anomalies_spoofing@difflabel"]
    # E7d (RS_HAT_P): binários numéricos e/ou entrada sem padronização, nos 15 artefatos.
    + [f"anomalies_{a}@{v}" for v in ("numeric", "noscale", "numeric+noscale")
       for a in ANOMALIES_ARTEFACTS if not (v == "numeric" and a in E7_ANOMALIES)]
)


def write_arff(sd: StreamData, path: Path, float_format: str = "%.10g") -> None:
    """Grava no formato ARFF do MOA/WEKA; o atributo de classe ``class`` {0,1} vem por último."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"@relation '{sd.name}'", ""]
    for c in sd.X.columns:
        kind = "{" + ",".join(sd.nominal[c]) + "}" if c in sd.nominal else "numeric"
        lines.append(f"@attribute {c} {kind}")
    lines += ["@attribute class {" + ",".join(CLASS_VALUES) + "}", "", "@data"]
    body = sd.X.assign(**{"class": sd.y.astype(str)})
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
        body.to_csv(fh, header=False, index=False, na_rep="?", float_format=float_format, lineterminator="\n")


def to_schema(sd: StreamData):
    """Schema do CapyMOA equivalente ao cabeçalho ARFF de :func:`write_arff`."""
    from capymoa.stream import Schema

    return Schema.from_custom(
        features=[*sd.X.columns, "class"],
        target="class",
        categories={**sd.nominal, "class": CLASS_VALUES},
        name=sd.name,
    )
