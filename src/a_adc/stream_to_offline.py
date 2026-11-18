"""E5: grava as instâncias em ARFF conforme chegam (componente Stream_to_offline, §4.4).

O artigo propõe guardar o stream processado para investigação pós-incidente (DFIR). Aqui
cada instância lida pelo loop prequencial é escrita no mesmo formato de
:func:`a_adc.datasets.write_arff`, o que permite conferir a integridade comparando o
SHA-256 da seção ``@data`` com a do ARFF de origem.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


class OfflineWriter:
    """Escreve um ARFF incrementalmente a partir de instâncias do CapyMOA."""

    def __init__(self, path: Path, schema, float_format: str = "%.10g"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = schema.get_moa_header()
        self.n_attrs = int(header.numAttributes()) - 1
        self.nominal = {}
        for i in range(self.n_attrs):
            att = header.attribute(i)
            if att.isNominal():
                self.nominal[i] = [str(att.value(k)) for k in range(att.numValues())]
        self.classes = list(schema.get_label_values())
        self.fmt = float_format
        self.fh = open(self.path, "w", encoding="utf-8", newline="\n")
        self.fh.write(str(schema).strip() + "\n")  # cabeçalho ARFF terminado em @data
        self.count = 0

    def _value(self, i: int, v: float) -> str:
        if v != v:  # NaN
            return "?"
        if i in self.nominal:
            return self.nominal[i][int(v)]
        return self.fmt % v

    def write(self, instance) -> None:
        x = instance.x
        vals = [self._value(i, float(x[i])) for i in range(self.n_attrs)]
        vals.append(str(self.classes[instance.y_index]))
        self.fh.write(",".join(vals) + "\n")
        self.count += 1

    def close(self) -> None:
        self.fh.close()


def data_section_sha256(path: Path) -> tuple[str, int]:
    """SHA-256 e nº de linhas da seção @data de um ARFF (ignora o cabeçalho)."""
    h = hashlib.sha256()
    n = 0
    in_data = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if in_data:
                if line.strip():
                    h.update(line.rstrip("\r\n").encode())
                    h.update(b"\n")
                    n += 1
            elif line.strip().lower() == "@data":
                in_data = True
    return h.hexdigest(), n
