# Replicação do A-ADC

Replicação de *Adaptive learning anomaly detection and classification model for cyber and physical threats in industrial control systems* (Ahmadi-Assalemi et al., IET Cyber-Physical Systems: Theory & Applications, 2025, [doi:10.1049/cps2.70004](https://doi.org/10.1049/cps2.70004)).

Os experimentos usam o [CapyMOA](https://capymoa.org), que roda o MOA (Java) a partir do Python. O plano completo está em [PLANO_REPLICACAO.md](PLANO_REPLICACAO.md) e o artigo em [references/](references/).

## Pré-requisitos

| Ferramenta | Versão | Para quê |
|---|---|---|
| Java JDK | 17 (11 ou mais funciona) | o CapyMOA executa o MOA dentro de uma JVM |
| [uv](https://docs.astral.sh/uv/) | 0.13 ou mais | instala o Python 3.11 e recria o ambiente a partir do `uv.lock` |

Não é preciso instalar Python à mão: o uv baixa o 3.11 (fixado em `.python-version`) e não mexe em outros Pythons do sistema.

## Instalação no Linux

```bash
# 1. Java 17
sudo apt update && sudo apt install -y openjdk-17-jdk      # Debian/Ubuntu
# sudo dnf install -y java-17-openjdk-devel                # Fedora/RHEL
java -version

# 2. uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc        # ou reabra o terminal

# 3. Ambiente (na raiz do projeto)
cd apredizado_drift
uv sync --locked
```

Também dá para usar o JDK 17 da Oracle: baixe o pacote `.deb`, `.rpm` ou `.tar.gz` no [arquivo de versões do JDK 17](https://www.oracle.com/java/technologies/javase/jdk17-archive-downloads.html).

Se o JPype não encontrar a JVM, defina o `JAVA_HOME`:

```bash
export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))
```

## Instalação no Windows (PowerShell)

1. **Java 17:** baixe e execute o instalador *Windows x64 Installer* (`jdk-17.x.x_windows-x64_bin.exe`) do [arquivo de versões do JDK 17 da Oracle](https://www.oracle.com/java/technologies/javase/jdk17-archive-downloads.html). Ele instala em `C:\Program Files\Java\jdk-17` e coloca o `java` no PATH.
2. **uv:**
   ```powershell
   winget install --id=astral-sh.uv -e
   # alternativa sem winget:
   # powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
3. **Feche e reabra o terminal** para atualizar o PATH, e confira as duas ferramentas:
   ```powershell
   java -version
   uv --version
   ```
4. **Ambiente** (na raiz do projeto):
   ```powershell
   cd D:\apredizado_drift
   uv sync --locked
   ```

### Erro `invalid peer certificate: UnknownIssuer`

Esse erro aparece quando um antivírus ou proxy intercepta o HTTPS. Acrescente `--system-certs` para o uv usar os certificados do Windows:

```powershell
uv sync --locked --system-certs
```

Para não precisar repetir a flag, defina `UV_SYSTEM_CERTS=1` nas variáveis de ambiente do usuário.

## Verificar a instalação

```bash
uv run python -c "import capymoa, jpype; print('capymoa', capymoa.__version__); print('JVM:', jpype.getDefaultJVMPath())"
```

O comando deve imprimir `capymoa 0.15.1` e o caminho da JVM, por exemplo `C:\Program Files\Java\jdk-17\bin\server\jvm.dll` ou `/usr/lib/jvm/java-17-openjdk-amd64/lib/server/libjvm.so`.

## Uso

```bash
uv run jupyter lab                      # notebooks
uv run python scripts/<script>.py       # scripts
uv run pytest                           # testes
```

Depois de baixar os dados (veja **Dados**), gere os streams processados:

```bash
uv run python scripts/check_raw_data.py   # confere os brutos (contagens da Tabela 3 e SHA-256)
uv run python scripts/build_datasets.py   # gera data/processed/ (cerca de 5 min)
```

Experimentos (Fase 5) e relatório (Fase 6):

```bash
uv run python scripts/run_experiments.py --config configs/experiments.yaml           # grade prequencial (~6 h, 4 workers)
uv run python scripts/run_experiments.py --config configs/experiments.yaml collect   # results/runs.parquet
uv run python scripts/compare_paper.py --variants                                    # artigo vs. nosso no terminal
uv run python scripts/make_report.py                                                 # results/tables e results/figures
```

O resultado da replicação está em [RELATORIO.md](RELATORIO.md). As tabelas e as figuras estão em `notebooks/02_tables.ipynb` e `notebooks/03_figures.ipynb`.

Se preferir ativar o venv: `source .venv/bin/activate` no Linux ou `.venv\Scripts\activate` no Windows.

## Dependências

- `pyproject.toml` lista as dependências diretas: capymoa, numpy, pandas, scikit-learn, scipy, statsmodels, matplotlib, pyarrow, pyyaml e jupyter. O `pytest` é dependência de desenvolvimento. O código em `src/a_adc` é instalado em modo editável.
- `uv.lock` fixa a versão exata de todas as dependências para Linux, Windows e macOS. Versione esse arquivo junto com o código.
- Para adicionar um pacote, use `uv add <pacote>`, que atualiza os dois arquivos. Não use `pip install`.
- `uv sync --locked` recusa rodar se o lock estiver desatualizado em relação ao `pyproject.toml`. É isso que garante o mesmo ambiente em todas as máquinas.

## Dados

Os datasets não vêm no repositório. Baixe-os manualmente para `data/raw/` (veja a Fase 1 do plano):

| Dataset | Fonte | Destino |
|---|---|---|
| aNomalies | [Data in Brief, doi:10.1016/j.dib.2017.07.038](https://doi.org/10.1016/j.dib.2017.07.038) (`mmc2.zip`) | `data/raw/anomalies/` |
| WDT | [IEEE DataPort, doi:10.21227/rbvf-2h90](https://dx.doi.org/10.21227/rbvf-2h90) (exige login) | `data/raw/wdt/` |
| HAI 20.07 | [Kaggle: icsdataset/hai-security-dataset](https://www.kaggle.com/datasets/icsdataset/hai-security-dataset) | `data/raw/hai/` |

Para o experimento E7c (MOA 2021.07, a versão do artigo), extraia a [distribuição oficial do MOA 2021.07](https://moa.cms.waikato.ac.nz/downloads/) em `moa-release-2021.07.0/`. O agente de medição de memória do MOA (`lib/sizeofag-1.0.4.jar`, o mesmo da distribuição) já vem no repositório.

## Desvios em relação ao artigo

O resumo está em [RELATORIO.md](RELATORIO.md), seção "Desvios e ambiguidades do artigo". Os detalhes e os riscos R1–R12 estão em [PLANO_REPLICACAO.md](PLANO_REPLICACAO.md).
