# Plano de replicação — A-ADC (Ahmadi-Assalemi et al., IET CPS 2025, doi:10.1049/cps2.70004)

## Contexto
O artigo propõe o **A-ADC**: classificação binária (normal vs. anômalo) de *streams* de sensores físicos de ICS. A cadeia é: rebalanceamento online (RebalanceStream), um classificador adaptativo (ARF/HAT/NB) e detectores de drift (HDDM_A, ADWIN). Tudo roda no MOA 2021.07 com avaliação prequencial (*test-then-train*).

O objetivo é reproduzir os resultados nos 3 datasets e montar uma tabela "artigo vs. nosso", com os desvios documentados. Os alvos principais são:
- MCC 0,999 / κ 0,9986 no aNomalies;
- MCC 0,981 / κ 0,9808 no HAI;
- MCC 0,987 no HAI depois do tuning;
- F1/Recall da Tabela 10 no WDT;
- a comparação com o SPEAR na Tabela 9.

Decisões já tomadas: **stack CapyMOA** (Python chamando o MOA real via JPype) e **escopo completo**.

Situação atual (18/11/2026): **Fases 0 a 4 concluídas; Fase 5 com a grade prequencial concluída** (526 jobs, incluindo o E7c) e comparada com o artigo, E4, E5 e a investigação do RS_HAT_P (E7d) concluídos (veja "Resultado da Fase 5"). **Fase 6 concluída:** o relatório está em [RELATORIO.md](RELATORIO.md). O texto extraído do artigo está em `C:\Users\RieiR\AppData\Local\Temp\claude\97e7697bf7e8d11a\e61f9e26-ef84-4d35-b273-78c6295ab859\scratchpad\paper.txt`.

## Estrutura do projeto (nova, em `d:\apredizado_drift\`)
```
references/                  (PDF, já existe)
data/raw/{anomalies,wdt,hai}/   downloads originais (não versionar)
data/processed/              <stream>.arff filtrado + raw/<stream>.parquet sem filtros (não versionar)
data/raw_checksums.sha256    SHA-256 dos brutos usados (já existe)
data/processed_manifest.json contagens e SHA-256 dos ARFF (já existe)
src/a_adc/                   pacote instalado em modo editável pelo uv sync
  datasets.py      loaders + transformação de cada dataset (já existe)
  preprocess.py    imputação média/moda e z-score online (já existe)
  learners.py      fábrica com as strings CLI da Tabela 2 e seed propagada (já existe)
  evaluate.py      loop prequencial, janelas de 10 000 instâncias, tempo, contagem de detecções (já existe)
  metrics.py       κ, MCC (e MCCw), F1/Recall por classe, % correto/incorreto/não classificado (já existe)
  stream_to_offline.py  grava as instâncias em ARFF conforme chegam (já existe)
  baseline_batch.py     super learner estilo SPEAR (scikit-learn) (já existe)
  experiments.py        expansão da grade, execução de um job, coleta (já existe)
configs/experiments.yaml     datasets × classificadores × seeds × hiperparâmetros (já existe)
scripts/e0_kpss.py, e4_baseline_batch.py, e5_stream_to_offline.py   E0, E4 e E5 (já existem)
scripts/check_moa_compat.py  teste de compatibilidade da Fase 0 (já existe)
scripts/check_raw_data.py    contagens da Tabela 3 + checksums dos brutos (já existe)
scripts/build_datasets.py    gera data/processed (já existe)
scripts/smoke_test.py        Verificação 1 + primeira comparação com a Tabela 7 no WDT (já existe)
tests/                       pytest: filtros sem vazamento, loaders × Tabela 3, ARFF lido pelo MOA (já existe)
scripts/run_experiments.py   executa e grava results/*.parquet
notebooks/01_eda_kpss.ipynb, 02_tables.ipynb, 03_figures.ipynb
results/, README.md (desvios documentados)
pyproject.toml + uv.lock     dependências (já existem; substituem o requirements.txt)
```

## Riscos para a validade da replicação
Este trabalho é uma **replicação com desvios documentados**. O critério de sucesso está na Verificação 4: |ΔMCC| ≤ 0,01, |Δκ| ≤ 0,01 e o mesmo ranking. As decisões se dividem em três grupos:
1. **Fiéis ao artigo:**
   - strings da Tabela 2 usadas literalmente;
   - seleção de atributos por conhecimento especialista;
   - filtros na ordem da Fig. 6.

   Aplicar os filtros uma vez, e não no loop, é matematicamente equivalente, porque eles são causais. Os testes provam isso.
2. **Inferidas e conferidas contra os números publicados** (o artigo omite como foram feitas):
   - a montagem dos streams do aNomalies, WDT e HAI;
   - a rotulagem por arquivo.

   Elas reproduzem as contagens e prevalências da Tabela 3.
3. **Escolhas próprias ou desvios inevitáveis.** São os riscos abaixo.

| # | Risco | Origem | Impacto esperado | Mitigação |
|---|---|---|---|---|
| R1 | **Representação dos atributos binários**: bits do aNomalies e booleanos do WDT como nominais. O artigo não diz; a Tabela 3 só cita "3 atributos" brutos no aNomalies | escolha nossa | **Alto** para o RS_HAT_P e o DDM_NB, que modelam atributos nominais e numéricos de forma diferente; baixo para o ARF. **Medido:** o RS_HAT_P cai de 0,997 para 0,90 com bits numéricos e para 0 sem z-score; os outros learners mudam menos de 0,01 | E7a, E7d |
| R2 | **Versão do MOA**: 2024.07.2-SNAPSHOT em vez de 2021.07 | inevitável com o CapyMOA (contornável: `a_adc.moa_runtime` roda o 2021.07) | Baixo a médio: opções e defaults iguais nas duas versões. Há uma diferença confirmada no ARF com subespaço de 1 atributo (Fase 5) | E7c/E7c_hai com o MOA 2021.07 real; se a diferença for grande, rodar as tabelas principais também no 2021.07 |
| R3 | ~~Rotulagem do spoofing~~ **resolvido na Fase 5**: no formato largo, o ultrassônico (`s4u`) do spoofing difere do normal em 100 % dos timestamps (ex.: 1 998 vs. 9 805). Os 82 % de valores iguais são dos outros registradores. Rotular por arquivo e rotular só onde difere dão rótulos idênticos | inferida e confirmada | Nenhum | E7b dispensado |
| R4 | **Setpoints `s5`/`s6` vazam o rótulo** em 9 dos 14 artefatos do aNomalies | propriedade dos dados (o artigo também foi afetado) | Não ameaça a replicação: tende a reproduzir o 0,999. Ameaça a *conclusão* do artigo | E1b |
| R5 | **HAI com 995 400 linhas** em vez de 999 000 (−1 h), possível revisão no Kaggle | inevitável | Desprezível: −0,36 % das instâncias, mesma prevalência | Documentar |
| R6 | **Seeds**: a Tabela 2 não traz seed, então o artigo usou os defaults do MOA (seed 1). O CapyMOA não propagava a seed aos learners aninhados (Fase 3) | omissão do artigo + limitação do CapyMOA (corrigida) | Variância entre execuções: as previsões mudam em 36–99,9 % com a seed nos learners com ARF ou Perceptron | `seed=1` = configuração do artigo (comparação principal); seeds 2–5 dão média ± desvio |
| R7 | **Agregação "overall" do aNomalies** (Tabelas 4 e 5) não descrita | omissão do artigo | Médio: soma das matrizes e média por arquivo podem diferir bastante | Calcular as duas (Fase 4) e reportar qual bate |
| R8 | **Baseline SPEAR** (E4) com base learners não descritos | omissão do artigo | Alto para a Tabela 9, mas fora do núcleo do A-ADC | Reportar também os números publicados do SPEAR |
| R9 | **Detalhes dos filtros**: o z-score inclui a instância atual; faltantes sem histórico (11 valores no início de cada artefato do aNomalies) recebem um valor neutro: 0 em z e a 1ª categoria | escolha nossa | Baixo depois da correção. Antes, eles iam como `?` e o NaN **inutilizava o RS_HAT_P**: 100 % não classificado, porque os pesos do Perceptron viravam NaN (Fase 4) | Corrigido; o teste `test_preprocessor_never_emits_nan` garante |
| R10 | **SAMkNN não determinístico** mesmo com a seed fixa | implementação do MOA | Nulo no WDT: 4/9 206 probabilidades mudam, nenhuma classe prevista muda. Desprezível no HAI: em duas execuções iguais, 29/995 400 previsões mudam e o κ fica igual até a 4ª casa (0,9596) | Documentar |
| R11 | **O pipeline do artigo parece ser o WEKA Knowledge Flow** com os classificadores do MOA: "arff loader", "incremental multi-filter", métricas "a cada 1000 instâncias" para "graphical and textual output", e os termos MCCw e "unclassified". A semântica exata da padronização e da imputação em modo incremental no WEKA é desconhecida | inferido do texto (§3.2) | Médio: afeta os valores de entrada de todos os learners, sobretudo no início dos streams. Fortalece a escolha da convenção WEKA para os não classificados | Nossos filtros são a leitura causal (online) do texto; documentar. A primeira comparação no WDT ficou dentro de ~0,01 (Fase 4) |
| R12 | **Agente SizeOf e limite de memória das árvores.** O `HoeffdingTree` (base do ARF e do HAT) mede o próprio tamanho a cada `-e` de peso de treino e, acima de `-m` (32 MB), desativa folhas. Sem `-javaagent:sizeofag` o `SizeOf` devolve 0 e o limite nunca vale. No Java 17 o agente sozinho também mede errado: as coleções saem rasas, 6 KB em vez de 45 KB numa árvore de teste; por isso também os `--add-opens`. O `moa.bat` usa o agente. Já o WEKA (R11) provavelmente não usa, então o regime do artigo é incerto | descoberto na Fase 5 (aviso "Can not access instrumentation environment" no log) | Só onde a estimativa dispara, ou seja, peso ≥ `-e`. A Tabela 2 usa `-e 200000` no ARF do RS_ARF e do FIHTE e `-e 100000` nas duas HAT; o RS_TAC usa o default, 2M. A estimativa dispara no HAI (todos) e no aNomalies (HAT a cada 100k instâncias; ARF com peso ~6 por instância). No WDT (9 206) não dispara. Só muda algo se alguma árvore passar de 32 MB | `a_adc.moa_runtime.enable_sizeof_agent` (agente com `--add-opens`), exigido em todo job. **Impacto medido: nulo.** Nos 14 runs refeitos (RS_ARF e RS_TAC no HAI, incluindo o E3 com m10–m30, e o DDM_NB no WDT), as previsões com e sem o agente são idênticas em todas as instâncias: nenhuma árvore chegou a 32 MB. No HAI, com 59 atributos, a estimativa dispara várias vezes, então o aNomalies, com 14 atributos e árvores menores, também não deve chegar ao limite. Os runs antigos estão em `*.noagent.*` |

**Regra de interpretação:**
- se um resultado ficar fora da tolerância, consultar o E7 antes de concluir;
- se a diferença sumir numa das variantes, ela vem de uma decisão nossa, que é documentada;
- se persistir em todas, é evidência contra a reprodutibilidade do resultado publicado.

## Fase 0 — Ambiente
1. Instalar o JDK 17 (Temurin) e o Python 3.11 (via `uv` ou conda), sem mexer no 3.8 que já existe.
2. Criar um venv e instalar `capymoa pandas numpy scikit-learn statsmodels scipy matplotlib jupyter pyarrow pyyaml`.
3. **Teste de compatibilidade (bloqueante):** o CapyMOA traz um MOA mais novo que o 2021.07. Instanciar cada classe da Tabela 2 via `capymoa.base.MOAClassifier` com a string CLI correspondente:
   - `meta.imbalanced.RebalanceStream`
   - `meta.TemporallyAugmentedClassifier`
   - `meta.AdaptiveRandomForest` + `ARFHoeffdingTree`
   - `trees.HoeffdingAdaptiveTree`
   - `trees.HoeffdingAdaptiveTreeClassifLeaves` + `functions.Perceptron`
   - `learners.featureanalysis.FeatureImportanceHoeffdingTreeEnsemble`
   - `drift.DriftDetectionMethodClassifier -d HDDM_A_Test`
   - `ADWINChangeDetector`

   Se alguma faltar ou tiver mudado de opção, usar como plano B o `moa.jar` 2021.07 (Maven/SourceForge) no classpath do JPype.

### Resultado da Fase 0 (concluída em 17/11/2026)
**Ambiente instalado**
- **Java:** Oracle JDK 17.0.12 em `C:\Program Files\Java\jdk-17`, no lugar do Temurin. O `JAVA_HOME` é variável de usuário do Windows e o JPype encontra a JVM sozinho.
- **Python:** 3.11.18, instalado pelo `uv` 0.13.8 (`.python-version`). O 3.8 e o Anaconda do sistema não foram tocados.
- **Dependências:**
  - as diretas são exatamente as 10 do passo 2, declaradas em `pyproject.toml`;
  - o `uv.lock` fixa 129 pacotes, todos vindos do PyPI;
  - para recriar o ambiente: `uv sync --locked`. Para adicionar um pacote: `uv add` (não usar `pip install`).
- **Auditoria das dependências:**
  - nenhum pacote fora do lock, nenhum nome alucinado ou parecido com outro, nenhuma instalação via git/URL;
  - nenhum `.pth` ou `sitecustomize`; os hashes de 22 700 arquivos conferem com os `RECORD`;
  - `uv sync --locked --check` e `uv pip check` passaram.

**Teste de compatibilidade** (`uv run python scripts/check_moa_compat.py`; a opção `--help-options` mostra as opções de cada classe)
- O CapyMOA 0.15.1 traz o **MOA 2024.07.2-SNAPSHOT**, e todas as classes da Tabela 2 existem nele.
- As 7 strings (6 da Tabela 2 mais o SAMkNN) e uma variante com as flags do E3 rodaram **literalmente**, sem adaptação. O parser do MOA recusa opção desconhecida, então nenhuma flag mudou de nome.
- **O plano B não é necessário.** Ele fica como recurso só se os números divergirem do artigo por causa da versão do MOA.

**Aprendizados que valem para as próximas fases**
- **Instanciação (vale para o `learners.py`):** o parâmetro `CLI` do `MOAClassifier` aceita só as opções, sem o nome da classe. Para usar a string completa da Tabela 2:
  1. `ClassOption.cliStringToObject(cli, moa.classifiers.Classifier, None)`;
  2. depois `MOAClassifier(learner, schema=schema, random_seed=seed)`.

  Nomes curtos (`meta.…`, `HDDM_A_Test`, `ARFHoeffdingTree`) são resolvidos pelo tipo exigido em cada opção.
- **Defaults confirmados neste MOA:**
  - **ARF:** `-s 100`, `-o` percentual, `-m 60`, `-a 6.0`, `-x ADWIN 0.001`, `-p ADWIN 0.01`.
  - **ARFHoeffdingTree:** o default é `-e 2000000`. A Tabela 2 usa `-e 200000`, então o valor tem de ser passado explicitamente.
  - **RebalanceStream:** limites `-c/-g/-h/-m` = −1.
  - **TemporallyAugmentedClassifier:** `-n 1`. Há uma flag `-d labelDelay`, desligada por padrão; não usar.
  - **DriftDetectionMethodClassifier:** base `bayes.NaiveBayes`, o que confirma o "NB" do DDM_NB_HDDM_A.
- **`-q` no ARF significa `disableBackgroundLearner`, não "desligar o warning".** O efeito é equivalente, porque no ARF o warning só serve para iniciar a árvore de fundo, mas o E3 deve usar esse nome.
- **FIHTE:**
  - imprime `The classifier is not an ensemble or does not implement getSubClassifiers()`. O aviso é inofensivo com o ARF: as importâncias saem corretas (no SEA, o atributo de ruído recebe a menor);
  - para ler as importâncias: `getFeatureImportances(True)`;
  - o MDI é o default (`-t FeatureImportanceHoeffdingTree -o MDI`);
  - com outro ensemble (OzaBag, por exemplo) as importâncias saem NaN. Manter o ARF.
- **"Não classificado":** os votos vazios ou todos zero aparecem de fato no início do stream (de 1 a 20 instâncias em 5 000 no teste), então o critério da Fase 4 funciona.

## Fase 1 — Dados (downloads manuais: dois deles exigem conta)
| Dataset | Fonte | Alvo de verificação |
|---|---|---|
| aNomalies (2017) | Data in Brief, doi:10.1016/j.dib.2017.07.038, arquivo `mmc2.zip` | 15 arquivos com 134 225–189 048 instâncias cada; 0,5–28 % de anomalias |
| WDT (2021) | IEEE DataPort doi:10.21227/rbvf-2h90 (exige login) — parte **física** | 9 206 instâncias, 40 atributos, 15,85 % de anomalias |
| HAI 20.07 | Kaggle `icsdataset/hai-security-dataset` (exige API/conta) | 999 000 instâncias, 59 atributos, 1,83 % de ataques |

Primeiro passo de cada dataset: conferir as contagens contra a Tabela 3 antes de seguir.
- **HAI:** descobrir qual combinação dos arquivos train/test do 20.07 soma 999 000 linhas, em ordem temporal.
- **WDT:** identificar quais arquivos físicos dão 9 206 linhas.

### Resultado da Fase 1 (contagens conferidas em 17/11/2026)
A verificação está em `uv run python scripts/check_raw_data.py`. O script também confere os SHA-256 dos 23 arquivos brutos usados, gravados em `data/raw_checksums.sha256` (esse arquivo é versionado; `data/raw/` não).

**aNomalies** — confere com a Tabela 3, depois de entender como os streams foram montados (o artigo não descreve):
- **Arquivos:** o `index.html` oficial lista 15: `normal` e 14 anomalias. O `normal_short.csv`, que veio no zip, não está entre eles e fica de fora.
- **Correspondência cenário → arquivo:**
  - floating objects 2 e 7 → `poly_2`, `poly_7`;
  - humidity → `wet_sensor`;
  - discrete sensor failure 1 e 2 → `second_blocked`, `high_blocked`;
  - wrong connection → `bad_conection`;
  - hits low/medium/high → `hits_1/2/3`.

  Isso confirma que a coluna "Labels" da Tabela 6 do artigo está desalinhada.
- **Instância = timestamp único.** Os 10 registradores são lidos em instantes diferentes, cerca de 5,8 timestamps por ciclo. O `normal.csv` tem 232 870 linhas e 134 224 timestamps únicos. O formato largo da Fase 2 deve ter uma linha por timestamp, repetindo o último valor conhecido de cada registrador (*forward-fill*).
- **Artefato = `normal` seguido de um arquivo de anomalia.** Os tamanhos vão de 134 224 a 189 048 (normal + spoofing = 134 224 + 54 824 = 189 048, exato). A prevalência vai de 0,46 % (`blocked_2`) a 28,36 % (`plastic_bag`), o que bate com a Tabela 3.
  - Os 15 artefatos seriam o `normal` sozinho mais os 14 pares.
  - O menor artefato tem 134 224 instâncias, contra 134 225 no artigo: diferença de 1.
  - **Concatenar, não ordenar por data:** as anomalias são de 2016 e 2017, em datas diferentes do normal.
- **Ambiguidade do spoofing:** o `spoofing.csv` são os primeiros 34 min do `normal.csv`, com os mesmos timestamps e 18 682 de 101 399 valores alterados. Rotular o arquivo inteiro como anomalia (o padrão, por arquivo) dá 29,0 % de prevalência. A alternativa é rotular só os timestamps cujo valor difere do normal. Decidir na Fase 2 e documentar.
- **Rótulo:** o dataset não tem coluna de rótulo. O rótulo vem do arquivo de origem: 0 para o `normal`, 1 para a anomalia.

**WDT** — confere exatamente:
- `phy_norm` + `phy_att_1` + `phy_att_2` + `phy_att_3` = **9 206 linhas, 40 atributos e 15,85 %** de anomalias (`Label_n` = 1).
- O `phy_att_4.csv`, de 21/02/2022, é de uma versão posterior do dataset e fica de fora.
- Armadilhas de formato:
  - quatro arquivos estão em UTF-16 com tabulação; o `phy_att_4` está em UTF-8 com vírgula;
  - no `phy_att_2` a coluna se chama `Lable_n` e há o rótulo textual `nomal`, mas o `Lable_n` dessas linhas está correto (0).
- **Ordem temporal:** `phy_norm` (09/04, 11:30), `phy_att_1` (18:23), `phy_att_3` (19:42) e `phy_att_2` (19/04).

**HAI 20.07** — 59 atributos e prevalência conferem; o total de linhas não fecha:
- **Ordem temporal:** `train1` (11/09/2019), `test1` (29/10), `train2` (01/11) e `test2` (04/11), sem sobreposição nem duplicatas.
- Os quatro arquivos somam **995 400 linhas** e **1,839 %** de ataques, contra 999 000 e 1,83 % no artigo.
- A diferença é de 3 600 linhas, exatamente 1 hora a 1 Hz. Provavelmente vem de uma revisão da versão 20.07 publicada no Kaggle. Registrar como desvio.
- Os 59 atributos são as 64 colunas menos `time`, `attack` e `attack_P1..P3`.

**Downloads que não são usados:** HAI 21.03, 22.04, 23.05, haiend-23.05 e `graph/`, e a parte de rede do WDT (pcap, cerca de 11 GB). Podem ser apagados para liberar espaço.

## Fase 2 — Pré-processamento (`datasets.py`, `preprocess.py`)
- **aNomalies:** cada um dos 15 arquivos é um stream separado. O arquivo vem em formato longo: `timestamp`, uma única feature `Register` com o id do registrador e o valor. Transformar para formato largo, uma coluna por registrador (s1…s10, com s2d = boias discretas por bit, s3p = bombas, s4u = ultrassônico), alinhado no tempo, conforme a §4.1. Label binário: 0 = normal, 1 = qualquer anomalia.
- **WDT/HAI:** ordenar por timestamp, remover o timestamp e os rótulos auxiliares (no HAI: `attack_P1..P3`). Manter só os valores de sensores e atuadores, que é a "seleção por conhecimento especialista". Label binário.
- **Filtros online, aplicados na ordem da Fig. 6:**
  1. Imputação de faltantes: média corrente para numéricos e moda para nominais.
  2. Z-score incremental (média e variância de Welford).

  Os dois são feitos em Python antes de passar cada `Instance` ao learner, sem olhar o futuro.
- **Exportação:** gravar CSV/ARFF em `data/processed/` para alimentar `capymoa.stream.ARFFStream`/`CSVStream`.

### Resultado da Fase 2 (concluída em 17/11/2026)
Para regenerar: `uv run python scripts/build_datasets.py` (cerca de 5 min; o HAI sozinho leva 2,5 min). Para testar: `uv run pytest`.

> **Correção feita na Fase 4:** os faltantes sem histórico agora recebem um valor neutro (0 em z e a 1ª categoria) em vez de `?`. O NaN inutilizava o RS_HAT_P (veja o R9). Os ARFF do aNomalies foram regenerados; os do WDT e do HAI não mudam, porque não têm faltantes.

**Saídas**
- `data/processed/<stream>.arff`: já filtrado. É a entrada do MOA via `ARFFStream`; a classe `class {0,1}` vem por último.
- `data/processed/raw/<stream>.parquet`: formato largo, em ordem e rotulado, mas *sem* os filtros, com a coluna `source` indicando o arquivo de origem. Serve ao EDA, ao KPSS (E0) e ao baseline em batch (E4), que precisam dos valores originais.
- `data/processed_manifest.json` (versionado): instâncias, atributos, prevalência, faltantes e SHA-256 de cada ARFF.

São 17 streams: `anomalies_<artefato>` (15), `wdt` e `hai`.

**Decisões de implementação**
- **Filtros aplicados uma vez, não no loop.** A imputação e o z-score são causais (a saída em t usa só 1..t) e não dependem do learner. Aplicá-los ao stream inteiro e gravar o ARFF é equivalente a filtrar cada `Instance` antes do `predict`/`train`, e o loop da Fase 4 fica mais rápido. Os testes provam a causalidade: mudar o futuro não altera a saída até t.
- **Detalhes dos filtros:**
  - **Imputação:** usa a média ou a moda dos valores *observados* antes de t; valores imputados não entram nas estatísticas.
  - **Sem histórico:** o valor continua faltante (`?` no ARFF). Isso só acontece nas primeiras leituras do `normal`: 11 valores por artefato.
  - **Z-score:** usa Welford sobre 1..t (inclui t), com desvio-padrão populacional. Desvio 0 dá z = 0.
- **Atributos nominais:**
  - estados binários viram nominais, como faria o carregador de CSV do WEKA/MOA, e isso dá uso à "moda para nominais" do plano;
  - aNomalies: bits das boias e das bombas, `{0,1}`;
  - WDT: as 28 bombas e válvulas, `{false,true}`.
- **aNomalies, 14 atributos:**
  - `s1`;
  - `s2d_1..4`: bits 0–3 do registrador 2 (boias);
  - `s3p_1..2`: bits 6–7 do registrador 3 (bombas);
  - `s4u`: o ultrassônico;
  - `s5..s10`.

  Uma instância por timestamp único, com forward-fill dentro de cada arquivo. O loader rejeita bits fora dessas posições.
- **Spoofing:** o arquivo inteiro é rotulado como anomalia (29,0 %). Bate com as 189 048 instâncias da Tabela 3.
- **Contagens finais:**
  - aNomalies: de 134 224 (`normal`) a 189 048 (`spoofing`);
  - WDT: 9 206, 40 atributos, 15,85 %;
  - HAI: 995 400, 59 atributos, 1,84 %.

**⚠ Risco para a interpretação do E1 (aNomalies): os setpoints vazam o rótulo.**
- Os registradores `s5`/`s6` valem 8000/2000 no `normal` e nos 5 arquivos de 2017. Nos **9 arquivos de 2016** valem 2000/1500: blocked_1/2, poly_2/7, wet_sensor, DoS_attack e hits_1/2/3. O CLP parece ter estado com outra configuração na época.
- Nesses 9 artefatos o rótulo é separável só pelo `s5`, o que provavelmente ajuda a explicar o MCC de 0,999 do artigo.
- O E1 mantém `s5..s10` para ser fiel ao artigo. Proposta de experimento extra (**E1b**): repetir o E1 sem `s5..s10`, ou só nos 5 artefatos de 2017, e reportar as duas versões.

## Fase 3 — Learners (`learners.py`)
As strings CLI da Tabela 2 são usadas literalmente; "200,000" vira 200000.
- **RS_TAC_ARF_ADWIN:** `meta.imbalanced.RebalanceStream -l (meta.TemporallyAugmentedClassifier -l (meta.AdaptiveRandomForest -x (ADWINChangeDetector -a 0.001) -p (ADWINChangeDetector -a 0.01)))`
- **RS_ARF_HDDM_A:** `meta.imbalanced.RebalanceStream -l (meta.AdaptiveRandomForest -l (ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) -x HDDM_A_Test -p HDDM_A_Test)`
- **RS_HAT_ADWIN:** `meta.imbalanced.RebalanceStream -l (trees.HoeffdingAdaptiveTree -e 100000 -z)`
- **RS_HAT_P:** `meta.imbalanced.RebalanceStream -l (trees.HoeffdingAdaptiveTreeClassifLeaves -a functions.Perceptron -e 100000 -z)`
- **FIHTE_ARF_HDDM_A:** `moa.learners.featureanalysis.FeatureImportanceHoeffdingTreeEnsemble -l (meta.AdaptiveRandomForest -l (ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) -x HDDM_A_Test -p HDDM_A_Test)`, com MDI
- **DDM_NB_HDDM_A:** `drift.DriftDetectionMethodClassifier -d HDDM_A_Test` (Naive Bayes como base)
- **Extra (§5.1, experimento preliminar):** kNN com SAM (`lazy.SAMkNN`). Alvo: MCC 0,989 no HAI e 0,959 no WDT.

Fixar a seed (`-s` / `random_seed`) e rodar **5 seeds** por configuração (média ± desvio). O artigo não informa seed.

### Resultado da Fase 3 (concluída em 17/11/2026)
`src/a_adc/learners.py` e `tests/test_learners.py` (17 testes; a suíte inteira tem 31 e passa).

**API**
- `make_learner(nome_ou_cli, schema, seed)` devolve um `MOAClassifier` montado a partir da string completa (via `ClassOption.cliStringToObject`). O objeto carrega `clf.spec` (nome, CLI, seed) para registrar nos resultados.
- `LEARNERS` tem as 6 strings da Tabela 2 e o SAMkNN, usadas literalmente; os testes conferem que o MOA as devolve idênticas.
- Grupos prontos: `E1_LEARNERS` (os 6) e `E2_LEARNERS` (os 4 do WDT e do HAI).
- `rs_arf_hddm_a(m, s, disable_drift, disable_background)` gera as variantes do E3. Com os defaults (`-m 60 -s 100`), o resultado é idêntico ao da Tabela 2.
- `cli_of(clf)` devolve a CLI efetiva, com os defaults resolvidos pelo MOA.

**Descoberta: a seed do CapyMOA não chegava aos learners aninhados**
- O `MOAClassifier` só chama `setRandomSeed` no componente de fora. Nos wrappers da Tabela 2, esse componente não é aleatório (RebalanceStream, FIHTE, TAC), e os aleatórios (o ARF e o Perceptron das folhas) são criados pelas opções `-l`. Resultado: seeds diferentes davam **execuções idênticas**, e as "5 seeds" teriam sido 5 cópias da mesma execução.
- Nesta versão do MOA a opção `-r` (randomSeed) também não pode ser passada pela CLI, porque o campo é `protected`.
- **Correção:** o `make_learner` percorre as `ClassOption`s e chama `setRandomSeed` em todos os classificadores aninhados antes do `prepareForUse`.
- Efeito medido no WDT, seed 1 vs. 2: as previsões mudam em 36 % (ARF), 45 % (TAC) e 99,9 % (RS_HAT_P). O RS_HAT_ADWIN e o DDM_NB são determinísticos (0 %).

**Consequência para a comparação com o artigo**
- A Tabela 2 não traz seed, então o artigo rodou com os defaults do MOA, ou seja, seed 1 em todos os componentes.
- O teste `test_seed1_equals_moa_defaults` prova que **`seed=1` reproduz exatamente essa configuração**.
- Nas tabelas, a comparação principal é com a seed 1. As seeds 2 a 5 dão o intervalo de variação (veja o R6).

**SAMkNN:** não é determinístico nem com a seed fixa. Em duas execuções idênticas no WDT, 4 de 9 206 probabilidades diferem (|Δp| até 0,16), mas nenhuma classe prevista muda. O efeito nas métricas é nulo (R10).

## Fase 4 — Avaliação (`evaluate.py`, `metrics.py`)
- **Loop prequencial:** para cada instância, `predict_proba` → registrar → `train`. Acumular a matriz de confusão global e também uma por janela de 10 000 instâncias, para as curvas.
- **"Não classificado":** instância em que o vetor de votos vem vazio ou todo zero, o que ocorre principalmente no início do stream. Contar separadamente de correto/incorreto (Tabelas 5 e 8).
- **Métricas:** κ de Cohen, MCC e MCCw (média das MCC por classe ponderada pelo suporte, como no WEKA; no caso binário é igual ao MCC), F1, Precision e Recall por classe e ponderados, tempo total e throughput (instâncias/s).
- **Agregação "overall" do aNomalies:** o artigo não deixa claro como agrega os 15 arquivos. Calcular as duas formas — soma das matrizes de confusão e média por arquivo — e reportar qual delas bate com a Tabela 4.
- **Contagem de detecções:** registrar os warnings e drifts detectados por stream, para o argumento de que menos instâncias de treino levam a menor acurácia no WDT.

### Resultado da Fase 4 (concluída em 17/11/2026)
Código: `src/a_adc/metrics.py`, `src/a_adc/evaluate.py`, `tests/test_metrics.py` e `scripts/smoke_test.py`. A suíte tem 43 testes e passa.

**API**
- `prequential(dataset, learner, seed, max_instances)` devolve um `RunResult` com a previsão de *cada* instância (int8, −1 = não classificado), os tempos de relógio e de CPU e as detecções.
- A partir dele, `metrics(convention)`, `windows(10_000)` e `to_record()` (uma linha para a tabela de resultados da Fase 5) recalculam qualquer métrica, janela ou convenção sem rodar de novo.
- `metrics.aggregate(..., "sum" | "mean")` dá as duas agregações "overall" do aNomalies.

**Convenções**
- **Não classificado:** o `predict_proba` do CapyMOA devolve `None` quando os votos vêm vazios, não finitos ou todos zero.
- A convenção principal é a **"weka"**: o não classificado fica fora da matriz e é reportado à parte, como nas Tabelas 5 e 8. O R11 indica que o artigo usou o WEKA.
- A convenção **"moa"** conta o não classificado como classe 0. O `to_record()` grava o κ nas duas convenções.
- Divisões 0/0: MCC, precisão, recall e F1 valem 0; κ vale NaN (por exemplo, no artefato `normal`, que só tem a classe 0).

**Detecções**, lidas por reflexão nos campos internos do MOA:
- ARF: drifts e warnings somados nas árvores;
- HAT: árvores alternativas criadas, podadas e trocadas;
- DDM: `changeDetected` e `warningDetected`;
- RebalanceStream: qual dos 4 modelos internos vota (`rs_model_in_use`);
- todos: `training_instances` do modelo mais interno. O NB do DDM_NB termina o WDT treinado com só 28 instâncias, o que sustenta o argumento do artigo.

**Verificações 1 e 2 do plano**
- **Sanidade das métricas:**
  - κ, MCC, precisão, recall e F1 (por classe e ponderados) iguais aos do scikit-learn;
  - MCCw = MCC no caso binário;
  - classe majoritária (`functions.MajorityClass`) dá MCC = κ = 0;
  - κ na convenção "moa" igual ao `BasicClassificationPerformanceEvaluator` do MOA.
- **Smoke test:** os 6 learners rodam e dão métricas no intervalo. Ele revelou o bug do NaN no RS_HAT_P (R9), já corrigido.

**Primeira comparação com o artigo: WDT, seed 1**

| Learner | κ nosso | κ artigo | Δκ | MCCw nosso | MCCw artigo |
|---|---|---|---|---|---|
| RS_ARF_HDDM_A | 0,9413 | 0,9332 | +0,008 | 0,941 | 0,933 |
| FIHTE_ARF_HDDM_A | 0,9413 | 0,9332 | +0,008 | 0,941 | 0,949 (erro de digitação) |
| RS_TAC_ARF_ADWIN | 0,9607 | 0,9486 | +0,012 | 0,961 | 0,949 |
| DDM_NB_HDDM_A | 0,9282 | 0,9245 | +0,004 | 0,928 | 0,925 |
| SAMkNN (§5.1) | 0,9621 | — | — | 0,962 | 0,959 (MCC) |

- Três dos quatro estão dentro da tolerância de 0,01; o RS_TAC fica em +0,012.
- O ranking é preservado: RS_TAC > RS_ARF = FIHTE > DDM_NB.
- RS_ARF e FIHTE dão o mesmo κ, como no artigo. Com os limites default (−1), o RebalanceStream fica no modelo base (`rs_model_in_use = 0`) e não altera as previsões.

**Vazão** (instâncias/s): ARF ~400 no WDT (40 atributos) e ~3 000 no aNomalies (14 atributos); HAT, HAT_P e DDM_NB entre 13 000 e 18 000. **Estimativa para a Fase 5**, com 1 processo:
- aNomalies: ~45 min por seed (6 learners × 15 artefatos);
- HAI: ~3 h por seed (4 learners do E2, ARF ~300 inst/s com 59 atributos);
- tuning do E3: mais de 20 configurações de ~1 h cada.

A máquina tem 8 CPUs lógicas, então a Fase 5 deve rodar execuções em paralelo, cada uma com sua JVM, e retomar de onde parou.

## Fase 5 — Experimentos (`configs/experiments.yaml`, `scripts/run_experiments.py`)
| ID | O quê | Saída alvo |
|---|---|---|
| E0 | KPSS (`statsmodels.tsa.stattools.kpss`, `regression='ct'`) no comportamento normal do aNomalies; esperado p > 0,05 | §4.1 |
| E1 | aNomalies: 15 streams × 6 classificadores | Tabelas 4 e 5, Figs. 11 e 12 |
| E1b | E1 sem os setpoints `s5..s10`, que vazam o rótulo em 9 artefatos (veja a Fase 2) | robustez do resultado do aNomalies |
| E2 | WDT e HAI × {RS_ARF_HDDM_A, FIHTE, RS_TAC_ARF_ADWIN, DDM_NB}, com mFeaturesMode = 60 (ARF `-m 60`, modo percentual, o padrão) | Tabelas 7, 8 e 10, Fig. 13 |
| E3 | Tuning do RS_ARF_HDDM_A no HAI: `-m` ∈ {10, 20, 30, 40, 50, 60}, nº de árvores `-s` ∈ {10, 50, 100}, e variantes com a detecção de drift desligada (`-u`) e com o background learner desligado (`-q`, que na prática desliga o uso do warning) | MCCw de 0,981 para 0,987 e erros de 0,07 % para 0,0474 % |
| E4 | Baseline em batch estilo SPEAR (ref. 76): super learner (`StackingClassifier` com RF, ExtraTrees, GB, kNN, LR e meta-learner LR), parâmetros padrão, features de janela deslizante de 10 s, avaliado por holdout/CV | Tabela 9, Figs. 14 e 15 (F1A/RecallA ≈ 0,990) |
| E5 | `stream_to_offline` ligado vs. desligado: diferença de tempo de execução e integridade do dataset gerado (contagem de linhas e hash) | §4.4, §5.2 |
| E6 | SAMkNN no WDT e no HAI | §5.1 |
| E7 | Sensibilidade às decisões da replicação: (a) bits nominais vs. numéricos 0/1 no aNomalies e booleanos do WDT; (b) spoofing rotulado inteiro vs. só onde difere do normal; (c) MOA 2024.07 vs. `moa.jar` 2021.07 nos 6 learners, num subconjunto (WDT e 3 artefatos do aNomalies); 1 seed cada | Seção **Riscos**: mostra se um desvio vem de uma decisão nossa |

No E4, reportar também os números publicados do SPEAR, já que a reimplementação é aproximada: o artigo não descreve os base learners.

### Resultado da Fase 5 (em andamento desde 17/11/2026)
**Infraestrutura**
- **Grade:** `configs/experiments.yaml` define E1, E1b, E2, E3, E6 e E7a.
- **Execução:** `uv run python scripts/run_experiments.py` expande a grade em **500 jobs** únicos e executa em paralelo, um processo e uma JVM por job.
  - Cada job grava `results/runs/<dataset>/<rótulo>__s<seed>.npz` (as previsões de todas as instâncias) e `.json` (métricas e metadados).
  - Jobs compartilhados entre experimentos rodam uma vez (ex.: `hai RS_ARF_HDDM_A s1` serve ao E2 e ao E3).
  - Jobs já concluídos são pulados, então dá para interromper e retomar.
  - `--dry-run` lista os jobs e a estimativa de tempo.
- **Coleta:** `... run_experiments.py collect` gera `results/runs.parquet` (um run por linha) e `results/windows.parquet` (janelas de 10 000 instâncias, para as figuras).
- **Seeds e paralelismo:**
  - os learners determinísticos (RS_HAT_ADWIN e DDM_NB_HDDM_A) rodam só com a seed 1;
  - **4 workers** (os 4 núcleos físicos), com `-Xmx2500m` por JVM;
  - a estimativa é de ~21 h de CPU, ou ~5 h de relógio.
- **Memória:** a máquina tem 16 GB, e o VS Code e o Edge ocupam ~7 GB. O arquivo de paginação é gerenciado pelo Windows. Se um job falhar por memória, ele fica registrado em `*.failed.txt` e basta rodar de novo.
- **Variantes dos datasets** (`datasets.load("<base>@<variante>")`, geradas pelo `build_datasets.py`):
  - `@nosetpoints` (E1b);
  - `@numeric` (E7a);
  - `@difflabel` (E7b, dispensado; veja o R3).

  Os parquets agora guardam a coluna `time`, usada pelo E4.

**E0 (KPSS, `scripts/e0_kpss.py` → `results/e0_kpss.csv`): o artigo é confirmado só em parte**
- No ultrassônico `s4u`, o único sensor contínuo do `normal`, o KPSS com tendência (`regression='ct'`, como no artigo) dá **estatística 0,166 e p = 0,033**. Isso **rejeita** a estacionariedade em torno de tendência a 5 %, por pouco (o valor crítico é 0,146).
- Sem tendência (`'c'`), o `s4u` é estacionário (p ≥ 0,10).
- Os bits das boias e das bombas dão resultados mistos.
- Registrar como desvio: o artigo não diz em qual série, nem com quantos lags, fez o teste.

**E4 (baseline SPEAR):**
- Código em `src/a_adc/baseline_batch.py` e `scripts/e4_baseline_batch.py`.
- As Figs. 14–15 ("ataques individuais") e a Tabela 9 indicam que o SPEAR foi avaliado no **aNomalies**.
- Features: valores atuais mais média, desvio, mínimo e máximo numa janela móvel causal de 10 s, que recomeça a cada arquivo de origem (70 features).
- Modelo: `StackingClassifier` com RF, ExtraTrees, HistGradientBoosting (no lugar do GradientBoosting clássico, que levaria horas), kNN e LR, meta-learner LR, parâmetros padrão.
- Avaliação: holdout estratificado 70/30 por artefato; F1A e RecallA por artefato e "overall" (soma das matrizes).
- **Roda depois da grade**, para ter todos os núcleos livres.

**E5 (Stream_to_offline):**
- Código em `src/a_adc/stream_to_offline.py`, com a opção `offline_path` em `prequential`, e `scripts/e5_stream_to_offline.py`.
- A cópia gravada instância a instância é **idêntica ao ARFF de origem**: mesmo SHA-256 da seção `@data` no WDT e no aNomalies (`tests/test_stream_to_offline.py`), e o MOA consegue relê-la.
- A medição do custo de tempo **roda depois da grade**, com a máquina livre.

**E7b:** dispensado (R3 resolvido).

**E7c (MOA 2021.07, a versão do artigo): pronto para rodar**
- **Origem:** o usuário baixou a distribuição oficial em `moa-release-2021.07.0/` (fora do git).
- **Verificação do `lib/moa.jar`:**
  - `pom.properties` com `version=2021.07.0`, compilado em 19/07/2021 pela equipe do MOA;
  - todas as classes da Tabela 2 presentes;
  - SHA-256 `d7b66d19b2765acf21311031e729b210cbcded063913836333eb5de25a31cd1d`, SHA-1 `b4ef6838a0d6393a4d2e6680f04640c52344164f`.
- **Por que não basta trocar o JAR:** o CapyMOA 0.15 importa classes que não existem no 2021.07 (`moa.classifiers.predictioninterval`).
- **Solução (`src/a_adc/moa_runtime.py`):** um classpath em camadas.
  - Primeiro vem o `moa.jar` 2021.07, cujo manifesto puxa as dependências da mesma pasta, inclusive o Weka 3.9.2. Depois vem o JAR do CapyMOA, só como reserva.
  - **Conferido:** todas as classes usadas pelos learners vêm do 2021.07 (RebalanceStream, TAC, ARF, ARFHoeffdingTree, HAT, HATClassifLeaves, Perceptron, FIHTE, DDM, NaiveBayes, HDDM_A, ADWIN, SAMkNN, `ArffFileStream`, `DenseInstance`, `ClassOption`, `weka.core.Utils`). Do JAR novo vêm só as classes ausentes no 2021.07, que os learners não usam.
  - Como ativar: a variável `A_ADC_MOA_JAR=<moa.jar>` ou a chave `moa:` de um experimento no YAML.
  - Testes: `tests/test_moa_runtime.py`.
- **Teste de compatibilidade no 2021.07:**
  - as 7 strings e a variante do E3 rodam (`A_ADC_MOA_JAR=... uv run python scripts/check_moa_compat.py`);
  - as opções (letras, nomes, defaults) do ARF, do ARFHoeffdingTree, do RebalanceStream, do TAC e da HAT são idênticas às do 2024.07.
- **Diferença de comportamento encontrada:**
  - com **1 atributo por árvore** (`-m` pequeno num stream de 3 atributos), o ARF do 2021.07 acerta 63,8 % no SEA, contra 86,0 % no 2024.07. O tamanho do subespaço é o mesmo (1) nas duas versões, então a diferença é de implementação, provavelmente uma correção posterior no ARF;
  - com `-m 60` (2 atributos), as duas ficam próximas (85,0 % vs. 86,4 %);
  - no HAI, o `-m 10` dá 5 atributos por árvore, mas ainda vale medir: o MCC de 0,987 do E3 vem justamente do `-m 10` no 2021.07.
- **Grade:** os experimentos `E7c` (6 learners no WDT e em 3 artefatos do aNomalies) e `E7c_hai` (RS_ARF_HDDM_A com `-m 60` e `-m 10` no HAI), com seed 1, somam 26 jobs. Os resultados vão para `results/runs/<dataset>/<rótulo>__s1__moa2021.07.*`, e cada `.json` registra o `moa_version` usado.

**Execução (17–18/11/2026):** 526 jobs, 0 falhas, 5h37 com 4 workers e o agente SizeOf (R12). `collect` → `results/runs.parquet` e `results/windows.parquet`; `scripts/compare_paper.py [--variants]` → `results/comparison.csv`.

**Comparação com o artigo (seed 1; tolerância 0,01)**

| Alvo | Nosso | Artigo | Veredito |
|---|---|---|---|
| T4 aNomalies, κ "overall" (soma das matrizes): RS_ARF, FIHTE, RS_TAC, DDM_NB | 0,9999 em todos | 0,9980–0,9988 | **Replica** (Δ ≤ +0,002) |
| T4 RS_HAT_ADWIN | 0,9988 | 0,9739 | Fora (+0,025): o nosso é melhor |
| T4 RS_HAT_P | 0,9974 | **0,2445** | **Não replica** (o artigo tem 13,8 % de erros; o nosso 0,04 %) |
| T5 aNomalies, % não classificado / incorreto | 0,0007–0,0046 / 0,0015–0,039 | 0,0007–0,0052 / 0,0028–13,8 | Replica, exceto o RS_HAT_P |
| T9 (A-ADC) F1A / RecallA no aNomalies | 0,9999 / 0,9998 | 0,998–0,999 / 0,996–0,998 | **Replica** |
| T7 WDT κ: RS_ARF, FIHTE, DDM_NB | 0,9413, 0,9413, 0,9282 | 0,9332, 0,9332, 0,9245 | **Replica** |
| T7 WDT κ: RS_TAC | 0,9607 (seeds: 0,9654 ± 0,0033) | 0,9486 | Fora por pouco (+0,012) |
| T10 WDT, recall e F1 por classe | todos | todos | **Replica** (Δ ≤ 0,01) |
| T7 HAI κ: os 4 learners | 0,9827 / 0,9827 / 0,9905 / 0,9852 | 0,9809 / 0,9809 / 0,9862 / 0,9845 | **Replica**, com o mesmo ranking (RS_TAC > DDM_NB > RS_ARF = FIHTE) |
| T8 HAI e WDT, % incorreto | dentro de ±0,4 p.p. | | Replica; o nosso % de não classificados é sempre um pouco menor |
| E3: o `-m 10` melhora o RS_ARF no HAI para 0,987 | 0,9753 (2024.07); **0,9797 no MOA 2021.07** (com `-m 60`: 0,9790) | 0,987 | **Não replica.** No 2021.07 a direção bate (+0,0007), mas a magnitude não. Nenhuma das 21 configurações passa de 0,9828 (`m60_s50`). Entre seeds, o `-m 60` varia de 0,9771 a 0,9827 |
| E6 SAMkNN, MCC | WDT 0,9621; HAI **0,9596** | 0,959; 0,989 | WDT replica; HAI não (−0,029) |

- **R7 resolvido:** o "overall" do artigo é a **soma das matrizes**. A média por arquivo dá MCCw ≈ 0,93, porque o artefato `normal` tem MCC 0 (só uma classe).
- **E1b (sem setpoints, R4):** o κ cai no máximo 0,0001 nos learners do A-ADC (0,9999 → 0,9998) e 0,007 no RS_HAT_P. O vazamento **não** explica o 0,999: as anomalias são fáceis mesmo sem os setpoints.
- **E7a (bits numéricos, R1):** no RS_HAT_P o κ cai de 0,9997 para **0,8729** nos 3 artefatos, e no DDM_NB do WDT de 0,928 para 0,900. É o único fator testado que move o RS_HAT_P na direção do artigo. Hipótese para a Fase 6: o artigo usou atributos numéricos e/ou sem padronização, e o Perceptron das folhas sofreu com isso.
- **E7c (MOA 2021.07, R2):** idêntico ao 2024.07 nos 3 artefatos em todos os learners. No WDT a diferença é pequena (RS_ARF 0,9444 vs. 0,9413; RS_TAC 0,9625 vs. 0,9607), e o 2021.07 não aproxima do artigo. No HAI o `-m 60` cai para 0,9790, ainda dentro da tolerância. **A versão do MOA não explica as divergências**, salvo a direção do E3.
- **E7d (investigação do RS_HAT_P, 18/11/2026):** variantes `@numeric`, `@noscale` (só imputação, sem z-score) e `@numeric+noscale` nos 15 artefatos. Os 3 learners rápidos rodaram com seed 1: 126 jobs em 12 min. Resultados no "overall" (κ / % incorreto):

  | Learner | Base | `@numeric` | `@noscale` | `@numeric+noscale` | Artigo |
  |---|---|---|---|---|---|
  | RS_HAT_P | 0,9974 / 0,04 | 0,8999 / 1,41 | **0,0000 / 8,27** | 0,0000 / 8,27 | **0,2445 / 13,79** |
  | RS_HAT_ADWIN | 0,9988 / 0,02 | 0,9999 / 0,002 | 0,9999 / 0,002 | 0,9999 / 0,002 | 0,9739 / 0,06 |
  | DDM_NB_HDDM_A | 0,9999 / 0,002 | 0,9995 / 0,007 | 0,9999 / 0,002 | 0,9990 / 0,015 | 0,9988 / 0,003 |

  - **O RS_HAT_P é extremamente sensível à representação da entrada**, ao contrário dos outros dois:
    - com z-score e bits nominais: 0,997;
    - com bits numéricos: 0,90, com quedas fortes por artefato (DoS_attack −0,001; high_blocked 0,63; second_blocked 0,75);
    - **sem padronização: colapsa**. O κ dá 0 e ele prevê sempre "normal"; o erro de 8,27 % é a prevalência. Isso é coerente com o Perceptron das folhas saturado por valores brutos como 9 805 no ultrassônico.
  - O 0,2445 do artigo fica **entre** esses extremos, e os 13,8 % de erros indicam que o modelo também errava nos normais. A explicação mais provável é que a entrada efetiva do Perceptron no pipeline do artigo **não estava padronizada como descrito**, ou estava parcialmente. Isso é coerente com o R11: a semântica do filtro incremental do WEKA é desconhecida, e um Standardize com estatísticas de um lote inicial, por exemplo, deixaria a escala errada depois da troca para o arquivo de anomalia. O valor exato não é reproduzível sem conhecer esse filtro.
  - **Consequência para o artigo:** a conclusão de que o RS_HAT_P é "inferior e não escala" (§5.1) parece vir do pré-processamento, não do learner. Com a entrada padronizada ele fica par com os outros.
  - **O RS_HAT_ADWIN continua sem explicação:** nenhuma variante o leva para baixo (todas dão 0,9999 contra 0,9739). Registrar como divergência aberta.
- **E4 (baseline SPEAR em batch, `results/e4_baseline_batch.csv`):** "overall" (soma das matrizes) **F1A 0,9885 / RecallA 0,9862**, contra 0,990 / 0,990 publicados: **replica** (Δ −0,002 / −0,004). Os artefatos mais difíceis são `plastic_bag` (0,972), `bad_conection` (0,994) e `spoofing` (0,994). A conclusão da Tabela 9 se mantém: o A-ADC (0,9999) supera o batch (0,9885).
- **E5 (stream_to_offline, `results/e5_stream_to_offline.csv`, 3 repetições, máquina livre):** a cópia sai íntegra em todos os casos. O custo é de **~0,14 ms por instância**:
  - **+15 a 17 %** no tempo do RS_ARF;
  - **+83 a 165 %** no DDM_NB, que é rápido, então o custo fixo pesa mais.

  O artigo diz "sem diferença significativa". Isso vale para os learners pesados, não para os leves. Parte do custo vem da nossa escrita em Python via JPype, instância por instância; no MOA nativo deve ser menor. Registrar como desvio parcial.
- **Em resumo:** os números centrais do A-ADC replicam em todas as tabelas (aNomalies, WDT, HAI e F1/Recall). Não replicam: o RS_HAT_P e o RS_HAT_ADWIN no aNomalies, a melhora do tuning do E3 e o SAMkNN no HAI. O RS_TAC no WDT fica no limite.

## Fase 6 — Relatório

### Resultado da Fase 6 (18/11/2026)
- **`src/a_adc/report.py`:** é a fonte única dos valores publicados e da agregação "overall". Gera as tabelas "artigo vs. nosso" (com Δ e veredito) e as figuras. Testes em `tests/test_report.py`.
- **Saídas:**
  - `scripts/make_report.py` → `results/tables/*.md` e `*.csv` (14 tabelas, com vírgula decimal) e `results/figures/*.png`;
  - figuras 11 a 15, mais duas extras: a grade do E3 e o RS_HAT_P do E7d;
  - os notebooks `02_tables.ipynb` e `03_figures.ipynb` só chamam o módulo e foram executados com as saídas embutidas;
  - o `compare_paper.py` passou a importar as constantes do módulo.
- **Figuras:**
  - o artigo não publica os valores por trás delas, então são reconstruções com os nossos resultados, e a comparação numérica fica nas tabelas;
  - a Fig. 11 é um mapa de calor (artefato × learner);
  - na Fig. 12 o RS_ARF e o FIHTE aparecem num painel só, porque são idênticos em todos os 108 pares de runs;
  - paleta categórica validada (3 cores, todos os pares; skill dataviz), com marcadores de formas diferentes e legendas.
- **[RELATORIO.md](RELATORIO.md):** resumo, tabelas, figuras, sensibilidade, desvios e como reproduzir. O README remete a ele.
- **Testes:** 64 passam.

Itens planejados originalmente para esta fase, todos feitos:
- O `notebooks/02_tables.ipynb` gera cada tabela do artigo lado a lado com a nossa (coluna Δ).
- O `03_figures.ipynb` gera as figuras 11 a 15.
- O `README.md` lista os desvios e ambiguidades encontrados:
  - "RS" aparece como *Rebalance Stream* e também como *Random Subset*;
  - a coluna de labels da Tabela 6 parece desalinhada;
  - a Tabela 7 mostra κ 0,9332 e MCC 0,949 para o FIHTE no WDT, o que parece erro de digitação;
  - o intervalo de relatório aparece como 1 000 e como 10 000 instâncias;
  - a legenda da Fig. 7 diz "A-CAYDN";
  - a versão do MOA é diferente: 2024.07.2-SNAPSHOT (via CapyMOA 0.15.1) em vez de 2021.07, com as mesmas opções e defaults da Tabela 2;
  - o FIHTE emite o aviso de `getSubClassifiers()` com o ARF, sem efeito nas importâncias;
  - as seeds são diferentes;
  - a seleção de arquivos do HAI e do WDT: WDT sem o `phy_att_4`; HAI com 995 400 linhas em vez de 999 000;
  - a montagem dos artefatos do aNomalies (normal + anomalia, um timestamp por instância) e a rotulagem do spoofing;
  - a representação dos atributos (bits como nominais, 14 atributos no aNomalies) e o tratamento de faltantes sem histórico;
  - os setpoints `s5`/`s6`, que separam sozinhos normal e anomalia em 9 dos 14 artefatos do aNomalies.

## Verificação
1. **Smoke test:** rodar os 6 learners nas primeiras 20 000 linhas de um arquivo do aNomalies; tudo deve executar e as métricas devem estar em [−1, 1].
2. **Sanidade das métricas:**
   - comparar `metrics.py` com `sklearn.metrics` (`matthews_corrcoef`, `cohen_kappa_score`, `f1_score`) na mesma matriz de confusão;
   - um classificador de classe majoritária (`NoChange`/`MajorityClass`) deve dar MCC ≈ 0 e κ ≈ 0;
   - conferir o κ do CapyMOA contra o `BasicClassificationPerformanceEvaluator` do próprio MOA.
3. **Sem vazamento:** testar que o z-score e a imputação só usam estatísticas do passado. Embaralhar o futuro não deve mudar a saída da instância t.
4. **Critério de replicação:** |ΔMCC| ≤ 0,01 e |Δκ| ≤ 0,01 em relação às Tabelas 4, 7 e 9. O ranking dos classificadores deve se manter: RS_HAT_P o pior no aNomalies, RS_TAC o melhor no HAI, e o tuning do E3 deve melhorar o HAI.
5. **Rodada completa:** `python scripts/run_experiments.py --config configs/experiments.yaml` seguido dos notebooks 02 e 03, gerando todas as tabelas e figuras a partir de `results/`.
