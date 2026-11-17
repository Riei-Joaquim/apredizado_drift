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

Situação atual (17/11/2026): **Fase 0 concluída** (veja os aprendizados abaixo). O ambiente está pronto em `.venv` e o teste de compatibilidade passou. O próximo passo é a Fase 1, com o download dos datasets. O texto extraído do artigo está em `C:\Users\RieiR\AppData\Local\Temp\claude\97e7697bf7e8d11a\e61f9e26-ef84-4d35-b273-78c6295ab859\scratchpad\paper.txt`.

## Estrutura do projeto (nova, em `d:\apredizado_drift\`)
```
references/                  (PDF, já existe)
data/raw/{anomalies,wdt,hai}/   downloads originais (não versionar)
data/processed/              CSV/ARFF ordenados por tempo, label binário
src/a_adc/
  datasets.py      loaders + transformação de cada dataset
  preprocess.py    seleção de atributos, z-score online, imputação média/moda
  learners.py      fábrica com as strings CLI da Tabela 2 (MOAClassifier wrapper)
  evaluate.py      loop prequencial, janelas de 10 000 instâncias, tempo
  metrics.py       κ, MCC (e MCCw), F1/Recall por classe, % correto/incorreto/não classificado
  stream_to_offline.py  grava as instâncias em ARFF/CSV conforme chegam
  baseline_batch.py     super learner estilo SPEAR (scikit-learn)
configs/experiments.yaml     datasets × classificadores × seeds × hiperparâmetros
scripts/check_moa_compat.py  teste de compatibilidade da Fase 0 (já existe)
scripts/run_experiments.py   executa e grava results/*.parquet
notebooks/01_eda_kpss.ipynb, 02_tables.ipynb, 03_figures.ipynb
results/, README.md (desvios documentados)
pyproject.toml + uv.lock     dependências (já existem; substituem o requirements.txt)
```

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

## Fase 2 — Pré-processamento (`datasets.py`, `preprocess.py`)
- **aNomalies:** cada um dos 15 arquivos é um stream separado. O arquivo vem em formato longo: `timestamp`, uma única feature `Register` com o id do registrador e o valor. Transformar para formato largo, uma coluna por registrador (s1…s10, com s2d = boias discretas por bit, s3p = bombas, s4u = ultrassônico), alinhado no tempo, conforme a §4.1. Label binário: 0 = normal, 1 = qualquer anomalia.
- **WDT/HAI:** ordenar por timestamp, remover o timestamp e os rótulos auxiliares (no HAI: `attack_P1..P3`). Manter só os valores de sensores e atuadores, que é a "seleção por conhecimento especialista". Label binário.
- **Filtros online, aplicados na ordem da Fig. 6:**
  1. Imputação de faltantes: média corrente para numéricos e moda para nominais.
  2. Z-score incremental (média e variância de Welford).

  Os dois são feitos em Python antes de passar cada `Instance` ao learner, sem olhar o futuro.
- **Exportação:** gravar CSV/ARFF em `data/processed/` para alimentar `capymoa.stream.ARFFStream`/`CSVStream`.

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

## Fase 4 — Avaliação (`evaluate.py`, `metrics.py`)
- **Loop prequencial:** para cada instância, `predict_proba` → registrar → `train`. Acumular a matriz de confusão global e também uma por janela de 10 000 instâncias, para as curvas.
- **"Não classificado":** instância em que o vetor de votos vem vazio ou todo zero, o que ocorre principalmente no início do stream. Contar separadamente de correto/incorreto (Tabelas 5 e 8).
- **Métricas:** κ de Cohen, MCC e MCCw (média das MCC por classe ponderada pelo suporte, como no WEKA; no caso binário é igual ao MCC), F1, Precision e Recall por classe e ponderados, tempo total e throughput (instâncias/s).
- **Agregação "overall" do aNomalies:** o artigo não deixa claro como agrega os 15 arquivos. Calcular as duas formas — soma das matrizes de confusão e média por arquivo — e reportar qual delas bate com a Tabela 4.
- **Contagem de detecções:** registrar os warnings e drifts detectados por stream, para o argumento de que menos instâncias de treino levam a menor acurácia no WDT.

## Fase 5 — Experimentos (`configs/experiments.yaml`, `scripts/run_experiments.py`)
| ID | O quê | Saída alvo |
|---|---|---|
| E0 | KPSS (`statsmodels.tsa.stattools.kpss`, `regression='ct'`) no comportamento normal do aNomalies; esperado p > 0,05 | §4.1 |
| E1 | aNomalies: 15 streams × 6 classificadores | Tabelas 4 e 5, Figs. 11 e 12 |
| E2 | WDT e HAI × {RS_ARF_HDDM_A, FIHTE, RS_TAC_ARF_ADWIN, DDM_NB}, com mFeaturesMode = 60 (ARF `-m 60`, modo percentual, o padrão) | Tabelas 7, 8 e 10, Fig. 13 |
| E3 | Tuning do RS_ARF_HDDM_A no HAI: `-m` ∈ {10, 20, 30, 40, 50, 60}, nº de árvores `-s` ∈ {10, 50, 100}, e variantes com a detecção de drift desligada (`-u`) e com o background learner desligado (`-q`, que na prática desliga o uso do warning) | MCCw de 0,981 para 0,987 e erros de 0,07 % para 0,0474 % |
| E4 | Baseline em batch estilo SPEAR (ref. 76): super learner (`StackingClassifier` com RF, ExtraTrees, GB, kNN, LR e meta-learner LR), parâmetros padrão, features de janela deslizante de 10 s, avaliado por holdout/CV | Tabela 9, Figs. 14 e 15 (F1A/RecallA ≈ 0,990) |
| E5 | `stream_to_offline` ligado vs. desligado: diferença de tempo de execução e integridade do dataset gerado (contagem de linhas e hash) | §4.4, §5.2 |
| E6 | SAMkNN no WDT e no HAI | §5.1 |

No E4, reportar também os números publicados do SPEAR, já que a reimplementação é aproximada: o artigo não descreve os base learners.

## Fase 6 — Relatório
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
  - a seleção de arquivos do HAI e do WDT.

## Verificação
1. **Smoke test:** rodar os 6 learners nas primeiras 20 000 linhas de um arquivo do aNomalies; tudo deve executar e as métricas devem estar em [−1, 1].
2. **Sanidade das métricas:**
   - comparar `metrics.py` com `sklearn.metrics` (`matthews_corrcoef`, `cohen_kappa_score`, `f1_score`) na mesma matriz de confusão;
   - um classificador de classe majoritária (`NoChange`/`MajorityClass`) deve dar MCC ≈ 0 e κ ≈ 0;
   - conferir o κ do CapyMOA contra o `BasicClassificationPerformanceEvaluator` do próprio MOA.
3. **Sem vazamento:** testar que o z-score e a imputação só usam estatísticas do passado. Embaralhar o futuro não deve mudar a saída da instância t.
4. **Critério de replicação:** |ΔMCC| ≤ 0,01 e |Δκ| ≤ 0,01 em relação às Tabelas 4, 7 e 9. O ranking dos classificadores deve se manter: RS_HAT_P o pior no aNomalies, RS_TAC o melhor no HAI, e o tuning do E3 deve melhorar o HAI.
5. **Rodada completa:** `python scripts/run_experiments.py --config configs/experiments.yaml` seguido dos notebooks 02 e 03, gerando todas as tabelas e figuras a partir de `results/`.
