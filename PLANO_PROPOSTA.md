# Plano de execução: o papel do detector de drift no A-ADC

**Base:** a replicação já feita neste repositório ([RELATORIO.md](RELATORIO.md), [PLANO_REPLICACAO.md](PLANO_REPLICACAO.md)). O código, os dados processados e os 652 runs dela são reaproveitados.

## Contexto

A proposta pergunta se o desempenho do RS_ARF_HDDM_A depende do detector de drift (Q1), se ele se mantém no HAI 23.05 (Q2) e se os alarmes dos detectores coincidem com os ataques (Q3). O desenho tem três fases:
- **Referência:** aNomalies, WDT e HAI 20.07, com a configuração do artigo.
- **Exploração no WDT:** o original, sem detector e 4 detectores alternativos, com 3 seeds.
- **Confirmação no HAI 20.07 e no HAI 23.05:** o original, sem detector e os 2 melhores da exploração, com 3 seeds.

As métricas são de classificação (MCC, F1 e Recall da anomalia, Kappa-M e Kappa-Temporal), do detector (nº de drifts, atraso e alarmes fora dos ataques) e de custo.

Este plano mantém esse desenho. O que muda vem do que a replicação já mostrou, descrito a seguir. Cada desvio da proposta está marcado e reunido em "Decisões para a equipe".

## O que a replicação já mostrou e o que isso muda

| # | Achado (medido na replicação) | Consequência para o projeto |
|---|---|---|
| L1 | **A Referência já está feita.** O RS_ARF_HDDM_A replica o artigo: MCC 0,9999 no aNomalies, 0,9413 no WDT e 0,9827 no HAI 20.07, com seed 1 | A fase de Referência reaproveita os runs. Só refazemos o que precisa de instrumentação nova (L5) |
| L2 | **O RebalanceStream é inerte.** Com os limites padrão ele nunca troca de modelo (`rs_model_in_use = 0`), e o FIHTE e o RS_ARF dão previsões idênticas nos 108 pares de runs | O "método base" é, na prática, ARF + HDDM_A. Q1 compara detectores dentro do ARF. Uma verificação barata confirma que tirar o RebalanceStream não muda nada (Fase 3) |
| L3 | **O warning da Tabela 2 é uma cópia do drift.** Com `-p HDDM_A_Test` igual ao `-x`, os warnings coincidem com os drifts (926 = 926 no HAI) e o `-q` (sem background learner) dá **resultado idêntico** ao padrão | Na configuração do artigo, o mecanismo de *background tree* do ARF não atua. Para trocar só o detector, as alternativas usam o mesmo detector em `-x` e em `-p`, como no artigo. Uma variante extra testa o HDDM_A com um warning de verdade (Fase 4) |
| L4 | **Sem detector, a diferença é pequena.** No HAI, seed 1, o `-u` dá MCC 0,9791 contra 0,9827 (Δ −0,0036), e o desvio entre seeds do original é 0,0027 (5 seeds: 0,977 a 0,983) | Q1 mede efeitos do tamanho do ruído entre seeds, então a regra de decisão precisa ser fixada antes de rodar (veja "Regras de decisão"). No WDT, que custa ~1 min por run, usamos mais seeds |
| L5 | **Os runs da replicação não guardam *quando* houve drift**, só as contagens finais. O ARF expõe, por árvore, `lastDriftOn` e `lastWarningOn` (a instância do último evento) e contadores | Q3 exige refazer os runs com um registro de eventos. Basta consultar esses campos a cada *k* instâncias para recuperar o instante exato |
| L6 | **A contagem de drifts varia muito com a seed:** de 413 a 926 no HAI e de 553 a 891 no WDT | O nº de drifts é reportado como média ± desvio, nunca a partir de uma seed só |
| L7 | **O Kappa-Temporal é fortemente negativo** com rótulo imediato: −55,8 no HAI, −2,1 no WDT e −2 a −4 no aNomalies. O classificador trivial "repete o rótulo anterior" acerta 99,992 % no HAI. O Kappa-M é informativo: 0,75 no HAI e 0,88 no WDT | Isso confirma com números a 4ª lacuna da proposta, e o κ_T vai ser negativo para *todos* os modelos. Para ainda separar os modelos, propomos uma avaliação com **rótulo atrasado** (extensão E-delay) e o baseline `NoChange` em todos os datasets |
| L8 | **O aNomalies satura:** todos os learners do A-ADC ficam ≥ 0,999, mesmo sem os setpoints. Cada artefato tem **um** bloco de ataque, que começa na emenda entre o arquivo normal e o de anomalia (um drift artificial) | ~~O aNomalies fica só na Referência~~ **A equipe rejeitou a D5:** o aNomalies entra na Exploração (seeds 1–3), mas não decide a seleção. No Q3 ele é o único dataset sem fim de ataque (cada bloco vai até o fim do stream), e o início coincide com a emenda (veja a Fase 4) |
| L9 | **Custo medido:** ARF no WDT ~53 s de CPU por run; no HAI 20.07 ~35 min de CPU (~500 inst/s), com ~2 GB de RAM por JVM e 4 workers em paralelo | O orçamento das fases está em "Custo". O HAI 23.05 deve custar ~1,7× o 20.07 por run (+19 % de instâncias, 86 vs. 59 atributos) |
| L10 | **O pré-processamento muda muito o resultado de alguns learners** (o RS_HAT_P vai de 0,997 a 0 sem z-score), mas o ARF é robusto (≤ 0,009) | O HAI 23.05 passa pelo mesmo pipeline online (imputação + z-score). Não é preciso explorar o pré-processamento para o ARF |
| L11 | **Medir tempo com a máquina carregada distorce o resultado** (E5). A memória do modelo só é medida certo com o agente SizeOf e os `--add-opens` (R12) | O custo é medido num passe dedicado, com a máquina livre. **A Fase 0 mostrou que nem o tempo de CPU escapa do paralelismo** (~2,8× com 4 workers). A memória vem do `measureByteSize` do MOA, já ativo em todo job |

## Dados

| Dataset | Instâncias | Atributos | Ataques (blocos) | Duração dos blocos | Prevalência | Situação |
|---|---|---|---|---|---|---|
| WDT | 9 206 | 40 | 28 | mediana 46 instâncias (1 a 147) | 15,9 % | processado |
| HAI 20.07 | 995 400 | 59 | 40 | mediana 371 s (151 a 2 888) | 1,84 % | processado |
| **HAI 23.05** | **1 180 800** | **86** (20 constantes, 6 binários) | **52** (14 no test1 + 38 no test2) | mediana 132–160 s (55 a 2 052) | **0,96 %** | processado (`hai2305`, Fase 1) |

**HAI 23.05:**
- **Arquivos:** 6, em ordem cronológica sem sobreposição: train1 (04–08/08/2022), test1 (12–13/08), train2 (13–16/08), test2 (17–19/08), train3 (19–21/08) e train4 (22–25/08). A amostragem é de 1 s.
- **Rótulos:** os dos testes vêm em `label-test{1,2}.csv`, alinhados por posição (Fase 1). Os de treino são 0, como confirma a documentação.
- **Montagem do stream:** os 6 arquivos em ordem de timestamp, como fizemos com o 20.07. O stream termina com 324 000 instâncias normais (train3 + train4), um trecho bom para medir alarmes falsos.
- **Atributos:** mantemos os 86. As colunas constantes viram z = 0 e não atrapalham. Removê-las usaria informação do stream inteiro (não causal) e mudaria o "mesmo modelo" do Q2.
- **Fora do escopo:** o 21.03, o 22.04 e o HAIEnd 23.05 também estão baixados.

## Questões, hipóteses e regras de decisão (fixadas antes de rodar)

**Métrica primária:** MCC da classificação binária, que é igual ao MCCw. Secundárias: F1 e Recall da classe anomalia, κ, Kappa-M e Kappa-Temporal. Não classificados seguem a convenção da replicação: ficam fora da matriz e são reportados em %.

**Comparação pareada por seed:** Δ_s = MCC(variante, seed s) − MCC(original, seed s).

**Regra de decisão** (fixada antes dos runs; justificativa no L4):
- **Efeito relevante:** |média de Δ_s| ≥ 0,005 **e** o mesmo sinal em todas as seeds.
- **Sem diferença detectável:** |média de Δ_s| < 0,005, ou sinais trocados entre seeds.
- O intervalo de *block bootstrap* sobre janelas temporais (10 000 instâncias no HAI, 500 no WDT) é reportado como apoio, mas não decide.

**Q1: o detector importa?**
- **H1a:** remover o detector reduz o MCC no HAI em menos de 0,005.
  - O piloto (seed 1) deu −0,0036. A hipótese é confirmatória nas seeds 2 e 3 e no HAI 23.05.
- **H1b:** trocar o HDDM_A por outro detector muda o MCC em menos de 0,005 no HAI.
- **H1c:** a troca muda muito o **número de drifts**, mesmo quando o MCC não muda.
  - Expectativa: o desempenho vem do ARF, e o detector afeta sobretudo quantas árvores são reiniciadas.

**Seleção dos "2 melhores" no WDT, para a Confirmação:**
- maior MCC médio entre as seeds;
- se os quatro alternativos ficarem a menos de 0,005 entre si, escolhemos por **diversidade**: o detector com mais alarmes e o com menos. Assim o HAI testa os dois extremos de sensibilidade em vez de dois quase iguais.

**Q2: o desempenho se mantém no HAI 23.05?**
- Por configuração: o MCC no 23.05 vs. no 20.07 (Δ entre datasets), e o Kappa-M, que corrige pela prevalência diferente (0,96 % vs. 1,84 %).
- **"Mantém"** quando |ΔMCC| < 0,01, a tolerância usada na replicação.
- **Transferência da escolha:** comparar o ranking das configurações no WDT com o ranking no HAI 20.07 e no 23.05.
  - Com 4 configurações, o ranking é reportado de forma qualitativa, sem teste estatístico.
  - Recomendado: rodar os 4 alternativos no HAI 20.07 com a seed 1, para medir se o filtro do WDT funciona. Custa +2 runs.

**Q3: os alarmes coincidem com os ataques?** (definições em "Métricas do detector")
- **H3:** a fração de alarmes dentro de [início, fim + τ] dos ataques é maior que a esperada ao acaso.
  - O "acaso" é o mesmo trem de alarmes com deslocamento circular aleatório no tempo, 1 000 vezes. Isso preserva o agrupamento dos alarmes. O p-valor é a fração de deslocamentos com coincidência ≥ à observada.
- **Confundidor declarado:** os detectores do ARF monitoram o **erro de cada árvore**, e com rótulo imediato o erro sobe justamente no início e no fim dos ataques. Logo, a coincidência é em parte mecânica: ela mostra que o detector reage aos erros que o ataque provoca, não que ele "detecta o ataque" a partir dos sensores. O relatório deve distinguir isso, e a extensão E-delay mostra quanto da coincidência depende do rótulo imediato.

## Desenho experimental

**Variantes** (strings CLI do MOA; o `{D}` é o detector com os parâmetros padrão do MOA, registrados na Fase 0):

| Rótulo | Configuração | Uso |
|---|---|---|
| `orig` | Tabela 2: `RebalanceStream -l (AdaptiveRandomForest -l (ARFHoeffdingTree -e 200000 -g 50 -c 0.01 -z) -x HDDM_A_Test -p HDDM_A_Test)` | todas as fases |
| `none` | `orig` + `-u` (desliga drift e warning; confirmado: 0 drifts e 0 warnings) | todas as fases |
| `adwin` | `-x (ADWINChangeDetector) -p (ADWINChangeDetector)` | Exploração |
| `hddm_w` | `-x (HDDM_W_Test) -p (HDDM_W_Test)` | Exploração |
| `ph` | `-x (PageHinkleyDM) -p (PageHinkleyDM)` | Exploração |
| `eddm` | `-x (EDDM) -p (EDDM)` | Exploração |
| `hddm_a_warn` *(extra, L3)* | `-x HDDM_A_Test -p (HDDM_A_Test -d 0.005)`: um warning mais sensível que o drift, o que reativa as *background trees* | Exploração |
| `arf_only` *(verificação, L2)* | o `orig` sem o RebalanceStream | Fase 3, seed 1 |
| `NoChange`, `MajorityClass` | baselines triviais do MOA (`functions.NoChange` e `functions.MajorityClass`) | Referência dos κ_T e κ_M |

As 5 classes de detector existem no MOA 2024.07 do CapyMOA. Também existem DDM, RDDM, STEPD, SEED, CUSUM, GMA e EWMA, que ficam como reserva se algum detector falhar.

**Grade:**

| Fase | Dataset | Configurações | Seeds | Runs novos |
|---|---|---|---|---|
| Referência | aNomalies, WDT, HAI 20.07 | `orig` (já rodado na replicação) | 1 | 0 |
| Referência instrumentada | WDT, HAI 20.07 | `orig`, `none`, `arf_only`, baselines | WDT 1–10; HAI 1–3 (`arf_only` só na 1) | ~30 |
| Exploração | WDT | `orig`, `none`, 4 alternativos, `hddm_a_warn` | **1–10** (a proposta tem 3) | 50 (os demais vêm da Referência) |
| Exploração *(D5 rejeitada)* | aNomalies (15 artefatos) | `orig`, `none`, 4 alternativos, `hddm_a_warn`, baselines | 1–3 (baselines: 1) | 345 jobs curtos (~1,3 min cada) |
| Confirmação | HAI 20.07 | `orig`, `none`, 2 melhores | 1–3 | 6 (os demais vêm da Referência) |
| Confirmação | HAI 23.05 | `orig`, `none`, 2 melhores, baselines | 1–3 | 14 |
| *Opcional:* transferência | HAI 20.07 | os 2 alternativos não selecionados | 1 | 2 |
| *Extensão E-delay* | WDT, HAI 20.07 | `orig`, `none`, melhor alternativo; atraso d ∈ {0, 60, 600} instâncias | 1 (WDT 1–3) | ~15 |

## Métricas

**Classificação.** As que já existem em `a_adc.metrics`, mais:
- **Kappa-M** = (p₀ − p_maj) / (1 − p_maj), onde p_maj é a acurácia prequencial do classificador de classe majoritária;
- **Kappa-Temporal** = (p₀ − p_nc) / (1 − p_nc), onde p_nc é a acurácia do classificador que repete o rótulo anterior (Žliobaitė et al., TKDE 2015);
- conferência: o `BasicClassificationPerformanceEvaluator` do MOA tem `getKappaMStatistic` e `getKappaTemporalStatistic`, e um teste compara os nossos valores com os dele.

**Detector** (por run):
- **Eventos:** cada drift e cada warning, com a instância e a árvore (`lastDriftOn`/`lastWarningOn`, consultados a cada *k* instâncias). *k* é escolhido na Fase 0 pelo custo, e o instante sai exato desde que a mesma árvore não dispare duas vezes em *k* instâncias, o que os contadores detectam.
- **Alarme do ensemble:**
  - principal: instância em que ≥ 1 das 100 árvores sinaliza drift;
  - secundário: ≥ 5 árvores numa janela de 10 instâncias, que filtra os disparos isolados.
- **Janelas de ataque:** blocos contíguos de rótulo 1, com início sᵢ e fim eᵢ. Um ataque é **detectado** se houver alarme em [sᵢ, eᵢ + τ]. Usamos τ = 60 instâncias (60 s no HAI), com sensibilidade τ ∈ {0, 300}.
- **Atraso:** primeiro alarme em [sᵢ, eᵢ + τ] menos sᵢ (mediana e IQR por run). Também é reportado o atraso em relação ao **fim** do ataque, porque o retorno ao normal também é uma mudança.
- **Alarmes falsos:** alarmes fora de todas as janelas, por hora de operação normal (HAI, 1 Hz) ou por 1 000 instâncias (WDT).
- **Compromisso:** curva de atraso mediano × alarmes falsos por hora, um ponto por detector.
- **Detectores-sonda:** replicam o fluxo de erros 0/1 já salvo (o `.npz` de cada run) através de cada detector **isolado**, fora do modelo. Isso compara os detectores na mesma entrada, sem o efeito de realimentação (o detector reinicia árvores, o que muda os erros seguintes). Custa segundos por run, porque não retreina nada. É a medida mais limpa para o Q3.

**Custo** (cadências fixadas na Fase 0):
- tempo e vazão: medidos num **passe dedicado**, com 1 worker e a máquina livre (seed 1 de cada configuração), porque o tempo de CPU da grade paralela fica inflado em ~2,8×;
- memória:
  - `measureByteSize()` do ARF a cada 10 000 instâncias no HAI e a cada 500 no WDT;
  - contagem das listas do RebalanceStream na mesma cadência;
  - o RebalanceStream inteiro e o pico de heap da JVM só no fim do run.

## Fases de execução

### Fase 0: verificações rápidas (sem dados novos)
- [x] Instanciar as variantes no CapyMOA e registrar os parâmetros padrão de cada detector. Feito com o `scripts/proposta_fase0.py` (A), não com o `check_moa_compat.py`.
- [x] Confirmar se o `-p (HDDM_A_Test -d 0.005)` produz warnings **antes** dos drifts, no WDT com seed 1 (B).
- [x] Protótipo do registro de eventos, com *k* ∈ {1, 10, 100}, no WDT (C).
- [x] Custo do `measureByteSize()` (D).

**Pronto quando:** as strings rodam, *k* e a cadência de memória estão escolhidos e o custo extra do registro fica abaixo de 10 %. **Concluída em 18/11/2026; veja abaixo.**

#### Resultado da Fase 0
Código: `learners.rs_arf`, `learners.PROPOSAL_VARIANTS` e `learners.BASELINES` (com teste em `tests/test_learners.py`), e o `scripts/proposta_fase0.py`, que grava em `results/proposta/fase0.json`.

**A. As 8 variantes e os 2 baselines rodam.** O teste foi um SEA com drift abrupto (função 1 → 4) na instância 10 000, seed 1, com 20 000 instâncias.

Parâmetros padrão do MOA:

| Detector | Parâmetros padrão |
|---|---|
| HDDM_A | drift 0,001, warning 0,005, bilateral |
| ADWIN | δ = 0,002 |
| HDDM_W | drift 0,001, warning 0,005, λ = 0,05, unilateral |
| Page-Hinkley | mínimo de 30 instâncias, δ = 0,005, λ = 50, α = 0,9999 |
| EDDM | sem opções |

Comportamento no drift sintético:

| Variante | Drifts antes / depois de 10 000 | 1º drift após 10 000 | Leitura |
|---|---|---|---|
| `orig` (HDDM_A) | 0 / 100 (95 árvores) | +262 | sem falsos alarmes; reage em todas as árvores |
| `adwin` | 0 / 100 (100 árvores) | +260 | praticamente igual ao HDDM_A |
| `hddm_w` | **671** / 740 | +52 | rápido, mas com muitos falsos alarmes no SEA, que tem 10 % de ruído |
| `ph` | 0 / 55 (55 árvores) | +688 | conservador: lento e reage em só metade das árvores |
| `eddm` | **1 734** / 1 335 | +3 | **hipersensível**, ao contrário do que o risco P5 supunha |
| `hddm_a_warn` | 0 / 99 | +262 | igual ao `orig` (veja B) |
| `arf_only` | 0 / 100 | +262 | igual ao `orig`: o L2 também vale aqui |
| `none` | 0 / 0 | — | sem detector, a acurácia depois do drift cai de 0,879 para 0,856 |

Os quatro alternativos cobrem bem o espectro de sensibilidade, do mais conservador ao mais sensível: PH < HDDM_A ≈ ADWIN < HDDM_W < EDDM.

**B. O warning no ARF é praticamente inútil, mesmo no nível de projeto do HDDM_A** (WDT, seed 1; só contagens, sem olhar o MCC):
- `orig`: os 891 warnings caem **na mesma instância** dos 891 drifts. O L3 está confirmado exatamente.
- `hddm_a_warn` (warning com δ = 0,005, o `warningConfidence` padrão do HDDM_A): de 877 drifts, 727 têm o warning na mesma instância e 135 têm o warning **1 instância antes** (mediana). Em ambos os casos a *background tree* quase não treina.
- Motivo: o limite de Hoeffding cresce com √ln(1/δ), então 0,005 e 0,001 dão limiares quase iguais.
- **Consequência:** o `hddm_a_warn` continua na Exploração, porque responde "o background learner importa no nível de projeto do detector?" por 10 runs baratos. Mas a expectativa é que ele empate com o `orig`. Não vamos procurar um δ de warning que "funcione" (D7).

**C. Registro de eventos: *k* = 10.**

| *k* | Custo extra de CPU | Eventos | Ambíguos | Igual a *k* = 1 |
|---|---|---|---|---|
| 1 | +47 % | 1 782 | 0 | — |
| **10** | **+6,5 %** | 1 782 | **0** | **sim** |
| 100 | −1,9 % | 1 752 | 30 | não |

- O custo extra com *k* = 10 fica dentro do ruído: o mesmo run sem registro variou de 17,8 a 20,1 s de CPU.
- Em todos os casos as previsões são **idênticas, instância por instância**, às da replicação, então o registro não interfere.
- O instante exato é `lastDriftOn − 1`: o `instancesSeen` do ARF começa em 1, e nosso índice em 0.
- Cada run da grade reporta o nº de eventos ambíguos (a mesma árvore disparando duas vezes em 10 instâncias). Se passarem de 1 % dos eventos, aquela configuração roda de novo com *k* = 1.

**D. Memória: medir é barato, e o RebalanceStream guarda instâncias.**
- O `measureByteSize()` do ARF custa ≤ 0,25 s. No WDT, o ARF cresce de 1,7 para 6,5 MB.
- **Achado:** o RebalanceStream guarda todas as instâncias em listas (`batch`, `batchMinority`, `batchMajority`) até o ADWIN interno dele sinalizar mudança.
  - No começo do HAI (o `train1`, só com a classe normal), as listas chegaram a 100 000 instâncias e o RebalanceStream a 354 MB, crescendo linearmente. O ARF ficou parado em 2,6 MB, porque com uma classe só as árvores não dividem.
  - Dos 4 modelos internos do RebalanceStream, só o `learner` treina a cada instância. Os outros 3 só entram quando há mudança, o que nunca aconteceu (L2). Então o custo de CPU é o de um ARF só.
- **Cadência escolhida:**
  - tamanho do ARF a cada 10 000 instâncias no HAI e a cada 500 no WDT;
  - tamanho das listas do RebalanceStream (só a contagem, por reflexão) na mesma cadência;
  - o `measureByteSize()` do RebalanceStream inteiro só no fim do run, porque com listas grandes leva segundos (8 s com 100 000 instâncias).

**Correção do L11: o tempo de CPU *não* é robusto ao paralelismo.** O mesmo run (`orig`, WDT, seed 1) gastou **53 s de CPU** na grade da replicação, com 4 workers, e **18 a 20 s** sozinho. O hyperthreading e a frequência de turbo inflam o tempo de CPU em ~2,8×. Por isso o custo passa a ser medido num **passe dedicado** (Fase 5): 1 worker, máquina livre, seed 1 de cada configuração, no WDT inteiro e no HAI. Os tempos da grade paralela servem só para planejar.

### Fase 1: HAI 23.05
- [x] Estender o `check_raw_data.py` com as contagens acima, os SHA-256 dos 10 arquivos e a confirmação de que os treinos não têm ataque.
- [x] Criar o loader do HAI 23.05. Ficou como `datasets.load_hai2305()`, com o nome de stream `hai2305`. O rótulo é alinhado **por posição**, não por timestamp (veja abaixo).
- [x] Gerar o `hai2305` com o `build_datasets.py`.
- [x] Testes em `tests/test_datasets.py`: contagens, ordem, treinos sem ataque, o primeiro ataque oficial ao segundo, o manifesto e a leitura pelo MOA.

**Pronto quando:** o stream é lido pelo MOA e os testes passam. **Concluída em 19/11/2026.**

#### Resultado da Fase 1
- **Stream `hai2305`:**
  - 1 180 800 instâncias, 86 atributos numéricos, 11 384 instâncias de ataque (0,96 %), 52 blocos;
  - nenhum valor faltante no bruto, então a imputação não teve o que fazer;
  - `data/processed/hai2305.arff` (1,08 GB) e `data/processed/raw/hai2305.parquet`, gerados em 4 min, com entrada no manifesto;
  - os 10 arquivos brutos (6 de dados, 2 de rótulos e 2 resumos) estão em `data/raw_checksums.sha256`, agora com 33 entradas. Os 23 checksums anteriores continuam conferindo.
- **Os rótulos são alinhados por posição.** No `label-test2.csv`, os timestamps foram truncados ao minuto (`2022-08-17 0:00`, sem segundos), provavelmente porque o arquivo foi salvo de novo numa planilha. A junção por timestamp é impossível. O alinhamento por posição foi validado de duas formas:
  1. 100 % das linhas caem no mesmo minuto do rótulo;
  2. **os 52 inícios e fins de ataque batem ao segundo** com as listas oficiais dos `summary_label{1,2}.txt`.

  O loader recusa o arquivo se a conferência por minuto falhar, e o `check_raw_data.py` refaz as duas conferências.
- **Documentação** (`hai_dataset_technical_details.pdf` v4.0, p. 1 e 30–32):
  - **P8 resolvido:** os 4 treinos são o "Normal Dataset", e os rótulos só existem para os testes. Os treinos entram com rótulo 0.
  - São 52 ataques, 14 no test1 e 38 no test2, como nos rótulos. O "Attacks: 40 times" do `summary_label2.txt` é um erro desse resumo, que lista só 38.
  - **Achado para o Q2:** os ataques do 23.05 visam o processo da caldeira (P1), alguns combinados com P2 ou P3. **8 dos 52 visam pontos internos** dos blocos de controle (cenários AE01–AE08: A220–A223 e A235–A238). Esses pontos só aparecem no HAIEnd, não nos 86 atributos do HAI. O efeito deles nos dados que usamos pode ser indireto e sutil, e o 20.07 não tem nada parecido. Na Fase 5, o recall e o atraso de detecção (Q3) vão ser reportados também separadamente para esses 8.
  - O 23.05 tem a mesma configuração experimental do 22.04. A operação normal foi gerada por um HMM que muda setpoints várias vezes ao dia, o que cria mudanças legítimas no regime normal. Isso importa para os alarmes falsos do Q3.

### Fase 2: instrumentação e métricas novas
- [x] `learners.rs_arf(detector, warning, rebalance)` (feito na Fase 0): gera a string CLI de qualquer variante, e o `rs_arf()` é igual à `TABLE2["RS_ARF_HDDM_A"]`.
- [x] `evaluate.prequential(..., drift_log_every=k, memory_every=n, label_delay=d)`, com o `TreeEventLogger` e o `MemorySampler` no `evaluate.py`.
  - Grava os eventos (`ev_t`, `ev_tree`, `ev_kind`, `ev_ambiguous`) e as amostras de memória (`mem_t`, `mem_arf_bytes`, `mem_rs_batch`) no `.npz`.
  - `label_delay` treina com (x₍ₜ₋d₎, y₍ₜ₋d₎) a partir de uma fila.
- [x] **Teste de não interferência:** o `orig` no WDT com seed 1, com o registro e a memória ligados, reproduz **instância por instância** o `.npz` da replicação.
- [x] `metrics.temporal_kappas` (Kappa-M e Kappa-Temporal) e `metrics.trivial_correct`, **iguais ao avaliador do MOA** até 10⁻¹² na mesma sequência. O MOA reporta em %.
- [x] Novo `a_adc.drift_events`: blocos de ataque, as duas definições de alarme, `match` (detecção, atraso ao início e ao fim, alarmes falsos por hora e por 1 000 instâncias), `chance_test` e `probe` (detectores-sonda).
- [x] `configs/proposta.yaml` e extensões do `experiments.py`, compatíveis com a grade da replicação (686 jobs, todos ainda encontrados): pasta própria dos runs, opções de instrumentação por dataset, atraso de rótulo como dimensão da grade, e grupos e nomes misturados nas listas de learners.

#### Resultado da Fase 2 (19/11/2026)
- **Testes:** `tests/test_proposta.py` (10) e 3 novos em `tests/test_experiments.py`.
  - A conferência com o avaliador do MOA, a não interferência e o rótulo atrasado com d ∈ {0, 3, 25}.
  - O teste do atraso usa o `NoChange`, que prevê o rótulo do último exemplo treinado. Com atraso d, a previsão em t tem que ser y[t−d−1]. Isso também prova que a fila não guarda objetos Java reaproveitados pelo stream.
- **Definições fixadas:**
  - **Triviais:** no MOA, o classificador majoritário conta a instância atual, e o empate vai para o menor índice; o no-change compara a 1ª instância com a classe 0. Seguimos o MOA para os valores baterem.
  - **Kappa-M e Kappa-T:** usam a convenção WEKA da replicação (não classificados fora). A convenção MOA também está disponível.
  - **Instante do evento:** `last*On − 1 + label_delay`, isto é, a instância do stream em que o alarme foi dado.
- **Limitação do `chance_test`, a registrar no relatório:** com ataques **periódicos**, deslocar o trem de alarmes por um múltiplo do período também alinha tudo, e o p-valor não cai abaixo da cobertura das janelas. No HAI os ataques têm espaçamento irregular, mas isso precisa ser conferido em cada dataset.
- **Ponta a ponta:** o job `F3_ref_wdt / orig / s1` já rodou e serve à Fase 3. Ele confirma:
  - previsões idênticas às da replicação;
  - 891 drifts registrados = 891 do MOA, sem ambíguos;
  - Kappa-M 0,901 e Kappa-T −1,57.
- **Grade da proposta (`--dry-run`):** 102 jobs sem os 2 selecionados, ~12h40 de CPU, ~3h10 com 4 workers. O `F4_explore` (70) compartilha o `orig` e o `none` com o `F3_ref_wdt`, e o `F5_hai` com o `F3_ref_hai`.

### Fase 3: Referência instrumentada (WDT e HAI 20.07)
- [x] Rodar `orig` e `none` (WDT com seeds 1–10, HAI com 1–3), o `arf_only` com seed 1 e os baselines `NoChange` e `MajorityClass`.
- [x] Conferir que o `orig` reproduz a replicação. Seeds 1–5 já existem; as instrumentadas têm que bater instância por instância.
- [x] Conferir que o `arf_only` é idêntico ao `orig` (L2). Se for, o relatório trata o método como "ARF + detector".
- [x] Primeiras respostas: H1a no HAI 20.07 e o Q3 do `orig`.

#### Resultado da Fase 3 (20/11/2026)
`scripts/proposta_fase3.py` → `results/proposta/fase3/{reproduction,h1a_runs,h1a_verdict,baselines,q3_orig}.csv`. Foram 33 jobs, 0 falhas e 1h47 de parede com 4 workers. A 1ª tentativa foi interrompida por um desligamento sem nenhum job concluído; o log dela está em `fase3_interrompida.log`.

- **Reprodução:** 0 previsões diferentes em todos os pares:
  - `orig` × replicação: WDT seeds 1–5 e HAI seeds 1–3;
  - `none` × `RS_ARF_HDDM_A_u` no HAI com seed 1;
  - `arf_only` × `orig` no WDT e no HAI, o que confirma o **L2**: o RebalanceStream é inerte, e o método é "ARF + detector".
- **H1a (MCC de `none` − `orig`, pareado por seed):**

  | Dataset | Seeds | MCC `orig` | MCC `none` | Δ médio (dp) | Δ mín. / máx. | Veredito pela regra |
  |---|---|---|---|---|---|---|
  | HAI 20.07 | 3 | 0,9817 ± 0,0016 | 0,9790 ± 0,0005 | −0,0027 (0,0011) | −0,0036 / −0,0015 | sem diferença detectável: **H1a confirmada** (queda < 0,005) |
  | WDT | 10 | 0,9424 ± 0,0019 | 0,9340 ± 0,0026 | −0,0085 (0,0033) | −0,0128 / −0,0024 | **efeito relevante** |

  - Δ é negativo em **todas** as 13 seeds: tirar o detector sempre piora um pouco. No HAI, porém, a queda fica abaixo do limiar fixado.
  - F1₁, Recall₁ e Kappa-M seguem o MCC. Com o `orig` e o `none`: Kappa-M de 0,964 e 0,959 no HAI, e de 0,903 e 0,889 no WDT.
  - **Memória (sinal de H1c):** sem o detector, o ARF termina com ~1,8× a memória no HAI (pico de 383 → 691 MB) e ~3,3× no WDT (10 → 32 MB). O detector age sobretudo **podando** as árvores: são 711 drifts por run no HAI e 784 no WDT. Para o MCC, ele faz pouco.
  - O tempo de CPU da grade paralela **não** vale como custo: o `orig` com seed 1 no WDT, rodado sozinho na Fase 2, deu 37 s, contra ~55 s das outras seeds. Mesmo assim, o `none` foi mais lento em 12 das 13 seeds, o que é coerente com árvores maiores. O custo sai do passe dedicado da Fase 5.
- **Baselines triviais (sanidade):**
  - o `NoChange` dá κ_T = 0 e o `MajorityClass` dá κ_M = 0 nos 3 datasets, como esperado;
  - **achado:** com rótulo imediato, o `NoChange` supera o A-ADC em MCC no WDT (0,977 contra 0,942) e no HAI 20.07 (0,998 contra 0,982), e tem MCC de 0,995 no HAI 23.05;
  - por isso o κ_T do `orig` é fortemente negativo: −1,53 no WDT e −7,3 no HAI. Isso reforça o L7 e a recomendação D4 (E-delay). Sem atraso de rótulo, o MCC alto do A-ADC não mostra que ele detecta ataques a partir dos sensores.
- **Q3 do `orig` (média entre seeds; "any" = ≥ 1 árvore, "k5_w10" = ≥ 5 drifts em 10 instâncias):**

  | Dataset | Alarme | τ | Alarmes | Recall dos ataques | Atraso mediano ao **início** | Atraso mediano ao **fim** | Falsos/h | Dentro das janelas | p (acaso) |
  |---|---|---|---|---|---|---|---|---|---|
  | HAI | any | 0 | 123 | 0,03 | 3 | — | 0,45 | 0,8 % | 0,71 |
  | HAI | any | 60 | 123 | 0,88 | 369 | **3** | 0,24 | 48 % | 0,002 |
  | HAI | k5_w10 | 60 | 32 | 0,70 | 371 | **3** | 0,015 | 87 % | 0,002 |
  | WDT | any | 0 | 79 | 0,45 | 3 | — | 27,6 | 25 % | 0,19 |
  | WDT | any | 60 | 79 | 0,83 | 16 | **3** | 9,0 | 81 % | 0,004 |
  | WDT | k5_w10 | 60 | 26 | 0,73 | 61 | **3** | 1,1 | 93 % | 0,004 |

  - **H3 confirmada (τ = 60 e 300):** a coincidência é maior que a do acaso, com p ≤ 0,016 em todas as combinações.
  - **Mas os alarmes marcam o fim do ataque, não o início.** No HAI, só 2 dos 128 alarmes da seed 1 caem dentro de um ataque, e 63 caem nos 60 s após o fim. O atraso ao fim tem mediana de 3 s; o atraso ao início (~370 s) é praticamente a duração do ataque (mediana de 371 s). No WDT o padrão é o mesmo: 19 alarmes dentro dos ataques e 40 logo depois.
  - Com τ = 0, o recall é quase nulo no HAI (0,03) e o teste não rejeita o acaso.
  - **Interpretação:** o confundidor declarado se confirma, numa forma específica. Com rótulo imediato, o ARF aprende o ataque em poucas instâncias. Ao terminar o ataque, as árvores erram em sequência, e o HDDM_A reage a essa **volta ao normal**. Na Fase 6, os detectores-sonda e a E-delay devem separar isso do papel do detector.
  - O consenso `k5_w10` corta 74 % dos alarmes no HAI e eleva a fração dentro das janelas de 48 % para 87 %, com uma perda de recall de 0,88 para 0,70.
- **Para as próximas fases:**
  - a regra fixada já produz vereditos opostos entre o WDT e o HAI para o `none`. Isso alimenta o Q2 e o risco P2 (o WDT como filtro do HAI);
  - o Q3 deve sempre reportar o atraso ao fim junto com o atraso ao início.

### Fase 4: Exploração no WDT
- [x] 4 alternativos e o `hddm_a_warn`, com seeds 1–10 (~50 runs, ~15 min com 4 workers).
- [x] Tabela pareada Δ_s, aplicação da regra de decisão e seleção dos 2 melhores pela regra fixada antes.
- [x] Q3 no WDT, com cautela: os blocos são curtos (mediana de 46 instâncias) e a dinâmica temporal do WDT é pouco documentada.
- [x] **aNomalies (D5 rejeitada pela equipe):** as 7 configurações com seeds 1–3 e os baselines nos 15 artefatos (`F4_explore_anomalies`).
  - **Q1:** Δ_s pareado por seed com a mesma regra, agregando os 14 artefatos com ataque por seed (MCC médio entre artefatos) e reportando cada artefato. A saturação (≥ 0,999) já é esperada, e "sem diferença detectável" ali é resultado. O aNomalies **não entra** na seleção dos 2 melhores, que segue a regra fixada antes (WDT).
  - **Q3:** cada artefato tem um bloco só, da emenda até o fim do stream. Logo, não há reação ao fim do ataque, e o alarme no início confunde ataque com emenda. Reportar a detecção e o atraso ao início por artefato, e os alarmes falsos por 1 000 instâncias no trecho normal. O artefato `normal`, sem ataque, dá a taxa de alarmes falsos pura de cada detector. O `chance_test` não se aplica (um bloco por artefato, sem fim).
  - **Memória e drifts (H1c):** mesma análise do WDT e do HAI.

#### Resultado da Fase 4 (22/11/2026)
`scripts/proposta_fase4.py` → `results/proposta/fase4/*.csv` e `selection.json`. Foram 395 jobs (50 no WDT e 345 no aNomalies), 0 falhas e 2h25 de parede com 4 workers.

**WDT, Q1 (10 seeds, Δ = variante − `orig`):**

| Variante | MCC (dp) | Δ médio | Δ mín. / máx. | Veredito | Drifts/run | Memória do ARF (MB) |
|---|---|---|---|---|---|---|
| `orig` (HDDM_A) | 0,9424 (0,0019) | — | — | — | 784 | 9,6 |
| `hddm_a_warn` | 0,9424 (0,0019) | −0,0000 | −0,0009 / +0,0008 | sem diferença detectável | 783 (923 warnings) | 10,1 |
| `eddm` | 0,9400 (0,0025) | −0,0025 | −0,0060 / +0,0043 | sem diferença detectável | 267 | 8,5 |
| `adwin` | 0,9393 (0,0024) | −0,0031 | −0,0090 / +0,0033 | sem diferença detectável | 181 | 17,0 |
| `hddm_w` | 0,9357 (0,0028) | −0,0068 | −0,0107 / −0,0010 | **efeito relevante** (pior) | 28 | 29,2 |
| `ph` | 0,9351 (0,0022) | −0,0074 | −0,0106 / −0,0027 | **efeito relevante** (pior) | 18 | 28,0 |
| `none` | 0,9340 (0,0026) | −0,0085 | −0,0128 / −0,0024 | **efeito relevante** (pior) | 0 | 31,6 |

- **Nenhum alternativo supera o HDDM_A.** Os detectores que disparam pouco (o HDDM_W e o PH) ficam próximos do `none`, e só eles têm efeito relevante. Entre as 7 configurações, o MCC médio acompanha o nº de drifts: a correlação é 0,92. A memória vai no sentido contrário: com menos podas, as árvores crescem até 3× mais.
- **H1c no WDT:** o nº de drifts varia 44× (de 18 a 784 por run), e o MCC varia no máximo 0,0085.
- **`hddm_a_warn` ≡ `orig`:** ele gera ~140 warnings sem drift por run, e o efeito é nulo (Δ dp 0,0005). Isso confirma o L3: o mecanismo de *background tree* não importa nem com um warning mais sensível.
- **Comportamento oposto ao do SEA (Fase 0):** o HDDM_W, que lá dava 671 alarmes falsos, aqui é dos mais conservadores.
- **Seleção (regra fixada antes):** a amplitude do MCC médio dos 4 alternativos foi **0,004899**, abaixo de 0,005, por pouco. Vale a diversidade: **`eddm`** (o que mais dispara, 267 drifts) e **`ph`** (o que menos dispara, 18).
  - Sem o empate, a escolha seria `eddm` e `adwin`. Os dois critérios concordam no `eddm` e só divergem entre `ph` e `adwin`.
  - Como a D3 foi aprovada, o `adwin` e o `hddm_w` também rodam no HAI 20.07 com a seed 1 (`F5_transfer`). A sensibilidade da escolha fica medida.
  - `selected: [eddm, ph]` em `configs/proposta.yaml`.

**WDT, Q3 por detector (alarme "any", τ = 60; médias das 10 seeds):**

| Variante | Alarmes | Recall dos ataques | Atraso ao início | Atraso ao fim | Falsos/1 000 | p (acaso) |
|---|---|---|---|---|---|---|
| `orig` | 79 | 0,83 | 16 | 3 | 2,5 | 0,004 |
| `eddm` | 172 | 0,86 | **0** | 0 | 4,9 | 0,002 |
| `adwin` | 120 | 0,71 | 28 | 14 | 3,3 | 0,006 |
| `hddm_w` | 28 | 0,63 | **2** | 0 | 0,4 | 0,005 |
| `ph` | 17 | 0,22 | 33 | 8,5 | 0,5 | 0,07 |

- **A reação ao fim do ataque não vale para todos os detectores.** Com τ = 0, isto é, só alarmes dentro do ataque:
  - o EDDM detecta 73 % dos ataques, com atraso mediano 0, e é o único que rejeita o acaso com p < 0,05 (p = 0,046);
  - o HDDM_W detecta 46 %, com p = 0,010;
  - o HDDM_A detecta 45 %, com p = 0,19.
- O PH é o único que não rejeita o acaso com τ = 60.
- **Compromisso:** o EDDM tem o maior recall e o menor atraso, mas também o maior nº de alarmes falsos. O HDDM_W tem ~6× menos alarmes falsos que o HDDM_A e recall menor. A curva completa fica para a Fase 6.

**aNomalies (seeds 1–3, 14 artefatos com ataque):**
- **Q1:** todas as variantes dão MCC médio de 0,99915 a 0,99919, com Δ ≤ 0,00004: sem diferença detectável, como esperado pela saturação.
  - Em 9 dos 14 artefatos, todas as 7 configurações dão o mesmo MCC.
  - Nos 5 artefatos de ataque longo (de 7 328 a 54 824 instâncias: `plastic_bag`, `spoofing`, `bad_conection`, `second_blocked` e `high_blocked`), o `orig` e o `hddm_a_warn` ficam ~0,0001 acima das demais.
- **Os detectores quase nunca disparam:**
  - o HDDM_W, o PH e o EDDM dão **0 drifts** em todos os artefatos, e por isso o MCC deles é igual ao do `none`;
  - o `orig` e o `adwin` só disparam nesses 5 artefatos de ataque longo, sempre logo após a emenda (atraso mediano de 3 e de 6 instâncias);
  - **nenhum detector** dá alarme no trecho normal. Esse trecho é o mesmo arquivo `normal` (134 224 instâncias) em todos os artefatos, e o modelo praticamente não erra nele;
  - os 9 ataques curtos (de 614 a 3 288 instâncias) passam sem nenhum alarme.
- **Q3:** no aNomalies não há como separar "detecta o ataque" de "reage à emenda". Os únicos alarmes caem a poucas instâncias dela, e 0 alarme falso não discrimina os detectores. Ele entra no relatório como caso-limite: com erro quase nulo, o detector do ARF fica inativo.
- **Baselines:** o `NoChange` (MCC de 0,9992 a 1,0000) iguala ou supera o `orig` em **todos** os 14 artefatos. O `MajorityClass` dá MCC 0.

**Custo:** o tempo de CPU desta grade paralela continua sem valer como custo. O passe dedicado é na Fase 5.

### Fase 5: Confirmação no HAI 20.07 e no HAI 23.05
- [x] HAI 20.07: os 2 selecionados com seeds 1–3, e, se a equipe aprovar, os 2 não selecionados com seed 1.
- [x] HAI 23.05: `orig`, `none` e os 2 selecionados com seeds 1–3, mais os baselines.
  - Fazer antes um run piloto com seed 1 para medir tempo e memória (risco P3).
- [x] Passe de custo dedicado (Fase 0, item C): 1 worker, máquina livre, seed 1 de cada configuração no WDT e no HAI.
- [x] Respostas a Q1 (H1a, H1b, H1c) e Q2, incluindo se a escolha feita no WDT se transfere para o HAI.

**Resultado da Fase 5** (`scripts/proposta_fase5.py`, saídas em `results/proposta/fase5/`; selecionados `eddm` e `ph`, Fase 4)

**Execução.** No HAI 23.05, com `-Xmx4g` e 2 workers, 7 dos 12 runs deram `OutOfMemoryError`, todos dentro do `measureByteSize()` e não no aprendizado. Só o `eddm` e 2 do `orig` passaram. O `orig` s3 chegou a processar o stream inteiro e quebrou na medição final. Os 7 foram refeitos com 1 worker e `-Xmx7g` (~52 min cada, 6h18 no total) e mediram a memória até o fim. Desde então, a medição é tolerante a falha: se estourar o heap, o run grava −1, para de medir e preserva as predições e os drifts (`mem_oom_at` e `mem_unmeasured` no JSON).

**Q1: Δ MCC pareado contra o `orig`**

| Dataset | Variante | Seeds | Δ médio | Δ por seed (mín.; máx.) | Veredito | Drifts | Memória do ARF |
|---|---|---|---|---|---|---|---|
| HAI 20.07 | `orig` | 3 | — | — | — | 711 | 383 MB |
| | `none` | 3 | −0,0027 | −0,0036; −0,0015 | sem diferença detectável | 0 | 691 MB |
| | `ph` | 3 | −0,0019 | −0,0027; −0,0009 | sem diferença detectável | 23 | 556 MB |
| | `eddm` | 3 | +0,0007 | −0,0005; +0,0024 | sem diferença detectável | 1 413 | 17 MB |
| | `adwin` | 1 | −0,0013 | — | só seed 1, indicativo | 2 507 | 15 MB |
| | `hddm_w` | 1 | −0,0016 | — | só seed 1, indicativo | 94 | 511 MB |
| HAI 23.05 | `orig` | 3 | — | — | — | 352 | 770 MB |
| | `none` | 3 | **−0,0074** | −0,0085; −0,0055 | **efeito relevante** | 0 | 1 305 MB |
| | `ph` | 3 | **−0,0051** | −0,0075; −0,0012 | **efeito relevante** | 20 | 1 127 MB |
| | `eddm` | 3 | +0,0027 | −0,0020; +0,0094 | sem diferença detectável | 1 839 | 25 MB |

- **H1a: confirmada no HAI 20.07 e refutada no HAI 23.05.** Remover o detector custa −0,0027 no 20.07, abaixo do limiar. No 23.05 custa −0,0074, com o mesmo sinal nas 3 seeds. O detector importa mais no dataset maior e mais difícil. O efeito do 23.05 ainda é pequeno (~0,8 % do MCC), da ordem do ruído entre seeds no WDT.
- **H1b: confirmada para o `eddm` nos dois HAIs, não para o `ph` no 23.05.** O `ph` dispara tão pouco (~20 drifts) que se comporta quase como o `none`: Δ de −0,0051, no limite da regra. O `eddm` é a melhor configuração nos dois HAIs (+0,0007 e +0,0027), mas com sinais trocados entre seeds, logo sem diferença detectável.
- **H1c: confirmada, e com força.** O nº de drifts varia de 0 a ~2 500 entre configurações cujo MCC difere em < 0,005. A memória do ARF acompanha: as configurações que reiniciam muito (`eddm` e `adwin`) ficam em 15–25 MB, contra 383–770 MB do `orig` e até 1,3 GB do `none`. **O detector quase não move o acerto, mas muda o custo em mais de 20×**. A correlação com o MCC da Fase 4 se mantém: menos reinícios, mais memória e MCC igual ou menor.
- **Baselines:** o `NoChange` dá MCC 0,9978 no 20.07 e 0,9954 no 23.05, acima de todas as configurações do ARF nos dois HAIs, como no WDT e no aNomalies.

**Q2: o desempenho se mantém no HAI 23.05?**

| Variante | MCC 20.07 | MCC 23.05 | Δ MCC | Kappa-M 20.07 | Kappa-M 23.05 | Δ Kappa-M | Recall 20.07 → 23.05 |
|---|---|---|---|---|---|---|---|
| `orig` | 0,9817 | 0,9606 | −0,021 | 0,964 | 0,922 | −0,042 | 0,985 → 0,960 |
| `none` | 0,9790 | 0,9533 | −0,026 | 0,959 | 0,908 | −0,051 | 0,981 → 0,949 |
| `ph` | 0,9798 | 0,9555 | −0,024 | 0,960 | 0,912 | −0,048 | 0,983 → 0,952 |
| `eddm` | 0,9824 | 0,9633 | −0,019 | 0,965 | 0,927 | −0,039 | 0,986 → 0,971 |

- **Não mantém, para nenhuma configuração:** |Δ MCC| ≈ 0,02 > 0,01, e o Kappa-M, que corrige pela prevalência, cai o dobro (~0,04). A queda não é artefato da prevalência menor do 23.05 (0,96 % contra 1,84 %).
- A ordem entre as configurações se mantém, e o detector com mais reinícios perde menos: o `eddm` perde 0,019 e o `none` 0,026.
- **Transferência da escolha (ranking por MCC médio):**

  | Posição | WDT (10 seeds) | HAI 20.07 (seed 1, as 6) | HAI 20.07 (média) | HAI 23.05 (média) |
  |---|---|---|---|---|
  | 1 | `orig` | `orig` | `eddm` | `eddm` |
  | 2 | `hddm_a_warn` (≡ `orig`) | `eddm` | `orig` | `orig` |
  | 3 | `eddm` | `adwin` | `adwin`¹ | `ph` |
  | 4 | `adwin` | `hddm_w` | `hddm_w`¹ | `none` |
  | 5 | `hddm_w` | `ph` | `ph` | |
  | 6 | `ph` | `none` | `none` | |
  | 7 | `none` | | | |

  ¹ só a seed 1.

  Com a seed 1 no HAI 20.07, a ordem dos 6 é **exatamente** a do WDT. Nas médias, o `orig` e o `eddm` trocam de lugar no topo, a menos de 0,001. O WDT funcionou como filtro, apesar do risco P2: ele separa bem os detectores que reiniciam muito (`eddm` e `adwin`) dos que quase não reiniciam (`ph` e `none`). Já os 2 melhores dentro de 0,005 ele não separa, e o HAI também não.

**Q3 no HAI 23.05 (alarme "any", τ = 60 s, média das seeds; detalhes em `q3_summary.csv` e `q3_blocks.csv`)**

| Variante | Alarmes | Recall dos ataques | Recall com τ = 0 | Atraso ao início | Atraso ao fim | Falsos/h | p (acaso) |
|---|---|---|---|---|---|---|---|
| `orig` | 149 | 0,56 | 0,02 | 136 s | 3 s | 0,32 | 0,001 |
| `eddm` | 1 193 | **0,97** | **0,85** | **0 s** | 0 s | 1,23 | 0,001 |
| `ph` | 20 | 0,04 | 0,01 | 420 s | 43 s | 0,06 | 0,053 |

- O padrão do 20.07 se repete. Os alarmes do `orig` caem no fim do ataque (atraso ao fim de 3 s, recall com τ = 0 de 2 %), e no 23.05 ele perde quase metade dos ataques (recall de 0,56, contra 0,875 no 20.07).
- O **EDDM reage ao início** do ataque nos dois HAIs, com atraso mediano 0 e recall com τ = 0 de 0,80 no 20.07 e 0,85 no 23.05. É também o que tem mais alarmes falsos (~3/h com τ = 0).
- O PH não rejeita o acaso em nenhum dos HAIs.
- O confundidor do Q3 continua valendo: com rótulo imediato, o erro sobe no início e no fim do ataque, e o EDDM é o detector mais sensível ao erro. A E-delay (Fase 6) mostra quanto disso sobra sem rótulo imediato.
- **P9 (ataques a pontos internos): o risco não se confirmou.** O mapeamento veio da tabela de ataques do `hai_dataset_technical_details.pdf` (v4.0, pp. 31–32, lida com o `pypdf` do Anaconda base, fora do ambiente do projeto). Os 52 blocos do stream batem um a um com os 52 ataques da tabela, cada um com 1 s a mais. Os cenários AE01–AE08 são os ataques A220–A223 e A235–A238, que correspondem aos blocos 33–36 e 48–51 (base 0). O mapeamento está em `fase5/hai2305_internal_blocks.csv`.

  | Variante | Recall de classificação: outros 44 / internos 8 | 1º acerto no bloco (mediana, instâncias) | Alarme (τ = 60): outros / internos |
  |---|---|---|---|
  | `orig` | 0,921 / 0,931 | 5 / 4,5 | 0,54 / 0,67 |
  | `none` | 0,903 / 0,919 | 5 / 5 | — |
  | `ph` | 0,907 / 0,926 | 5 / 5 | 0,05 / 0 |
  | `eddm` | 0,948 / 0,944 | 4 / 4 | 0,97 / 1,00 |
  | `NoChange` | 0,992 / 0,991 | 1 / 1 | — |

  Os 8 ataques internos são reconhecidos tão bem quanto os outros, e nenhum bloco passa sem acerto. Isso não quer dizer que os sensores revelem esses ataques. Com rótulo imediato, o modelo acerta a partir da ~5ª instância de qualquer ataque, porque aprende com o próprio rótulo. O `NoChange` acerta da 1ª instância em diante. É a mesma conclusão da E-delay (Fase 6): o desempenho vem do rótulo imediato, e com ele a "dificuldade" de cada ataque nos dados não aparece. Detalhes por bloco em `fase5/q2_p9_block_recall.csv` e `q3_p9_internal.csv`.

**Custo: passe dedicado** (1 worker, máquina livre, sem instrumentação, seed 1; `cost.csv`)

| Variante | HAI 20.07: parede | HAI 20.07: instâncias/s | vs. `orig` | WDT: parede |
|---|---|---|---|---|
| `orig` | 17,9 min | 925 | — | 18,8 s |
| `hddm_a_warn` | 18,5 min | 899 | +3 % | 20,0 s |
| `eddm` | **14,4 min** | 1 156 | **−20 %** | 21,0 s |
| `adwin` | **14,4 min** | 1 155 | **−20 %** | 20,7 s |
| `none` | 19,3 min | 862 | +7 % | 20,6 s |
| `ph` | 19,5 min | 849 | +9 % | 21,2 s |
| `hddm_w` | 20,5 min | 810 | +14 % | 21,7 s |

- **No HAI, o custo segue a memória (H1c).** Os detectores que reiniciam muito, e por isso mantêm árvores pequenas (`eddm` e `adwin`), são ~20 % mais rápidos que o `orig`. Os que quase não reiniciam (`none` e `ph`) e o `hddm_w` são 7–14 % mais lentos. Somado ao Q1: o `eddm` iguala ou supera o `orig` no MCC, com ~20× menos memória e ~20 % menos tempo.
- **No WDT, o tempo não discrimina:** todos ficam entre 19 e 22 s, dominados pela inicialização da JVM e do CapyMOA.
- O tempo da grade paralela da Fase 3 era ~3,3× o do passe dedicado no HAI (`cpu_s` de 3 870 s contra 1 185 s no `orig`), o que confirma a correção do L11.
- **Verificação do passe:** o 1º job (`orig` no HAI) rodou junto com a análise da Fase 5 e foi refeito sozinho. A diferença foi de 2 % (1 095 s contra 1 076 s de parede), e a versão contaminada ficou como `orig__s1.contaminado.json`. O `hddm_a_warn` deu MCC 0,9828 contra 0,9827 do `orig` no HAI, ou seja, não é idêntico ao `orig` fora do WDT, mas a diferença fica bem abaixo do limiar.

### Fase 6: Q3, extensão E-delay e relatório
- [x] Q3 completo: alarmes internos e detectores-sonda, nos 3 datasets com ataques múltiplos (WDT, HAI 20.07 e HAI 23.05). Atraso, alarmes falsos, curva de compromisso e o teste de acaso. P9 respondido na Fase 5.
- [x] E-delay *(se aprovada)*: o efeito do atraso de rótulo sobre o MCC, o κ_T e a coincidência dos alarmes.
- [ ] Relatório no mesmo molde do `RELATORIO.md`:
  - uma seção por questão, com veredito pela regra fixada antes;
  - tabelas e figuras geradas pelo `a_adc.report` (estendido);
  - limitações.

**Resultado da Fase 6: detectores-sonda** (`scripts/proposta_fase6_sonda.py`, saídas em `results/proposta/fase6/sonda_*.csv` e `error_profile.csv`)

O fluxo de erros 0/1 do ensemble passou pelos 5 detectores isolados, com os parâmetros padrão. A fonte principal é o `none` (sem realimentação), e o `orig` serve de conferência. São 10 seeds no WDT e 3 em cada HAI, e tudo levou 7,5 min.

**Onde o modelo erra (o confundidor do Q3, em números).** "Início" são as 60 primeiras instâncias do ataque, e "após o fim" as 60 seguintes. Fonte `none`:

| Dataset | Erro no início | Erro no meio | Erro após o fim | Erro no normal | Fração dos erros nas duas bordas |
|---|---|---|---|---|---|
| WDT | 8,3 % | 2,1 % | 5,3 % | 0,7 % | **78 %** |
| HAI 20.07 | 15,1 % | 1,9 % | 19,7 % | 0,4 % | 15 % |
| HAI 23.05 | 16,1 % | 2,1 % | 16,4 % | 0,6 % | 12 % |

Nas bordas do ataque o modelo erra 30 a 40× mais que no trecho normal. Com rótulo imediato, ele aprende o ataque em segundos e erra de novo quando o ataque acaba. Qualquer detector alimentado por esse fluxo tende a "coincidir" com os ataques.

**Compromisso entre os detectores na mesma entrada** (fonte `none`, τ = 60, média das seeds)

| Detector | HAI 20.07: recall | atraso ao início | falsos/h | HAI 23.05: recall | atraso ao início | falsos/h |
|---|---|---|---|---|---|---|
| HDDM_A | 0,44 | **3 s** | 0,05 | 0,67 | **3 s** | 0,16 |
| EDDM | **0,79** | 136 s | 0,33 | 0,75 | 70 s | 0,50 |
| ADWIN | 0,73 | 262 s | 0,11 | **0,80** | 85 s | 0,20 |
| HDDM_W | 0,29 | 396 s | 0,04 | 0,31 | 136 s | 0,08 |
| PH | 0,05 | 238 s | 0,01 | 0,03 | 192 s | 0,02 |

- **Os detectores diferem em sensibilidade, e o compromisso é claro.** O HDDM_A alarma em 3 s, logo que o erro sobe, com poucos alarmes falsos, mas perde de 1/3 a 1/2 dos ataques. O EDDM e o ADWIN pegam ~75–80 %, mais tarde e com até 6× mais alarmes falsos. O PH quase não dispara.
- **H3: confirmada no HAI**, contra o acaso com p ≤ 0,007 para todos os detectores com τ = 60, exceto o PH no 23.05 (p = 0,06).
- **No WDT a sonda é inconclusiva.** O erro do ensemble é raro demais: de 0 a 5 alarmes por run, nenhum detector rejeita o acaso, e o HDDM_A não dispara nenhuma vez.
- **A sonda difere dos alarmes de dentro do ARF**, em que há um detector por árvore com realimentação. Como sonda, o HDDM_A reage ao **início** do ataque (3 s). Dentro do ARF, o `orig` alarma no **fim** (Fases 3 e 5). O EDDM faz o contrário: dentro do ARF reage ao início com atraso 0, e como sonda demora 70–136 s. As árvores do ARF erram de forma diferente do ensemble, porque cada uma é treinada com *bagging*.
- A fonte do fluxo (`none` ou `orig`) não muda nenhuma dessas conclusões.

**Resultado da Fase 6: E-delay** (`scripts/proposta_fase6_delay.py`, saídas em `results/proposta/fase6/delay_*.csv`; seed 1)

| Dataset | Variante | MCC d = 0 | MCC d = 60 | MCC d = 600 | κ_T d = 0 | κ_T d = 600 | Drifts (d = 0 / 600) |
|---|---|---|---|---|---|---|---|
| WDT | `orig` | 0,941 | 0,106 | 0,083 | −1,6 | −42 | 891 / 840 |
| | `none` | 0,929 | 0,113 | 0,104 | −2,1 | −38 | 0 / 0 |
| | `eddm` | 0,937 | 0,092 | 0,053 | −1,8 | −43 | 275 / 261 |
| HAI 20.07 | `orig` | 0,983 | 0,763 | 0,228 | −7,0 | −386 | 926 / 926 |
| | `none` | 0,979 | 0,732 | 0,350 | −8,5 | −316 | 0 / 0 |
| | `eddm` | 0,982 | 0,761 | 0,150 | −7,1 | −555 | 1 406 / 1 406 |

- **O desempenho do A-ADC depende do rótulo imediato.** Com 60 instâncias de atraso, o MCC cai para ~0,1 no WDT, onde os ataques duram 46 instâncias na mediana. No HAI 20.07 cai para ~0,75, e com 600 s, mais que a duração mediana dos ataques (371 s), cai para 0,15–0,35. O modelo acerta porque aprende cada ataque **durante** ele. É o mesmo motivo de o `NoChange` superar todas as configurações (Fases 3–5).
- **Com atraso, o detector passa a atrapalhar.** No HAI com d = 600, o `none` (0,350) supera o `orig` (0,228) e o `eddm` (0,150). Reiniciar árvores quando o rótulo já está velho só descarta o que o modelo sabia. No WDT o MCC fica perto de 0,1 em todas as variantes. *Ressalva: é só a seed 1.*
- **Os alarmes não mudam, só se deslocam.** Com atraso d, os drifts são exatamente os de d = 0, deslocados em d instâncias (conferido instância a instância no `orig`). O nº de drifts no HAI é idêntico (926 e 1 406). No WDT ele cai um pouco porque as últimas d instâncias nunca são treinadas. Isso acontece porque o ARF calcula o erro de cada árvore no momento do treino, então a sequência de treino e os detectores são os mesmos, só que atrasados.
- **Consequência para o Q3:** com d = 600, o recall dos ataques no HAI só se recupera com τ = d + 60 (0,90 para o `orig`, igual a d = 0 com τ = 60). O alarme chega ~10 min depois do fim do ataque e, como sinal de ataque, não serve na operação. Isso confirma que a coincidência entre alarmes e ataques é **mecânica**: ela vem do erro de treino, e não de algo que o detector veja nos sensores.
- **κ_T:** já era negativo com d = 0 (L7) e fica muito negativo com atraso (até −555). O `NoChange` com rótulo atrasado seria o baseline justo, e fica como limitação.
- **Não classificados sobem com o atraso:** de 0,3 % para 8–17 % no WDT e para 2–7 % no HAI, bem além das d primeiras instâncias. Pela convenção eles ficam fora do MCC, e a causa não foi investigada. Isso entra como limitação.

## Custo estimado (4 workers; tempo de CPU medido na replicação)

| Bloco | Runs | CPU estimada | Tempo de parede |
|---|---|---|---|
| Referência instrumentada | WDT ~22 × 1 min; HAI ~7 × 35 min | ~4,5 h | ~1,2 h |
| Exploração WDT | ~50 × 1 min | ~0,9 h | ~15 min |
| Exploração aNomalies (D5 rejeitada) | 7 configurações × 3 seeds × 15 artefatos (~20 min de CPU por configuração e seed, medido na replicação) + baselines | ~7,5 h | ~2 h |
| Confirmação HAI 20.07 | 6 (+2 opcionais) × 35 min | 3,5–4,7 h | ~1–1,2 h |
| Confirmação HAI 23.05 | 12 × ~60 min + baselines | ~12,5 h | ~3,5 h |
| E-delay (opcional) | ~15, quase todos no HAI com seed 1 | ~4 h | ~1 h |
| **Total** | | **~32 h de CPU** | **~9 h de máquina** |

O que mais pesa é o HAI 23.05. A estimativa é de ~1,7× o 20.07 por run e é confirmada pelo piloto da Fase 5.

## Riscos

| # | Risco | Mitigação |
|---|---|---|
| P1 | O efeito do detector é menor que o ruído entre seeds (o piloto indica isso, L4) | A regra de decisão fixada antes evita ler ruído como efeito. "Sem diferença detectável" é um resultado válido e responde a pergunta da proposta ("o ARF sozinho já explica a maior parte?") |
| P2 | O WDT (9 206 instâncias, blocos curtos) é um filtro fraco para o HAI | 10 seeds no WDT, seleção por diversidade quando houver empate e o run opcional de transferência no HAI 20.07 |
| P3 | O HAI 23.05 estoura a memória ou o tempo com 86 atributos e 4 JVMs. **Aconteceu no piloto (Fase 5):** o `none` com seed 1 deu `OutOfMemoryError` com `-Xmx2500m` após 1h13, dentro do `measureByteSize()`, que percorre o grafo inteiro do ARF (log em `results/proposta/fase5_piloto_oom.txt`) | **4 GB também não bastaram:** com 2 workers, 7 dos 12 runs estouraram, sempre na medição. **Solução:** 1 worker com `--jvm-args "-Xmx7g -Xss10M"` (~52 min por run), e a medição passou a ser tolerante a falha, de modo que o run nunca se perde por ela (Fase 5) |
| P4 | Registrar eventos muda o resultado ou fica caro demais | Teste de não interferência (as previsões têm que ser idênticas às da replicação) e *k* > 1 com recuperação exata pelo `lastDriftOn` |
| P5 | Um detector com os parâmetros padrão quase nunca dispara ou dispara sem parar. **A Fase 0 confirmou os dois extremos:** o Page-Hinkley é conservador, e o EDDM e o HDDM_W disparam muito em dados ruidosos (1 734 e 671 falsos alarmes no SEA) | Reportar como resultado (o nº de alarmes é métrica do Q3), sem ajustar parâmetros para "dar certo". Ajuste fino fica fora do escopo. Um detector que reinicia árvores sem parar pode derrubar o MCC, e isso também é resposta ao Q1 |
| P6 | A coincidência entre alarmes e ataques é mecânica (os detectores monitoram o erro do modelo, que sobe no ataque). **A Fase 3 confirmou:** os alarmes do `orig` caem ~3 s após o **fim** dos ataques, quase nunca dentro deles | Declarado como confundidor, com os detectores-sonda e a E-delay para separar os efeitos; o atraso ao fim é sempre reportado junto com o atraso ao início |
| P7 | O κ_T fica negativo para todos os modelos (L7) e não ordena nada | Reportar como achado sobre o protocolo e usar o Kappa-M, o MCC e a E-delay para comparar |
| P8 | ~~Os treinos do HAI 23.05 contêm ataques não rotulados~~ **Resolvido na Fase 1:** a documentação os descreve como o "Normal Dataset" | — |
| P9 | 8 ataques do HAI 23.05 visam pontos internos do controlador, que não estão entre os 86 atributos (Fase 1) | Reportar o recall e o atraso desses 8 separadamente. Recall baixo neles é limite dos dados, não falha do detector. **Fase 5:** com rótulo imediato, eles são reconhecidos tão bem quanto os outros 44 (recall de 0,93 contra 0,92 no `orig`), porque o modelo aprende com o rótulo e não com os sensores |

## Decisões para a equipe (desvios da proposta)

Respondidas pela equipe em 22/11/2026.

| # | Decisão | Recomendação | Por quê | Equipe |
|---|---|---|---|---|
| D1 | Seeds na Exploração do WDT | **10** em vez de 3 | Cada run custa ~1 min, e com 3 seeds o ruído (dp ~0,002–0,003) esconde efeitos de 0,005 (L4) | aprovada |
| D2 | Variante extra `hddm_a_warn` | **Incluir** | O L3 mostra que, na configuração do artigo, o background learner não atua. Testar isso custa 10 runs no WDT | aprovada |
| D3 | Rodar os 4 alternativos no HAI 20.07 com seed 1 | **Incluir** (+2 runs, ~1 h de CPU) | Sem isso, o Q2 não consegue dizer "se a melhor no WDT continua a melhor no HAI" | aprovada |
| D4 | Extensão E-delay (rótulo atrasado) | **Incluir** | O L7 mostra que, com rótulo imediato, um baseline trivial acerta 99,992 % no HAI. É a 4ª lacuna da proposta, e só o κ_T não a resolve | aprovada |
| D5 | O aNomalies só na Referência | **Sim** | Ele satura e tem um ataque por artefato, que começa num drift artificial (L8) | **rejeitada:** o aNomalies entra na Exploração (7 configurações, seeds 1–3, baselines), sem decidir a seleção dos 2 melhores |
| D6 | Detectores-sonda para o Q3 | **Incluir** | Comparam os detectores na mesma entrada, sem realimentação, por um custo quase nulo | aprovada |
| D7 | Detectores com os parâmetros padrão do MOA, o mesmo em `-x` e em `-p` | **Sim** | Isola a troca de detector, como a proposta pede, e espelha a Tabela 2. Ajustar parâmetros abriria outra grade | aprovada |

## Estrutura do código (o que muda no repositório)

```
configs/proposta.yaml          grade das Fases 3–6
src/a_adc/learners.py          + rs_arf(detector, warning, rebalance)
src/a_adc/evaluate.py          + drift_log_every, memory_every, label_delay
src/a_adc/metrics.py           + kappa_m, kappa_t
src/a_adc/drift_events.py      novo: blocos de ataque, alarmes, atraso, falsos alarmes, sonda, teste de acaso
src/a_adc/datasets.py          + HAI 23.05
src/a_adc/report.py            + tabelas e figuras de Q1–Q3
scripts/check_moa_compat.py    + detectores (Fase 0)
scripts/q3_drift_analysis.py   novo: análise do Q3 a partir dos .npz
tests/                         + test_drift_events.py, extensões nos testes existentes
RELATORIO_PROPOSTA.md          relatório final
```
