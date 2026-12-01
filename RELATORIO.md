# Relatório de replicação: A-ADC

**Artigo:** Ahmadi-Assalemi et al., *Adaptive learning anomaly detection and classification model for cyber and physical threats in industrial control systems*, IET Cyber-Physical Systems: Theory & Applications, 2025, [doi:10.1049/cps2.70004](https://doi.org/10.1049/cps2.70004).

**Data:** 18/11/2026 (E8, baselines triviais, em 19/11/2026). **Código e plano:** [PLANO_REPLICACAO.md](PLANO_REPLICACAO.md) (decisões, riscos R1–R12 e resultados por fase). **Tabelas e figuras:** [notebooks/02_tables.ipynb](notebooks/02_tables.ipynb), [notebooks/03_figures.ipynb](notebooks/03_figures.ipynb), [results/tables/](results/tables/) e [results/figures/](results/figures/).

## Resumo

Os resultados centrais do A-ADC **replicam** nos três datasets, dentro da tolerância de |Δ| ≤ 0,01:

- os quatro learners do A-ADC no aNomalies (Tabelas 4, 5 e 9);
- o WDT (Tabelas 7, 8 e 10), exceto o RS_TAC, que fica no limite;
- o HAI (Tabelas 7 e 8), com o mesmo ranking do artigo;
- a comparação com o baseline em batch no estilo SPEAR (Tabela 9).

Quatro afirmações **não replicam**:

| Afirmação do artigo | Artigo | Nosso | Diagnóstico |
|---|---|---|---|
| RS_HAT_P é fraco no aNomalies (Tabela 4) | κ 0,2445 | κ 0,9974 | O RS_HAT_P é extremamente sensível ao pré-processamento: cai para 0,90 com os bits como números e para 0 sem padronização. O 0,2445 indica uma entrada mal padronizada no pipeline do artigo, e não uma fraqueza do learner (E7d) |
| RS_HAT_ADWIN no aNomalies (Tabela 4) | κ 0,9739 | κ 0,9988 | Sem explicação: nenhuma variante testada o leva para baixo |
| O tuning `-m 10` eleva o RS_ARF no HAI para MCCw 0,987 (§4–5) | 0,987 | 0,9753 (MOA 2024.07); 0,9797 (MOA 2021.07) | No MOA 2021.07 a melhora existe, mas é de +0,0007. Nenhuma das 21 configurações passa de 0,983 |
| SAMkNN no HAI, MCC (§5.1) | 0,989 | 0,9596 | Sem explicação. No WDT replica (0,9621 vs. 0,959) |

Duas outras afirmações replicam só em parte:
- **E5:** o `stream_to_offline` custa +15 % no RS_ARF e até +165 % no DDM_NB. O artigo diz "sem diferença significativa".
- **E0:** o KPSS com tendência rejeita a estacionariedade do ultrassônico por pouco (p = 0,033).

> **Ressalva sobre o que esses números medem (E8).** O classificador trivial `NoChange`, que só repete o último rótulo visto, sem olhar nenhum atributo, **supera todos os learners do A-ADC nos três datasets**: κ 0,99996 no aNomalies, 0,9772 no WDT e 0,9978 no HAI. Os rótulos vêm em blocos longos e, na avaliação prequencial, cada rótulo verdadeiro fica disponível logo após a previsão. No aNomalies o efeito é extremo, porque cada artefato tem **uma única troca de rótulo**. A replicação é fiel ao artigo, mas os κ ≈ 0,999 refletem a estrutura dos streams, e não a capacidade de detecção (seção [Baselines triviais](#baselines-triviais-e8)).

## O que foi replicado e como

O modelo é rebalanceamento online (RebalanceStream), um classificador adaptativo (ARF, HAT ou NB) e detectores de drift (HDDM_A, ADWIN), com avaliação prequencial (*test-then-train*).

- **Learners:** as 6 strings CLI da Tabela 2, usadas literalmente no MOA real, via CapyMOA 0.15.1 (MOA 2024.07.2). O MOA 2021.07, versão do artigo, foi usado num subconjunto (E7c).
- **Pré-processamento** (Fig. 6 do artigo): filtros online e causais. Primeiro a imputação pela média ou moda do passado, depois o z-score incremental (Welford).
- **Dados:** os 15 artefatos do aNomalies, o WDT (9 206 instâncias, 40 atributos) e o HAI 20.07 (995 400 instâncias, 59 atributos).
- **Métricas:** κ, MCC e MCCw (que é igual ao MCC no caso binário), e as % de não classificados, incorretos e corretos. Instâncias não classificadas ficam fora da matriz de confusão (convenção do WEKA).
- **Seeds:** a comparação principal usa a seed 1, que equivale aos defaults do MOA e, portanto, à configuração do artigo. As seeds 2–5 medem a variância.
- **Volume:** 686 execuções prequenciais (652 da replicação e 34 dos baselines triviais do E8).

## Resultados

### aNomalies: Tabelas 4 e 5

O "overall" do artigo é a **soma das matrizes de confusão** dos 15 artefatos. A média por arquivo daria MCCw ≈ 0,93, porque o artefato `normal` tem MCC 0.

| learner | κ nosso | κ artigo | Δκ | MCCw nosso | MCCw artigo | κ seeds 1–5 | replica |
|---|---|---|---|---|---|---|---|
| RS_ARF_HDDM_A | 0,9999 | 0,9986 | +0,0013 | 0,9999 | 0,9990 | 0,9999 ± 0,0000 | sim |
| FIHTE_ARF_HDDM_A | 0,9999 | 0,9987 | +0,0012 | 0,9999 | 0,9990 | 0,9999 ± 0,0000 | sim |
| RS_HAT_ADWIN | 0,9988 | 0,9739 | +0,0249 | 0,9988 | 0,9750 | (determinístico) | não |
| RS_HAT_P | 0,9974 | 0,2445 | +0,7529 | 0,9974 | 0,2870 | 0,9965 ± 0,0024 | não |
| RS_TAC_ARF_ADWIN | 0,9999 | 0,9980 | +0,0019 | 0,9999 | 0,9980 | 0,9999 ± 0,0001 | sim |
| DDM_NB_HDDM_A | 0,9999 | 0,9988 | +0,0011 | 0,9999 | 0,9988 | (determinístico) | sim |

| learner | % não class. (nosso / artigo) | % incorreto (nosso / artigo) |
|---|---|---|
| RS_ARF_HDDM_A | 0,0007 / 0,0013 | 0,0020 / 0,0034 |
| FIHTE_ARF_HDDM_A | 0,0007 / 0,0014 | 0,0020 / 0,0030 |
| RS_HAT_ADWIN | 0,0046 / 0,0052 | 0,0177 / 0,0608 |
| RS_HAT_P | 0,0007 / 0,0007 | 0,0388 / **13,7928** |
| RS_TAC_ARF_ADWIN | 0,0015 / 0,0015 | 0,0015 / 0,0059 |
| DDM_NB_HDDM_A | 0,0020 / 0,0028 | 0,0016 / 0,0028 |

![Fig. 11](results/figures/fig11_anomalies_mccw.png)

![Fig. 12](results/figures/fig12_anomalies_rates.png)

### WDT e HAI: Tabelas 7, 8 e 10

| dataset | learner | κ nosso | κ artigo | Δκ | κ seeds 1–5 | replica |
|---|---|---|---|---|---|---|
| WDT | RS_ARF_HDDM_A | 0,9413 | 0,9332 | +0,0081 | 0,9425 ± 0,0017 | sim |
| WDT | FIHTE_ARF_HDDM_A | 0,9413 | 0,9332 | +0,0081 | 0,9425 ± 0,0017 | sim |
| WDT | RS_TAC_ARF_ADWIN | 0,9607 | 0,9486 | +0,0121 | 0,9654 ± 0,0033 | não (no limite) |
| WDT | DDM_NB_HDDM_A | 0,9282 | 0,9245 | +0,0037 | (determinístico) | sim |
| HAI | RS_ARF_HDDM_A | 0,9827 | 0,9809 | +0,0018 | 0,9799 ± 0,0027 | sim |
| HAI | FIHTE_ARF_HDDM_A | 0,9827 | 0,9809 | +0,0018 | 0,9799 ± 0,0027 | sim |
| HAI | RS_TAC_ARF_ADWIN | 0,9905 | 0,9862 | +0,0043 | 0,9878 ± 0,0016 | sim |
| HAI | DDM_NB_HDDM_A | 0,9852 | 0,9845 | +0,0007 | (determinístico) | sim |

- **Ranking:** é o mesmo do artigo nos dois datasets. No WDT: RS_TAC > RS_ARF = FIHTE > DDM_NB. No HAI: RS_TAC > DDM_NB > RS_ARF = FIHTE.
- **Tabela 8:** as % de incorretos ficam a até 0,4 ponto percentual das do artigo. As nossas % de não classificados são sistematicamente um pouco menores (HAI: 0,39 vs. 0,62 no RS_ARF).
- **Tabela 10:** os 18 valores de recall e F1 por classe no WDT replicam, todos com |Δ| ≤ 0,01. O maior desvio é o F1 da anomalia no RS_TAC (+0,0099).
- **MCCw do FIHTE no WDT:** o artigo traz 0,949, mas o κ do FIHTE é 0,9332, igual ao do RS_ARF. Deve ser erro de digitação; aqui, o MCCw do FIHTE é igual ao do RS_ARF.

![Fig. 13](results/figures/fig13_mccw_datasets.png)

### Baseline em batch no estilo SPEAR: Tabela 9

O baseline é um `StackingClassifier` com RF, ExtraTrees, HistGradientBoosting, kNN e LR, sobre features de janela móvel de 10 s, avaliado em holdout 70/30 por artefato. O artigo não descreve os base learners do SPEAR, então este é uma reimplementação aproximada (R8).

| classificador | F1A nosso | F1A artigo | RecallA nosso | RecallA artigo | replica |
|---|---|---|---|---|---|
| SPEAR (batch) | 0,9885 | 0,990 | 0,9862 | 0,990 | sim |
| RS_ARF_HDDM_A | 0,9999 | 0,999 | 0,9998 | 0,997 | sim |
| FIHTE_ARF_HDDM_A | 0,9999 | 0,999 | 0,9998 | 0,998 | sim |
| DDM_NB_HDDM_A | 0,9999 | 0,998 | 0,9998 | 0,996 | sim |

A conclusão do artigo se mantém: o A-ADC supera o batch. A diferença está nos artefatos de alta prevalência, onde o batch erra mais: `plastic_bag` com recall 0,966, `bad_conection` e `spoofing`. Mas a comparação favorece os learners online: o batch é avaliado num holdout estratificado aleatório, e os learners online, num stream com um único bloco de anomalia por artefato. Nessas mesmas condições, o `NoChange` também supera o batch, com F1A 0,99996 (E8).

![Fig. 14](results/figures/fig14_spear_f1a.png)

![Fig. 15](results/figures/fig15_spear_recalla.png)

### Tuning no HAI (E3) e SAMkNN (E6)

| MOA | `-m` | MCCw nosso | MCCw artigo | Δ |
|---|---|---|---|---|
| 2024.07 (CapyMOA) | 60 | 0,9827 | 0,981 | +0,0017 |
| 2024.07 (CapyMOA) | 10 | 0,9753 | 0,987 | −0,0117 |
| 2021.07 | 60 | 0,9790 | 0,981 | −0,0020 |
| 2021.07 | 10 | 0,9797 | 0,987 | −0,0073 |

- **A melhora do tuning não replica.** Testamos `-m` de 10 a 60 com 10, 50 e 100 árvores, mais as variantes `-u` (sem detecção de drift) e `-q` (sem background learner). A melhor configuração é `-m 60 -s 50`, com 0,9828; nenhuma chega a 0,987.
- **A versão do MOA importa aqui:** no 2024.07, o `-m 10` *piora* o resultado; no 2021.07, melhora, mas só +0,0007. Para comparação, as seeds do `-m 60` variam de 0,977 a 0,983.
- **SAMkNN:** MCC 0,9621 no WDT (o artigo dá 0,959; replica) e 0,9596 no HAI (o artigo dá 0,989; não replica).

![E3](results/figures/fig_e3_tuning.png)

### Baselines triviais (E8)

O E8 roda dois classificadores triviais do MOA, com a seed 1 e o mesmo pipeline dos outros: o `functions.NoChange`, que prevê o último rótulo visto, e o `functions.MajorityClass`. Tabela completa: [results/tables/e8_trivial_baselines.md](results/tables/e8_trivial_baselines.md).

| classificador | κ aNomalies | FN aNomalies | FP aNomalies | κ WDT | κ HAI |
|---|---|---|---|---|---|
| **NoChange** | **0,99996** | **14** | 0 | **0,9772** | **0,9978** |
| MajorityClass | 0 | 181 525 | 0 | 0 | 0 |
| RS_TAC_ARF_ADWIN | 0,99990 | 34 | 0 | 0,9607 | 0,9905 |
| DDM_NB_HDDM_A | 0,99989 | 35 | 0 | 0,9282 | 0,9852 |
| RS_ARF_HDDM_A | 0,99987 | 43 | 0 | 0,9413 | 0,9827 |
| FIHTE_ARF_HDDM_A | 0,99987 | 43 | 0 | 0,9413 | 0,9827 |
| RS_HAT_ADWIN | 0,99883 | 388 | 0 | 0,7461 | — |
| RS_HAT_P | 0,99744 | 852 | 0 | 0,6559 | — |

**Por que os valores do aNomalies saem ≈ 0,9999:**

- **Cada artefato tem só uma troca de rótulo.** Ele é o arquivo `normal` inteiro (134 224 instâncias, rótulo 0), seguido do arquivo de anomalia inteiro (rótulo 1). Na avaliação prequencial, o learner só precisa perceber essa troca uma vez:
  - todos os learners têm **0 falsos positivos**;
  - o RS_ARF erra só as 2 a 4 primeiras instâncias de anomalia de cada artefato.
  - O `NoChange` erra exatamente 1 instância por artefato, a da troca, e por isso fica com 14 FN no total.
- **A soma das matrizes repete o mesmo trecho normal 15 vezes.** Os 2 013 345 TN do "overall" são 15 × 134 223 instâncias do mesmo arquivo, cerca de 92 % da matriz. Nesse trecho, todos os learners acertam tudo.
- **O spoofing é um sinal claro disso.** Ele é rotulado 1 no arquivo inteiro, inclusive onde os valores são iguais ao normal, e mesmo assim todos os learners com ARF ficam com κ 0,9999. O learner está acompanhando o regime, não reconhecendo o ataque.

**WDT e HAI:** também têm rótulos em blocos longos, com 28 e 40 episódios de ataque. O `NoChange` erra só 2 instâncias por episódio, uma na entrada e outra na saída, e ainda assim supera todos os learners.

**Implicação:** κ, MCC e F1 com rótulo imediato não separam esses modelos de um preditor que ignora os atributos. Duas formas de avaliação conseguem separar: as métricas relativas ao `NoChange` (κ_T) e a avaliação com rótulo atrasado. As duas fazem parte da proposta ([PLANO_PROPOSTA.md](PLANO_PROPOSTA.md), L7). O artigo não traz nenhum baseline trivial, e o κ 0,9986 que ele reporta sugere que os seus streams têm a mesma estrutura.

## Sensibilidade às decisões da replicação

O artigo deixa várias decisões em aberto. Cada decisão que tomamos foi testada com uma variante: o κ "overall" com a seed 1 está em [results/tables/e7_sensitivity.md](results/tables/e7_sensitivity.md).

| Decisão | Variante | Efeito |
|---|---|---|
| Setpoints `s5`/`s6`, que vazam o rótulo em 9 artefatos (R4) | E1b, sem `s5..s10` | Nos learners do A-ADC, de 0,9999 para 0,9998: **o 0,999 não vem do vazamento**, e sim da estrutura em blocos dos streams (E8) |
| Bits de boias e bombas como atributos nominais (R1) | E7a/E7d, bits como 0/1 numéricos | RS_HAT_P de 0,997 para 0,90; DDM_NB no WDT de 0,928 para 0,900; os learners com ARF mudam até 0,009 (RS_TAC no WDT) |
| Z-score online (R9/R11) | E7d, sem padronização | **RS_HAT_P colapsa para κ = 0**; os outros não mudam |
| MOA 2024.07 em vez de 2021.07 (R2) | E7c, MOA 2021.07 real | Idêntico no aNomalies; até 0,003 no WDT (sem aproximar do artigo); muda a direção do tuning do E3 |
| Agente de medição de memória do MOA (R12) | refeito com e sem o agente | Previsões idênticas instância por instância |

![E7d](results/figures/fig_e7d_rs_hat_p.png)

## Outros resultados

- **E0, estacionariedade (KPSS com tendência, como no artigo):** o ultrassônico do comportamento normal dá estatística 0,166 e **p = 0,033**, o que rejeita a estacionariedade a 5 %, por pouco. Sem tendência, ele é estacionário. O artigo não diz em qual série fez o teste.
- **E5, custo do `stream_to_offline`:** a cópia gravada é íntegra (mesmo SHA-256 da seção de dados do ARFF de origem). O custo é de ~0,14 ms por instância, o que dá +15 a 17 % no RS_ARF e +83 a 165 % no DDM_NB. O artigo diz "sem diferença significativa", o que só vale para os learners pesados. Parte do custo vem da nossa escrita em Python (via JPype).

## Desvios e ambiguidades do artigo

- **Ambiguidades do texto:**
  - "RS" aparece tanto como *Rebalance Stream* quanto como *Random Subset*.
  - A coluna de rótulos da Tabela 6 está desalinhada.
  - O MCCw 0,949 do FIHTE no WDT (Tabela 7) parece erro de digitação.
  - O intervalo de relatório aparece como 1 000 e como 10 000 instâncias.
  - A legenda da Fig. 7 diz "A-CAYDN".
  - O "mFeaturesMode = 60" do texto foi interpretado como o `-m` (mFeaturesPerTreeSize, em modo percentual), não como o `-o`.
- **FIHTE e RS_ARF são indistinguíveis:** dão previsões idênticas em todos os datasets e seeds (108 pares comparados). Com os limites padrão, o RebalanceStream nunca troca para os modelos rebalanceados, e o FIHTE envolve o mesmo ARF. O artigo os trata como dois classificadores.
- **Pipeline do artigo:** pelo texto (§3.2), parece ter sido o WEKA Knowledge Flow com os classificadores do MOA. Não se sabe como funcionam a padronização e a imputação incrementais do WEKA (R11). É a causa provável da divergência do RS_HAT_P.
- **Dados:**
  - O HAI tem 995 400 linhas em vez de 999 000 (R5).
  - O WDT foi usado sem o `phy_att_4`.
  - Os artefatos do aNomalies foram montados como normal + anomalia, com um timestamp por instância.
- **Aspectos de execução:**
  - Versão do MOA 2024.07 em vez de 2021.07, com as mesmas opções e defaults (R2).
  - Seeds fixadas e propagadas aos learners aninhados (R6).
  - Faltantes sem histórico recebem um valor neutro (R9).
  - A seleção de atributos ("conhecimento especialista") não é descrita; usamos todos os sensores e atuadores.

## Como reproduzir

```bash
uv sync --locked
uv run python scripts/check_raw_data.py
uv run python scripts/build_datasets.py                          # data/processed (~5 min)
uv run python scripts/run_experiments.py --config configs/experiments.yaml   # ~6 h com 4 workers
uv run python scripts/e0_kpss.py
uv run python scripts/e4_baseline_batch.py --n-jobs -1
uv run python scripts/e5_stream_to_offline.py                    # com a máquina livre
uv run python scripts/run_experiments.py --config configs/experiments.yaml collect
uv run python scripts/make_report.py                             # results/tables e results/figures
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_tables.ipynb notebooks/03_figures.ipynb
```

O MOA 2021.07 (E7c) precisa da distribuição oficial em `moa-release-2021.07.0/`.
