# Migração 0.5 → 0.6

Nada quebra. Mudanças de comportamento a conhecer:

* Resultados de `test_interaction` e `test_dependence_change` podem mudar um pouco: o bloco do bootstrap circular ficou
  cerca de 13% mais longo e a regra de estimabilidade passou a usar a variância RBG (entradas antes descartadas podem
  ser testadas agora, como EUR–DKK na aplicação cambial).
* `test_edges` usa por padrão a regra conservadora de blocos (`tg.block_lengths(X)["edge tests"]`); antes, o dobro da
  mediana do comprimento de Politis–White. Passe `block_size=` para reproduzir números antigos.
* `test_change` / `scan_change` com `permutation="auto"` usam o nulo por blocos com 24 janelas ordenadas ou mais.
* As tabelas de `test_interaction` têm colunas com os nomes das variáveis (antes `u state`, `v state`) e os rótulos
  dos estados.
* `GraphResult.plot()` devolve a figura de quatro painéis; `plot(kind="graph")` dá só o grafo.

# Migração do código da IC para o `tangara` (antigo `mrfselect`)

## Correspondência de nomes

| IC (`src/core/...`) | `tangara` |
|---|---|
| `Configuracao` (caminhos e parâmetros globais) | parâmetros dos estimadores; caminhos ficam nos scripts |
| `CarregadorDados` | `examples/02_eeg_goalkeeper.py::load_volunteer` (específico dos dados) |
| `SeletorEletrodos.selecionar_candidatos` | `screening="correlation"` (ou `screen_features`) |
| `ModeloMRF.log_verossimilhanca` | `EmpiricalConditionalModel(...).fit(X, y).log_likelihood(X, y)` |
| `ModeloMRF.prever_probabilidades` | `EmpiricalConditionalModel(neighbors, unseen="marginal", threshold="f1")` |
| `SeletorModelos.selecionar_melhor_modelo_no_treino` | `MRFNeighborhoodSelector(c0, k_min, k_max).fit(X, y)` |
| `SeletorModelos.precomputar_log_verossimilhanca_cv` + `selecionar_modelo_validacao_cruzada` | `MRFNeighborhoodSelector(criterion="cv", cv=TemporalSplit(...))` |
| `SeletorModelos.avaliar_c0_validacao_cruzada` | `MRFSearchCV(strategy="legacy")` |
| `SeletorModelos._penalizacao` | `penalties.penalty_value` |
| `GerenciadorCache` | desnecessário (combinações geradas sob demanda) |
| `Complexity.py` (grade de `k_max`) | `MRFSearchCV(k_max_grid=[...])` e `path_summary` |
| `Complexity.avaliar_vizinhanca_em_cv` | `cross_validate_neighborhood` |
| `construir_splits_temporais` | `TemporalSplit(adapt=True)` |
| `separar_treino_teste` | `temporal_train_test_split` |
| `autocorrelacao` | `diagnostics.acf` |
| `ACF.py` (ADF, KPSS, CUSUM, médias móveis, ADF móvel, entropias, ganho temporal) | `diagnostics.stationarity_*`, `rolling_*`, `entropy`, `temporal_information_gain` |
| `ESTABILIDADE.py` (tamanho de bloco, MBB, CBB) | `diagnostics.estimate_block_size`, `moving_block_bootstrap_indices`, `circular_block_bootstrap_indices` |
| `Suficiencia.py` / parte de `ESTABILIDADE.py` (cheio × vizinhos, KL, retenção) | `diagnostics.neighborhood_sufficiency` |

Para reproduzir a configuração da IC: `TemporalSplit(n_splits=6, gap=40, max_train_size=450, adapt=False)`, `screening="correlation"`, `alpha=1.0`, `k_min=1`.

## Diferenças intencionais (correções)

1. **`alpha` na log-verossimilhança.** Em `ModeloMRF.log_verossimilhanca` e na verossimilhança condicional, a suavização estava fixa em `+1/+2`, ignorando `ALPHA_LAPLACE`; só a predição usava `alpha`. Agora o mesmo `alpha` vale em todo lugar (com `alpha=1` os números são idênticos).
2. **Configurações não vistas.** A seleção atribuía `1/2` a configurações ausentes do treino (prior de Laplace), mas a predição atribuía a frequência marginal. Agora há um único parâmetro, `unseen`, usado tanto na seleção quanto na predição. O padrão é `"laplace"`; `"marginal"` reproduz a predição antiga.
3. **Limiar de decisão.** O `prever_probabilidades` escolhia o limiar que maximiza o F1 *nos dados de treino*. O padrão agora é 0,5; `threshold="f1"` reproduz o comportamento antigo.
4. **Validação cruzada de `c0`.** A rotina original escolhia, em cada fold, a vizinhança pelo score calculado *na própria validação* e depois media essa mesma verossimilhança, o que é otimista. O padrão de `MRFSearchCV` é `strategy="nested"`: a estrutura é escolhida só no treino do fold e avaliada na validação. `strategy="legacy"` continua disponível e é testada contra o original.
5. **Tamanho de bloco.** `estimate_block_size` não força mais múltiplos de 3 no intervalo [6, 15] (regra específica da IC). O resultado fica limitado a `[min_size, max_fraction · n]`.
6. **Retenção de informação.** `information_retained` é `(LL_W − LL_nulo) / (LL_cheio − LL_nulo)`: a fração do ganho do modelo completo sobre o modelo marginal que a vizinhança captura. A métrica antiga `100 · ΣlogP_cheio / ΣlogP_W` era difícil de interpretar.
7. **Multiclasse e mais estados.** Alvos com K classes e preditores com mais de 2 estados usam a contagem geral de parâmetros `|configurações| · (K − 1)`, que se reduz a `2^k` no caso binário.

## O que ficou de fora (próximos passos)

Ficaram de fora da primeira versão, conforme o escopo escolhido: os modelos comparativos (logística, Naive Bayes, OvO/OvR), o pipeline de predição e os testes de hipótese (Wilcoxon empírico, bootstrap do LR, Diebold-Mariano, FBST, permutação em blocos). Os índices de bootstrap em blocos já estão em `diagnostics.resampling`, o que facilita acrescentar esses testes num módulo `tangara.tests_stat`.

## Mudanças da v0.3

- `SGDConditionalModel`: `optimizer="momentum"` e `schedule="step"` foram removidos (use `"adam"`/`"sgd"` e
  `"cosine"`/`"inverse"`/`"constant"`); o padrão de `schedule` passou a `"cosine"`.
- `KLGreedySelector`: o padrão passou de `tau="auto"` para `tau="chi2"`, com `n_effective="auto"` (correção do
  limiar pela dependência temporal). Para reproduzir a v0.2: `KLGreedySelector(tau="auto", n_effective=None)`.
- `MRFGraphEstimator` ganhou `edge_strength_`, `edge_table()` e `plot()`.

## Da versão 0.3 para a 0.4

Nenhum código antigo quebra: os nomes antigos continuam como apelidos. Três padrões mudaram e podem alterar números:

| O quê | 0.3 | 0.4 | Para reproduzir a 0.3 |
|---|---|---|---|
| Esquema do bootstrap | `"stationary"` | `"subsample"` | `bootstrap(scheme="stationary")` |
| Entradas | aceitas como vieram | validadas e recodificadas para 0..K−1 | recodificar antes; resultados iguais se já forem 0..K−1 |
| Nulo do teste de mudança | — (novo) | `permutation="auto"` | `permutation="exchangeable"` |

Nomes recomendados:

| 0.3 | 0.4 |
|---|---|
| `MRFNeighborhoodSelector` | `NeighborhoodSelector` |
| `MRFSearchCV` | `NeighborhoodSearchCV` |
| `KLGreedySelector` | `GreedyInfluenceSelector` |
| `SGDConditionalModel` | `GradientConditionalModel` |
| `EmpiricalConditionalModel` | `ConditionalProbabilityModel` |
| `MRFGraphEstimator` | `NodewiseGraphEstimator` |
| `GlobalMRFGraphEstimator` | `GlobalGraphEstimator` |
| `method="neighborhood"` | `method="nodewise"` |

Para dados brutos, use `X, coding = prepare(df, n_states=3)` em vez de chamar `discretize` coluna a coluna.

## Da versão 0.4 para a 0.5

O pacote mudou de nome: troque `import mrfselect as mrf` por `import tangara as tg`. O nome antigo continua
funcionando (com aviso). O que pode mudar números ou código:

| O quê | 0.4 | 0.5 |
|---|---|---|
| Nome | `mrfselect` | `tangara` (`mrfselect` é apelido) |
| `UnitGraph.communities()` | `Series` com rótulos 0..K-1 | objeto `Communities`, rótulos 1..K (`.labels`) |
| Testes de permutação | laço por permutação | vetorizado: mesma distribuição, outros números aleatórios |
| Saídas padrão | todos os testes | testes principais; `report(details=True)` mostra o resto |
| Cores | paleta genérica | paleta `"aves"`; `tg.use_birds(...)` troca |

Novos: `test_interaction`, `test_dependence_change`, `communities`, `n_jobs`, `progress`, `set_config`.
