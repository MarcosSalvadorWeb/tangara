---
title: "tangara — Guia do usuário"
subtitle: "Estimação de grafos markovianos a partir de séries temporais discretas multivariadas (v0.3)"
lang: pt-BR
---

# 1. O que o pacote faz

Você observa $d$ variáveis discretas ao longo do tempo: opiniões de pessoas de um grupo, movimentos diários de ações,
eletrodos de EEG binarizados. Os dados formam uma tabela com uma linha por instante e uma coluna por variável. O
`tangara` estima o **grafo de dependências condicionais** entre as variáveis. Uma aresta $u - v$ significa que
$X_u$ e $X_v$ continuam dependentes mesmo condicionando em todas as outras variáveis; a ausência de aresta é uma
independência condicional.

O modelo estatístico é um *campo aleatório de Markov num grafo* (Lauritzen, 1996). Os dados **podem ter dependência
temporal**: pela teoria de Leonardi & Severino (2023), o estimador de pseudo-verossimilhança penalizada recupera o grafo
verdadeiro com probabilidade um quando $n \to \infty$, desde que o processo seja $\psi$-mixing com
$\psi(\ell) = O(\ell^{-(1+\varepsilon)})$.

# 2. Instalação

```bash
pip install "tangara[all] @ git+https://github.com/MarcosSalvadorWeb/tangara.git"
```

`[all]` inclui o statsmodels (testes temporais), o matplotlib e o networkx (figuras).

# 3. Tour de cinco minutos

```python
import tangara as tg

# 12 amigos, opiniões binárias ao longo de 3000 dias
data = tg.load_example("social")
# DataFrame: linhas = tempo, colunas = variáveis (estados inteiros)
X = data.X

# (1) dependência temporal: Ljung–Box, sequências, ordem de Markov, bloco, mixing

temporal = tg.analyze_temporal(X)
print(temporal.summary())
temporal.plot()

# (2) estima o grafo, escolhendo a penalidade por validação cruzada temporal
result = tg.fit_graph(X, tune=True)
print(result.summary())                   # parâmetros, arestas e força de cada uma
result.adjacency                          # a matriz de adjacência (DataFrame de 0/1)
result.plot()                             # grafo + mapa de calor da adjacência
result.plot_tuning()                      # curva de CV da penalidade

# (3) o grafo é estável?  bootstrap com concordância de Jaccard, respeitando o tempo
boot = result.bootstrap(n_boot=200, scheme="stationary")
print(boot.summary())
boot.plot()

# (4) as arestas são significativas?  permutação em blocos com controle de FDR
tests = result.permutation_test(n_perm=999)
tests[["u", "v", "p_value", "q_bh", "significant"]]
```

Os seus dados só precisam estar num `pandas.DataFrame` com estados inteiros (0, 1, 2, ...). Séries contínuas podem
ser discretizadas com `tg.binarize` ou `tg.discretize` (use `fit_on=slice(0, n_treino)` para não olhar o futuro).

# 4. Conceitos em uma página

| Termo | Significado |
|---|---|
| vizinhança $\mathrm{ne}(v)$ | menor conjunto $W$ com $P(x_v \mid x_{\text{resto}}) = P(x_v \mid x_W)$ |
| grafo $G^\ast$ | aresta $u - v$ se e somente se $u \in \mathrm{ne}(v)$ (simétrico) |
| pseudo-verossimilhança | $\log \hat L(G) = \sum_v \sum_t \log \hat P(x^{(t)}_v \mid x^{(t)}_{G(v)})$ |
| constante de penalidade $c$ | $\hat G = \arg\max_G \{\log \hat L(G) - c \log n \sum_v \lvert A\rvert^{\lvert G(v)\rvert}\}$; $c$ maior = grafo mais esparso |
| $\psi$-mixing | a dependência entre passado e futuro decai com a distância temporal $\ell$ |
| índice de Jaccard | $J(E_1, E_2) = \lvert E_1 \cap E_2\rvert / \lvert E_1 \cup E_2\rvert$; 1 = conjuntos de arestas idênticos |

# 5. Escolhendo o método

`fit_graph(X, method=...)`

| `method` | O que faz | Parâmetro | Quando usar |
|---|---|---|---|
| `"global"` (padrão) | maximiza a pseudo-verossimilhança penalizada global sobre grafos não direcionados (Leonardi & Severino, 2023) | `c` | padrão; consistente sob mixing |
| `"neighborhood"` | uma vizinhança penalizada por nó, combinadas com `rule="or"`/`"and"` (Leonardi, Carvalho & Frondana, 2023) | `c` | rápido, clássico |
| `"greedy"` | busca gulosa por influência condicional com limiar $\chi^2$ corrigido pela dependência temporal (Bresler, 2015; Carvalho, 2023) | `level` | muitas variáveis |

A penalidade `c` pesa mais quando o mixing é lento (persistência forte): nesse caso, `c` pequeno gera arestas espúrias
mesmo com $n$ grande. **Use `tune=True`**: o `c` é escolhido maximizando a pseudo-verossimilhança fora da amostra numa
validação cruzada temporal, o que compensou o mixing lento em todos os nossos exemplos.

# 6. Escolhendo o esquema de validação e reamostragem

| Situação | Validação cruzada (`cv=`) | Bootstrap (`scheme=`) | Permutação (`method=`) |
|---|---|---|---|
| linhas independentes | `"kfold"` | `"iid"` | `"conditional"` |
| dependência temporal fraca | `"temporal"` ou `"hv_block"` | `"stationary"` | `"block_conditional"` |
| persistência forte (tipo EEG) | `"temporal"` com `gap` | `"stationary"` (bloco de Politis–White) | `"block_conditional"` ou `"shift_conditional"` |

Ignorar o tempo é **otimista**. No exemplo da rede social (com `c = 0,5`), o bootstrap i.i.d. deu Jaccard médio de
0,95, e o bootstrap em blocos, 0,78. No EEG, o teste de permutação ingênuo marcou 97% das não-arestas como
significativas; a permutação em blocos, 3%.

# 7. Lendo as saídas

* `result.summary()`: método, parâmetro, $n$, $p$, número de arestas e lista de arestas ordenada pela **força** (quanto
  a pseudo-log-verossimilhança cai se a aresta for removida).
* `result.adjacency`: matriz simétrica de 0/1; `result.degrees()`: número de vizinhos de cada variável.
* `result.conditional_table("Gil")`: o $P(x_{\text{Gil}} \mid \text{vizinhos})$ estimado.
* `boot.summary()`: Jaccard médio com o grafo dos dados completos e o intervalo de 95%;
  `prop_identical_to_reference`; `boot.edge_frequency` (seleção por estabilidade); `boot.stable_graph(0.6)`.
* `result.convergence()`: Jaccard em subamostras crescentes; deve se aproximar de 1.
* `tests`: para cada aresta, a estatística (informação mútua condicional), os p-valores unilaterais de permutação em
  cada direção, `p_value` (Bonferroni nas duas direções), `p_holm` (FWER), `q_bh` (FDR) e `significant`.
* `temporal.summary()`: testes de dependência e o diagnóstico de $\psi$-mixing. `consistent` significa que o
  $\psi(\ell)$ empírico decai como $\rho^\ell$ ou como $\ell^{-\beta}$ com $\beta > 1$.

# 8. Armadilhas

* **Poucas permutações.** Com $B$ permutações, o menor p-valor possível é $1/(B+1)$; depois da correção para $m$
  testes, é preciso $B \gtrsim 2m/\alpha$. A função avisa.
* **Tamanho do alfabeto.** Cada vizinho a mais multiplica o número de configurações por $\lvert A\rvert$; mantenha
  `max_degree` pequeno (padrão 4) e discretize de forma grossa.
* **Mixing só pode ser verificado, não provado.** Os diagnósticos rejeitam mixing claramente lento, mas não o certificam.
* **Bootstrap e penalidades pequenas.** As réplicas do bootstrap contêm linhas repetidas; com `c` pequeno, elas admitem
  arestas extras e a concordância cai (no exemplo do mercado: Jaccard médio de 0,69 com o `c = 0,28` escolhido pela CV
  e 1,0 com `c = 0,5`). Compare esquemas com o mesmo `c`, ou ajuste com `rule_select="one_se"`.
* **Não estacionariedade.** Verifique ADF/KPSS (`tg.diagnostics.stationarity_tests`) antes de interpretar um único
  grafo para todo o período.

# 9. Exemplos embutidos

| `load_example(...)` | Variáveis | Alfabeto | Dinâmica |
|---|---|---|---|
| `"social"` | 12 amigos em dois grupos ligados por uma ponte | 2 (apoia / não apoia) | 25% reconsideram por dia; persistência moderada |
| `"stocks"` | 9 ações em 3 setores + 2 ligações entre setores | 3 (cai / estável / sobe) | todas sorteadas diariamente; persistência fraca |
| `"eeg"` | 10 eletrodos do sistema 10-20, vizinhos no escalpo | 2 (potência baixa / alta) | 10% atualizados por passo; persistência forte |

Todos são gerados pela dinâmica de Glauber de um modelo de Potts (`tg.simulate_glauber`). A lei estacionária dessa
dinâmica é um campo aleatório de Markov no grafo conhecido `data.adjacency`, e ela é $\psi$-mixing com taxa
exponencial.

# 10. Referência rápida da API

```python
tg.fit_graph(X, method="global", c=None, tune=False, cv="temporal",
              scoring="log_likelihood", rule_select="best",
              max_degree=4, rule="or")                    # -> GraphResult
# -> TemporalAnalysis
tg.analyze_temporal(X)
tg.GlobalMRFGraphEstimator(c=0.5, search="greedy" | "annealing" | "exhaustive")
tg.MRFGraphEstimator(tg.MRFNeighborhoodSelector(c0=0.5, k_max=4), rule="or")
tg.graph_bootstrap(estimator, X, n_boot, scheme)
tg.graph_convergence(estimator, X)
tg.edge_permutation_test(X, adjacency, n_perm, method)
tg.diagnostics.{acf_test, ljung_box, runs_test, markov_order_test,
                 optimal_block_length, psi_coefficients, fit_mixing_rate,
                 markov_mixing}
# blocos de nível mais baixo
tg.MRFNeighborhoodSelector / MRFSearchCV / SGDConditionalModel
```

A documentação matemática completa (fórmulas, revisão das provas, simulações) está no relatório
`docs/report/tangara_v0.3.0_relatorio.pdf`.
