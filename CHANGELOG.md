# Changelog

## Não lançado

Aplicações e documentação
- Nova aplicação `applications/goalkeeper_eeg/`: revisão e reanálise completa da Iniciação Científica (EEG e escolhas
  no Jogo do Goleiro), na estrutura de pastas do repositório original; artigo `tangara_v0.6.2_goleiro.pdf`. Reproduz
  as 57 vizinhanças da IC e acrescenta grafos entre eletrodos com testes honestos, comunidades, grafo entre
  voluntários, ajuste pelo contexto, grafo do comportamento, outros estimadores e a revisão temporal dos estados do
  EEG (informação do feedback, posterior à decisão).
- `mrfstyle.sty`: versão, autor e equipe da capa configuráveis (`\mrfversao`, `\mrfautor`, `\mrfequipe`), com os
  valores anteriores como padrão.
- Bibliografia: Leonardi & Severino passa a citar a versão publicada (*Stochastic Processes and their Applications*
  180, 2025) em vez do preprint.

## 0.6.2

Correções
- `adjust_for`: a coluna interna das covariáveis não dispara mais o aviso de "muitos estados" (aparecia em todo
  bootstrap de um ajuste com covariáveis).
- `test_dependence_change(...).plot()` não falha mais quando o grafo não tem arestas.
- Site: as 94 imagens não estavam no repositório (o `.gitignore` excluía todo `*.png`), e a página de aplicações
  mostrava resultados da versão 0.5. Ambos corrigidos.
- O relatório técnico não compilava a partir de um clone limpo (lia um arquivo de `applications/output`, fora do Git).

Documentação e organização
- Artigo separado do câmbio (`tangara_v0.6.2_cambio.pdf`); o relatório técnico passa a descrever o pacote e resumir
  as aplicações.
- `docs/report/v06/build_pdfs.sh` compila todos os PDFs; `docs/site/build_site.py` reconstrói o site publicado.
- `.gitignore` reorganizado (arquivos auxiliares de LaTeX, PDFs intermediários, saídas locais); relatórios antigos em
  `docs/report/v02` e `v03`; o CI roda também na branch `master`.
- Artigo de consumo de eletricidade (`tangara_v0.6.2_energia.pdf`), com os dados reais da UCI: 3 arestas descontado o calendário, contra 8 sem ele; nenhuma mudança entre anos. O relatório técnico e o site passam a citá-lo.
- `applications/uci_household/analyze.py` revisado: circuito "resto da casa", comparação só entre anos completos,
  arquivo baixado à mão aceito, e geração das tabelas e números do artigo (`--report`).

## 0.6.1

Correções
- Capas dos relatórios: a faixa de título/cores estava deslocada (para a direita, com folga no topo) no artigo e no
  relatório de eficácia. Agora todas as capas usam o mesmo comando `\mrfcover` (faixa em largura total, margens zeradas).
- Artigo das aves: o texto dizia que nenhuma interação mudou; os resultados mostram 1 de 22 (BeakLength–Tarsus,
  q = 0,041; Simes p = 0,041). Discussões conferidas contra as tabelas.
- Página inicial do site: o título "tangara" agora fica dentro da faixa colorida, também no celular.

Novidades
- Formatação dos dados: `tg.format_data` (coluna de tempo como índice, números escritos como texto, vírgula
  decimal, sim/não, grafias de categorias, colunas identificadoras e constantes; registra cada mudança, nunca imputa),
  `tg.from_long` (formato longo → largo) e `tg.events_to_table` (lista de eventos → tabela por janela).
- Avisos e erros: `TangaraDataWarning`; avisos para tempo fora de ordem ou repetido, grafias diferentes da mesma
  categoria, estados raros e poucas linhas; erro para números escritos como texto; mensagens dizem a coluna e o
  comando que resolve.
- Extra: `tg.impute_missing` ("posso usar isso para dados faltantes?"), exemplo simples de preenchimento pelos
  vizinhos no grafo, fora do fluxo de entrada dos dados.
- Relatórios separados no estilo de artigo de revista: `tangara_v0.6.1_aves.pdf` e `tangara_v0.6.1_comunidades.pdf`;
  o artigo principal resume essas aplicações.

## 0.6.0

Novidades
- `adjust_for=` em `fit_graph` (módulo `adjust`): covariáveis (colunas de X, atalhos `"trend"`, `"weekday"`,
  `"weekend"`, `"month"`, `"quarter"`, `"hour"`, `"year"`, ou Series/DataFrames) entram na lei condicional de todo
  nó, sem virar nós; codificação padronizada (`adjust_states=3` faixas de quantis); penalização multiplicada pelo
  número de estratos; as covariáveis acompanham bootstrap, janelas e divisões, e entram no condicionamento de
  `test_edges`, `test_interaction` e `test_dependence_change`. Só para `method="global"`.
- `structure`: `result.structure()` / `tg.analyze_graph`: grau, força, intermediação, proximidade, autovetor,
  agrupamento, núcleo k, nós-chave, pontos de articulação, pontes, motivos (triângulos, tríades abertas, 3-estrelas,
  ciclos de 4, 4-cliques) contra grafos religados com os mesmos graus, razões de mundo pequeno e estabilidade por
  bootstrap (`P(key)`, `P(bridge)`). `tg.motif_counts`.
- `mixcheck`: `tg.check_mixing(X)` (veredito por variável e geral, blocos padrão, figura de 4 painéis) e
  `tg.block_lengths(X)`.
- `inputs`: `tg.check_data` (tipo de cada coluna, ausentes, estados raros, veredito), `tg.input_format`,
  `tg.export_graph` / `result.export(...)` (GraphML, GEXF, GML, CSV, JSON, NetworkX); mensagens de erro com a coluna
  e o comando que resolve.
- Rótulos dos estados (`result.state_labels`, também vindos de `prepare` e de categorias) em `conditional_table`,
  `test_interaction`, relatório do grafo e exportação.
- `tg.set_seed`, `tg.get_seed`, `tg.default_rng`: semente global para todo `random_state=None`.
- Relatórios exportáveis: `to_markdown()`, `to_html()`, `to_latex()`, `save_report(path, figure=True)`.
- Figuras de quatro painéis (`figures`) para `GraphResult`, testes de arestas, interação, mudança de dependência,
  convergência, comunidades, estrutura, mistura, amostras de grafos, varredura e diagnósticos temporais; `kind=`
  devolve os painéis isolados.
- Exemplos `football` (`simulate_football`, `passes_to_table`, `n_matches`) e `markets` (`dated_markets`: datas,
  estados rotulados, mudança conhecida).
- Paletas com os HEX do autor (ajustes em `papagaio`, `arara_guara`, `saira_sabia`) e `INSTITUCIONAL`.

Correções da revisão teórica
- Estimabilidade das log-razões de chances pela variância de Robins–Breslow–Greenland (`4/Var >= min_mass`).
- Bootstrap circular com o comprimento de Politis–White circular; Wald com graus de liberdade = posto de V.
- Regra única e conservadora de blocos nos testes de arestas, interação e mudança de dependência.
- `permutation="auto"`: nulo por blocos para janelas ordenadas com pelo menos 24 janelas.
- LR do teste de mudança com d(G-1) graus de liberdade; Ljung–Box a alfa/2, sem o teste duplicado em binárias.
- `analyze_temporal` aceita categorias (passa por `_check_coded`).

## 0.5.0

Nome
- O pacote passa a se chamar **tangara** (`import tangara as tg`). `import mrfselect` continua funcionando, com
  um `FutureWarning`, e devolve o mesmo pacote.

Novidades
- `interaction`: `test_interaction(u, v)` estima a interação de uma aresta (log da razão de chances condicional,
  modelo log-linear [uS][vS][uv], com S = vizinhos do par; estimador de Mantel–Haenszel) com intervalo
  λ ± 1,96 ep (bootstrap em blocos) e três testes (razão de verossimilhanças, a mesma estatística sob
  permutação em blocos dentro dos estratos de S, Wald com covariância bootstrap; em séries temporais a decisão
  usa o Wald).
  `test_dependence_change(split | groups)` testa, aresta por aresta, se a interação mudou entre períodos ou
  grupos com as marginais livres (λ por Mantel–Haenszel; Wald com covariâncias bootstrap em blocos dentro de
  cada período; BH; teste global de Simes; arestas do grafo estimado com todos os dados). Separa a mudança de
  dependência da mudança de marginais desde que o grafo tenha todos os vizinhos do par e cada período seja
  homogêneo (`conditioning="all"` é a verificação de sensibilidade); arestas sem contagens suficientes num
  período são marcadas como não estimáveis.
- `community`: `result.communities()` / `tg.find_communities(...)` / `tg.communities(...)`: Louvain (melhor de
  vários inícios), guloso, propagação de rótulos ou espectral; modularidade e teste contra grafos com os mesmos
  graus; papéis dos nós (Guimerà & Amaral); comparação com rótulos (ARI, NMI); estabilidade por bootstrap
  (coatribuição e partição de consenso); gráfico. Funciona em `GraphResult`, `UnitGraph`, matrizes e networkx.
- `palettes`: paletas de aves do Brasil. Categórica `"aves"` (8 cores validadas para daltonismo), versão escura,
  10 paletas por espécie, escalas sequenciais e divergentes; `bird_palette`, `bird_cmap`, `use_birds`,
  `show_birds`. Todos os gráficos usam a paleta ativa.
- Paralelismo e progresso: `n_jobs` e `progress` no bootstrap, testes de permutação, convergência, grafos por
  janela, validação cruzada, estabilidade, comunidades e testes de interação; `tg.set_config`,
  `tg.get_config`, `tg.config_context`. Resultados idênticos para qualquer `n_jobs`.
- `report(details=True)`: as saídas padrão mostram os testes principais; os secundários (estatística M,
  p-valores por aresta, Holm, ordem de Markov, cadeia conjunta, papéis de todos os nós...) ficam no modo
  detalhado.
- Divisões por data: `test_change`, `scan_change` e `test_dependence_change` aceitam uma data quando os dados
  têm índice de datas, uma fração em (0, 1) ou uma linha; cada lado precisa de pelo menos 30 linhas.

Velocidade
- O caminho de vizinhanças e as verossimilhanças de cada nó não dependem da constante de penalização; ficam em
  cache (LRU) e são reaproveitados entre ajustes nos mesmos dados (validação cruzada ~3x mais rápida).
- Tabelas de contingência com códigos int32 e dados transpostos; testes de permutação vetorizados (todas as
  permutações de um lote num único `bincount`); busca global pré-calcula em lote as verossimilhanças.

Mudanças de comportamento
- Comunidades numeradas a partir de 1 (C1 = a maior). `UnitGraph.communities()` devolve um objeto
  `Communities` (o antigo `Series` está em `.labels`).
- Relatórios mais curtos por padrão (veja `details=True`).
- `fit_graph` sem `tune=True` avisa que a penalização não foi ajustada.
- Mensagens de erro com as opções válidas (nomes de colunas, esquemas de bootstrap).
- Dependência nova: `tqdm`; `joblib>=1.3`.

## 0.4.0

Novidades
- `change`: teste de mudança do grafo no tempo (Cerqueira et al., 2017). `graph_samples` (grafos por janela),
  `test_graph_change` (estatísticas $W$, $W_k$, máximo $M$ e contraste de Jaccard; mudança aresta a aresta com
  Holm/BH), `scan_graph_change` (varredura do ponto de mudança, máximos locais, aviso de empate),
  `window_dependence` e nulos `permutation="exchangeable" | "block" | "cyclic" | "auto"`; aviso de mudança nas
  marginais (distância de variação total).
- `units`: grafos entre unidades (indivíduos, espécies, regiões). `fit_unit_graph` (kNN mútuo/união, $k$ pelo
  erro de reconstrução, Gower com covariáveis categóricas), `UnitGraph` (comunidades de Louvain, homofilia,
  Mantel, Moran, comparação com outro grafo, estabilidade), `homophily_test`, `graph_overlap_test`,
  `mantel_test`, `morans_i`, `spatial_knn_graph`, `haversine_matrix`, `taxonomic_distance`.
- Saídas: `report()` em todos os resultados (`plot=True` devolve a figura; `show=False` devolve o texto), com
  tabelas, réguas `====`, p-valores com piso de Monte Carlo e um parágrafo de leitura.
- `GraphResult`: `test_edges(split=...)` (testes pós-seleção honestos), `convergence_curve`, `scan_change`,
  `test_change`, `conditional_table`, `summary_frame`, `to_networkx`, colunas CMI e associação nas arestas.
- `prepare(data, n_states)` e `print_coding`; `discretize(missing=...)`.
- Diagnósticos temporais: Ljung–Box em $|x-\mathrm{mediana}|$ (agrupamento de volatilidade); bloco de
  Politis–White pelo maior dos dois; novos painéis de ACF/PACF/Ljung–Box.
- Três aplicações com dados públicos (câmbio diário, AVONET, habitação na Califórnia) em `applications/`.
- Site de documentação (Sphinx, inglês e português) em `docs/site/`; relatório em formato de artigo e relatório
  de eficácia em `docs/report/v04/`; revisão por conselho de modelos em `docs/conclave/`.

Mudanças de comportamento
- Bootstrap: padrão `scheme="subsample"` (metade dos blocos, sem reposição); `scheme="cluster"` com `groups`.
- `_check_coded` valida e recodifica as entradas: rejeita NaN, colunas contínuas, constantes e duplicadas;
  codifica texto e remapeia códigos inteiros para 0..K−1.
- `edge_permutation_test` alinha a matriz de adjacência às colunas de `X`.
- `markov_mixing` declara "não estimável" quando a cadeia conjunta colapsa.
- Rótulos de mistura ψ mais cautelosos ("geometric decay", "no evidence against", …).
- Estimador global usa busca progressiva na inicialização quando $p>12$.

Nomes novos (os antigos continuam como apelidos)
- `MRFNeighborhoodSelector` → `NeighborhoodSelector`; `MRFSearchCV` → `NeighborhoodSearchCV`;
  `KLGreedySelector` → `GreedyInfluenceSelector`; `SGDConditionalModel` → `GradientConditionalModel`;
  `EmpiricalConditionalModel` → `ConditionalProbabilityModel`; `MRFGraphEstimator` → `NodewiseGraphEstimator`;
  `GlobalMRFGraphEstimator` → `GlobalGraphEstimator`; `graph_bootstrap` também como `bootstrap_graph`;
  `method="neighborhood"` também como `method="nodewise"`.

Dependências
- `scipy`, `statsmodels` e `networkx` passam a ser obrigatórios; novos extras `docs` e `all`.

## 0.3.0

- `GlobalMRFGraphEstimator`: estimador global de Leonardi & Severino (2023) (busca gulosa, annealing ou exaustiva).
- Saída final com matriz de adjacência, força das arestas e `plot()` em todos os estimadores de grafo.
- `inference`: `graph_bootstrap` (iid, mbb, cbb, stationary) com Jaccard, `compare_bootstrap_schemes`,
  `graph_convergence`, `edge_permutation_test` (conditional, block_conditional, shift_conditional, crt; Holm e BH).
- `diagnostics.temporal`: ACF/PACF com Bartlett, Ljung–Box, runs test, ordem de Markov (LR e BIC), Politis–White;
  `diagnostics.mixing`: psi empírico, ajuste de taxa, cadeia de Markov conjunta.
- Dados: `simulate_glauber`, `load_example("social" | "stocks" | "eeg")`.
- API: `fit_graph`, `tune_graph`, `analyze_temporal`, `GraphResult`, `TemporalAnalysis`.
- `simulation.asymptotic_study`.
- Removidos `optimizer="momentum"` e `schedule="step"` do SGD; `schedule="cosine"` é o padrão.
- `KLGreedySelector`: padrão `tau="chi2"` com `n_effective="auto"`.
- Guias em inglês e português; relatório com revisão matemática.

## 0.2.0

- Splitters: `HoldoutSplit` (80/20), `KFoldSplit` (embaralhado; K fixo ou sorteado), `BlockedKFold` (hv-block),
  `MonteCarloSplit`, `RepeatedKFold`, `StratifiedKFoldSplit`, `make_cv`, `split_table`, `plot_splits`.
- `SearchSpace` (Grid, linspace, logspace, Uniform, LogUniform, IntUniform), busca em grade ou aleatória, `cost()`.
- `MRFSearchCV`: `scoring` (log_likelihood, rmse, nll, brier, accuracy, auc), `rule="elbow"`, `path_results_`,
  `complexity_curve_`, `elbow_`; `tune_hyperparameters` e `plot_tuning` (figura de 4 painéis); `elbow_point`.
- Port do mrfse: `search="annealing"`, `KLGreedySelector` (limiares auto e chi2), `penalty="mrfse"`, `alpha=0`,
  `simulate_dag_mrf`, `random_dag`, `moral_graph`.
- `SGDConditionalModel`: saturado / efeitos principais / interações; sgd, momentum, adam; 4 schedules; L2;
  group lasso proximal + polimento ISTA; early stopping.
- Colunas de `cv_results_` renomeadas para `val_<métrica>_mean/std/se` e `score_mean`.
- Relatório PDF gerado por `docs/report/build_report.py`.

## 0.1.0

Primeira versão: seleção de vizinhança MRF (verossimilhança penalizada e por CV), busca exaustiva e forward, `MRFSearchCV` (nested e legacy, regra de 1 erro-padrão), `TemporalSplit`, estimação de grafo, variáveis defasadas, diagnósticos temporais (ACF, estacionariedade, informação) e estruturais (estabilidade, suficiência). Equivalência numérica testada contra o `Core.py` da IC.
