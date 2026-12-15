# Novidades da 0.6.2

* A aplicação ao câmbio virou um artigo separado, no mesmo formato dos artigos das aves e da Califórnia; o
  relatório técnico agora descreve o pacote e resume as aplicações.
* Correções: o aviso de "muitos estados" não aparece mais para a coluna interna das covariáveis de `adjust_for`, e a
  figura de `test_dependence_change` funciona quando não há arestas para testar.
* A página de aplicações traz os resultados atuais (versão 0.6) e os links para os artigos.

# Novidades da 0.6.1

* `tg.format_data`: limpa a tabela bruta (datas como índice, números com vírgula decimal, sim/não em qualquer grafia,
  grafias diferentes de categorias, colunas de identificador e constantes) e relata cada mudança.
* `tg.from_long` (tabela longa para larga) e `tg.events_to_table` (lista de eventos para janelas 0/1).
* Avisos `tg.TangaraDataWarning` e mensagens de erro com a coluna e o comando que resolve.
* Extra: `tg.impute_missing`, uma resposta simples a "posso usar isso para dados faltantes?".
* Relatórios: capas corrigidas; as aplicações às aves e à Califórnia viraram artigos separados.

# Novidades da 0.6

**Novo**
* `adjust_for=` em `fit_graph`: covariáveis (tendência, calendário, fatores comuns) na lei condicional de todo nó, sem
  virar nós do grafo; acompanham todas as reamostragens e testes.
* `resultado.structure()` / `tg.analyze_graph`: centralidades, nós-chave, pontos de articulação, pontes, motivos
  contra nulos que preservam os graus e estabilidade por bootstrap.
* `tg.check_mixing`: veredito por variável, blocos padrão de cada ferramenta e figura de quatro painéis.
* `tg.check_data`, `tg.input_format` e mensagens de erro que dizem a coluna e a solução.
* Rótulos dos estados em todas as tabelas e figuras; `tg.set_seed(s)`; exportação GraphML/GEXF/CSV/JSON/NetworkX;
  relatórios em Markdown, HTML e LaTeX; figuras de quatro painéis.
* Exemplos `football` e `markets`; paletas de aves com os HEX do autor e paleta institucional.

**Corrigido após a revisão teórica**: estimabilidade pela variância RBG, bloco do bootstrap circular, regra única
de blocos, nulo por blocos nas comparações de janelas, graus de liberdade do Wald, Ljung–Box a $\alpha/2$ e os textos
(alcance do teorema, fórmula de $G^2$, corolário de Potts, "marginais livres").

# Novidades da 0.5

**Novo nome:** o pacote agora é **tangara** (`import tangara as tg`); `import mrfselect` ainda funciona.

**Novo**
* `test_interaction` / `GraphResult.test_interaction(u, v)`: a interação de uma aresta (log da razão de
  chances condicional, modelo $[uS][vS][uv]$) com intervalo bootstrap em blocos e três testes.
* `test_dependence_change` / `GraphResult.test_dependence_change(split)`: a interação de cada aresta mudou
  entre períodos ou grupos, com as marginais fixas? Isola a mudança de dependência.
* `GraphResult.communities()`, `find_communities`, `tg.communities`: modularidade, teste contra grafos
  aleatórios com os mesmos graus, papéis dos nós, comparação com rótulos, estabilidade por bootstrap.
* `n_jobs` e `progress` em todos os laços; `set_config`, `get_config`, `config_context`.
* Paletas de aves do Brasil: `bird_palette`, `bird_cmap`, `use_birds`, `show_birds`.
* `report(details=True)`; divisão por datas; mensagens de erro mais claras.

**Mais rápido:** caminhos de vizinhança em cache entre valores da penalização, tabelas de contingência de
32 bits, testes de permutação vetorizados.

**Mudou:** comunidades numeradas a partir de 1; `UnitGraph.communities()` devolve um objeto `Communities`
(o `Series` antigo é `.labels`); relatórios mais curtos por padrão; aviso quando a penalização não foi
ajustada.

# Novidades da 0.4

**Novo**
* `scan_graph_change`, `test_graph_change`, `graph_samples`; `GraphResult.scan_change`, `.test_change`,
  `.samples`: mudança do grafo no tempo com a estatística $W$ de Cerqueira et al. (2017), uma
  estatística do tipo máximo $M$ para mudanças esparsas e um contraste de Jaccard $D_J$.
* `fit_unit_graph` e `UnitGraph`: grafos entre unidades a partir de covariáveis, com $k$ e distância
  escolhidos em conjunto; `homophily_test`, `graph_overlap_test` (QAP), `mantel_test`, `morans_i`,
  `spatial_knn_graph`, `haversine_matrix`, `taxonomic_distance`, comunidades de Louvain, bootstrap de covariáveis.
* Relatórios formatados para todo resultado (`print(result)`, `result.report(plot=True/False)`).
* `analyze_temporal(...).plot()` (visão geral) e `.plot(variable=...)` (detalhe em seis painéis).
* `bootstrap(..., scheme="cluster", groups=...)` para dependência por grupos (ex.: filogenética).
* `test_edges`, `convergence_curve` com saídas formatadas; `plot(node_groups=...)` colore nós por grupo.

**Renomeado** (os nomes antigos continuam funcionando): `NeighborhoodSelector`, `NodewiseGraphEstimator`,
`GlobalGraphEstimator`, `GreedyInfluenceSelector`, `ConditionalProbabilityModel`,
`GradientConditionalModel`, `NeighborhoodSearchCV`, `bootstrap_graph`; `method="nodewise"`.

**Corrigido**
* A cadeia de Markov conjunta é relatada como *não estimável* quando a maior parte das observações cai
  em estados conjuntos raros (antes colapsava em um único estado e relatava $\rho=0$).
* A disposição do grafo mantém componentes desconexas e nós isolados visíveis.
* As notas de interpretação nos relatórios e aplicações são calculadas a partir dos resultados.
