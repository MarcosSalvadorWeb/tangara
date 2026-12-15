# Métodos

O **manual de métodos** (PDF, em português) explica cada método do pacote com a mesma estrutura: a definição com a
fórmula exata que o código calcula, como o pacote calcula ou aproxima, por que é um bom método (fundamento teórico ou
evidência de simulação) e quando falha. A referência de métodos do site, uma página por função e teste com a saída
real e a figura de quatro painéis, está em inglês:

| Tema | Funções | Página |
|---|---|---|
| Estimação do grafo | `fit_graph` | [Graph estimation](../en/methods/fit_graph.md) |
| Escolha da penalização | `fit_graph(tune=True)` | [Penalty selection](../en/methods/tuning.md) |
| Ajuste por covariáveis | `adjust_for=` | [Covariate adjustment](../en/methods/adjust_for.md) |
| Dados e rótulos | `check_data`, `prepare` | [Data check](../en/methods/check_data.md) |
| Dependência serial | `check_mixing`, `analyze_temporal` | [Serial dependence](../en/methods/check_mixing.md) |
| Concordância por bootstrap | `bootstrap` | [Bootstrap](../en/methods/bootstrap.md) |
| Curva de convergência | `convergence_curve` | [Convergence](../en/methods/convergence.md) |
| Testes de arestas | `test_edges` | [Edge tests](../en/methods/test_edges.md) |
| Interação | `test_interaction` | [Interaction test](../en/methods/test_interaction.md) |
| Mudança de dependência | `test_dependence_change` | [Dependence change](../en/methods/test_dependence_change.md) |
| Mudança do grafo | `test_change`, `scan_change` | [Graph change](../en/methods/graph_change.md) |
| Comunidades | `communities` | [Communities](../en/methods/communities.md) |
| Estrutura | `structure` | [Graph structure](../en/methods/structure.md) |
| Grafos entre unidades | `fit_unit_graph` | [Unit graphs](../en/methods/unit_graph.md) |
| Saídas | `save_report`, `export`, `set_seed` | [Outputs](../en/methods/outputs.md) |
