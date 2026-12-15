# Relatórios, figuras e exportação

```python
print(resultado)                                  # relatório padrão
resultado.report(details=True)                    # mais diagnósticos secundários
resultado.save_report("grafo.md", figure=True)    # .txt, .md, .html ou .tex, com a figura ao lado
resultado.export("grafo.graphml")                 # Gephi, Cytoscape, igraph, R (também .gexf, .csv, .json, .gml)
G = resultado.export()                            # um networkx.Graph
tg.set_seed(2026)                                 # análise inteira reprodutível
```

Toda figura `plot()` tem quatro painéis (a)–(d), à maneira dos gráficos de diagnóstico do GAMLSS: a estimativa,
sua incerteza, a checagem das hipóteses e a decisão. Painéis isolados saem com `kind=` (por exemplo
`resultado.plot(kind="graph")`). Os estados aparecem com seus rótulos (categorias, valores originais ou faixas de
`prepare`) em todas as tabelas e figuras.
