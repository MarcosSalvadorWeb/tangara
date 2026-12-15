# Exemplos e tutorial: a dependência mudou?

Todos os exemplos são simulados com semente fixa (`tg.load_example(nome)`): `social`, `stocks`, `eeg`,
`football` (11 jogadores, 90 minutos em janelas de 15 s, 1 = participou de um passe, jogo pelas pontas a partir do
minuto 60) e `markets` (6 ativos diários com datas, estados down/flat/up, mudança de dependência em 01/03/2022).

## Futebol: dos passes ao grafo

```python
fb = tg.load_example("football")
X = tg.passes_to_table(fb.meta["passes"], players=fb.X.columns, slot=0.25, end=90)   # igual a fb.X
resultado = tg.fit_graph(X)
```

```{figure} ../../_static/generated/football_graph.png
:class: framed
```

Uma partida mostra a rede de passes; dez partidas mostram a mudança tática:

```{figure} ../../_static/generated/football_change.png
:class: framed
```

## Tutorial: a dependência mudou?

```python
X = tg.load_example("markets").X
tg.check_data(X)                                   # 1. a tabela está pronta?
tg.check_mixing(X)                                 # 2. dependência serial e blocos
res = tg.fit_graph(X, tune=True)                   # 3. grafo do período todo
dep = res.test_dependence_change(split="2022-03-01")   # 4. interações antes x depois
res.scan_change(n_windows=30)                      # 5. quando o grafo mudou? (sem dar a data)
tg.fit_graph(X, tune=True, adjust_for="trend")     # 6. robustez a uma tendência comum
dep.save_report("mudanca.html", figure=True)       # 7. exporta
```

```{literalinclude} ../../_static/generated/markets_change.txt
:language: none
```

```{figure} ../../_static/generated/markets_change.png
:class: framed

As duas arestas que mudaram são as únicas marcadas; a mudança de volatilidade de todos os ativos (painel d) é
absorvida pelos parâmetros de incômodo.
```

O passo 5 compara grafos estimados e é sensível a mudanças de marginais: serve para localizar a mudança, que o
passo 4 confirma. A saída completa de cada passo está na [versão em inglês](../../en/guide/examples.md).
