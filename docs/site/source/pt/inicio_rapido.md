# Tour de cinco minutos

Os dados são uma tabela: **linhas são observações** (instantes de tempo ou unidades independentes)
e **colunas são variáveis discretas** codificadas como inteiros `0, 1, 2, ...`. Variáveis contínuas
são discretizadas antes (`tg.discretize`, tercis com `pandas.qcut`, ...).

Usamos o exemplo embutido de rede social: a opinião binária de 12 pessoas ao longo de 3000
instantes, simulada a partir de um grafo conhecido para que possamos conferir as respostas.

```python
import tangara as tg

data = tg.load_example("social")
X = data.X                      # DataFrame 3000 x 12, valores 0/1
```

## 1. Existe dependência temporal?

```python
temporal = tg.analyze_temporal(X)
print(temporal)                 # relatório formatado
temporal.plot()                 # visão geral de todas as variáveis
temporal.plot(variable="Ana")   # detalhe em seis painéis de uma variável
```

```{literalinclude} ../_static/generated/temporal_social.txt
:language: none
```

![visão geral](../_static/generated/temporal_social_overview.png)

![detalhe](../_static/generated/temporal_social_Ana.png)

**Como ler.** Todas as séries são fortemente autocorrelacionadas (ACF no lag 1 em torno de 0,87,
Ljung–Box com p < 0,001) e se comportam como cadeias de Markov de ordem 1. Os coeficientes de
$\psi$-mixing decaem geometricamente ($\rho \approx 0{,}9$): não há evidência contra a condição de
mistura sob a qual o estimador global é consistente (a checagem é marginal: apoia, mas não prova, a condição). O tamanho de bloco de Politis–White (cerca de 75) é o que o bootstrap em
blocos e os testes de permutação em blocos vão usar.

## 2. Estimar o grafo

```python
result = tg.fit_graph(X, tune=True, grid=[0.1, 0.25, 0.5, 1, 2, 4])
print(result)
result.plot(true_adjacency=data.adjacency)
result.plot_tuning()
```

```{literalinclude} ../_static/generated/graph_social.txt
:language: none
```

![grafo](../_static/generated/graph_social.png)

![ajuste](../_static/generated/graph_social_tuning.png)

**Como ler.** A constante de penalização $c$ foi escolhida por validação cruzada temporal
(pseudo-log-verossimilhança fora da amostra; a regra de um erro-padrão também está disponível).
As 15 arestas estimadas são exatamente as 15 verdadeiras (azul na figura; uma aresta falsa
apareceria tracejada em laranja e uma perdida pontilhada em cinza).

## 3. O grafo é confiável?

```python
boot = result.bootstrap(n_boot=100, random_state=0)   # subamostragem em blocos
print(boot); boot.plot()
tests = result.test_edges(n_perm=999, random_state=0)  # permutação em blocos por aresta
print(tests); tests.plot()
conv = result.convergence_curve(n_rep=10, random_state=0)  # Jaccard vs tamanho da amostra
print(conv); conv.plot()
```

```{literalinclude} ../_static/generated/bootstrap_social.txt
:language: none
```

![bootstrap](../_static/generated/bootstrap_social.png)

```{literalinclude} ../_static/generated/edge_tests_social.txt
:language: none
```

## 4. Todo resultado imprime do mesmo jeito

| chamada | o que você recebe |
|---|---|
| `print(result)` | o relatório formatado (linhas `====`, tabelas alinhadas, nota *Reading*) |
| `result.report()` | imprime o relatório e o devolve como texto |
| `result.report(plot=True)` | imprime o relatório e devolve `(texto, figura)` |
| `result.report(show=False)` | só devolve o texto (para arquivos, logs, e-mails) |
| `result.plot()` | só a figura |
| atributos (`result.edges`, `boot.edge_frequency`, `tests.table`, ...) | os números como DataFrames |

Os relatórios impressos estão em inglês (como em scikit-learn e statsmodels); esta documentação
explica cada campo em português.

Próximo passo: o {doc}`guia do usuário <guia/index>`.
