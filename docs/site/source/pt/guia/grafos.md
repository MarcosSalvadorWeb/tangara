# Estimação do grafo

**Pergunta:** quais variáveis estão diretamente relacionadas, depois de levar todas as outras em conta?

Uma aresta $u - v$ significa *dependência condicional*: conhecer $X^u$ ainda muda a distribuição de
$X^v$ quando já conhecemos todas as outras variáveis. Isso é mais forte que correlação: duas
variáveis correlacionadas só por meio de uma terceira **não** ficam ligadas.

## Uma chamada

```python
result = tg.fit_graph(X, method="global", tune=True)
```

| argumento | padrão | significado |
|---|---|---|
| `method` | `"global"` | `"global"` (Leonardi & Severino, 2023), `"nodewise"` (uma vizinhança por variável + regra E/OU), `"greedy"` (seleção gulosa por influência condicional) |
| `c` | 0,5 | constante de penalização; $c$ maior = menos arestas |
| `tune` | `False` | escolhe `c` por validação cruzada |
| `cv` | `"temporal"` | `"temporal"` (séries temporais), `"kfold"` (linhas independentes) ou qualquer divisor |
| `rule_select` | `"best"` | `"best"`, `"one_se"` (o mais esparso a um erro-padrão), `"elbow"` (cotovelo) |
| `max_degree` | 4 | maior vizinhança buscada |

## Qual método?

| método | pontos fortes | limitações |
|---|---|---|
| `global` | consistente sob $\psi$-mixing; uma penalização para o grafo todo; melhor recuperação exata nos nossos estudos | mais lento com muitas variáveis |
| `nodewise` | simples, paralelizável, regra E/OU | precisa de $c$ maior sob dependência forte; a regra OU adiciona arestas falsas |
| `greedy` | o mais rápido | perde arestas fracas |

Os números por trás desta tabela estão no relatório de eficácia.

## Lendo a saída

* **strength (LL drop)**: quanto a pseudo-log-verossimilhança cai quando a aresta é removida. Cresce
  com $n$; compare arestas dentro de um mesmo grafo, não entre bases de dados.
* **isolated variables**: variáveis condicionalmente independentes de todas as outras.
* `result.conditional_table("Ana")`: a probabilidade estimada $P(X^{Ana}=a \mid \text{vizinhos})$,
  a resposta substantiva por trás de uma aresta.

## Escolhendo a penalização

Com `tune=True`, o grafo é estimado na parte de treino de cada dobra para cada valor de `c`, e a
pseudo-log-verossimilhança é avaliada na parte de teste. `result.plot_tuning()` mostra o escore (com
erros-padrão) e o número de arestas contra `c`. Quando a curva é plana, prefira `rule_select="one_se"`.
