# Validação do grafo

Três verificações complementares, todas métodos do resultado de `fit_graph`.

## 1. Concordância por bootstrap (Jaccard)

```python
boot = result.bootstrap(n_boot=200, random_state=0)      # scheme="subsample" por padrão
print(boot); boot.plot()
```

O grafo é reestimado em dados reamostrados e comparado com o grafo dos dados completos pelo índice de
Jaccard $J = |E_1\cap E_2|/|E_1\cup E_2|$.

| esquema | usar para |
|---|---|
| `"subsample"` (padrão) | séries temporais e linhas independentes: metade dos blocos de linhas consecutivas, sem reposição (bloco de Politis–White; 1 para linhas independentes) |
| `"stationary"`, `"mbb"`, `"cbb"` | bootstrap em blocos *com* reposição |
| `"iid"` | linhas independentes, com reposição |
| `"cluster"` + `groups=` | grupos independentes de linhas dependentes (ex.: famílias de espécies) |

**Por que subamostragem por padrão.** Reamostrar *com* reposição duplica blocos de linhas. O estimador
penalizado então vê configurações com mais frequência do que de fato ocorrem e adiciona arestas espúrias:
esses esquemas são pessimistas. No exemplo social (grafo verdadeiro recuperado exatamente em amostras novas
na maioria das vezes), o bootstrap estacionário relata Jaccard médio de cerca de 0,78, com quatro arestas
extras por réplica, enquanto a subamostragem relata cerca de 0,98. O relatório separa as duas causas de um
Jaccard baixo: arestas de referência perdidas e arestas extras.

**Leitura:** Jaccard médio perto de 1 e arestas com suporte $\ge 0{,}6$ (o *grafo estável*) iguais à
estimativa significam que a resposta não depende da amostra particular.

![bootstrap](../../_static/generated/bootstrap_social.png)

## 2. Teste de permutação para cada aresta

```python
tests = result.test_edges(n_perm=999, method="block_conditional")
print(tests); tests.plot()
```

$H_0$: $X^u$ e $X^v$ são independentes dados os outros vizinhos de $v$. A estatística é a informação
mútua condicional; $X^u$ é permutado **dentro** dos estratos dos vizinhos, em blocos (séries
temporais), para que a hipótese nula preserve a dependência serial. Cada aresta é testada nas duas
direções (Bonferroni) e são relatados os ajustes de Holm (erro familiar) e Benjamini–Hochberg (FDR).

```{literalinclude} ../../_static/generated/edge_tests_social.txt
:language: none
```

| método | quando |
|---|---|
| `block_conditional` (padrão) | séries temporais |
| `shift_conditional` | séries com mistura muito lenta (deslocamentos circulares) |
| `conditional` | linhas independentes |
| `crt` | randomização condicional (linhas independentes, amostras pequenas) |

Com `n_perm` permutações, o menor p-valor direcional possível é $1/(n_{perm}+1)$; com Bonferroni nas duas
direções, $2/(n_{perm}+1)$; e com Holm sobre $K$ arestas, $2K/(n_{perm}+1)$. O relatório avisa quando esse piso
passa de $\alpha$. O bloco usado aqui é o dobro do bloco de Politis–White relatado por `analyze_temporal`
(escolha conservadora).

**Selecionadas e testadas nos mesmos dados?** Testar só as arestas que o estimador escolheu, nos dados usados
para escolhê-las, é otimista. `test_edges(split=True)` (séries temporais, metades contíguas) ou
`split="random"` (linhas independentes) estima o grafo numa metade e testa suas arestas na outra.

## 3. Convergência com o tamanho da amostra

```python
conv = result.convergence_curve(n_rep=20)
print(conv); conv.plot()
```

![convergência](../../_static/generated/convergence_social.png)

O Jaccard entre os grafos de subamostras de tamanho $m$ e o grafo completo deve se aproximar de 1 à
medida que $m$ cresce. Uma curva ainda subindo no maior $m$ indica que mais dados ainda mudariam o grafo.
