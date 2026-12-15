# Mudança do grafo ao longo do tempo

**Pergunta:** a estrutura de dependência é a mesma ao longo de toda a série, ou mudou (uma crise, uma
nova política, outra condição experimental)?

## Ideia

Em vez de um grafo por período, construímos uma **amostra de grafos** por período (um grafo por janela,
sem sobreposição) e comparamos as amostras (Cerqueira, Fraiman, Vargas & Leonardi, 2017). Para uma
amostra de $m$ grafos, o **grafo médio** é

$$\bar g_{ij} = \frac{1}{m}\sum_{k=1}^{m} g^{k}_{ij}
\qquad (\text{proporção de janelas cujo grafo contém a aresta } ij).$$

Três estatísticas comparam duas amostras $A$ e $B$:

| estatística | fórmula | poderosa quando |
|---|---|---|
| $W$ (Cerqueira et al.) | $\sum_{i<j} \lvert \bar g^A_{ij}-\bar g^B_{ij}\rvert$ | muitas arestas mudam um pouco |
| $M$ (tipo máximo) | $\max_{i<j} \lvert \bar g^A_{ij}-\bar g^B_{ij}\rvert$ | poucas arestas mudam muito |
| $D_J$ (Jaccard) | $J$ médio dentro dos períodos $-$ $J$ médio entre períodos | grafos de um mesmo período se parecem |

Todos os p-valores são de permutação: juntam-se os $m_A+m_B$ grafos, redivide-se ao acaso nos tamanhos
originais, recalcula-se, e relata-se $(1+\#\{T^*\ge T\})/(1+B)$.

## Testar uma data dada

```python
result = tg.fit_graph(X, c=0.5)                      # fixe c uma vez, com todos os dados
test = result.test_change(split=6000, window=500)     # janelas antes vs depois da linha 6000
print(test); test.plot()
```

```{literalinclude} ../../_static/generated/change_test.txt
:language: none
```

![teste](../../_static/generated/change_test.png)

## Encontrar a data

```python
scan = result.scan_change(window=500, n_perm=499)
print(scan); scan.plot()
```

Para cada divisão $k$ das $m$ janelas,
$T(k)=\sqrt{k(m-k)/m}\;\sum_{i<j}\lvert \bar g^{1:k}_{ij}-\bar g^{k+1:m}_{ij}\rvert$; o ponto de mudança é
$\arg\max_k T(k)$ e seu p-valor usa a distribuição de permutação de $\max_k T(k)$, o que leva em conta
termos varrido todos os $k$.

![varredura](../../_static/generated/change_scan.png)

## Janelas dependentes e marginais que mudam

Os p-valores de permutação supõem grafos de janelas intercambiáveis. Duas verificações são impressas com todo
teste:

* **dependência entre janelas**: Jaccard médio entre janelas vizinhas contra janelas distantes, *dentro* de cada
  período (para que uma mudança verdadeira não pareça dependência), com p-valor por permutação
  (`tg.window_dependence`);
* **mudança de marginais**: a maior distância de variação total entre as distribuições de estados dos períodos.
  O teste compara grafos *estimados*, e uma mudança nas marginais muda o que o estimador consegue detectar;
  acima de 0,1 o relatório avisa que uma rejeição pode refletir as marginais, e não a dependência.

`permutation="auto"` (padrão) usa o nulo comum ou, quando há dependência, um **nulo por blocos** que embaralha
blocos de `block_windows` janelas consecutivas; os dois p-valores são sempre impressos. O nulo por blocos é mais
seguro quando as janelas podem ser dependentes (regimes, volatilidade), mas tem menos poder e, com poucas
janelas, é grosseiro; `permutation="cyclic"` (rotações) existe, mas precisa de umas 40 janelas ou mais. O
relatório de eficácia quantifica essas trocas (estudos S1, S2, S3 e S6).

## Funções de mais baixo nível

```python
smp = tg.graph_samples(X, window=250, gap=5, method="global", c=0.5, labels=datas)
smp.plot()                                   # matriz de Jaccard, arestas por janela
tg.test_graph_change(smp_a, smp_b, smp_c)   # versão com k amostras
```

## Boas práticas

* **Mantenha a penalização fixa** entre janelas (ajuste uma vez com todos os dados); do contrário as
  janelas diferem por construção.
* As janelas devem ser **longas em relação ao tempo de mistura** (veja `analyze_temporal`); um `gap`
  entre janelas reduz a dependência entre grafos consecutivos, que o teste de permutação supõe
  intercambiáveis.
* Para dados independentes (ex.: dois grupos de espécies), use `graph_samples(..., shuffle=True)`:
  pedaços aleatórios disjuntos em vez de janelas de tempo.
