# Comunidades

**Pergunta:** as variáveis se dividem em grupos que dependem sobretudo umas das outras — blocos de
moedas, regiões do cérebro, grupos de amigos?

## Ideia

Uma **comunidade** é um conjunto de nós com muitas arestas entre si e poucas para o resto do grafo. No
grafo de Markov das variáveis, é um bloco de variáveis condicionalmente dependentes sobretudo umas das
outras. A partição maximiza a **modularidade** (Newman, 2006)

$$Q=\frac{1}{2m}\sum_{i,j}\Big[w_{ij}-\frac{k_i k_j}{2m}\Big]\mathbf 1\{c_i=c_j\},$$

em que $w_{ij}$ é o peso da aresta (por padrão a força da aresta, a queda da pseudo-log-verossimilhança
quando ela é removida), $k_i=\sum_j w_{ij}$ e $2m=\sum_i k_i$. O algoritmo de Louvain (Blondel et al.,
2008) é aleatorizado; fica a melhor de 25 execuções.

## Na prática

```python
resultado = tg.fit_graph(X, tune=True)
com = resultado.communities()        # ou tg.communities(resultado)
com.test(n_perm=199)                 # Q é maior que em grafos aleatórios com os mesmos graus?
com.stability(n_boot=100)            # as comunidades sobrevivem à reestimação do grafo?
com.compare(grupos_conhecidos)       # concordância com rótulos (ARI, NMI)
print(com); com.plot()
```

```{literalinclude} ../../_static/generated/communities_social.txt
:language: none
```

![comunidades](../../_static/generated/communities_social.png)

## Como ler

* **Q** sozinho não é evidência: grafos aleatórios com os mesmos graus também têm modularidade alta
  (Guimerà, Sales-Pardo & Amaral, 2004). `test()` religa o grafo mantendo os graus, refaz as comunidades
  e compara. Com poucas arestas o teste tem pouco poder.
* **condutância** = fração das arestas da comunidade que saem dela (0 = bloco isolado).
* **papéis** (Guimerà & Amaral, 2005): os hubs ($z\ge2{,}5$, o que exige comunidades de 8 nós ou mais)
  são *provincial*, *connector* ou *kinless*; os demais nós são *ultra-peripheral*, *peripheral*,
  *connector* (arestas em várias comunidades: por onde a dependência passa de um bloco a outro) ou
  *kinless*.
* `test()` usa o grafo 0/1: religar mantém os graus, mas não manteria as forças com pesos.
* **estabilidade**: reestima o grafo em subamostras e refaz as comunidades; a matriz de coatribuição dá,
  para cada par, a fração das réplicas em que ficam juntos. ARI médio abaixo de ~0,4 indica partição
  pouco confiável.

O mesmo objeto sai de um grafo entre unidades (`grafo_unidades.communities()`), de uma matriz de
adjacência ou de um grafo networkx (`tg.find_communities(A)`).
