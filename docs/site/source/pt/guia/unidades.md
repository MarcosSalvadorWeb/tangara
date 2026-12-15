# Grafos entre unidades

**Pergunta:** se cada indivíduo (espécie, região, paciente, país) for ligado aos indivíduos mais
parecidos com ele, que estrutura aparece? Ela coincide com uma estrutura externa, como uma taxonomia,
um hábitat ou o mapa?

Aqui os **nós são as linhas** dos dados. A unidade $j$ é vizinha da unidade $i$ quando está entre as $k$
unidades com perfil de covariáveis mais próximo.

```python
ug = tg.fit_unit_graph(dados, features=[...], log=[...], k="auto", rule="mutual",
                        metric=["euclidean", "manhattan"])
ug.compare_groups(dados["Order"], "order")
ug.compare_distance(tg.taxonomic_distance(dados[["Order", "Family", "Genus"]]), "taxonomy")
ug.stability(n_boot=50)
print(ug); ug.plot(color_by=dados["Order"]); ug.plot_tuning()
```

```{literalinclude} ../../_static/generated/units_raptors.txt
:language: none
```

![unidades](../../_static/generated/units_raptors.png)

## Escolhendo $k$ e a distância (otimização multivariada)

Cada unidade é reconstruída a partir das suas $k$ unidades mais próximas,
$\hat z_i(k)=\frac1k\sum_{j\in N_k(i)} z_j$, e o erro deixa-um-fora
$E(k)=\frac{1}{nd}\sum_i\lVert z_i-\hat z_i(k)\rVert^2$ é calculado para cada $k$ e cada distância em
`metric`. Usa-se o par $(k,\text{distância})$ de menor erro (`k_rule="min"`) ou o menor $k$ a um
erro-padrão do mínimo (`k_rule="one_se"`).

## Regras

* `rule="mutual"` (E): aresta quando *as duas* unidades estão entre as $k$ mais próximas uma da outra:
  esparso, robusto, pode deixar unidades isoladas.
* `rule="union"` (OU): aresta quando *qualquer uma* está: toda unidade tem pelo menos $k$ ligações;
  melhor para detectar comunidades.

## Comparações

| método | teste | saída |
|---|---|---|
| `compare_groups(rotulos)` | homofilia, permutação de rótulos | proporção de arestas dentro de um rótulo, proporção esperada, assortatividade $r$ de Newman |
| `compare_graph(outro)` | Jaccard, QAP (reetiquetagem dos nós) | sobreposição com, por exemplo, um grafo espacial |
| `compare_distance(D)` | Mantel (Spearman) | correlação entre distâncias de covariáveis e externas |
| `morans_i(valores)` | $I$ de Moran | autocorrelação de uma variável no grafo |
| `communities()` | Louvain | rótulo de comunidade de cada unidade |
| `stability(scheme="features")` | reamostra covariáveis (como o bootstrap de Felsenstein) | suporte das arestas, Jaccard médio |
