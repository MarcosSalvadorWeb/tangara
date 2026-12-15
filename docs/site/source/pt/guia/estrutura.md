# Estrutura do grafo

`resultado.structure()` descreve como o grafo estimado se organiza: quais nós concentram a dependência, quais
arestas mantêm o grafo unido e quais padrões pequenos aparecem mais que o acaso.

```python
st = resultado.structure(n_null=200, n_boot=100, communities=resultado.communities())
print(st); st.plot()
```

```{figure} ../../_static/generated/structure_social.png
:class: framed

(a) tamanho = intermediação, anel preto = ponto de articulação, tracejado = ponte; (b) centralidades; (c) escores
$z$ dos motivos; (d) probabilidade de ser nó-chave nos grafos bootstrap.
```

| Medida | Leitura para dependência condicional |
|---|---|
| grau | tamanho do cobertor de Markov: de quantas variáveis o nó depende diretamente |
| intermediação | quanto da dependência entre outras variáveis passa pelo nó |
| ponto de articulação | removê-lo desconecta o grafo: as partes são condicionalmente independentes dado ele |
| ponte | o único caminho de dependência entre dois grupos de variáveis |
| triângulos, 4-cliques | grupos coesos de variáveis mutuamente dependentes |

Os motivos são comparados com grafos religados por trocas duplas de arestas, que preservam os graus. Com
`n_boot > 0`, tudo é recalculado em grafos reestimados por subamostragem em blocos. No estudo S13, a ponte
verdadeira entre dois blocos foi encontrada em 98,8% dos grafos estimados.
