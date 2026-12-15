# Extra: posso usar isso para dados faltantes?

Em parte, sim — como um extra simples. Conhecido o grafo, a distribuição de uma variável dado o resto só depende dos
vizinhos, então um valor ausente pode ser preenchido a partir de $\hat p(x_v \mid x_{N(v)})$.

```python
X_completo = tg.impute_missing(X)                    # grafo estimado nas linhas completas
X_completo = tg.impute_missing(X, method="sample")   # um sorteio em vez do estado mais provável
```

```{literalinclude} ../../_static/generated/impute_example.txt
:language: none
```

**Quando é razoável?** Quando faltam poucos valores (menos de 10% por variável) e a ausência é aleatória dado o resto.
Os valores preenchidos são previsões: reestimar o grafo na tabela preenchida faz a dependência parecer mais forte do
que é. Se o fato de faltar é informativo, codifique "ausente" como um estado (`tg.prepare(dados, missing="state")`).
