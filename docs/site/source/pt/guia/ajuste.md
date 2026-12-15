# Ajuste por covariáveis

Uma covariável que move várias variáveis ao mesmo tempo — uma tendência, o dia da semana, um fator de mercado, a
fase de uma partida — cria dependência entre elas que não é interação direta. Torná-la um nó mistura-a com as
variáveis de interesse; ignorá-la produz arestas espúrias. `adjust_for=` a coloca **na distribuição condicional de
todo nó**:

$$P(X^v=a \mid X^{N(v)}, Z) ,$$

de modo que uma aresta significa dependência *além* das covariáveis.

```python
res = tg.fit_graph(X, adjust_for="mercado")                 # uma coluna de X (sai dos nós)
res = tg.fit_graph(X, adjust_for=["weekday", "trend"])       # atalhos de calendário
res = tg.fit_graph(X, adjust_for=indice_de_mercado)          # Series/DataFrame com uma linha por linha de X
```

```{figure} ../../_static/generated/adjust_compare.png
:class: framed

Um fator de mercado move A, B e C: sem ajuste elas parecem ligadas; com `adjust_for` sobra só a aresta direta D – E.
```

* **Codificação padronizada:** covariáveis numéricas com muitos valores viram `adjust_states=3` faixas de quantis;
  as combinações observadas formam os estratos.
* **Penalização** multiplicada pelo número de estratos: continua contando as condicionais livres.
* **Todos os testes seguintes** condicionam nas covariáveis (`test_edges`, `test_interaction`,
  `test_dependence_change`, `bootstrap`), e elas acompanham as linhas em toda reamostragem.
* **Calibração** (estudo S12): com um regime oculto comum, o grafo sem ajuste teve em média 1,1 aresta falsa e o
  teste de interação de um par não ligado rejeitou 29%; com `adjust_for`, nenhuma aresta falsa e 6%.
* **Cuidado:** ajuste só por causas comuns externas; ajustar por uma consequência das variáveis cria dependência.
