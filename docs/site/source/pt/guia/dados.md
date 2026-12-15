# Codificação e discretização

Os estimadores trabalham sobre uma tabela de **códigos inteiros**: uma linha por observação (instante de
tempo ou unidade), uma coluna por variável, poucos estados por coluna. Este capítulo vai dos dados brutos
até essa tabela.

## Uma chamada

```python
X, coding = tg.prepare(brutos, n_states=3, missing="drop")
tg.print_coding(coding)        # o que cada código significa, ausentes, estados raros
result = tg.fit_graph(X)
```

`prepare` transforma colunas numéricas em `n_states` faixas de quantis, colunas de texto/categóricas/lógicas
em códigos de categoria, e trata valores ausentes (`"drop"` remove as linhas, `"state"` cria um estado
extra, `"raise"` gera erro). O próprio `fit_graph` aceita colunas de texto (codifica-as) e renumera códigos
inteiros para `0..K-1`, mas recusa colunas contínuas e valores ausentes com uma mensagem explícita.

## Decisões a tomar

| decisão | recomendação | por quê |
|---|---|---|
| número de estados | 2–3 para $p \ge 10$ ou $n < 2000$; até 4–5 com $n$ grande | o número de configurações de vizinhança cresce como $\prod_u \lvert A_u\rvert$: com 3 estados e 4 vizinhos são 81 configurações por estado do alvo |
| pontos de corte | quantis (estados balanceados), salvo limiar substantivo | estados balanceados maximizam a informação por observação |
| séries temporais | calcule os cortes na parte de treino (`discretize(..., fit_on=slice(0, n_treino))`) quando for prever | evita olhar o futuro |
| tendência e volatilidade | remova tendências; divida retornos por um desvio-padrão móvel antes de cortar | senão os estados descrevem regimes, e o teste de mudança detecta mudanças de regime em vez de mudanças de dependência |
| fatores comuns | remova causas comuns conhecidas (fator de mercado, tamanho corporal, efeito regional) quando não forem a pergunta | uma causa comum cria arestas entre todos os seus efeitos |
| variáveis derivadas | não inclua uma variável que é função de outras (razões, somas) | a "aresta" seria aritmética |
| valores ausentes | remova linhas se forem poucas; codifique como estado se a ausência puder ser informativa | nunca deixe que virem um estado comum em silêncio |
| quantidade de dados | como regra prática, pelo menos 20 observações por configuração da maior vizinhança esperada | abaixo disso o estimador fica esparso e perde arestas |

## Verifique a sensibilidade

```python
grafos = {k: tg.fit_graph(tg.prepare(brutos, n_states=k)[0], c=0.5) for k in (2, 3, 4)}
tg.jaccard(grafos[2].adjacency.to_numpy(), grafos[3].adjacency.to_numpy())
```

Arestas que aparecem para todo número de estados não dependem da discretização.

## Escolhendo $c$, janelas e $k$

* **Penalização $c$**: `fit_graph(X, tune=True, grid=...)`; o relatório avisa quando o melhor valor está na
  borda da grade. Prefira `rule_select="one_se"` quando a curva de validação cruzada for plana.
* **Janelas para testes de mudança**: longas o bastante para estimar cada grafo razoavelmente (veja o
  relatório de eficácia: 250–500 observações por janela para 8 variáveis binárias), separadas por um `gap`
  da ordem do bloco de Politis–White, e pelo menos 5 janelas por período.
* **$k$ para grafos entre unidades**: `k="auto"` (erro de reconstrução deixa-um-fora); use `rule="union"`
  quando precisar de um grafo conexo (comunidades).
