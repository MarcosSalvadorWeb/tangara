# Dependência serial e mistura

**Pergunta:** as observações são dependentes no tempo, e o processo *mistura* rápido o bastante para
que o estimador do grafo seja confiável?

```python
temporal = tg.analyze_temporal(X, nlags=20)
print(temporal)
temporal.plot()                    # todas as variáveis
temporal.plot(variable="Ana")      # uma variável em detalhe
temporal.plot(kind="grid")         # ACF em pequenos múltiplos
```

## O que é calculado

| coluna | teste | leitura |
|---|---|---|
| `ACF(1)`, `lags>band` | autocorrelação com banda de Bartlett de 95% | correlação serial, lag a lag |
| `LB p` | Ljung–Box $Q(m)=n(n+2)\sum_{k\le m}\hat r_k^2/(n-k)$ | p pequeno: dependência serial |
| `runs p` | teste de sequências de Wald–Wolfowitz | checagem não paramétrica |
| `Markov ord.` | ordem da cadeia por razão de verossimilhanças e BIC | 0 = sem memória |
| `block` | tamanho de bloco automático de Politis–White | bloco para bootstrap e permutações |
| `rho`, `psi fit` | ajuste $\hat\psi(\ell)\approx C\rho^\ell$ | decaimento marginal: evidência *contra* a condição de mistura de Leonardi & Severino (2023) quando não decai (não prova a condição) |

A cadeia conjunta (todas as variáveis juntas) recebe irredutibilidade, aperiodicidade, o segundo
autovalor $\rho$ e o tempo de relaxação $1/(1-\rho)$ quando o número de estados conjuntos observados
permite. Com muitas variáveis isso deixa de ser estimável e o relatório diz isso explicitamente.

## As figuras

![visão geral](../../_static/generated/temporal_social_overview.png)

*Da esquerda para a direita:* mapa de calor da autocorrelação (um ponto marca um lag fora da banda de
Bartlett), evidência de Ljung–Box (laranja = dependente), coeficientes de $\psi$-mixing com o piso de
ruído por permutação, e tamanho de bloco de Politis–White.

![detalhe](../../_static/generated/temporal_social_Ana.png)

*Detalhe:* a série, ACF e PACF com bandas, a estatística de Ljung–Box contra seu valor crítico de 95%
para cada número de lags, $\hat\psi(\ell)$ com o decaimento geométrico ajustado, e a matriz de transição.

## Por que importa para o grafo

* Com dependência, o **bootstrap iid é otimista** (quebra a estrutura temporal); use os esquemas em
  blocos, com o tamanho de bloco relatado aqui.
* Mistura lenta ($\rho$ perto de 1) significa menos observações efetivas: espere precisar de uma
  penalização $c$ maior ou de mais dados.
