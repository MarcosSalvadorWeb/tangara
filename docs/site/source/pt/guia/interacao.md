# Interação de uma aresta e mudança de dependência

**Pergunta:** a aresta $u - v$ está no grafo. Quão forte é a dependência que ela carrega, ela é
significativa, e mudou entre dois períodos — *sem* se confundir com mudanças na frequência dos estados
de cada variável?

## O parâmetro de interação

Num campo de Markov par a par, a dependência entre $u$ e $v$ dado o resto dos vizinhos $S$ (a união dos
vizinhos de $u$ e de $v$) tem a forma log-linear

$$\log P(u=a, v=b \mid S=s)=\alpha_s(a)+\beta_s(b)+\lambda(a,b)+\text{const}_s ,$$

o modelo de associação homogênea $[uS][vS][uv]$ (Agresti, 2013). Os níveis marginais e a dependência em
relação a $S$ ficam em $\alpha_s$ e $\beta_s$; a **interação** $\lambda$ é a mesma em todos os estratos de
$S$. Com o estado 0 como referência, $\lambda(a,b)$ é um **log da razão de chances** condicional; para
duas variáveis binárias é um número só. Num campo par a par, $\lambda$ não depende das marginais nem das demais
interações, desde que $S$ *contenha* o cobertor de Markov do par (vizinhos a mais não prejudicam). No modelo de
Potts, $\lambda(a,a)=2J$ e $\lambda(a,b)=J$ para $a\neq b$ (binárias: $\lambda=2J$).

## A interação é significativa?

```python
it = resultado.test_interaction("Ana", "Bruno")
print(it)
```

```{literalinclude} ../../_static/generated/interaction_social.txt
:language: none
```

$\lambda$ é estimado por Mantel–Haenszel em cada subtabela $2\times2$ dos estratos (consistente com estratos
muitos e esparsos; uma entrada é estimável quando seu número efetivo de observações $4/\mathrm{Var}_{\mathrm{RBG}}$
é pelo menos 2). São três testes de $\lambda=0$: a razão de verossimilhanças $G^2$
de $[uS][vS]$ contra $[uS][vS][uv]$ (qui-quadrado, para linhas independentes), o mesmo $G^2$ sob permutação em
blocos de $u$ dentro dos estratos de $S$, e Wald com covariância de bootstrap em blocos. Em séries temporais a conclusão usa o **teste de Wald** (que manteve o nível em 500
réplicas simuladas: 4,4–5,8%); a permutação em blocos foi um pouco liberal e o qui-quadrado, que supõe linhas
independentes, rejeitou cerca de 14% sob $H_0$. Para linhas independentes, decide a permutação.

```{figure} ../../_static/generated/interaction_social.png
:class: framed

`it.plot()`: (a) $\lambda$ com intervalos de 95%, (b) homogeneidade entre estratos, (c) distribuição bootstrap,
(d) os três testes (azul: o que a conclusão usa).
```

## Mudança de dependência (marginais livres)

Os testes do capítulo anterior comparam *grafos estimados*. Se só as marginais mudam — uma moeda fica
mais volátil, uma pessoa passa a dizer sim mais vezes — o poder do estimador muda e os grafos podem
diferir sem que a dependência tenha mudado. `test_dependence_change` compara apenas as interações:

$$H_0:\ \lambda^{(1)}=\dots=\lambda^{(G)}\qquad\text{com } \alpha_s^{(g)},\ \beta_s^{(g)} \text{ livres.}$$

Para cada aresta, $\lambda$ é estimado em cada período e a estatística de Wald
$W=\sum_g(\hat\lambda_g-\bar\lambda)^\top V_g^{-1}(\hat\lambda_g-\bar\lambda)$ é comparada com uma
$\chi^2_{(G-1)d}$; as covariâncias $V_g$ vêm de um bootstrap circular em blocos dentro de cada período. As
arestas são corrigidas por Benjamini–Hochberg e o teste global é o de Simes. Por padrão as arestas e os
conjuntos $S$ vêm do grafo estimado com todas as linhas.

```python
dep = resultado.test_dependence_change("2008-09-15")   # data (índice de datas), fração ou linha
dep = resultado.test_dependence_change(groups=era)     # ou um rótulo por linha, dois ou mais grupos
print(dep); dep.plot()
```

Aqui só as marginais mudam (dois campos externos se deslocam); o teste não acusa nada:

```{literalinclude} ../../_static/generated/dependence_marginal_only.txt
:language: none
```

Aqui o próprio grafo muda, e o teste encontra as arestas:

![dependência](../../_static/generated/dependence_graph_change.png)

**Cuidados.** O argumento exige que $S$ seja o cobertor de Markov do par; arestas que o grafo estimado
perdeu podem fazer uma mudança de marginais parecer mudança de $\lambda$. Cada período também precisa ser
homogêneo: uma divisão fora do ponto de mudança mistura regimes, e misturas mudam $\lambda$. Para variáveis com mais de dois
estados a tabela mostra a raiz da média dos quadrados dos log-razões (*rms*); o teste usa todas.
