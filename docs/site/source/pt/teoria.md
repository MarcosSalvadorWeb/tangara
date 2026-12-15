# Teoria

A notação segue os artigos de onde vêm os métodos, simplificada sempre que possível.

## Cenário e notação

| símbolo | significado |
|---|---|
| $V=\{1,\dots,p\}$ | as variáveis (nós) |
| $A_v$, $\lvert A_v\rvert$ | conjunto finito de estados da variável $v$ e seu tamanho |
| $X_t=(X^1_t,\dots,X^p_t)$, $t=1,\dots,n$ | a observação no instante $t$ (ou da unidade $t$) |
| $X^W_t$ | o subvetor das variáveis em $W\subset V$ |
| $N(v)$ | vizinhança de $v$ no grafo $G$ |
| $\lvert A_W\rvert=\prod_{u\in W}\lvert A_u\rvert$ | número de configurações de $X^W$ |
| $N_n(a,w)$ | número de instantes $t$ com $X^v_t=a$ e $X^W_t=w$ |

:::{admonition} Definição 1 (grafo de Markov)
:class: definition-box
O grafo $G=(V,E)$ é o grafo de Markov do processo se, para todo $v$ e todo instante $t$,

$$\P\left(X^v_t=a \mid X^{V\setminus\{v\}}_t\right)=\P\left(X^v_t=a\mid X^{N(v)}_t\right),$$

sendo $N(v)$ o menor conjunto com essa propriedade. Uma aresta $u-v$ significa que $u\in N(v)$
(equivalentemente $v\in N(u)$).
:::

:::{admonition} Definição 2 (probabilidade condicional empírica e pseudo-verossimilhança)
:class: definition-box
$$\hat p(a\mid w)=\frac{N_n(a,w)}{N_n(w)},\qquad
\log\hat L(G)=\sum_{v\in V}\sum_{t=1}^{n}\log \hat p\left(X^v_t\mid X^{N(v)}_t\right).$$
:::

## Estimadores

:::{admonition} Definição 3 (estimador global — Leonardi & Severino, 2023)
:class: definition-box
$$\hat G=\arg\max_{G}\Big\{\log\hat L(G)-c\,\log n\sum_{v\in V}\lvert A_{N(v)}\rvert\Big\}.$$
A penalização conta as probabilidades condicionais livres: mais vizinhos, mais configurações,
penalização maior. A maximização é uma busca gulosa (ou por recozimento simulado) sobre arestas.
:::

:::{admonition} Definição 4 (estimador por nó — Leonardi et al., 2023)
:class: definition-box
Para cada $v$:
$\hat N(v)=\arg\max_{W}\{\log\hat L_v(W)-c\,\lvert A_W\rvert(\lvert A_v\rvert-1)\log n\}$; em seguida
a regra E mantém $u-v$ quando $u\in\hat N(v)$ **e** $v\in\hat N(u)$, a regra OU quando qualquer uma vale.
:::

## Mistura (mixing)

:::{admonition} Definição 5 ($\psi$-mixing)
:class: definition-box
$$\psi(\ell)=\sup\left\lvert\frac{\P(\text{evento futuro}\mid\text{evento passado})}{\P(\text{evento futuro})}-1\right\rvert,$$
o supremo sobre eventos do passado até $t$ e do futuro a partir de $t+\ell$. $\psi(\ell)\to 0$
significa que o futuro distante esquece o passado. `analyze_temporal` estima $\hat\psi(\ell)$ com um
piso de ruído por permutação e ajusta $\hat\psi(\ell)\approx C\rho^{\ell}$.
:::

:::{admonition} Teorema 1 (consistência — Leonardi & Severino, 2023, informal)
:class: theorem-box
Se o processo satisfaz a propriedade de interseção de Markov (não é preciso que todas as probabilidades sejam
positivas), tem alfabeto finito comum e $\psi(\ell)=O(\ell^{-(1+\varepsilon)})$ para algum $\varepsilon>0$, então
para qualquer constante $c>0$ na penalização $c\log n$ e número fixo de variáveis, $\hat G=G$ para todo $n$
suficientemente grande, quase certamente (Teorema 4 do artigo).
:::

:::{admonition} Alcance do teorema
:class: caveat-box
O teorema trata do maximizador *global* sobre todos os grafos, com alfabeto comum e $c$ fixo. O pacote maximiza
localmente (troca de arestas a partir do grafo OU; busca exaustiva só para $p\le6$), limita o grau a
`max_degree`, aceita alfabetos diferentes e pode escolher $c$ por validação cruzada. A garantia cobre o
estimador implementado apenas quando a busca encontra o máximo global, o grau verdadeiro é no máximo
`max_degree`, os alfabetos são iguais e $c$ é fixo; nenhum resultado cobre $\hat c$ escolhido pelos dados.
:::

**Em amostras finitas** (uma observação empírica dos nossos estudos, não parte do teorema) o valor de $c$ que
recupera o grafo cresce com a dependência serial: cerca de 0,5–1 para a rede social binária e cerca de 2 para
o exemplo tipo EEG, que mistura devagar. A validação cruzada encontra isso automaticamente. Note que $c$ não é
comparável entre métodos: a penalização global conta $\lvert A_{N(v)}\rvert$, a por nó
$\lvert A_W\rvert(\lvert A_v\rvert-1)$.

## Validação

:::{admonition} Definição 6 (índice de Jaccard)
:class: definition-box
$J(G,H)=\dfrac{\lvert E_G\cap E_H\rvert}{\lvert E_G\cup E_H\rvert}$ (1 quando ambos são vazios).
:::

:::{admonition} Definição 7 (informação mútua condicional e o teste da aresta)
:class: definition-box
$$I(X^u;X^v\mid X^S)=\sum_{a,b,s}\hat p(a,b,s)\log\frac{\hat p(a,b\mid s)}{\hat p(a\mid s)\,\hat p(b\mid s)},$$
com $S=N(v)\setminus\{u\}$. Sob $H_0$: $X^u\perp X^v\mid X^S$, permutar $X^u$ dentro dos estratos de
$X^S$ (em blocos de tamanho $b$ para séries temporais) preserva a distribuição nula; o p-valor é
$(1+\#\{I^*\ge I\})/(1+B)$.
:::

## Mudança ao longo do tempo

:::{admonition} Definição 8 (grafo médio e a estatística de Cerqueira et al.)
:class: definition-box
Para uma amostra de grafos $g^1,\dots,g^m$: $\bar g_{ij}=\frac1m\sum_k g^k_{ij}$. Para duas amostras,
$W=\sum_{i<j}\lvert\bar g^A_{ij}-\bar g^B_{ij}\rvert$; para $k$ amostras
$W_k=\sum_{g}\frac{m_g}{m}\sum_{i<j}\lvert\bar g^g_{ij}-\bar g_{ij}\rvert$.
:::

:::{admonition} Teorema 2 (exatidão do teste de permutação)
:class: theorem-box
Se, sob $H_0$, os $m_A+m_B$ grafos são intercambiáveis (por exemplo, independentes e identicamente
distribuídos), o p-valor de permutação satisfaz $\P(p\le\alpha)\le\alpha$ para todo $\alpha$.
:::

## Grafos entre unidades

:::{admonition} Definição 9 (grafos de $k$ vizinhos mais próximos, mútuo e união)
:class: definition-box
Com vetores de covariáveis $z_i$ e uma distância $d$, seja $N_k(i)$ o conjunto das $k$ unidades mais próximas.
Mútuo: $i\sim j \iff j\in N_k(i)$ e $i\in N_k(j)$. União: $i\sim j\iff j\in N_k(i)$ ou $i\in N_k(j)$.
$k$ minimiza $E(k)=\frac{1}{nd}\sum_i\lVert z_i-\frac1k\sum_{j\in N_k(i)}z_j\rVert^2$.
:::

:::{admonition} Definição 10 (homofilia, Mantel, Moran)
:class: definition-box
Homofilia: proporção de arestas cujas duas unidades têm o mesmo rótulo, comparada com reetiquetagens
aleatórias. Mantel: correlação de Spearman entre as entradas fora da diagonal de duas matrizes de
distância, comparada com permutações aleatórias das unidades. Moran:
$I=\frac{n}{S_0}\frac{\sum_{ij}w_{ij}(x_i-\bar x)(x_j-\bar x)}{\sum_i(x_i-\bar x)^2}$, $E[I]=-1/(n-1)$.
:::

## Referências

* Cerqueira, A., Fraiman, D., Vargas, C. D. & Leonardi, F. (2017). A test of hypotheses for random graph distributions built from EEG data. *IEEE Transactions on Network Science and Engineering* 4(2): 75–82.
* Leonardi, F., Carvalho, R. R. S. & Frondana, I. M. (2023). Structure recovery for partially observed discrete Markov random fields on graphs under not necessarily positive distributions. *Scandinavian Journal of Statistics*, doi:10.1111/sjos.12674.
* Leonardi, F. & Severino, M. T. F. (2023). Model selection for Markov random fields on graphs under a mixing condition. arXiv:2311.01999.
* Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *JASA* 89.
* Politis, D. N. & White, H. (2004). Automatic block-length selection for the dependent bootstrap. *Econometric Reviews* 23.
* Ljung, G. M. & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika* 65.
* Mantel, N. (1967). The detection of disease clustering and a generalized regression approach. *Cancer Research* 27.
* Moran, P. A. P. (1950). Notes on continuous stochastic phenomena. *Biometrika* 37.
* Newman, M. E. J. (2003). Mixing patterns in networks. *Physical Review E* 67.
* Blondel, V. D. et al. (2008). Fast unfolding of communities in large networks. *J. Stat. Mech.*
* Tobias, J. A. et al. (2022). AVONET: morphological, ecological and geographical data for all birds. *Ecology Letters* 25.
* Pace, R. K. & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters* 33.
