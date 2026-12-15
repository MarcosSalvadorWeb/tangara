# Glossário

**Dependência condicional (aresta).** $u$ e $v$ estão ligados quando conhecer $u$ muda a distribuição de $v$
mesmo depois de conhecidas todas as outras variáveis.

**Pseudo-log-verossimilhança (LL drop).** Soma, sobre as variáveis, do log da probabilidade estimada de cada
estado observado dados os vizinhos. O *LL drop* de uma aresta é quanto ela cai quando a aresta é removida;
cresce com $n$, então compare só dentro de uma mesma análise.

**CMI (informação mútua condicional).** Informação, em nats por observação, que $u$ dá sobre $v$ além dos
outros vizinhos. 0 = nenhuma; valores perto de 0,01 são fracos mas detectáveis com milhares de observações;
acima de 0,1 é forte.

**Associação (sinal).** Correlação de postos condicional dos códigos: $+$ alto com alto, $-$ alto com baixo.

**$\psi$-mixing, $\rho$.** Quão rápido o processo esquece o passado; $\rho$ é a taxa de decaimento ajustada de
$\psi(\ell)\approx C\rho^\ell$ (0 = sem memória, perto de 1 = memória longa).

**Bloco de Politis–White.** Tamanho de bloco, escolhido pelos dados, usado em bootstraps e testes de
permutação para que as séries reamostradas mantenham a dependência serial.

**Índice de Jaccard.** Arestas comuns / arestas em algum dos grafos: 1 idênticos, 0 nada em comum. Acima de
0,8 é alto, abaixo de 0,5 é baixo.

**Grafo estável.** Arestas presentes em pelo menos 60% das réplicas bootstrap.

**Holm / Benjamini–Hochberg.** Correções para testar muitas arestas: Holm controla a probabilidade de qualquer
descoberta falsa; BH controla a proporção esperada de descobertas falsas.

**Grafo médio, $W$, $M$, $D_J$.** Para uma amostra de grafos, a proporção de grafos que contêm cada aresta;
$W$ soma as diferenças absolutas dessas proporções entre dois períodos, $M$ toma a maior delas, $D_J$ compara
a similaridade de Jaccard dentro e entre períodos.

**Homofilia, assortatividade $r$.** Proporção de arestas ligando unidades com o mesmo rótulo, e o coeficiente
de Newman (0 = sem preferência, 1 = só dentro dos rótulos).

**QAP.** Procedimento de atribuição quadrática: teste de permutação que reetiqueta ao acaso os nós de um grafo
para julgar se dois grafos sobre as mesmas unidades se sobrepõem mais do que o acaso.

**Teste de Mantel.** Correlação entre duas matrizes de distância sobre todos os pares de unidades, com p-valor
por permutação das unidades.

**$I$ de Moran.** Autocorrelação de uma variável em um grafo ou mapa: vizinhos com valores parecidos dão $I>0$.

**ARI / NMI.** Concordância entre duas partições (ex.: comunidades e ordens); 0 = acaso, 1 = idênticas.
