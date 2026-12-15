## Introdução

A forma e a ecologia das aves estão relacionadas por processos de seleção, história evolutiva e restrições funcionais. Medidas de bico, asas, pernas, cauda e massa corporal frequentemente covariam; habitat, dieta e modo de vida também podem estar associados a essas medidas. Uma correlação pareada, porém, não distingue uma associação direta de outra que desaparece ao condicionar em variáveis intermediárias ou correlacionadas.

Uma rede de dependência condicional oferece uma descrição compacta dessa estrutura, na tradição dos modelos gráficos probabilísticos (Lauritzen, 1996): cada nó representa um traço e uma aresta indica dependência entre um par de variáveis condicionada às demais variáveis incluídas. Essa leitura não é causal e depende do conjunto de variáveis, da codificação e do modelo. Ainda assim, ela pode complementar análises de correlação, redução de dimensão e modelos focados em respostas específicas.

Neste estudo usamos a base global AVONET para demonstrar três possibilidades do TANGARA: (i) estimar um grafo entre traços morfológicos e ecológicos discretos; (ii) avaliar sua estabilidade sob reamostragem de famílias e sua sensibilidade à correção alométrica; e (iii) explorar se as interações condicionais diferem entre Passeriformes e outras ordens. Perguntamos se as dimensões do bico, do aparelho de voo e do tamanho corporal permanecem conectadas após condicionamento nos demais traços, e se as conexões morfoecológicas são estáveis a escolhas analíticas razoáveis.

## 2. Materiais e métodos

### Dados

O AVONET compila traços morfológicos, ecológicos e geográficos de aves em escala global. A publicação original descreve medidas brutas de 90.020 indivíduos pertencentes a 11.009 espécies, com cobertura em 181 países (Tobias et al., 2022). Utilizamos a tabela de médias por espécie baseada na taxonomia BirdLife, redistribuída junto ao repositório do projeto. Após remover espécies sem classificação para habitat, nível trófico ou nicho trófico, a amostra analítica contém **10.906 espécies**, **36 ordens**, **243 famílias** e **2.339 gêneros**. A licença dos dados é CC BY 4.0; a fonte, citação completa e URL estão indicadas na seção de disponibilidade.

As variáveis morfológicas foram comprimento, largura e profundidade do bico, comprimento do tarso, comprimento da asa, comprimento da cauda, massa corporal e o índice mão-asa (HWI). O HWI é derivado do comprimento da asa e da distância de Kipp; para evitar uma dependência aritmética direta, a distância de Kipp foi excluída. As variáveis ecológicas foram habitat, nível trófico e estilo de vida. Categorias raras de habitat e dieta foram agrupadas conforme documentado no script de análise.

### Preparação dos dados

Aplicamos logaritmo natural às medidas contínuas positivas. Cada medida foi convertida em três estados ordenados definidos pelos tercis da distribuição entre espécies: baixo, intermediário e alto. A escolha dos tercis reduz a influência de valores extremos e mantém frequências marginais aproximadamente equilibradas, mas descarta diferenças dentro de cada faixa. Habitat, dieta e estilo de vida foram mantidos como fatores categóricos, com seus estados originais agrupados conforme a recodificação publicada no código.

Como correção exploratória de tamanho, ajustamos para cada traço logarítmico (exceto massa) uma regressão linear contra log-massa corporal e discretizamos os resíduos em tercis. Essa análise secundária não representa uma correção filogenética: ela pergunta apenas quanto da estrutura estimada é sensível à remoção de uma tendência alométrica linear global.

### Grafo entre variáveis

Estimamos um grafo global de campo aleatório de Markov com o estimador de pseudo-verossimilhança penalizada do TANGARA (TANGARA contributors, 2026), desenvolvido para a seleção de modelos de campos aleatórios de Markov discretos (Leonardi & Severino, 2023). A penalização foi selecionada por validação cruzada em **0,01; 0,02; 0,05; 0,10; 0,20; 0,35; 0,50; 1,00**, usando o critério de um erro-padrão e grau máximo configurado em **4**. Uma aresta indica que o modelo selecionado reteve dependência condicional entre as duas variáveis, dado o restante dos nós. Reportamos a informação mútua condicional (CMI, em nats por observação) como medida de intensidade e a lista de arestas como resumo descritivo; a CMI não é uma medida causal nem uma fração de variância explicada.

Comparamos o grafo principal com o grafo dos traços corrigidos por tamanho corporal usando o índice de Jaccard entre conjuntos de arestas. Para refletir a estrutura taxonômica, calculamos também a estabilidade por bootstrap de famílias, reamostrando famílias inteiras, e comparamos esse resultado ao bootstrap de espécies como se fossem linhas independentes. As reamostragens são diagnósticos de sensibilidade e não substituem um modelo filogenético explícito.

Como exploração de heterogeneidade, comparamos a estrutura de dependência de Passeriformes com a de outras ordens. Os tercis das medidas morfológicas foram recalculados dentro de cada grupo para reduzir diferenças de prevalência causadas pela distribuição de tamanhos entre clados. Geramos dez amostras de grafos por grupo e usamos 4.999 permutações para a comparação global. Em análise complementar, o teste de mudança de interações manteve as marginais livres, com 300 réplicas de bootstrap em blocos de 192 espécies. As comparações por grupo são interpretadas com cautela, dadas a dependência filogenética, a heterogeneidade dentro do grupo agregado “outras ordens” e as configurações raras de alguns fatores.

### Implementação e reprodutibilidade

A análise foi implementada em Python com TANGARA 0.6.0. O script `applications/birds_traits.py` prepara os dados, estima as redes e grava tabelas, relatórios e figuras em `applications/output/birds_traits/`. A execução completa usa `python applications/birds_traits.py`; `--fast` reduz número de réplicas e permutações para uma verificação rápida e não deve ser usada para conclusões inferenciais. A semente aleatória é fixada no script.

## 3. Resultados

### Amostra e codificação

Após as exclusões, a análise incluiu **10.906 espécies** em **36 ordens**, **243 famílias** e **2.339 gêneros**. Oito medidas contínuas foram recodificadas em três estados ordenados; habitat teve **4** estados, dieta **3** e estilo de vida **5**. A documentação completa da codificação está no relatório `03_coding.txt` produzido pelo script.

### Associações condicionais entre traços

A validação cruzada selecionou **c = 0,05**, no interior da grade. O grafo principal continha **26 arestas** entre 11 nós. As associações de maior CMI foram largura–profundidade do bico (0,255 nats), habitat–estilo de vida (0,156), asa–massa (0,150) e asa–HWI (0,148). Em termos biológicos, as associações entre largura e profundidade do bico e entre variáveis do aparelho de voo foram compatíveis com integração morfológica; ligações com habitat, dieta ou estilo de vida indicam que parte da estrutura morfológica se alinha a categorias ecológicas mesmo após condicionamento nos demais nós. Essas leituras são descrições condicionais do conjunto de variáveis analisado.

**Figura 1.** Grafo de dependência condicional entre traços morfológicos e atributos ecológicos. Arestas representam dependências retidas pelo estimador global; a espessura corresponde à intensidade estimada.

![Grafo de traços e ecologia](figures/01_conditional_graph.png)

### Sensibilidade alométrica e estabilidade taxonômica

A correção alométrica produziu **28 arestas** e Jaccard **0,500** em relação ao grafo principal. As associações mais fortes (por exemplo, dimensões do bico e habitat–estilo de vida) permaneceram em ambas as especificações; outras foram sensíveis à remoção da relação linear com massa. No bootstrap por família, o Jaccard médio com o grafo completo foi **0,740** (intervalo entre réplicas 0,615–0,891), comparado com **0,719** no bootstrap por espécie. A proximidade entre esses valores, junto à concordância apenas moderada, sugere que a estrutura taxonômica afeta a estabilidade estimada e reforça que réplicas de espécies não são intercambiáveis.

**Figura 2.** Frequência de seleção das arestas em 100 reamostragens por família.

![Estabilidade por família](figures/02_family_bootstrap.png)

### Comparação exploratória entre Passeriformes e outras ordens

O teste global de mudança de grafos (dez grafos por grupo e 4.999 permutações) apresentou **W = 16,9** (**p ≤ 0,0002**) e diferença de similaridade de Jaccard **D_J = 0,162** (**p ≤ 0,0002**). No teste de interações com as marginais livres, **1 de 22 arestas estimáveis** permaneceu diferente após controle de FDR (**BeakLength–Tarsus**, q = 0,041); quatro arestas não foram estimáveis em ao menos um grupo. O resultado **é** consistente com a hipótese de que associações entre traços dependem do clado, embora não permita separar história evolutiva compartilhada de diferenças ecológicas ou amostrais.

**Figura 3.** Frequências das arestas estimadas em reamostragens de Passeriformes e de outras ordens.

![Comparação entre clados](figures/03_clade_comparison.png)

## 4. Discussão

A aplicação mostra como o TANGARA pode complementar análises macroecológicas com uma representação das associações que permanecem após condicionar em múltiplos traços. Em vez de apresentar dezenas de correlações pareadas, o grafo resume uma estrutura conjunta e permite comparar especificações, quantificar estabilidade e testar mudanças entre grupos.

A interpretação substantiva depende de cautela. Primeiro, o conjunto de nós é seletivo: variáveis omitidas podem alterar quais associações permanecem no grafo. Segundo, a discretização por tercis facilita o ajuste e reduz sensibilidade a valores extremos, mas perde informação quantitativa e torna os resultados dependentes dos pontos de corte. Terceiro, as espécies compartilham história evolutiva. Reamostrar famílias é uma análise de sensibilidade mais apropriada que tratar todas as espécies como independentes, mas não modela a covariância filogenética e não elimina pseudorrepetição. Quarto, habitat, dieta e estilo de vida foram agrupados em categorias, o que simplifica a interpretação à custa de detalhe. O HWI também é uma razão que envolve comprimento de asa; portanto, a aresta asa–HWI pode refletir em parte essa relação matemática. Por fim, uma aresta denota dependência condicional no modelo especificado; não identifica uma relação causal nem a direção de um processo adaptativo.

A comparação por ordem é especialmente exploratória: Passeriformes representam um clado extenso, enquanto o grupo de referência combina linhagens diversas. A estimação estratificada, o reequilíbrio de tercis e a avaliação de mudança de interação reduzem alguns artefatos, mas análises futuras deveriam comparar ordens ou famílias com critérios filogenéticos explícitos, controlar covariáveis ecológicas e avaliar os resultados em uma árvore de espécies.

Em trabalhos futuros, a mesma abordagem pode ser ampliada em três direções: redes regionais de traços com dados de ocorrência do eBird; redes multiescala ligando traços, dieta e interações tróficas; e séries temporais de uso de habitat ou abundância, nas quais os diagnósticos temporais e testes de mudança do TANGARA seriam diretamente aplicáveis. Um exemplo de base temporal pública é o conjunto Individual Household Electric Power Consumption da UCI: 2.075.259 medições por minuto de uma residência ao longo de 47 meses, com potência, tensão, corrente e submedição de três áreas (Hebrail & Berard, 2006). Essa base poderia sustentar uma aplicação complementar de análise temporal, mas não foi usada neste estudo. Essas extensões exigem dados e desenhos que representem a estrutura espacial, temporal e evolutiva correspondente.

## 5. Conclusão

O TANGARA oferece uma ferramenta prática para explorar dependências condicionais em conjuntos de traços mistos e discretizados. Na aplicação ao AVONET, o método organiza associações morfológicas e ecológicas em um grafo, permite investigar sensibilidade alométrica e comparar estruturas entre grupos. A contribuição é principalmente metodológica e exploratória; conclusões macroevolutivas requerem modelos que representem explicitamente a filogenia e validação independente.

