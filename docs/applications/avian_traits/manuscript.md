# Associações condicionais entre morfologia e ecologia de aves: uma aplicação do TANGARA ao AVONET

**Tipo de manuscrito:** artigo de pesquisa aplicado  
**Versão:** análise reproduzível com TANGARA 0.6.0  
**Autor:** Marcos Junior  
**Afiliação:** Instituto de Matemática e Estatística, Universidade de São Paulo

## Resumo

Traços morfológicos e ecológicos de aves covariam em múltiplas escalas, mas correlações pareadas podem refletir dependências mediadas por outros traços. Aplicamos o TANGARA, pacote Python para estimação de grafos de dependência em dados discretos, a uma seleção de oito medidas morfológicas e três atributos ecológicos do AVONET. Após transformação logarítmica e discretização em tercis, estimamos um campo aleatório de Markov global com seleção de penalização por validação cruzada. A análise incluiu uma avaliação de sensibilidade à remoção alométrica do tamanho corporal, reamostragem por família e uma comparação exploratória entre Passeriformes e as demais ordens. A base analítica reuniu **10.906 espécies**, de **243 famílias**. O grafo selecionado contém **26 associações condicionais**; as ligações de maior intensidade foram largura–profundidade do bico, habitat–estilo de vida e asa–massa. A concordância entre os grafos com e sem correção de tamanho foi **0,50** (Jaccard), e a reamostragem de famílias produziu concordância média **0,74**. A estrutura dos grafos diferiu entre Passeriformes e outras ordens (W = 16,9; p ≤ 0,0002), mas apenas uma interação permaneceu significativa no teste com marginais livres após ajuste por FDR. Os resultados ilustram como redes condicionais podem resumir associações multivariadas entre forma e ecologia, mas devem ser interpretados como exploratórios: as espécies compartilham história evolutiva, os atributos foram discretizados e o desenho transversal não identifica mecanismos causais. O código e os dados usados estão incluídos no repositório do projeto, com a atribuição exigida pela licença dos dados.

**Palavras-chave:** redes de dependência; campos aleatórios de Markov; traços funcionais; macroecologia; AVONET; TANGARA.

## Abstract

Morphological and ecological traits in birds covary across multiple scales, but pairwise correlations may reflect dependencies mediated by other traits. We applied TANGARA, a Python package for estimating dependency graphs in discrete data, to eight morphological measurements and three ecological attributes from AVONET. After log transformation and tertile discretisation, we estimated a global Markov random field with cross-validated penalty selection. The analysis assessed sensitivity to allometric size correction, family-level resampling, and differences between Passeriformes and other orders. The analytical dataset included **10,906 species** from **243 families**. The selected graph contained **26 conditional associations**. The strongest links involved beak width and depth, habitat and lifestyle, and wing length and body mass. Jaccard similarity between the original and size-corrected graphs was **0.50**; mean Jaccard similarity under family bootstrap was **0.74**. The global graph comparison differed between Passeriformes and other orders (W = 16.9; p ≤ 0.0002), while one interaction remained significant after false-discovery-rate adjustment in a test that allowed marginal distributions to vary. These results illustrate how conditional networks can summarise multivariate associations between form and ecology. They remain exploratory because species share evolutionary history, traits were discretised, and the cross-sectional design cannot identify causal mechanisms.

**Keywords:** dependency networks; Markov random fields; functional traits; macroecology; AVONET; TANGARA.

## 1. Introdução

A forma e a ecologia das aves estão relacionadas por processos de seleção, história evolutiva e restrições funcionais. Medidas de bico, asas, pernas, cauda e massa corporal frequentemente covariam; habitat, dieta e modo de vida também podem estar associados a essas medidas. Uma correlação pareada, porém, não distingue uma associação direta de outra que desaparece ao condicionar em variáveis intermediárias ou correlacionadas.

Uma rede de dependência condicional oferece uma descrição compacta dessa estrutura, na tradição dos modelos gráficos probabilísticos (Lauritzen, 1996): cada nó representa um traço e uma aresta indica dependência entre um par de variáveis condicionada às demais variáveis incluídas. Essa leitura não é causal e depende do conjunto de variáveis, da codificação e do modelo. Ainda assim, ela pode complementar análises de correlação, redução de dimensão e modelos focados em respostas específicas.

Neste estudo usamos a base global AVONET para demonstrar três possibilidades do TANGARA: (i) estimar um grafo entre traços morfológicos e ecológicos discretos; (ii) avaliar sua estabilidade sob reamostragem de famílias e sua sensibilidade à correção alométrica; e (iii) explorar se as interações condicionais diferem entre Passeriformes e outras ordens. Perguntamos se as dimensões do bico, do aparelho de voo e do tamanho corporal permanecem conectadas após condicionamento nos demais traços, e se as conexões morfoecológicas são estáveis a escolhas analíticas razoáveis.

## 2. Materiais e métodos

### 2.1 Dados

O AVONET compila traços morfológicos, ecológicos e geográficos de aves em escala global. A publicação original descreve medidas brutas de 90.020 indivíduos pertencentes a 11.009 espécies, com cobertura em 181 países (Tobias et al., 2022). Utilizamos a tabela de médias por espécie baseada na taxonomia BirdLife, redistribuída junto ao repositório do projeto. Após remover espécies sem classificação para habitat, nível trófico ou nicho trófico, a amostra analítica contém **10.906 espécies**, **36 ordens**, **243 famílias** e **2.339 gêneros**. A licença dos dados é CC BY 4.0; a fonte, citação completa e URL estão indicadas na seção de disponibilidade.

As variáveis morfológicas foram comprimento, largura e profundidade do bico, comprimento do tarso, comprimento da asa, comprimento da cauda, massa corporal e o índice mão-asa (HWI). O HWI é derivado do comprimento da asa e da distância de Kipp; para evitar uma dependência aritmética direta, a distância de Kipp foi excluída. As variáveis ecológicas foram habitat, nível trófico e estilo de vida. Categorias raras de habitat e dieta foram agrupadas conforme documentado no script de análise.

### 2.2 Preparação dos dados

Aplicamos logaritmo natural às medidas contínuas positivas. Cada medida foi convertida em três estados ordenados definidos pelos tercis da distribuição entre espécies: baixo, intermediário e alto. A escolha dos tercis reduz a influência de valores extremos e mantém frequências marginais aproximadamente equilibradas, mas descarta diferenças dentro de cada faixa. Habitat, dieta e estilo de vida foram mantidos como fatores categóricos, com seus estados originais agrupados conforme a recodificação publicada no código.

Como correção exploratória de tamanho, ajustamos para cada traço logarítmico (exceto massa) uma regressão linear contra log-massa corporal e discretizamos os resíduos em tercis. Essa análise secundária não representa uma correção filogenética: ela pergunta apenas quanto da estrutura estimada é sensível à remoção de uma tendência alométrica linear global.

### 2.3 Grafo entre variáveis

Estimamos um grafo global de campo aleatório de Markov com o estimador de pseudo-verossimilhança penalizada do TANGARA (TANGARA contributors, 2026), desenvolvido para a seleção de modelos de campos aleatórios de Markov discretos (Leonardi & Severino, 2023). A penalização foi selecionada por validação cruzada em **0,01; 0,02; 0,05; 0,10; 0,20; 0,35; 0,50; 1,00**, usando o critério de um erro-padrão e grau máximo configurado em **4**. Uma aresta indica que o modelo selecionado reteve dependência condicional entre as duas variáveis, dado o restante dos nós. Reportamos a informação mútua condicional (CMI, em nats por observação) como medida de intensidade e a lista de arestas como resumo descritivo; a CMI não é uma medida causal nem uma fração de variância explicada.

Comparamos o grafo principal com o grafo dos traços corrigidos por tamanho corporal usando o índice de Jaccard entre conjuntos de arestas. Para refletir a estrutura taxonômica, calculamos também a estabilidade por bootstrap de famílias, reamostrando famílias inteiras, e comparamos esse resultado ao bootstrap de espécies como se fossem linhas independentes. As reamostragens são diagnósticos de sensibilidade e não substituem um modelo filogenético explícito.

Como exploração de heterogeneidade, comparamos a estrutura de dependência de Passeriformes com a de outras ordens. Os tercis das medidas morfológicas foram recalculados dentro de cada grupo para reduzir diferenças de prevalência causadas pela distribuição de tamanhos entre clados. Geramos dez amostras de grafos por grupo e usamos 4.999 permutações para a comparação global. Em análise complementar, o teste de mudança de interações manteve as marginais livres, com 300 réplicas de bootstrap em blocos de 192 espécies. As comparações por grupo são interpretadas com cautela, dadas a dependência filogenética, a heterogeneidade dentro do grupo agregado “outras ordens” e as configurações raras de alguns fatores.

### 2.4 Implementação e reprodutibilidade

A análise foi implementada em Python com TANGARA 0.6.0. O script `applications/birds_traits.py` prepara os dados, estima as redes e grava tabelas, relatórios e figuras em `applications/output/birds_traits/`. A execução completa usa `python applications/birds_traits.py`; `--fast` reduz número de réplicas e permutações para uma verificação rápida e não deve ser usada para conclusões inferenciais. A semente aleatória é fixada no script.

## 3. Resultados

### 3.1 Amostra e codificação

Após as exclusões, a análise incluiu **10.906 espécies** em **36 ordens**, **243 famílias** e **2.339 gêneros**. Oito medidas contínuas foram recodificadas em três estados ordenados; habitat teve **4** estados, dieta **3** e estilo de vida **5**. A documentação completa da codificação está no relatório `03_coding.txt` produzido pelo script.

### 3.2 Associações condicionais entre traços

A validação cruzada selecionou **c = 0,05**, no interior da grade. O grafo principal continha **26 arestas** entre 11 nós. As associações de maior CMI foram largura–profundidade do bico (0,255 nats), habitat–estilo de vida (0,156), asa–massa (0,150) e asa–HWI (0,148). Em termos biológicos, as associações entre largura e profundidade do bico e entre variáveis do aparelho de voo foram compatíveis com integração morfológica; ligações com habitat, dieta ou estilo de vida indicam que parte da estrutura morfológica se alinha a categorias ecológicas mesmo após condicionamento nos demais nós. Essas leituras são descrições condicionais do conjunto de variáveis analisado.

**Figura 1.** Grafo de dependência condicional entre traços morfológicos e atributos ecológicos. Arestas representam dependências retidas pelo estimador global; a espessura corresponde à intensidade estimada.

![Grafo de traços e ecologia](figures/01_conditional_graph.png)

### 3.3 Sensibilidade alométrica e estabilidade taxonômica

A correção alométrica produziu **28 arestas** e Jaccard **0,500** em relação ao grafo principal. As associações mais fortes (por exemplo, dimensões do bico e habitat–estilo de vida) permaneceram em ambas as especificações; outras foram sensíveis à remoção da relação linear com massa. No bootstrap por família, o Jaccard médio com o grafo completo foi **0,740** (intervalo entre réplicas 0,615–0,891), comparado com **0,719** no bootstrap por espécie. A proximidade entre esses valores, junto à concordância apenas moderada, sugere que a estrutura taxonômica afeta a estabilidade estimada e reforça que réplicas de espécies não são intercambiáveis.

**Figura 2.** Frequência de seleção das arestas em 100 reamostragens por família.

![Estabilidade por família](figures/02_family_bootstrap.png)

### 3.4 Comparação exploratória entre Passeriformes e outras ordens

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

## Disponibilidade dos dados e do código

O AVONET foi publicado por Tobias et al. (2022) e os dados associados estão disponíveis sob licença CC BY 4.0. A cópia utilizada está em `applications/data/avonet_birdlife.csv`; a atribuição original deve acompanhar qualquer redistribuição. O script reproduzível está em `applications/birds_traits.py`. Relatórios e figuras da execução completa usada neste manuscrito estão incluídos nesta pasta. TANGARA 0.6.0, código-fonte e documentação estão no repositório do projeto.

## Declarações

**Financiamento:** projeto de iniciação científica FAPESP 2025/06138-1 (IME-USP).  
**Conflito de interesses:** o autor é desenvolvedor do software avaliado; esta relação deve ser declarada à revista.  
**Contribuições:** conceitualização, análise, software e redação: Marcos Junior.  
**Ética:** foram analisados dados agregados de traços por espécie, sem dados de participantes humanos ou experimentação animal realizada neste estudo.

## Referências

1. Tobias, J. A., Sheard, C., Pigot, A. L., et al. (2022). AVONET: morphological, ecological and geographical data for all birds. *Ecology Letters*, 25(3), 581–597. https://doi.org/10.1111/ele.13898.
2. Tobias, J. A. et al. (2022). AVONET 1.0 species-level means (BirdLife taxonomy) [data set]. Figshare. https://doi.org/10.6084/m9.figshare.16586228.v7.
3. Leonardi, F. & Severino, A. (2023). Global estimation of discrete Markov random fields under temporal dependence. arXiv:2311.01999.
4. Lauritzen, S. L. (1996). *Graphical Models*. Oxford University Press.
5. Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300.
6. Hebrail, G. & Berard, A. (2006). Individual Household Electric Power Consumption [data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54.
7. TANGARA contributors. (2026). *TANGARA: Markov random field graphs for discrete data and time series* (version 0.6.0) [software]. https://github.com/MarcosSalvadorWeb/tangara.

