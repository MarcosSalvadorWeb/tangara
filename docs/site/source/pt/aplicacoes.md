# Aplicações com dados públicos

Análises feitas como um pesquisador usaria o pacote. Cada script está em `applications/` e grava todos os relatórios e figuras mostrados aqui (`python applications/<nome>.py`). Cada aplicação tem um artigo próprio, no formato de revista:

| Aplicação | Artigo (PDF) | Script |
|---|---|---|
| Quais moedas se movem juntas? | [câmbio](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_cambio.pdf) | `applications/fx_currencies.py` |
| Medidas, ecologia e evolução das aves | [aves](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_aves.pdf) | `applications/birds_traits.py` |
| Comunidades de perfil parecido | [comunidades](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_comunidades.pdf) | `applications/california_communities.py` |
| Consumo de eletricidade de uma residência | [energia](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_energia.pdf) | `applications/uci_household/analyze.py` |

O pacote em si é descrito no [relatório técnico](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_artigo.pdf) e no [manual de métodos](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_manual_de_metodos.pdf).

## 1. Quais moedas se movem juntas? (série temporal)

Cotações diárias de 16 moedas contra o dólar, 1999–2026 (Federal Reserve H.10). Os retornos são desvolatilizados (divididos pelo desvio-padrão dos 60 dias anteriores) e comparados com a cesta das 16 moedas; os tercis dão três estados por dia.

![paths](../_static/apps/fx_currencies/01_currency_paths.png)

```{literalinclude} ../_static/apps/fx_currencies/05_graph.txt
:language: none
```

![graph](../_static/apps/fx_currencies/05_graph.png)

**Leitura.** EUR–DKK (a coroa é atrelada ao euro) é um controle positivo embutido. Seguem AUD–NZD, SEK–NOK, EUR–CHF, MXN–BRL e o par de portos seguros CHF–JPY; metade das arestas fica dentro de uma região (2,4 vezes o acaso). Uma calibração nula com substitutos deslocados no tempo mostra que a cesta sozinha cria cerca de 3 arestas fracas; todas as arestas reais são mais fortes. Só EUR–DKK, SEK–NOK e AUD–NZD resistem a todas as formas de remover o dólar:

```{literalinclude} ../_static/apps/fx_currencies/06_sensitivity.txt
:language: none
```

**O grafo mudou?** Um grafo por ano útil (intervalos de 46 dias):

![scan](../_static/apps/fx_currencies/07_change_scan.png)

```{literalinclude} ../_static/apps/fx_currencies/07_change_scan.txt
:language: none
```

A evidência é moderada e a data não é identificada (2011 e 2007 quase empatam); as comparações pré-especificadas entre 1999–2007, 2010–2019 e 2020–2026 não são significativas após Holm. Uma versão anterior desta análise afirmava uma ruptura clara em 2007; o conselho de revisores mostrou que ela era otimista demais.

**Comunidades.** As regiões formam blocos? Não de forma detectável: com 14 arestas, a modularidade do grafo
cambial é a que grafos aleatórios com os mesmos graus atingem, e a partição é instável na reestimação.

```{literalinclude} ../_static/apps/fx_currencies/05_communities.txt
:language: none
```

**As interações mudaram? (marginais livres)** Seis das 14 arestas mudaram de interação entre 1999–2007,
2010–2019 e 2020–2026 (Simes, p = 0,026): MXN–ZAR, AUD–NZD, KRW–SGD, MXN–BRL, SEK–NOK e EUR–DKK. Na paridade do
euro, o teste usa só as duas log-razões de chances estimáveis em todas as eras (movimentos discordantes quase não
ocorrem).

```{literalinclude} ../_static/apps/fx_currencies/07_dependence_change.txt
:language: none
```

![dependência](../_static/apps/fx_currencies/07_dependence_change.png)

## 2. Medidas, ecologia e evolução das aves (unidades independentes)

AVONET (Tobias et al. 2022): 10 906 espécies, oito medidas corporais, hábitat, dieta e modo de vida. A distância de Kipp foi excluída (o índice mão-asa é calculado a partir dela).

![data](../_static/apps/birds_traits/01_data.png)

![graph](../_static/apps/birds_traits/03_graph.png)

**Passeriformes contra as demais ordens.** O teste de Cerqueira rejeita, mas com as marginais livres só 1 das 22
interações testáveis difere entre os clados (BeakLength–Tarsus, q = 0,041): a diferença entre os grafos vem
sobretudo das distribuições das medidas (os passeriformes são quase todos pequenos).

```{literalinclude} ../_static/apps/birds_traits/04_dependence_change.txt
:language: none
```

**Grafo entre espécies.** Cada espécie é ligada às vizinhas mútuas mais próximas em medidas corporais:

```{literalinclude} ../_static/apps/birds_traits/05_species_graph.txt
:language: none
```

![species](../_static/apps/birds_traits/05_species_graph.png)

Os vizinhos morfológicos seguem a evolução (97% das arestas dentro de uma ordem, 77% dentro de uma família) muito mais que a ecologia. Ligações entre ordens incluem gaviões–falcões e gaviões–corujas.

```{literalinclude} ../_static/apps/birds_traits/05_convergence.txt
:language: none
```

## 3. Comunidades de perfil parecido ficam juntas? (geoestatística)

20 323 grupos de quarteirões da Califórnia (censo de 1990), seis covariáveis socioeconômicas; o grafo de perfis parecidos é construído sem usar a localização e depois comparado com o mapa.

![maps](../_static/apps/california_communities/01_maps.png)

```{literalinclude} ../_static/apps/california_communities/05_approximation.txt
:language: none
```

![correlogram](../_static/apps/california_communities/04_correlogram.png)

![communities](../_static/apps/california_communities/06_communities_map.png)

As vizinhas geográficas recuperam de 50% a 83% da variância de cada covariável (o valor dos imóveis é o melhor caso). Comunidades encontradas só pelas covariáveis ocupam regiões contíguas (30% dos pares de vizinhos geográficos compartilham a comunidade, contra 4% ao acaso). A semelhança é local: o I de Moran do valor dos imóveis cai de 0,85 a cerca de 1 km para 0,62 a cerca de 10 km.
