# Applications with public data

Analyses done the way a researcher would use the package. Each script is in `applications/` and writes every report and figure shown here (`python applications/<name>.py`). Each application has its own journal-style article, in Portuguese:

| Application | Article (PDF) | Script |
|---|---|---|
| Which currencies move together? | [cambio](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_cambio.pdf) | `applications/fx_currencies.py` |
| Bird traits, ecology and evolution | [aves](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_aves.pdf) | `applications/birds_traits.py` |
| Communities with similar profiles | [comunidades](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_comunidades.pdf) | `applications/california_communities.py` |
| Household electricity use | [energia](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_energia.pdf) | `applications/uci_household/analyze.py` |

The package itself is described in the [technical report](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_artigo.pdf) and the [methods manual](https://github.com/MarcosSalvadorWeb/tangara/blob/master/docs/report/v06/tangara_v0.6.2_manual_de_metodos.pdf).

## 1. Which currencies move together? (time series)

Daily rates of 16 currencies against the US dollar, 1999–2026 (Federal Reserve H.10). Returns are devolatilised (divided by the previous 60-day standard deviation) and compared with the basket of the 16 currencies; tertiles give three states per day.

![paths](../_static/apps/fx_currencies/01_currency_paths.png)

```{literalinclude} ../_static/apps/fx_currencies/05_graph.txt
:language: none
```

![graph](../_static/apps/fx_currencies/05_graph.png)

**Reading.** EUR–DKK (the krone is pegged to the euro) is a built-in positive control. AUD–NZD, SEK–NOK, EUR–CHF, MXN–BRL and the safe-haven pair CHF–JPY follow; half of the edges are within a region (2.4 times chance). A null calibration with time-shifted surrogates shows that the basket alone creates about 3 weak edges; all real edges are stronger. Only EUR–DKK, SEK–NOK and AUD–NZD survive every way of removing the dollar:

```{literalinclude} ../_static/apps/fx_currencies/06_sensitivity.txt
:language: none
```

**Did the graph change?** One graph per trading year (gaps of 46 days):

![scan](../_static/apps/fx_currencies/07_change_scan.png)

```{literalinclude} ../_static/apps/fx_currencies/07_change_scan.txt
:language: none
```

The evidence is moderate and the date is not identified (2011 and 2007 almost tie); pre-specified comparisons of 1999–2007, 2010–2019 and 2020–2026 are not significant after Holm. An earlier version of this analysis claimed a clear 2007 break; the review council showed it was over-optimistic.

**Communities.** Do the regions form blocks? Not detectably: with 14 edges the modularity of the currency graph
is what random graphs with the same degrees reach, and the partition is unstable under re-estimation.

```{literalinclude} ../_static/apps/fx_currencies/05_communities.txt
:language: none
```

**Did the interactions change? (marginals held fixed)** Six of the 14 edges changed their interaction between
1999–2007, 2010–2019 and 2020–2026 (Simes p = 0.026): MXN–ZAR, AUD–NZD, KRW–SGD, MXN–BRL, SEK–NOK and EUR–DKK.
For the euro peg only the two log odds ratios that can be estimated in every era are used (discordant moves are
almost never observed).

```{literalinclude} ../_static/apps/fx_currencies/07_dependence_change.txt
:language: none
```

![dependence](../_static/apps/fx_currencies/07_dependence_change.png)

## 2. Bird traits, ecology and evolution (independent units)

AVONET (Tobias et al. 2022): 10 906 species, eight body measurements, habitat, diet and lifestyle. Kipp's distance is dropped (the hand-wing index is computed from it).

![data](../_static/apps/birds_traits/01_data.png)

![graph](../_static/apps/birds_traits/03_graph.png)

**Songbirds against the other orders.** The graph-change test of Cerqueira et al. rejects, but with the
marginals held fixed only 1 of the 22 testable interactions differs between the clades (BeakLength–Tarsus,
q = 0.041): the difference between the graphs comes mostly from the distributions of the measurements (songbirds
are almost all small).

```{literalinclude} ../_static/apps/birds_traits/04_dependence_change.txt
:language: none
```

**Graph between species.** Each species is linked to its mutual nearest neighbours in body measurements:

```{literalinclude} ../_static/apps/birds_traits/05_species_graph.txt
:language: none
```

![species](../_static/apps/birds_traits/05_species_graph.png)

Morphological neighbours follow evolution (97% of edges within an order, 77% within a family) far more than ecology. Cross-order links include hawks–falcons and hawks–owls.

```{literalinclude} ../_static/apps/birds_traits/05_convergence.txt
:language: none
```

## 3. Do communities with similar profiles sit together? (geostatistics)

20 323 Californian block groups (1990 census), six socio-economic covariates; the graph of similar profiles is built without using location and then compared with the map.

![maps](../_static/apps/california_communities/01_maps.png)

```{literalinclude} ../_static/apps/california_communities/05_approximation.txt
:language: none
```

![correlogram](../_static/apps/california_communities/04_correlogram.png)

![communities](../_static/apps/california_communities/06_communities_map.png)

Geographic neighbours recover 50–83% of the variance of each covariate (house value best). Communities found only from covariates occupy contiguous regions (30% of geographic-neighbour pairs share a community against 4% at random). Similarity is local: Moran's I falls from 0.85 at about 1 km to 0.62 at about 10 km for house value.
