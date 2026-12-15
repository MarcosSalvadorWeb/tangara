# Methods

One page per function and test, all with the same layout: what it computes (the exact formula), how the package computes or approximates it, why it is a good method, when it fails, the output and the four-panel figure.

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Graph estimation
:link: fit_graph
:link-type: doc
:img-top: ../../_static/generated/graph_social_diag.png

Estimates the Markov graph of a multivariate discrete series: an edge $u - v$ means that $u$ and $v$ are dependent given all the other variables.
:::

:::{grid-item-card} Penalty selection by cross-validation
:link: tuning
:link-type: doc
:img-top: ../../_static/generated/graph_social_tuning.png

Chooses the penalty constant $c$ by out-of-sample pseudo-likelihood.
:::

:::{grid-item-card} Covariate adjustment
:link: adjust_for
:link-type: doc
:img-top: ../../_static/generated/adjust_compare.png

Removes the dependence created by common causes (a trend, the day of the week, a market factor, the phase of a match) without making them nodes of the graph.
:::

:::{grid-item-card} Data check, coding and state labels
:link: check_data
:link-type: doc

Checks that a table is ready for the estimators, codes it, and keeps the meaning of every state.
:::

:::{grid-item-card} Serial dependence and mixing
:link: check_mixing
:link-type: doc
:img-top: ../../_static/generated/mixing_stocks.png

Are the rows dependent, does the dependence fade fast enough, and which block lengths should the resampling tools use?
:::

:::{grid-item-card} Bootstrap concordance
:link: bootstrap
:link-type: doc
:img-top: ../../_static/generated/bootstrap_social.png

How stable is the estimated graph under resampling?
:::

:::{grid-item-card} Convergence curve
:link: convergence
:link-type: doc
:img-top: ../../_static/generated/convergence_social.png

Has the graph stabilised, or would more data change it?
:::

:::{grid-item-card} Edge permutation tests
:link: test_edges
:link-type: doc
:img-top: ../../_static/generated/edge_tests_social.png

Is each edge significant?
:::

:::{grid-item-card} Interaction test
:link: test_interaction
:link-type: doc
:img-top: ../../_static/generated/interaction_social.png

How strong is the dependence carried by one edge, and is it significant?
:::

:::{grid-item-card} Dependence change test
:link: test_dependence_change
:link-type: doc
:img-top: ../../_static/generated/markets_change.png

Did the interactions change between periods or groups, with the marginals free to change?
:::

:::{grid-item-card} Graph change over time
:link: graph_change
:link-type: doc
:img-top: ../../_static/generated/markets_scan.png

Has the graph changed, and when?
:::

:::{grid-item-card} Communities
:link: communities
:link-type: doc
:img-top: ../../_static/generated/communities_social.png

Which variables form blocks of mutual dependence?
:::

:::{grid-item-card} Graph structure
:link: structure
:link-type: doc
:img-top: ../../_static/generated/structure_social.png

Which nodes and edges organise the graph, and how stable is that?
:::

:::{grid-item-card} Graphs between units
:link: unit_graph
:link-type: doc
:img-top: ../../_static/generated/units_raptors.png

Which units (species, regions, people) have similar profiles?
:::

:::{grid-item-card} Reports, figures, seeds and export
:link: outputs
:link-type: doc

Everything a result prints can be saved, every graph exported, and every analysis made reproducible.
:::

::::

```{toctree}
:hidden:

fit_graph
tuning
adjust_for
check_data
check_mixing
bootstrap
convergence
test_edges
test_interaction
test_dependence_change
graph_change
communities
structure
unit_graph
outputs
```
