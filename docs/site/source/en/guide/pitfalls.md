# Pitfalls and limitations

* **Discretisation matters.** The graph is about the discretised variables. Tertiles are robust;
  check that conclusions survive 2 or 4 states.
* **Unobserved common causes** create edges between their effects (e.g. the US dollar between
  exchange rates). Remove the common factor first when it is not the object of study, but note that a
  factor *estimated from the same variables* (a cross-sectional mean, principal components) itself creates
  weak dependence between them: calibrate with surrogate data in which the variables are made independent
  (e.g. shifted in time) and interpret only edges stronger than the surrogate edges, or use an external
  reference (the exchange-rate application does both).
* **Small samples and many states.** The number of neighbour configurations grows as
  $\prod_{u}|A_u|$; with few observations per configuration the estimator stays sparse.
* **iid bootstrap on time series** overstates stability — use block schemes.
* **Permutation p-values have a floor** $1/(B+1)$; use enough permutations for the number of tests.
* **Window graphs** in change tests must use the same penalty and long, separated windows.
* **Mutual kNN graphs** leave isolated units; use `rule="union"` for communities.
* **Taxonomy is not a phylogeny.** The bird application uses order/family/genus as a proxy for
  evolutionary distance.
