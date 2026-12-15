# API reference / Referência da API

Docstrings are in English. Every function and class listed here is importable from the top level
(`import tangara as tg`). / As docstrings estão em inglês; tudo é importável de `tangara`.

## Start here / Comece aqui

```{eval-rst}
.. currentmodule:: tangara

.. autosummary::
   :toctree: generated
   :nosignatures:

   fit_graph
   analyze_temporal
   fit_unit_graph
   scan_graph_change
   test_graph_change
   graph_samples
   test_dependence_change
   test_interaction
   find_communities
   analyze_graph
   check_data
   check_mixing
   load_example
```

## Data, examples and reproducibility / Dados, exemplos e reprodutibilidade

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   input_format
   format_data
   from_long
   events_to_table
   impute_missing
   FormattedData
   prepare
   block_lengths
   set_seed
   export_graph
   passes_to_table
   simulate_football
   dated_markets
   motif_counts
   DataCheck
   MixingCheck
   GraphStructure
```

## Results / Resultados

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   GraphResult
   TemporalAnalysis
   UnitGraph
   GraphSample
   GraphChangeTest
   GraphChangeScan
   Communities
   InteractionTest
   DependenceChangeTest
   inference.GraphBootstrapResult
   inference.EdgeTestResult
   inference.ConvergenceResult
```

## Validation / Validação

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   bootstrap_graph
   test_edges
   convergence_curve
   compare_bootstrap_schemes
   jaccard
   homophily_test
   graph_overlap_test
   mantel_test
   morans_i
   spatial_knn_graph
   haversine_matrix
   taxonomic_distance
```

## Estimators / Estimadores

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   GlobalGraphEstimator
   NodewiseGraphEstimator
   NeighborhoodSelector
   GreedyInfluenceSelector
   ConditionalProbabilityModel
   GradientConditionalModel
   NeighborhoodSearchCV
   tune_hyperparameters
   tune_graph
   make_graph_estimator
```

## Cross-validation and search / Validação cruzada e busca

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   TemporalSplit
   HoldoutSplit
   KFoldSplit
   BlockedKFold
   MonteCarloSplit
   RepeatedKFold
   StratifiedKFoldSplit
   make_cv
   SearchSpace
   Grid
   Uniform
   LogUniform
   IntUniform
```

## Data / Dados

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   simulate_glauber
   simulate_binary_mrf
   simulate_dag_mrf
   social_network_opinions
   stock_market_moves
   eeg_like_activity
   binarize
   discretize
   add_lags
```

## Diagnostics / Diagnósticos (`tangara.diagnostics`)

```{eval-rst}
.. currentmodule:: tangara.diagnostics

.. autosummary::
   :toctree: generated
   :nosignatures:

   temporal_report
   acf_test
   ljung_box
   runs_test
   markov_order_test
   optimal_block_length
   psi_coefficients
   fit_mixing_rate
   markov_mixing
```

## Options, palettes

```{eval-rst}
.. currentmodule:: tangara

.. autosummary::
   :toctree: generated
   :nosignatures:

   set_config
   get_config
   config_context
   bird_palette
   bird_palettes
   bird_cmap
   use_birds
   show_birds
```
