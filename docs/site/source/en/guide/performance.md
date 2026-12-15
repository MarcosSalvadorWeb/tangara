# Performance and colours

## Parallel runs

Every loop of the package — bootstrap replicates, permutations, windows, cross-validation folds,
stability replicates — accepts `n_jobs` (processes; `-1` = all cores) and `progress` (a progress
bar; by default shown for long loops in terminals and notebooks):

```python
result.bootstrap(n_boot=500, n_jobs=-1)
result.test_edges(n_perm=4999, n_jobs=-1, progress=True)

tg.set_config(n_jobs=-1)            # default for the whole session
with tg.config_context(progress=False):
    ...                             # temporarily silent
```

Random numbers are drawn before the work is split (or from one seed per task), so **the results are
identical for any number of jobs**.

## What was made faster in 0.5

* The best neighbourhood of each size does not depend on the penalty constant $c$; it is cached and
  reused across fits on the same data, so tuning $c$ over a grid costs about one fit per fold.
* Contingency tables use 32-bit codes over the transposed data; permutation tests compute all
  permutations of a batch in a single `bincount`.
* The global search computes the needed node likelihoods in batches.

The efficacy report has the timings (version 0.4 against 0.5).

## Bird colours

The default colours come from Brazilian birds: arara-azul, tucano-toco, saíra-sete-cores,
canário-da-terra, colhereiro, papagaio-verdadeiro, beija-flor-violeta and guará. The eight slots were
validated for colour-vision deficiency between neighbouring slots; for scatter plots where any two
colours can touch, use at most three groups.

```python
tg.show_birds()                              # every palette
tg.bird_palette("saira_sete_cores", 7)       # 7 colours along a species palette
tg.use_birds("tucano_toco")                  # make it the default of every plot
cmap = tg.bird_cmap("arara")                 # sequential scale for heat maps
```

![palettes](../../_static/generated/bird_palettes.png)
