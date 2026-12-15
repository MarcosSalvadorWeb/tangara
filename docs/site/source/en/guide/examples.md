# Examples and tutorial: has the dependence changed?

All examples are simulated from a fixed seed (`tg.load_example(name)`), so the outputs in this documentation are
reproducible.

| Name | Content |
|---|---|
| `social` | 12 people, binary opinions, 3000 days; two groups linked by a bridge |
| `stocks` | 9 stocks in 3 sectors, down / flat / up, weak persistence |
| `eeg` | 10 binary electrodes, slow mixing |
| `football` | 11 players over 90 minutes in 15-second slots; 1 = took part in a pass; wing play from minute 60 |
| `markets` | 6 daily assets with dates, states down / flat / up; the dependence changes on 2022-03-01 |

## Football: from passes to a graph

Each observation behind the table is a pass from one player to another. The team alternates between the
opponent's possession, build-up from the back and attack, each with its passing network; from minute 60 it plays
down the wings.

```{literalinclude} ../../_static/generated/football_passes.txt
:language: none
```

```python
fb = tg.load_example("football")
X = tg.passes_to_table(fb.meta["passes"], players=fb.X.columns, slot=0.25, end=90)   # same as fb.X
result = tg.fit_graph(X)
```

```{figure} ../../_static/generated/football_graph.png
:class: framed

One match: every estimated edge is a true passing link (panel a, solid lines).
```

One match shows the passing network; ten are needed to see the tactical change:

```python
fb10 = tg.simulate_football(n_matches=10)
period = np.where(fb10.X.index >= 60, "wing play", "central play")
tg.fit_graph(fb10.X.reset_index(drop=True)).test_dependence_change(groups=period)
```

```{figure} ../../_static/generated/football_change.png
:class: framed
```

## Tutorial: has the dependence changed?

The `markets` example has dates, labelled states and a known change on 2022-03-01: the link between European and
Brazilian equities disappears and gold becomes linked to US bonds, while every asset becomes more volatile.

```{literalinclude} ../../_static/generated/markets_head.txt
:language: none
```

**1. Is the table ready?** `tg.check_data(X)`

```{literalinclude} ../../_static/generated/markets_check.txt
:language: none
```

**2. How far does the time dependence reach?** `tg.check_mixing(X)`

```{literalinclude} ../../_static/generated/markets_mixing.txt
:language: none
```

**3. The graph of the whole period.** `res = tg.fit_graph(X, tune=True)`

```{literalinclude} ../../_static/generated/markets_graph.txt
:language: none
```

**4. Did the interactions change on the date?** `res.test_dependence_change(split="2022-03-01")`

```{literalinclude} ../../_static/generated/markets_change.txt
:language: none
```

```{figure} ../../_static/generated/markets_change.png
:class: framed

The two edges that changed are the only ones flagged; the volatility change of every asset (panel d) is absorbed
by the nuisance parameters.
```

**5. When did the graph change, without giving the date?** `res.scan_change(n_windows=30)`

```{literalinclude} ../../_static/generated/markets_scan.txt
:language: none
```

```{figure} ../../_static/generated/markets_scan.png
:class: framed
```

The scan compares *estimated* window graphs and is sensitive to changes of marginals; use it to locate a change,
and confirm with step 4.

**6. Robustness to a slow common drift.** `tg.fit_graph(X, tune=True, adjust_for="trend")`

```{literalinclude} ../../_static/generated/markets_adjust.txt
:language: none
:lines: 1-24
```

**7. Save the results.** `dep.save_report("change.html", figure=True)`; `res.export("markets.graphml")`.
