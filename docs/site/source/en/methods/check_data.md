# Data check, coding and state labels

Checks that a table is ready for the estimators, codes it, and keeps the meaning of every state.

<div class="signature">tg.check_data(data); X, coding = tg.prepare(data, n_states=3, missing='drop')</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

`check_data` classifies every column (integer states, text, categorical, boolean, continuous, identifier/free
text, constant), counts distinct values, missing values and rare states (<5), and gives a verdict: **ok**,
**needs preparation** or **unusable** (fewer than 2 usable variables or 30 rows). `prepare` codes numeric
columns with more than `n_states` values into quantile bins and text/categories into codes (alphabetical, or
the order of an ordered `pd.Categorical`).

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

* The meaning of every code (category, original value or bin such as `[0.02, 2.74]`) is kept in
  `result.state_labels` and shown in every table, figure and export.
* Error messages say which column has which problem and give the command that fixes it.
* `tg.input_format()` prints the expected layout with an example.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

The estimators treat states as labels, so relabelling to $0,\dots,K-1$ changes nothing but avoids unused codes
inflating the penalty. Quantile bins give equally frequent states, which maximises the information per state and
avoids empty strata.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

Discretising a continuous variable can destroy conditional independences and create higher-order interactions:
the graph is the graph of the **coded** vector. Repeat the analysis with 2 and 4 states and compare.

</div>

## Output

```{literalinclude} ../../_static/generated/check_data.txt
:language: none
```

## See also

* API: {py:obj}`tangara.check_data`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).
