# Data format

tangara works with **one wide table**: one row per observation (in time order for a time series), one column per
variable, every value a discrete state (integer, text, category or boolean), no missing values. This chapter shows
how to get there from the layouts data usually come in, and what the warnings and errors mean.

```{literalinclude} ../../_static/generated/input_format.txt
:language: none
```

## A wide table that needs cleaning: `format_data`

A hand-typed sheet: dates as text (day first), a category with different spellings, numbers with a decimal comma,
yes/no in four spellings, an identifier and a constant column.

```{literalinclude} ../../_static/generated/format_raw.txt
:language: none
```

```python
f = tg.format_data(raw, time="dia")     # prints what it changed
X = f.X
```

```{literalinclude} ../../_static/generated/format_report.txt
:language: none
```

```{literalinclude} ../../_static/generated/format_out.txt
:language: none
```

`format_data` never fills missing values and never discretises: after it, `tg.check_data(X)` says whether the table
is ready, and `tg.prepare(X, n_states=3)` bins continuous columns (here `sono`).

## A long table: `from_long`

One row per time and variable (as many databases and APIs return data):

```{literalinclude} ../../_static/generated/long_raw.txt
:language: none
```

```python
X = tg.from_long(long, time="date", variable="asset", value="move")
```

```{literalinclude} ../../_static/generated/long_wide.txt
:language: none
```

## A list of events: `events_to_table`

Interactions with a time (passes, messages, trades, contacts) become 0/1 involvement per time slot:

```python
X = tg.events_to_table(events, slot=0.25, time="minute", source="passer", target="receiver")
```

The football example (`tg.load_example("football").meta["passes"]`) shows the full path.

## Warnings and errors

Warnings (`tg.TangaraDataWarning`) never stop the analysis; they point at something that may bias it:

```{literalinclude} ../../_static/generated/warnings_example.txt
:language: none
```

| Warning | What to do |
|---|---|
| rows not in time order | `X = X.sort_index()` or `tg.format_data(data, time="date")` |
| repeated times | aggregate repeated measurements: `X.groupby(level=0).last()` |
| spelling variants of a state | `tg.format_data(data)` unifies spaces and upper/lower case |
| states with fewer than 5 observations | merge rare states or use fewer bins (`tg.prepare(data, n_states=2)`) |
| many states in a column | `tg.prepare(data, n_states=3)` |
| fewer than 100 rows | expect a sparse graph; prefer simple codings (2–3 states) |

Errors stop the analysis and always name the column and the command that fixes it:

```{literalinclude} ../../_static/generated/error_continuous.txt
:language: none
```

| Error | Cause | Fix |
|---|---|---|
| column is continuous | real numbers | `X, coding = tg.prepare(data, n_states=3)` |
| numbers written as text | `"7,5"`, `"1.234,5"` | `tg.format_data(data)` |
| identifier or free text | one value per row | drop the column |
| constant column | a single value | drop the column |
| missing values | NaN in a column | drop the rows (`missing="drop"`) or make "missing" a state (`missing="state"`) |

Filling missing values in is not part of the data preparation; see the extra
[Can I use tangara for missing data?](missing.md).
