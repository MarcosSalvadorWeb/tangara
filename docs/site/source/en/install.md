# Installation

`tangara` needs Python 3.9 or newer.

```bash
pip install "tangara[all]"          # from PyPI, once published
pip install -e ".[all]"               # from a clone of the repository
```

| extra | adds | needed for |
|---|---|---|
| `plot` | matplotlib, networkx | every `.plot()` and `report(plot=True)` |
| `diagnostics` | statsmodels | Ljung–Box, runs test, PACF in `analyze_temporal` |
| `all` | both, plus scikit-learn extras | everything in this documentation |

Check the installation:

```python
import tangara as tg
print(tg.__version__)
```
