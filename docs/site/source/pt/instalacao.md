# Instalação

O `tangara` precisa de Python 3.9 ou superior.

```bash
pip install "tangara[all]"          # pelo PyPI, quando publicado
pip install -e ".[all]"               # a partir de um clone do repositório
```

| extra | adiciona | necessário para |
|---|---|---|
| `plot` | matplotlib, networkx | todo `.plot()` e `report(plot=True)` |
| `diagnostics` | statsmodels | Ljung–Box, teste de sequências e PACF em `analyze_temporal` |
| `all` | os dois, mais extras do scikit-learn | tudo desta documentação |

```python
import tangara as tg
print(tg.__version__)
```
