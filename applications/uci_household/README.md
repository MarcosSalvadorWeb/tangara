# Consumo doméstico de energia

O script [`analyze.py`](analyze.py) reproduz uma análise da série pública *Individual Household Electric
Power Consumption*, do UCI Machine Learning Repository. Ele agrega medições válidas por dia, estima um
grafo ajustado ao calendário, avalia sua estabilidade temporal e compara interações condicionais entre
anos.

## Execução

Na raiz do repositório, instale o pacote e as dependências opcionais e execute:

```bash
pip install -e ".[all]"
python applications/uci_household/analyze.py
```

O arquivo bruto é baixado na primeira execução. Os dados baixados e os resultados ficam nesta pasta e
não fazem parte do histórico Git.

Fonte: Hebrail, G. & Berard, A. (2006), *Individual Household Electric Power Consumption*, UCI Machine
Learning Repository, [doi:10.24432/C58K54](https://doi.org/10.24432/C58K54).
