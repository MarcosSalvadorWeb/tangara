# Consumo doméstico de energia

O script [`analyze.py`](analyze.py) reproduz a análise do artigo [`tangara_v0.6.2_energia.pdf`](../../docs/report/v06/tangara_v0.6.2_energia.pdf), uma análise da série pública *Individual Household Electric
Power Consumption*, do UCI Machine Learning Repository. Ele agrega medições válidas por dia, estima um
grafo ajustado ao calendário, avalia sua estabilidade temporal e compara interações condicionais entre
anos.

## Execução

Na raiz do repositório, instale o pacote e as dependências opcionais e execute:

```bash
pip install -e ".[all]"
python applications/uci_household/analyze.py
```

Para gerar também os números, tabelas e figuras do artigo (`docs/report/v06/energia.tex`), acrescente `--report` e compile com `bash docs/report/v06/build_pdfs.sh energia`.

O arquivo bruto é baixado na primeira execução; se o download estiver bloqueado, coloque `household_power_consumption.txt` (ou o `.zip` original) em `data/raw/`. Os dados baixados e os resultados ficam nesta pasta e
não fazem parte do histórico Git.

Fonte: Hebrail, G. & Berard, A. (2006), *Individual Household Electric Power Consumption*, UCI Machine
Learning Repository, [doi:10.24432/C58K54](https://doi.org/10.24432/C58K54).
