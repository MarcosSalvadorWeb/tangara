# Aplicações reproduzíveis

Este diretório reúne análises com dados reais desenvolvidas com o TANGARA. Os scripts podem ser
executados a partir da raiz do repositório depois da instalação das dependências descritas em
[`pyproject.toml`](../pyproject.toml). Cada aplicação informa no próprio código como obter ou preparar
os dados e onde salvar os resultados.

| Pasta ou script | Tema | Dados e materiais |
|---|---|---|
| [`birds_traits.py`](birds_traits.py) | Redes de dependência condicional e semelhança entre traços de aves. | AVONET; dados em [`data/avonet_birdlife.csv`](data/avonet_birdlife.csv); manuscrito e resultados em [`docs/applications/avian_traits/`](../docs/applications/avian_traits/). |
| [`california_communities.py`](california_communities.py) | Grafos de semelhança entre áreas censitárias e comparação com vizinhança geográfica. | Censo dos EUA de 1990; arquivo em [`data/california_housing.csv`](data/california_housing.csv). |
| [`uci_household/`](uci_household/) | Dependências temporais no consumo doméstico de energia e nos submedidores. | UCI Individual Household Electric Power Consumption; [instruções](uci_household/README.md). |
| [`goalkeeper_eeg/`](goalkeeper_eeg/) | Vizinhanças MRF entre canais de EEG e escolhas no Jogo do Goleiro; grafos entre eletrodos, comunidades, comportamento e revisão dos dados. | Dados de participantes (NeuroMat), não incluídos; [instruções](goalkeeper_eeg/README.md); artigo em [`docs/report/v06/tangara_v0.6.2_goleiro.pdf`](../docs/report/v06/tangara_v0.6.2_goleiro.pdf). |
| [`fx_currencies.py`](fx_currencies.py) | Dependência temporal entre taxas de câmbio diárias. | Dados de câmbio em [`data/fx_daily.csv`](data/fx_daily.csv); artigo em [`docs/report/v06/tangara_v0.6.2_cambio.pdf`](../docs/report/v06/tangara_v0.6.2_cambio.pdf). |

Dados de terceiros permanecem sujeitos às licenças e condições dos respectivos provedores. Consulte os
comentários dos scripts e os documentos de cada estudo antes de reutilizar os dados ou resultados.
