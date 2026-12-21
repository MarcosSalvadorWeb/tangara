<p align="center">
  <img src="docs/assets/tangara-cover.jpg" alt="Saíra-sete-cores na Mata Atlântica, com uma rede de dependências ao fundo" width="100%">
</p>

<h1 align="center">TANGARA</h1>

<p align="center">
  <strong>Grafos de campos aleatórios de Markov para dados discretos e séries temporais</strong><br>
  Métodos, software e aplicações com dados reais.
</p>

<p align="center">
  <a href="https://marcossalvadorweb.github.io/tangara/">Documentação online</a> ·
  <a href="docs/site/published/pt/index.html">Abrir site neste repositório</a> ·
  <a href="docs/applications/README.md">Aplicações</a> ·
  <a href="docs/publications/README.md">Artigos e relatórios</a>
</p>

**TANGARA** é um pacote Python para estimar redes de dependência entre variáveis, verificar a
estabilidade das estimativas, detectar mudanças ao longo do tempo e construir redes de semelhança
entre indivíduos a partir de suas características. O projeto combina desenvolvimento metodológico,
software aberto, documentação e estudos com dados de aves, câmbio, energia, comunidades da Califórnia e
EEG no Jogo do Goleiro (a Iniciação Científica que deu origem ao pacote).

O nome vem do gênero *Tangara*, que inclui a saíra-sete-cores. A paleta padrão dos gráficos é inspirada
nas cores das aves brasileiras.

> **Site:** [marcossalvadorweb.github.io/tangara](https://marcossalvadorweb.github.io/tangara/) · A documentação
> está incluída em [`docs/site/published`](docs/site/published/pt/index.html). A publicação automática usa
> GitHub Pages; para ativá-la no repositório, selecione **Settings → Pages → Source: GitHub Actions**.

## O que o pacote faz

- Estima grafos de dependência condicional para variáveis discretas, incluindo dados temporais.
- Avalia incerteza, estabilidade e convergência por bootstrap, testes de arestas e diagnósticos temporais.
- Testa mudanças na estrutura e na intensidade das interações ao longo do tempo.
- Identifica comunidades, nós importantes e motivos em grafos.
- Constrói grafos entre indivíduos usando atributos, vizinhanças e distâncias.
- Prepara dados brutos, trata dados ausentes e converte tabelas longas em séries analisáveis.

## Instalação rápida

Requer Python 3.9 ou superior. Para instalar o projeto localmente com as dependências opcionais:

```bash
git clone https://github.com/MarcosSalvadorWeb/tangara.git
cd tangara
pip install -e ".[all]"
```

```python
import tangara as tg

data = tg.load_example("social")
diagnostics = tg.analyze_temporal(data.X)
result = tg.fit_graph(data.X, tune=True)

print(diagnostics)
print(result.report(plot=True))
```

Mais exemplos estão em [`examples/`](examples/) e as instruções completas de instalação estão no
[site em português](https://marcossalvadorweb.github.io/tangara/pt/instalacao.html) e no
[site em inglês](https://marcossalvadorweb.github.io/tangara/en/install.html).

## Aplicações com dados reais

Os scripts reproduzíveis estão em [`applications/`](applications/); o índice descreve dados, comandos
e objetivos de cada análise.

| Aplicação | Pergunta e método | Materiais |
|---|---|---|
| Aves (AVONET) | Como medidas corporais e traços ecológicos se organizam em redes de dependência e semelhança entre 10.906 espécies? | [Script](applications/birds_traits.py) · [Artigo](docs/report/v06/tangara_v0.6.2_aves.pdf) |
| Comunidades da Califórnia | Áreas censitárias com perfis socioeconômicos semelhantes também ficam próximas? Análise de 20.323 áreas com dados do censo de 1990. | [Script](applications/california_communities.py) · [Artigo](docs/report/v06/tangara_v0.6.2_comunidades.pdf) |
| Consumo doméstico de energia | Quais circuitos de uma casa se associam diretamente, descontados o dia da semana e a estação, e isso mudou entre anos? | [Análise reproduzível](applications/uci_household/analyze.py) · [Artigo](docs/report/v06/tangara_v0.6.2_energia.pdf) · [Instruções e dados](applications/uci_household/README.md) |
| Câmbio | Quais moedas se movem juntas depois de descontado o dólar, e essa estrutura mudou entre 1999 e 2026? | [Script](applications/fx_currencies.py) · [Artigo](docs/report/v06/tangara_v0.6.2_cambio.pdf) |
| Jogo do Goleiro (EEG) | Vizinhanças de 32 canais de EEG nas escolhas de 19 pessoas: o que se reproduz, o que a revisão corrige e o que o comportamento revela. Reanálise da IC FAPESP 2025/06138-1. | [Análise](applications/goalkeeper_eeg/) · [Artigo](docs/report/v06/tangara_v0.6.2_goleiro.pdf) |

## Artigos e relatórios

O trabalho inclui manuscritos de aplicação e relatórios técnicos. Os PDFs e os arquivos-fonte ficam
organizados em [`docs/report/v06/`](docs/report/v06/) e os manuscritos e materiais editoriais em
[`docs/applications/`](docs/applications/).

- [Medidas corporais, ecologia e evolução das aves](docs/report/v06/tangara_v0.6.2_aves.pdf) — redes de dependência condicional e semelhança entre espécies usando AVONET.
- [Comunidades com perfis socioeconômicos parecidos ficam perto umas das outras?](docs/report/v06/tangara_v0.6.2_comunidades.pdf) — rede de semelhança entre áreas censitárias da Califórnia.
- [Quais moedas se movem juntas?](docs/report/v06/tangara_v0.6.2_cambio.pdf) — grafo de dependência condicional entre 16 moedas, 1999–2026, e sua mudança ao longo do tempo.
- [Cozinha, lavanderia e aquecimento](docs/report/v06/tangara_v0.6.2_energia.pdf) — consumo de eletricidade de uma residência (UCI): o calendário explica cinco de oito associações aparentes.
- [Campos Markovianos e o Jogo do Goleiro](docs/report/v06/tangara_v0.6.2_goleiro.pdf) — revisão e reanálise da Iniciação Científica (EEG e escolhas): reprodução, vazamento temporal nos dados, comunidades e grafo do comportamento.
- [TANGARA: pacote, implementação e métodos](docs/report/v06/tangara_v0.6.2_artigo.pdf) — relatório técnico do pacote, com o resumo das aplicações.
- [Eficácia, convergência e revisão independente](docs/report/v06/tangara_v0.6.2_eficacia.pdf) — estudos de simulação e avaliação metodológica.
- [Manual de métodos](docs/report/v06/tangara_v0.6.2_manual_de_metodos.pdf) — descrição dos métodos, aproximações e fundamentos.

Os materiais neste repositório são identificados como artigos ou relatórios conforme seus PDFs; a
presença de um manuscrito aqui não implica que ele já tenha sido publicado em periódico.

## Organização do repositório

| Pasta | Conteúdo |
|---|---|
| [`src/tangara/`](src/tangara/) | Código do pacote Python. |
| [`applications/`](applications/) | Análises reproduzíveis e dados usados por elas. |
| [`examples/`](examples/) | Exemplos curtos e fluxos de análise. |
| [`docs/site/`](docs/site/) | Fontes e versão HTML publicada da documentação, em português e inglês. |
| [`docs/report/`](docs/report/) | Artigos, manuais, relatórios e materiais de análise por versão. |
| [`docs/conclave/`](docs/conclave/) | Revisões e sínteses metodológicas independentes. |
| [`tests/`](tests/) | Testes automatizados do pacote. |

Para recompilar os PDFs, use `bash docs/report/v06/build_pdfs.sh`; para reconstruir o site, `python docs/site/build_site.py`.
Para detalhes de execução, fontes dos dados e dependências de cada análise, consulte o
[índice de aplicações](applications/README.md) e o [índice de artigos e relatórios](docs/publications/README.md).

## English

**TANGARA** is a Python package for estimating Markov random field graphs from discrete data and time
series. It supports graph estimation, temporal diagnostics, stability assessment, change detection,
community analysis, and similarity graphs between units. Applications include bird traits, currencies, household electricity, California
communities and EEG recordings from the Goalkeeper Game, the undergraduate research project the package grew out of. This repository brings together the software,
method documentation, reproducible applications, and research manuscripts developed with the project.

Start with the [online documentation](https://marcossalvadorweb.github.io/tangara/), the
[examples](examples/), or the [application index](applications/README.md). The website is included in
[`docs/site/published`](docs/site/published/en/index.html); publishing it online requires enabling
GitHub Pages with **GitHub Actions** in the repository settings.

## Referências metodológicas

Leonardi & Severino (2023), *Model selection for Markov random fields on graphs under a mixing condition*;
Leonardi, Carvalho & Frondana (2023), *Structure recovery for partially observed discrete Markov random
fields on graphs*; Cerqueira et al. (2017), *A test of hypotheses for random graph distributions built
from EEG data*; Politis & White (2004), *Automatic block-length selection for the dependent bootstrap*.

Desenvolvido a partir do projeto de iniciação científica FAPESP 2025/06138-1, no IME-USP, com orientação
de Florencia Leonardi. Até a versão 0.4 o pacote se chamava `mrfselect`; o namespace antigo segue disponível
para compatibilidade.
