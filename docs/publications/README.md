# Artigos e relatórios

Este índice aponta para os materiais da versão 0.6.2. Os PDFs finais, as fontes LaTeX e a bibliografia ficam em
[`docs/report/v06/`](../report/v06/); cada aplicação tem seu script em [`applications/`](../../applications/).
Para recompilar todos os PDFs: `bash docs/report/v06/build_pdfs.sh`.

## Artigos de aplicação

| Trabalho | Dados | PDF · código |
|---|---|---|
| *Quais moedas se movem juntas? Grafos de dependência condicional entre 16 moedas, 1999–2026* | Cotações diárias do Federal Reserve (H.10) | [PDF](../report/v06/tangara_v0.6.2_cambio.pdf) · [script](../../applications/fx_currencies.py) |
| *Medidas corporais, ecologia e evolução das aves: grafos de dependência condicional e de semelhança entre 10.906 espécies* | AVONET | [PDF](../report/v06/tangara_v0.6.2_aves.pdf) · [script](../../applications/birds_traits.py) · [manuscrito editável](../applications/avian_traits/) |
| *Comunidades com perfis socioeconômicos parecidos ficam perto umas das outras? Um grafo de semelhança entre 20.323 áreas da Califórnia* | Censo dos EUA de 1990 | [PDF](../report/v06/tangara_v0.6.2_comunidades.pdf) · [script](../../applications/california_communities.py) |
| *Cozinha, lavanderia e aquecimento: grafos de dependência no consumo de eletricidade de uma residência* | UCI Individual Household Electric Power Consumption | [fonte](../report/v06/energia.tex) (PDF gerado após `analyze.py --report`) · [script](../../applications/uci_household/analyze.py) |

## Relatórios do pacote

| Trabalho | Conteúdo | PDF · fontes |
|---|---|---|
| *TANGARA: grafos de campos aleatórios de Markov para dados discretos e séries temporais* | Relatório técnico: modelo, estimadores, testes, implementação e resumo das aplicações | [PDF](../report/v06/tangara_v0.6.2_artigo.pdf) · [fontes](../report/v06/artigo.tex) |
| *TANGARA: manual de métodos* | Cada método: fórmula, cálculo e justificativa | [PDF](../report/v06/tangara_v0.6.2_manual_de_metodos.pdf) · [fontes](../report/v06/manual.tex) |
| *TANGARA 0.6: eficácia, convergência e revisão independente* | Estudos de simulação e revisões | [PDF](../report/v06/tangara_v0.6.2_eficacia.pdf) · [fontes](../report/v06/eficacia.tex) |

Versões anteriores estão em [`docs/report/v02`](../report/v02/) a [`docs/report/v05`](../report/v05/). A
classificação como artigo indica o formato do manuscrito, não publicação em periódico.
