# Jogo do Goleiro: EEG, escolhas e comportamento

Revisão e reanálise, com o TANGARA, da Iniciação Científica FAPESP 2025/06138-1 (*Campos Markovianos em grafos com
evolução temporal e aplicações à neurociência*, IME-USP; orientadora Florência G. Leonardi, coorientador Paulo R.
Cabral Passos). A pesquisa original estimou vizinhanças de campos aleatórios de Markov entre 32 canais de EEG (banda
alfa, estados binários) e as escolhas de esquerda, meio e direita no Jogo do Goleiro.

**Artigo:** [`docs/report/v06/tangara_v0.6.2_goleiro.pdf`](../../docs/report/v06/tangara_v0.6.2_goleiro.pdf)
(fontes em [`docs/report/v06/goleiro.tex`](../../docs/report/v06/goleiro.tex)).

## O que a análise faz

| Etapa | Módulo (`goleiro/`) | Funções do pacote |
|---|---|---|
| Vizinhanças por voluntário e direção, grade c0 × k_max (modos `legacy` e `nested`) | `structure_selection/estimacao.py`, `complexidade.py` | `MRFSearchCV`, `MRFNeighborhoodSelector`, `cross_validate_neighborhood` |
| Outros estimadores e vizinhança multiclasse direta | `structure_selection/seletores.py` | `KLGreedySelector`, `search="annealing"` |
| Suficiência contra o modelo completo, o nulo e vizinhanças aleatórias | `validation/suficiencia.py` | `diagnostics.neighborhood_sufficiency` |
| Estabilidade, mistura e mudança na sessão | `validation/estabilidade.py` | `diagnostics.bootstrap_stability`, `check_mixing`, `analyze_temporal` |
| Topografia (qui-quadrado da IC, permutação dentro do voluntário) | `topography/topografia.py` | — |
| OvR multiclasse contra o acaso | `prediction/multiclasse.py` | — |
| Grafos entre eletrodos, comunidades, testes honestos, convergência | `networks/grafos_eletrodos.py`, `arestas.py` | `fit_graph`, `communities`, `test_edges(split=True)`, `convergence_curve`, `analyze_graph` |
| Grafo entre voluntários | `networks/grafo_voluntarios.py` | `fit_unit_graph`, `compare_groups`, `compare_distance`, `mantel_test` |
| Contexto da tarefa | `context/contexto.py` | `fit_graph(adjust_for=...)`, `test_interaction` |
| Grafo do comportamento e aprendizagem | `behavior/comportamento.py` | `MRFSearchCV`, `fit_graph` |
| Revisão temporal dos estados do EEG | `review/vazamento.py` | `test_interaction` |
| Sensibilidade ao voluntário excluído | `validation/sensibilidade.py` | — |
| Figuras e macros numéricas do artigo | `reporting/` | paletas `tangara.palettes` |

## Principais resultados

- Com o protocolo original, as 57 vizinhanças coincidem com as da IC em 100% dos casos, e todas as tabelas do
  relatório são reproduzidas.
- **Revisão da construção dos dados:** os estados binários do EEG carregam informação do feedback, posterior à
  decisão. Nos ensaios em que o chute é sorteado, o estado do ensaio *t* se associa ao chute ainda não visto em 18,9%
  dos testes eletrodo × voluntário (5% esperados; controle negativo, 6,1%), com sinais opostos para os chutes *t* e
  *t − 1*.
- A associação topográfica da IC dependia do descarte das seleções únicas; com a tabela completa e permutação dentro
  do voluntário, p = 0,63. A validação aninhada favorece vizinhanças de um eletrodo, e as vizinhanças são instáveis
  sob bootstrap em blocos.
- Os grafos entre eletrodos são confirmados fora da amostra (94% das arestas) e formam 6 comunidades de consenso
  moldadas pela proximidade física (condução de volume).
- A vizinhança multiclasse direta supera a união das vizinhanças binárias usada na IC.
- O grafo do comportamento mostra contextos mais longos que o necessário e *probability matching* (P = 0,74 contra
  0,7); os chutes anteriores preveem a escolha com AUC de 0,95, sem ganho preditivo com o EEG.

## Dados

Os dados são de participantes do projeto FAPESP NeuroMat (proc. 13/07699-0) e **não fazem parte deste repositório**.
Quem tiver autorização deve copiar a pasta `data/raw/processed_data` do repositório privado da IC (arquivos
`volXXgraph_input.csv`, `volXXbehavior.csv`, `volXXmount.csv`, `volXXalpha_data.csv`) para
`applications/goalkeeper_eeg/data/processed_data/`, ou indicar outra pasta em `IC_DATA_DIR`. Para conferir a
reprodução das vizinhanças originais, copie também `data/metrics/Estimação/modelos_escolhidos.csv` da IC para
`output/data/metrics/IC_original/modelos_escolhidos_ic.csv`. As pastas `data/` e `output/` estão no `.gitignore`.

## Como executar

```bash
pip install -e ".[all]"                       # na raiz do repositório
cd applications/goalkeeper_eeg
python run_all.py                             # tudo: cerca de 2 h em 2 núcleos (IC_N_JOBS)
python run_all.py --so-figuras --pdf          # só tabelas, figuras, números e PDF, a partir do cache
```

As saídas seguem a estrutura de pastas do repositório original da IC (`output/data/metrics/Estimacao`,
`output/results/Complexity_Analysis`, `Stability_Tests`, `Prediction_Tests`, `Graphics`), mais `Graph_Analysis`,
`Context_Analysis`, `Behavior_Analysis`, `Review` e `Sensitivity`. As figuras em PDF e as macros com cada número
citado no artigo são gravadas em `docs/report/v06/figs/goleiro/` e `docs/report/v06/gen/goleiro/`; as saídas por
voluntário ficam só em `output/`.
