# Desempenho e cores

## Execução em paralelo

Todo laço do pacote — réplicas de bootstrap, permutações, janelas, dobras da validação cruzada,
réplicas de estabilidade — aceita `n_jobs` (processos; `-1` = todos os núcleos) e `progress` (barra de
progresso; por padrão aparece em laços longos no terminal e no Jupyter):

```python
resultado.bootstrap(n_boot=500, n_jobs=-1)
resultado.test_edges(n_perm=4999, n_jobs=-1, progress=True)

tg.set_config(n_jobs=-1)             # padrão para a sessão
with tg.config_context(progress=False):
    ...                              # silencioso temporariamente
```

Os números aleatórios são sorteados antes da divisão do trabalho (ou vêm de uma semente por tarefa), então
**os resultados são idênticos para qualquer número de processos**.

## O que ficou mais rápido na 0.5

* A melhor vizinhança de cada tamanho não depende da constante de penalização $c$: fica em cache e é
  reaproveitada entre ajustes nos mesmos dados, de modo que ajustar $c$ numa grade custa cerca de um
  ajuste por dobra.
* Tabelas de contingência com códigos de 32 bits sobre os dados transpostos; os testes de permutação
  calculam todas as permutações de um lote num único `bincount`.
* A busca global calcula em lote as verossimilhanças necessárias.

O relatório de eficácia traz os tempos (versão 0.4 contra 0.5).

## Cores de aves

As cores padrão vêm de aves brasileiras: arara-azul, tucano-toco, saíra-sete-cores, canário-da-terra,
colhereiro, papagaio-verdadeiro, beija-flor-violeta e guará. As oito posições foram validadas para
daltonismo entre posições vizinhas; em gráficos de dispersão, onde quaisquer duas cores podem se
encostar, use no máximo três grupos.

```python
tg.show_birds()                              # todas as paletas
tg.bird_palette("saira_sete_cores", 7)       # 7 cores ao longo de uma paleta de espécie
tg.use_birds("tucano_toco")                  # vira o padrão de todos os gráficos
cmap = tg.bird_cmap("arara")                 # escala sequencial para mapas de calor
```

![paletas](../../_static/generated/bird_palettes.png)
