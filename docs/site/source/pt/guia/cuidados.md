# Cuidados e limitações

* **A discretização importa.** O grafo se refere às variáveis discretizadas. Tercis são robustos;
  verifique se as conclusões resistem a 2 ou 4 estados.
* **Causas comuns não observadas** criam arestas entre seus efeitos (ex.: o dólar entre taxas de
  câmbio). Remova o fator comum antes, quando ele não for o objeto de estudo; mas um fator *estimado a
  partir das mesmas variáveis* (média transversal, componentes principais) cria ele próprio uma dependência
  fraca entre elas: calibre com dados substitutos em que as variáveis ficam independentes (por exemplo,
  deslocadas no tempo) e interprete só arestas mais fortes que as dos substitutos, ou use uma referência
  externa (a aplicação de câmbio faz as duas coisas).
* **Amostras pequenas e muitos estados.** O número de configurações de vizinhança cresce como
  $\prod_{u}|A_u|$; com poucas observações por configuração o estimador fica esparso.
* **Bootstrap iid em séries temporais** superestima a estabilidade: use esquemas em blocos.
* **P-valores de permutação têm piso** $1/(B+1)$; use permutações suficientes para o número de testes.
* **Grafos por janela** nos testes de mudança devem usar a mesma penalização e janelas longas e separadas.
* **Grafos kNN mútuos** deixam unidades isoladas; use `rule="union"` para comunidades.
* **Taxonomia não é filogenia.** A aplicação das aves usa ordem/família/gênero como aproximação da
  distância evolutiva.
