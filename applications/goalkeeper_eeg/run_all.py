"""Jogo do Goleiro (EEG): reproduz a análise completa, as figuras e os números do artigo.

    cd applications/goalkeeper_eeg
    python run_all.py              # tudo (cerca de 2 h em 2 núcleos; cada etapa guarda cache em output/)
    python run_all.py --so-figuras # só tabelas, figuras e números, a partir do cache
    python run_all.py --pdf        # e compila docs/report/v06/goleiro.tex (requer XeLaTeX)

Variáveis de ambiente: ``IC_DATA_DIR`` (dados processados), ``IC_OUTPUT_DIR`` (saídas) e ``IC_N_JOBS``.
"""

from __future__ import annotations

import argparse
import subprocess
import time

from goleiro import config as C

T0 = time.time()


def etapa(nome):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {nome}", flush=True)


def pesado():
    from goleiro.context import contexto
    from goleiro.networks import grafos_eletrodos
    from goleiro.structure_selection import estimacao
    from goleiro.validation import estabilidade, suficiencia

    res = estimacao.rodar(C.VOLUNTARIOS, list(C.DIRECOES))
    estimacao.consolidar(res)
    estimacao.rodar(["vol09"], list(C.DIRECOES))
    estimacao.rodar(["vol09"], list(C.DIRECOES), realinhar=True, tag="_realinhado")
    etapa("estimação")
    grafos_eletrodos.rodar()
    etapa("grafos entre eletrodos")
    suficiencia.rodar()
    etapa("suficiência")
    contexto.rodar()
    etapa("contexto")
    estabilidade.rodar()
    etapa("estabilidade")
    from goleiro.behavior import comportamento
    from goleiro.networks import arestas
    from goleiro.review import vazamento
    from goleiro.structure_selection import seletores

    vazamento.rodar()
    etapa("revisão: vazamento temporal")
    comportamento.rodar()
    arestas.rodar()
    seletores.rodar()
    etapa("comportamento, arestas honestas e seletores")


def leve():
    import pandas as pd

    from goleiro.context import contexto
    from goleiro.networks import grafo_voluntarios, grafos_eletrodos
    from goleiro.prediction import multiclasse
    from goleiro.reporting import fig_estrutura, fig_redes, numeros
    from goleiro.structure_selection import complexidade
    from goleiro.topography import topografia
    from goleiro.validation import estabilidade, sensibilidade, suficiencia

    complexidade.rodar()
    topo = topografia.rodar()
    fig_estrutura.topografia(topo["contagens"], topo["residuos"])
    ovr, _ = multiclasse.rodar()
    fig_estrutura.ovr_vs_acaso(ovr)
    suf = pd.read_csv(C.RESULTS / "Stability_Tests" / "tables" / "resumo_geral.csv")
    suficiencia.resumir(suf)
    fig_estrutura.suficiencia(suf)
    etapa("replicação: tabelas e figuras")
    res_g, tab_g, cons = grafos_eletrodos.rodar()
    fig_redes.consenso(cons, tab_g)
    fig_redes.distancia(res_g)
    _, tab_c, inter, _ = contexto.rodar()
    fig_redes.contexto(tab_c, inter)
    res_v, comp, _, _, _ = grafo_voluntarios.rodar()
    fig_redes.voluntarios(res_v, comp)
    tab_e, _, _, acf = estabilidade.rodar()
    fig_redes.estabilidade(tab_e, acf)
    sensibilidade.rodar()
    from goleiro.behavior import comportamento
    from goleiro.networks import arestas
    from goleiro.reporting import fig_revisao
    from goleiro.review import vazamento
    from goleiro.structure_selection import seletores

    tv, _, pe = vazamento.rodar()
    fig_revisao.vazamento(tv, pe)
    _, tb, _, curvas = comportamento.rodar()
    fig_revisao.comportamento(tb, curvas)
    _, ta, conv, _, _ = arestas.rodar()
    fig_revisao.arestas(ta, conv)
    ts, mc, _, _ = seletores.rodar()
    fig_revisao.seletores(ts, mc)
    etapa("análises novas: tabelas e figuras")
    numeros.gerar()
    etapa("números do artigo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-figuras", action="store_true")
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    if not a.so_figuras:
        pesado()
    leve()
    if a.pdf:
        subprocess.run(["bash", "build_pdfs.sh", "goleiro"], cwd=C.ARTIGO_TEX.parent, check=True)
        etapa("PDF")
