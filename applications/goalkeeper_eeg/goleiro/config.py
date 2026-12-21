"""Configuração única da aplicação: caminhos, voluntários, grades e constantes.

Todas as análises leem daqui; para mudar um parâmetro, mude só este arquivo.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # applications/goalkeeper_eeg
REPO = ROOT.parents[1]                               # raiz do repositório tangara
DATA_DIR = Path(os.environ.get("IC_DATA_DIR", ROOT / "data" / "processed_data"))
SAIDA = Path(os.environ.get("IC_OUTPUT_DIR", ROOT / "output"))   # fora do Git
METRICS = SAIDA / "data" / "metrics"
RESULTS = SAIDA / "results"
ARTIGO_TEX = REPO / "docs" / "report" / "v06" / "goleiro.tex"
FIGS_ARTIGO = REPO / "docs" / "report" / "v06" / "figs" / "goleiro"
GEN_ARTIGO = REPO / "docs" / "report" / "v06" / "gen" / "goleiro"

# ---------------------------------------------------------------- voluntários
TODOS = ["vol04", "vol05", "vol06", "vol09", "vol11", "vol12", "vol43", "vol44", "vol45", "vol46",
         "vol47", "vol48", "vol50", "vol51", "vol52", "vol54", "vol55", "vol56", "vol57", "vol58"]
EXCLUIDOS = {"vol09": "arquivo de comportamento desalinhado em um ensaio (acerto 12,9%)"}
VOLUNTARIOS = [v for v in TODOS if v not in EXCLUIDOS]

# ---------------------------------------------------------------- alvos
DIRECOES = {"bin_esquerda": 0, "bin_meio": 1, "bin_direita": 2}
NOMES_DIRECAO = {"bin_esquerda": "Esquerda", "bin_meio": "Meio", "bin_direita": "Direita"}

# ---------------------------------------------------------------- protocolo (o mesmo da IC)
PCT_TREINO = 0.7
N_SPLITS_CV = 6
GAP_CV = 40
MAX_TREINO_CV = 450
ALPHA_LAPLACE = 1.0
GRADE_C0 = [0.1, 0.2, 0.3, 0.4, 0.5]
GRADE_KMAX = [1, 2, 3, 4, 5]
K_MAX_CAMINHO = 6  # caminho completo no treino (na IC, k = 7 nunca foi escolhido com c >= 0,1)
C0_FINAL = 0.3
KMAX_FINAL = 3
SEED = 2025

# ---------------------------------------------------------------- análises novas
N_BOOT = 100           # reamostragens em blocos (estabilidade das vizinhanças e dos grafos)
N_PERM = 999           # permutações (testes de arestas, topografia, homofilia)
N_JOBS = int(os.environ.get("IC_N_JOBS", 2))

# ---------------------------------------------------------------- eletrodos (sistema 10-20)
REGIOES = {
    "Frontal": ["Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8"],
    "Central": ["FC1", "FC2", "FC5", "FC6", "C3", "C4", "Cz"],
    "Temporal": ["FT9", "FT10", "T7", "T8", "TP9", "TP10"],
    "Parietal": ["CP1", "CP2", "CP5", "CP6", "P3", "P4", "P7", "P8", "Pz"],
    "Occipital": ["O1", "O2", "Oz"],
}
REGIAO_DE = {e: r for r, es in REGIOES.items() for e in es}


def hemisferio(eletrodo: str) -> str:
    """Esquerdo (número ímpar), direito (par) ou linha média (z)."""
    if eletrodo.endswith("z"):
        return "Linha média"
    return "Esquerdo" if int("".join(ch for ch in eletrodo if ch.isdigit())) % 2 else "Direito"


def pasta(*partes) -> Path:
    p = RESULTS.joinpath(*partes)
    p.mkdir(parents=True, exist_ok=True)
    return p
