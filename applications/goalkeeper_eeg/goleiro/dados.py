"""Carga dos dados processados e construção dos alvos e covariáveis de contexto."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import DATA_DIR, DIRECOES


@dataclass
class Voluntario:
    vol: str
    X: pd.DataFrame          # estados binários do EEG (1500 x 32), colunas = eletrodos
    gk_ch: np.ndarray        # escolha do goleiro (0 = esquerda, 1 = meio, 2 = direita)
    taker_ch: np.ndarray     # chute do batedor
    rt: np.ndarray           # tempo de resposta (s)
    montagem: pd.DataFrame   # coordenadas dos eletrodos

    def alvo(self, nome: str) -> np.ndarray:
        """Alvo binário direcional (``bin_*``) ou a escolha ternária (``gk_ch``)."""
        if nome == "gk_ch":
            return self.gk_ch
        return (self.gk_ch == DIRECOES[nome]).astype(int)

    def contexto(self, lags=(1, 2)) -> pd.DataFrame:
        """Chutes anteriores do batedor (o contexto que gera o próximo chute)."""
        out = {}
        for lag in lags:
            s = pd.Series(self.taker_ch).shift(lag).fillna(1).astype(int)
            out[f"chute_t-{lag}"] = s.to_numpy()
        return pd.DataFrame(out)

    @property
    def taxa_acerto(self) -> float:
        return float(np.mean(self.gk_ch == self.taker_ch))


def _limpa(nome: str) -> str:
    return nome.replace(" average", "").strip()


@lru_cache(maxsize=None)
def carregar(vol: str, realinhar: bool = False) -> Voluntario:
    """Lê ``volXXgraph_input.csv``, ``volXXbehavior.csv`` e ``volXXmount.csv``.

    ``realinhar=True`` desloca o comportamento em um ensaio (correção usada só na
    análise de sensibilidade do vol09).
    """
    eeg = pd.read_csv(DATA_DIR / f"{vol}graph_input.csv").astype(int)
    eeg.columns = [_limpa(c) for c in eeg.columns]
    beh = pd.read_csv(DATA_DIR / f"{vol}behavior.csv")
    mont = pd.read_csv(DATA_DIR / f"{vol}mount.csv")
    mont["chan_name"] = mont["chan_name"].map(_limpa)
    gk, tk, rt = beh["gk_ch"].to_numpy(), beh["taker_ch"].to_numpy(), beh["rt"].to_numpy()
    if realinhar:  # escolha registrada um ensaio depois do chute correspondente
        gk, rt = np.r_[gk[1:], gk[-1]], np.r_[rt[1:], rt[-1]]
    n = min(len(eeg), len(beh))
    return Voluntario(vol, eeg.iloc[:n].reset_index(drop=True), gk[:n], tk[:n], rt[:n],
                      mont.set_index("chan_name"))


def eletrodos() -> list:
    return list(carregar("vol04").X.columns)
