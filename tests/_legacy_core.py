"""Verbatim excerpt of the original IC ``Core.py`` (ModeloMRF, SeletorModelos).

Kept only to check that ``tangara`` reproduces the original numbers.
Source: MarcosSalvadorWeb/-MarcosSalvador--FAPESP-IC, src/core/Core.py.
"""
# flake8: noqa
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit

EPS = 1e-12
GAP_VALIDACAO_CRUZADA = 40


@dataclass
class Configuracao:
    N_SPLITS_CV: int = 6
    MAX_TREINO_CV: int = 450
    N_JOBS_COMBINACOES: int = 1


class GerenciadorCache:
    def __init__(self, config):
        pass

    def obter_ou_criar_combinacoes(self, eletrodos, k):
        return list(combinations(eletrodos, k))


class SeletorEletrodos:
    @staticmethod
    def _correlacao_absoluta_coluna(x, y):
        if np.std(x) < EPS or np.std(y) < EPS:
            return 0.0
        corr = np.corrcoef(x, y)[0, 1]
        return 0.0 if np.isnan(corr) else float(abs(corr))

    def selecionar_candidatos(self, treino, n_eeg, alvo_idx):
        x = treino[:, :n_eeg]
        y = treino[:, alvo_idx].astype(int)
        corr_abs = np.array([self._correlacao_absoluta_coluna(x[:, j], y) for j in range(n_eeg)])
        return np.argsort(-corr_abs, kind="mergesort").tolist()


class ModeloMRF:
    """Implementa o MRF empirico binario com suavizacao de Laplace."""

    @staticmethod
    def _configuracoes(dados: np.ndarray, vizinhos: List[int]) -> np.ndarray:
        """Codifica a configuracao binaria dos vizinhos em um inteiro por linha."""
        if not vizinhos:
            return np.zeros(len(dados), dtype=int)
        pesos = 2 ** np.arange(len(vizinhos))
        return (dados[:, vizinhos] @ pesos).astype(int)

    @staticmethod
    def _contagens_binarias_por_configuracao(
        dados: np.ndarray,
        alvo_idx: int,
        vizinhos: List[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Conta eventos de classe 0 e 1 para cada configuracao dos vizinhos."""
        configuracoes = ModeloMRF._configuracoes(dados, vizinhos).astype(np.int64, copy=False)
        y = dados[:, alvo_idx].astype(np.int8, copy=False)
        n_configs = int(2 ** len(vizinhos)) if vizinhos else 1
        n1 = np.bincount(configuracoes[y == 1], minlength=n_configs).astype(float)
        n0 = np.bincount(configuracoes[y == 0], minlength=n_configs).astype(float)
        return n0, n1

    @staticmethod
    def log_verossimilhanca(dados: np.ndarray, alvo_idx: int, vizinhos: List[int]) -> float:
        """Calcula a log-verossimilhanca do MRF para um conjunto de dados."""
        n0, n1 = ModeloMRF._contagens_binarias_por_configuracao(dados, alvo_idx, vizinhos)
        n = n0 + n1
        p1 = (n1 + 1.0) / (n + 2.0)
        return float(np.sum(n1 * np.log(p1 + EPS) + n0 * np.log(1.0 - p1 + EPS)))

    @staticmethod
    def prever_probabilidades(
        treino: np.ndarray,
        teste: np.ndarray,
        alvo_idx: int,
        vizinhos: List[int],
        alpha: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prediz probabilidades e classes no teste usando um MRF ajustado no treino."""
        y_treino = treino[:, alvo_idx]
        cfg_treino = ModeloMRF._configuracoes(treino, vizinhos)
        cfg_teste = ModeloMRF._configuracoes(teste, vizinhos)

        mapa_probabilidades: Dict[int, float] = {}
        for valor_config in np.unique(cfg_treino):
            mask = cfg_treino == valor_config
            mapa_probabilidades[int(valor_config)] = (
                np.sum(y_treino[mask] == 1) + alpha
            ) / (np.sum(mask) + 2 * alpha)

        p_base = (np.sum(y_treino == 1) + alpha) / (len(y_treino) + 2 * alpha)
        probs_treino = np.array([mapa_probabilidades.get(int(c), p_base) for c in cfg_treino], dtype=float)
        probs_teste = np.array([mapa_probabilidades.get(int(c), p_base) for c in cfg_teste], dtype=float)

        precision, recall, thresholds = precision_recall_curve(y_treino, probs_treino)
        if len(thresholds) > 0:
            escores_f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], EPS)
            melhor_idx = int(np.argmax(escores_f1))
            threshold = float(thresholds[melhor_idx])
        else:
            threshold = 0.5

        preds_teste = (probs_teste >= threshold).astype(int)
        return probs_teste, preds_teste


def _avaliar_log_verossimilhanca_condicional_combinacao(
    treino: np.ndarray,
    validacao: np.ndarray,
    alvo_idx: int,
    comb: Tuple[int, ...],
) -> Tuple[float, Tuple[int, ...]]:
    """Avalia uma combinacao de vizinhos em uma particao de validacao."""
    ll = SeletorModelos._log_verossimilhanca_condicional_estatica(treino, validacao, alvo_idx, list(comb))
    return ll, comb


class SeletorModelos:
    """Executa a selecao estrutural por validacao cruzada classica."""

    def __init__(self, config: Configuracao):
        """Inicializa o seletor com configuracao e cache compartilhados."""
        self.config = config
        self.cache = GerenciadorCache(config)

    @staticmethod
    def _penalizacao(c0: float, k: int, n_amostras: int) -> float:
        """Calcula a penalizacao estrutural usada na comparacao dos modelos."""
        return float(c0 * (2 ** k) * np.log(max(n_amostras, 2)))

    @staticmethod
    def _log_verossimilhanca_condicional_estatica(
        treino: np.ndarray,
        teste: np.ndarray,
        alvo_idx: int,
        vizinhos: List[int],
    ) -> float:
        """Calcula a log-verossimilhanca condicional no teste usando o treino."""
        if len(teste) == 0:
            return np.nan

        cfg_treino = ModeloMRF._configuracoes(treino, vizinhos).astype(np.int64, copy=False)
        cfg_teste = ModeloMRF._configuracoes(teste, vizinhos).astype(np.int64, copy=False)
        y_treino = treino[:, alvo_idx].astype(np.int8, copy=False)
        y_teste = teste[:, alvo_idx].astype(np.int8, copy=False)

        n_configs = int(2 ** len(vizinhos)) if vizinhos else 1
        n1_treino = np.bincount(cfg_treino[y_treino == 1], minlength=n_configs).astype(float)
        n0_treino = np.bincount(cfg_treino[y_treino == 0], minlength=n_configs).astype(float)
        p1 = (n1_treino + 1.0) / (n0_treino + n1_treino + 2.0)

        n1_teste = np.bincount(cfg_teste[y_teste == 1], minlength=n_configs).astype(float)
        n0_teste = np.bincount(cfg_teste[y_teste == 0], minlength=n_configs).astype(float)
        return float(np.sum(n1_teste * np.log(p1 + EPS) + n0_teste * np.log(1.0 - p1 + EPS)))

    def _log_verossimilhanca_condicional(
        self,
        treino: np.ndarray,
        teste: np.ndarray,
        alvo_idx: int,
        vizinhos: List[int],
    ) -> float:
        """Encapsula a avaliacao condicional para uso orientado a objeto."""
        return self._log_verossimilhanca_condicional_estatica(treino, teste, alvo_idx, vizinhos)

    def _obter_combinacoes(
        self,
        eletrodos: List[int],
        k: int,
        cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
    ) -> List[Tuple[int, ...]]:
        """Recupera as combinacoes de vizinhos de um tamanho especifico."""
        combinacoes = cache_combinacoes.get(k) if cache_combinacoes is not None else None
        if combinacoes is not None:
            return combinacoes
        combinacoes = self.cache.obter_ou_criar_combinacoes(eletrodos, k)
        if cache_combinacoes is not None:
            cache_combinacoes[k] = combinacoes
        return combinacoes

    def _avaliar_combinacoes_em_validacao(
        self,
        treino: np.ndarray,
        validacao: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        k: int,
        cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
    ) -> List[Tuple[float, Tuple[int, ...]]]:
        """Avalia todas as combinacoes de tamanho `k` em uma particao temporal."""
        combinacoes = self._obter_combinacoes(eletrodos, k, cache_combinacoes)
        if not combinacoes:
            return []
        if self.config.N_JOBS_COMBINACOES == 1 or len(combinacoes) <= 1:
            return [
                _avaliar_log_verossimilhanca_condicional_combinacao(treino, validacao, alvo_idx, comb)
                for comb in combinacoes
            ]
        return Parallel(n_jobs=self.config.N_JOBS_COMBINACOES, prefer="processes")(
            delayed(_avaliar_log_verossimilhanca_condicional_combinacao)(treino, validacao, alvo_idx, comb)
            for comb in combinacoes
        )

    def precomputar_log_verossimilhanca_cv(
        self,
        dados: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        k_min: int,
        k_max: int,
        c0_grid: List[float],
    ) -> List[Dict[str, object]]:
        """Precomputa escores e LLs por combinacao para todas as particoes de CV."""
        if not c0_grid:
            return []

        splitter = TimeSeriesSplit(
            n_splits=self.config.N_SPLITS_CV,
            max_train_size=self.config.MAX_TREINO_CV,
            gap=GAP_VALIDACAO_CRUZADA,
        )
        cache_combinacoes: Dict[int, List[Tuple[int, ...]]] = {}
        resultados: List[Dict[str, object]] = []

        for k in range(k_min, k_max + 1):
            if k > len(eletrodos):
                continue

            score_por_comb_c0: Dict[Tuple[Tuple[int, ...], float], List[float]] = {}
            ll_por_comb: Dict[Tuple[int, ...], List[float]] = {}

            for idx_treino, idx_validacao in splitter.split(dados):
                treino = dados[idx_treino]
                validacao = dados[idx_validacao]
                resultados_combs = self._avaliar_combinacoes_em_validacao(
                    treino=treino,
                    validacao=validacao,
                    alvo_idx=alvo_idx,
                    eletrodos=eletrodos,
                    k=k,
                    cache_combinacoes=cache_combinacoes,
                )
                for ll_val, comb in resultados_combs:
                    chave_comb = tuple(comb)
                    ll_por_comb.setdefault(chave_comb, []).append(float(ll_val))
                    for c0 in c0_grid:
                        score = ll_val - self._penalizacao(c0, k, len(treino))
                        chave = (chave_comb, float(c0))
                        score_por_comb_c0.setdefault(chave, []).append(float(score))

            for (comb, c0), scores in score_por_comb_c0.items():
                lls_folds = ll_por_comb.get(comb, [])
                resultados.append(
                    {
                        "comb": list(comb),
                        "k": int(k),
                        "c0": float(c0),
                        "score_mean": float(np.mean(scores)),
                        "score_std": float(np.std(scores)),
                        "ll_mean": float(np.mean(lls_folds)) if lls_folds else np.nan,
                        "ll_std": float(np.std(lls_folds)) if lls_folds else np.nan,
                        "scores_folds": [float(x) for x in scores],
                    }
                )

        return resultados

    def selecionar_modelo_validacao_cruzada(
        self,
        resultados_precomputados: List[Dict[str, object]],
    ) -> Tuple[Optional[Dict[str, object]], List[Dict[str, object]]]:
        """Escolhe o melhor modelo a partir da media do score na validacao cruzada."""
        if not resultados_precomputados:
            return None, []

        linhas_cv: List[Dict[str, object]] = []
        for row in resultados_precomputados:
            linhas_cv.append(
                {
                    "c0": float(row["c0"]),
                    "k": int(row["k"]),
                    "vizinhos": list(row["comb"]),
                    "Score_CV_Mean": float(row["score_mean"]),
                    "Score_CV_Std": float(row["score_std"]),
                    "LL_CV_MEAN": float(row.get("ll_mean", np.nan)),
                    "LL_CV_STD": float(row.get("ll_std", np.nan)),
                    "AIC_CV": np.nan,
                    "BIC_CV": np.nan,
                }
            )

        melhor = max(linhas_cv, key=lambda row: row["Score_CV_Mean"])
        return melhor, linhas_cv

    def selecionar_melhor_modelo_no_treino(
        self,
        treino: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        c0: float,
        k_min: int,
        k_max: int,
        cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
    ) -> Dict[str, object]:
        """Escolhe o melhor modelo usando o score calculado no treino completo."""
        melhor_modelo = None

        for k in range(k_min, k_max + 1):
            if k > len(eletrodos):
                continue

            combinacoes = self._obter_combinacoes(eletrodos, k, cache_combinacoes)
            if not combinacoes:
                continue

            penalizacao = self._penalizacao(c0, k, len(treino))
            for comb in combinacoes:
                vizinhos = list(comb)
                ll = ModeloMRF.log_verossimilhanca(treino, alvo_idx, vizinhos)
                score = ll - penalizacao
                if melhor_modelo is None or score > melhor_modelo["score_penalizado"]:
                    melhor_modelo = {
                        "vizinhos": vizinhos,
                        "k": int(k),
                        "ll_treino": float(ll),
                        "score_penalizado": float(score),
                        "penalizacao": float(penalizacao),
                    }

        if melhor_modelo is None:
            raise ValueError("Nenhum modelo valido encontrado.")
        return melhor_modelo

    def avaliar_c0_validacao_cruzada(
        self,
        dados: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        c0_grid: List[float],
        k_min: int,
        k_max: int,
    ) -> Tuple[float, List[Dict[str, float]]]:
        """Seleciona o melhor c0 a partir da media de LL nas particoes temporais."""
        splitter = TimeSeriesSplit(
            n_splits=self.config.N_SPLITS_CV,
            max_train_size=self.config.MAX_TREINO_CV,
            gap=GAP_VALIDACAO_CRUZADA,
        )
        resultados: List[Dict[str, float]] = []
        cache_combinacoes: Dict[int, List[Tuple[int, ...]]] = {}

        for c0 in c0_grid:
            scores_folds: List[float] = []
            lls_folds: List[float] = []
            aics_folds: List[float] = []
            bics_folds: List[float] = []

            for idx_treino, idx_validacao in splitter.split(dados):
                treino = dados[idx_treino]
                validacao = dados[idx_validacao]

                melhor_score = -np.inf
                melhor_ll = None
                melhor_k = None

                for k in range(k_min, k_max + 1):
                    if k > len(eletrodos):
                        continue
                    resultados_combs = self._avaliar_combinacoes_em_validacao(
                        treino=treino,
                        validacao=validacao,
                        alvo_idx=alvo_idx,
                        eletrodos=eletrodos,
                        k=k,
                        cache_combinacoes=cache_combinacoes,
                    )
                    if not resultados_combs:
                        continue

                    penalizacao = self._penalizacao(c0, k, len(treino))
                    for ll_val, _ in resultados_combs:
                        score = ll_val - penalizacao
                        if score > melhor_score:
                            melhor_score = float(score)
                            melhor_ll = float(ll_val)
                            melhor_k = int(k)

                if melhor_ll is not None and melhor_k is not None:
                    scores_folds.append(melhor_score)
                    lls_folds.append(melhor_ll)
                    n_params = 2 ** melhor_k
                    aics_folds.append(-2.0 * melhor_ll + 2.0 * n_params)
                    bics_folds.append(-2.0 * melhor_ll + n_params * np.log(len(validacao)))

            if scores_folds:
                resultados.append(
                    {
                        "c0": float(c0),
                        "SCORE_CV_MEAN": float(np.mean(scores_folds)),
                        "SCORE_CV_STD": float(np.std(scores_folds)),
                        "LL_CV_MEAN": float(np.mean(lls_folds)),
                        "LL_CV_STD": float(np.std(lls_folds)),
                        "AIC_CV_MEAN": float(np.mean(aics_folds)),
                        "BIC_CV_MEAN": float(np.mean(bics_folds)),
                    }
                )

        if not resultados:
            return float("nan"), []

        melhor = max(resultados, key=lambda row: row["LL_CV_MEAN"])
        return float(melhor["c0"]), resultados

    def encontrar_melhor_c0_na_grade(
        self,
        treino: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        c0_grid: List[float],
        k_min: int,
        k_max: int,
    ) -> Tuple[float, List[Dict[str, float]]]:
        """Encaminha a busca do melhor c0 para a rotina de validacao cruzada."""
        return self.avaliar_c0_validacao_cruzada(
            dados=treino,
            alvo_idx=alvo_idx,
            eletrodos=eletrodos,
            c0_grid=c0_grid,
            k_min=k_min,
            k_max=k_max,
        )

    def escolher_melhor_modelo(
        self,
        treino: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        c0: float,
        k_min: int,
        k_max: int,
        cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
    ) -> Dict[str, object]:
        """Encaminha a selecao final da estrutura para o treino completo."""
        return self.selecionar_melhor_modelo_no_treino(
            treino=treino,
            alvo_idx=alvo_idx,
            eletrodos=eletrodos,
            c0=c0,
            k_min=k_min,
            k_max=k_max,
            cache_combinacoes=cache_combinacoes,
        )


