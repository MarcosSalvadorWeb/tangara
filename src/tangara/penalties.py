"""Penalty functions for penalised (pseudo-)likelihood structure selection.

A penalty is a function ``f(n_params, n_samples, n_classes)``; the selection
criterion is ``LL(W) - c0 * f(...)`` with ``n_params = |configs(W)| (K - 1)``.

* ``"log"`` (default, the IC/Frondana criterion): ``n_params * log(n)``.
  For binary data this is ``2**k * log(n)``.
* ``"bic"``: ``n_params * log(n) / 2`` (``c0 = 1`` gives the BIC).
* ``"aic"``: ``n_params``.
* ``"mrfse"``: ``|configs(W)| * log(n) / log(K)`` — the penalty of the R
  package *mrfse* (Carvalho, 2023), ``c * A^|W| * log_A(n)`` with alphabet
  size ``A = K``.
"""

from __future__ import annotations

import inspect
from typing import Callable, Union

import numpy as np

PenaltyLike = Union[str, Callable]


def log_penalty(n_params: int, n_samples: int, n_classes: int = 2) -> float:
    return float(n_params * np.log(max(n_samples, 2)))


def bic_penalty(n_params: int, n_samples: int, n_classes: int = 2) -> float:
    return 0.5 * log_penalty(n_params, n_samples)


def aic_penalty(n_params: int, n_samples: int, n_classes: int = 2) -> float:
    return float(n_params)


def mrfse_penalty(n_params: int, n_samples: int, n_classes: int = 2) -> float:
    n_configs = n_params / max(n_classes - 1, 1)
    return float(n_configs * np.log(max(n_samples, 2)) / np.log(max(n_classes, 2)))


_PENALTIES = {"log": log_penalty, "bic": bic_penalty, "aic": aic_penalty, "mrfse": mrfse_penalty}


def get_penalty(penalty: PenaltyLike) -> Callable[[int, int, int], float]:
    """Resolve a name or callable; user callables may take 2 or 3 arguments."""
    if callable(penalty):
        try:
            n_args = len(inspect.signature(penalty).parameters)
        except (TypeError, ValueError):
            n_args = 3
        if n_args >= 3:
            return penalty
        return lambda p, n, k=2: penalty(p, n)
    try:
        return _PENALTIES[penalty]
    except KeyError as exc:
        raise ValueError(f"Unknown penalty {penalty!r}. Use one of {sorted(_PENALTIES)} or a callable.") from exc


def penalty_value(c0: float, n_params: int, n_samples: int, penalty: PenaltyLike = "log", n_classes: int = 2) -> float:
    """``c0 * penalty(n_params, n_samples, n_classes)``."""
    return float(c0) * get_penalty(penalty)(int(n_params), int(n_samples), int(n_classes))
