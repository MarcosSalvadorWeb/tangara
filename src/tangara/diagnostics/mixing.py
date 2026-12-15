"""Empirical diagnostics for the psi-mixing condition of Leonardi & Severino (2023).

The consistency theorem of the global graph estimator assumes (their eq. 3)

    | P(X^(n:n+k-1) = x | X^(1:m) = y) - P(X^(n:n+k-1) = x) |  <=  psi(l) P(X^(n:n+k-1) = x),   n >= m + l,

with ``psi(l) = O(l^-(1+eps))``. Mixing cannot be *proved* from data, but two
complementary checks are available:

1. :func:`psi_coefficients` — a plug-in estimate of ``psi`` restricted to
   events on windows of length ``k`` of a (sub)vector,

       psi_hat(l) = max_{a, b}  | P_hat(Y_{t+l} = b | Y_t = a) / P_hat(Y_{t+l} = b) - 1 |,

   over cells with at least ``min_count`` observations, compared with a noise
   floor obtained from randomly permuted series (for which the true psi is 0).
   Because the sub-process of a psi-mixing process is psi-mixing with the same
   rate (Leonardi & Severino, Lemmas 5–6), ``psi_hat`` of a projection
   estimates a *lower bound* of the psi of the full process: a slowly decaying
   ``psi_hat`` is evidence against the condition; fast decay is consistent
   with it. :func:`fit_mixing_rate` fits an exponential and a power-law decay.

2. :func:`markov_mixing` — if the vector process is (approximately) a
   first-order Markov chain on the joint state space, psi-mixing holds with an
   exponential rate whenever the chain is irreducible and aperiodic: for a
   stationary chain with transition matrix ``P`` and invariant ``pi``, the
   Markov property gives

       psi(l) <= max_{a, b} | P^l(a, b) / pi(b) - 1 |  <=  C rho^l / pi_min,

   with ``rho`` the second-largest eigenvalue modulus. The function estimates
   ``P`` on the observed states, checks irreducibility (strongly connected
   transition graph) and aperiodicity (period 1), and reports ``rho``, the
   relaxation time ``1 / (1 - rho)`` and the model-based ``psi_hat(l)``.
"""

from __future__ import annotations

from math import gcd
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .._parallel import default_rng as _default_rng


def _codes(X, columns=None) -> np.ndarray:
    df = pd.DataFrame(X)
    if columns is not None:
        df = df[list(columns)]
    arr = df.to_numpy()
    if arr.ndim == 1 or arr.shape[1] == 1:
        return pd.Categorical(arr.ravel()).codes.astype(np.int64)
    _, inv = np.unique(arr, axis=0, return_inverse=True)
    return inv.ravel().astype(np.int64)


def _window_codes(codes: np.ndarray, k: int) -> np.ndarray:
    if k == 1:
        return codes
    n = len(codes) - k + 1
    W = np.column_stack([codes[i:i + n] for i in range(k)])
    _, inv = np.unique(W, axis=0, return_inverse=True)
    return inv.ravel()


def _psi_at(w: np.ndarray, lag: int, k: int, min_count: int) -> float:
    a = w[: len(w) - lag - k + 1]
    b = w[lag + k - 1:]
    if len(a) < min_count:
        return np.nan
    na, nb = a.max() + 1, b.max() + 1
    joint = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float)
    ra = joint.sum(1)
    pb = joint.sum(0) / joint.sum()
    ok_a = ra >= min_count
    ok_b = pb * len(a) >= min_count
    if not ok_a.any() or not ok_b.any():
        return np.nan
    cond = joint[ok_a][:, ok_b] / ra[ok_a][:, None]
    return float(np.max(np.abs(cond / pb[ok_b][None, :] - 1.0)))


def psi_coefficients(X, max_lag: int = 30, columns: Optional[Sequence] = None, k: int = 1, min_count: int = 30,
                     n_null: int = 50, null_quantile: float = 0.95, random_state=None) -> pd.DataFrame:
    """Plug-in psi-mixing coefficients of a (sub)vector process, with a noise floor.

    Parameters
    ----------
    X : array/DataFrame (n, d) of discrete states (or a single series)
    columns : subset of columns forming the process ``Y_t = X_t[columns]``
        (default: all columns, coded as joint configurations)
    k : window length of the past and future events (``k = m`` in eq. 3)
    min_count : minimum count for a conditioning or target cell
    n_null : number of permuted series used for the noise floor

    Returns
    -------
    DataFrame with ``lag``, ``psi_hat``, ``null_q`` (``null_quantile`` of psi_hat
    under random permutation) and ``significant`` (``psi_hat > null_q``).
    """
    rng = _default_rng(random_state)
    codes = _codes(X, columns)
    w = _window_codes(codes, k)
    lags = np.arange(1, max_lag + 1)
    psi = np.array([_psi_at(w, int(lag), k, min_count) for lag in lags])
    null = np.empty((n_null, len(lags)))
    for r in range(n_null):
        wp = _window_codes(rng.permutation(codes), k)
        null[r] = [_psi_at(wp, int(lag), k, min_count) for lag in lags]
    q = np.nanquantile(null, null_quantile, axis=0)
    return pd.DataFrame({"lag": lags, "psi_hat": psi, "null_q": q, "significant": psi > q})


def fit_mixing_rate(psi_table: pd.DataFrame) -> Dict[str, float]:
    """Fit ``psi(l) = C rho^l`` and ``psi(l) = C l^-beta`` on the significant lags.

    Returns ``rho``, ``r2_exponential``, ``beta``, ``r2_power``,
    ``last_significant_lag`` (``l*``), ``condition`` and ``no_evidence_against``.

    ``condition`` is a qualitative description of the marginal psi_hat(l):
    ``"no dependence detected"`` (within the noise floor from lag 1),
    ``"fast decay"`` (above the floor for only 1-2 lags), ``"geometric decay"``
    or ``"power decay"`` (good fit, R^2 >= 0.8, with rho < 1 / beta > 1),
    ``"slow or irregular decay"`` or ``"no decay within max_lag"``.
    ``no_evidence_against`` is True for the first four. This is *not* a
    verification of the mixing condition of Leonardi & Severino (2023): that
    condition concerns the joint process, and the theorem also assumes
    stationarity and positivity. It only flags variables whose own dependence
    decays too slowly to be compatible with it.
    """
    t = psi_table.dropna()
    # use the initial run of lags where psi_hat is clearly above the noise floor (> 2 x null quantile);
    # closer to the floor the estimate flattens and biases the decay rate upwards
    flags = (t["significant"] & (t["psi_hat"] > 2 * t["null_q"])).to_numpy()
    run = int(np.argmin(flags)) if not flags.all() else len(flags)
    sig = t.iloc[:run]
    out = {"rho": np.nan, "r2_exponential": np.nan, "beta": np.nan, "r2_power": np.nan,
           "last_significant_lag": int(sig["lag"].max()) if len(sig) else 0,
           "decayed_within_max_lag": bool(run < len(t))}
    if len(sig) < 3:
        if run == len(t):
            out["condition"] = "no decay within max_lag"
        else:
            out["condition"] = "no dependence detected" if len(sig) == 0 else "fast decay"
        out["no_evidence_against"] = out["condition"] != "no decay within max_lag"
        return out
    lag = sig["lag"].to_numpy(float)
    lp = np.log(sig["psi_hat"].to_numpy(float))

    def lin(x, y):
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        r2 = 1 - res @ res / max(((y - y.mean()) ** 2).sum(), 1e-300)
        return coef, r2

    ce, r2e = lin(lag, lp)
    cp, r2p = lin(np.log(lag), lp)
    out.update({"rho": float(np.exp(ce[1])), "C": float(np.exp(ce[0])), "r2_exponential": float(r2e),
                "beta": float(-cp[1]), "r2_power": float(r2p), "fit_lags": int(run)})
    out["decayed_within_max_lag"] = bool(run < len(t))
    fit_ok = max(r2e, r2p) >= 0.8
    if fit_ok and out["rho"] < 1 and r2e >= r2p:
        out["condition"] = "geometric decay"
    elif fit_ok and out["beta"] > 1:
        out["condition"] = "power decay"
    else:
        out["condition"] = "slow or irregular decay" if run < len(t) else "no decay within max_lag"
    out["no_evidence_against"] = out["condition"] in ("geometric decay", "power decay")
    return out


def _period(adj: np.ndarray) -> int:
    n = adj.shape[0]
    level = np.full(n, -1)
    level[0] = 0
    queue = [0]
    g = 0
    while queue:
        u = queue.pop(0)
        for v in np.flatnonzero(adj[u]):
            if level[v] < 0:
                level[v] = level[u] + 1
                queue.append(v)
            else:
                g = gcd(g, int(level[u] + 1 - level[v]))
    return abs(g) if g else 0


def markov_mixing(X, columns: Optional[Sequence] = None, max_lag: int = 30, min_visits: int = 5,
                  max_states: int = 400, max_rare_share: float = 0.2) -> Dict[str, object]:
    """Mixing of the joint process seen as a first-order finite Markov chain.

    States visited fewer than ``min_visits`` times are lumped into one state.
    If more than ``max_rare_share`` of the observations fall in such rare
    states (too many variables for the sample size) the chain is declared not
    estimable (``ValueError``) instead of returning a meaningless lumped chain.
    ``reliable`` is False when there are fewer than 20 transitions per state
    (the spectral estimate is then rough).

    Returns a dict with ``n_states``, ``irreducible``, ``period``,
    ``aperiodic``, ``rho`` (second largest
    eigenvalue modulus of the estimated transition matrix), ``relaxation_time``
    and ``psi_markov`` (DataFrame of ``max_{a,b} |P^l(a,b)/pi(b) - 1|``).
    """
    from scipy.sparse.csgraph import connected_components

    codes = _codes(X, columns)
    vals, counts = np.unique(codes, return_counts=True)
    frequent = vals[counts >= min_visits]
    n_rare = int(np.sum(counts < min_visits))
    if len(frequent) + (n_rare > 0) > max_states:
        raise ValueError(f"{len(frequent)} frequent joint states exceed max_states={max_states}; "
                         "use fewer columns or the per-variable psi diagnostics.")
    share_rare = float(counts[counts < min_visits].sum() / len(codes))
    if len(frequent) < 2 or share_rare > max_rare_share:
        raise ValueError(f"the joint chain is not estimable: {len(vals)} distinct joint states in {len(codes)} "
                         f"observations, {share_rare:.0%} of them in states seen fewer than {min_visits} times. "
                         "Use the per-variable diagnostics or fewer columns.")
    # states visited fewer than min_visits times are lumped into a single "rare" state
    lut = {v: i for i, v in enumerate(frequent)}
    rare_id = len(frequent)
    z = np.array([lut.get(c, rare_id) for c in codes])
    m = rare_id + (1 if n_rare else 0)
    T = np.bincount(z[:-1] * m + z[1:], minlength=m * m).reshape(m, m).astype(float)
    good = T.sum(1) > 0
    T, m = T[np.ix_(good, good)], int(good.sum())
    P = T / T.sum(1, keepdims=True)
    n_comp, _ = connected_components(P > 0, directed=True, connection="strong")
    irreducible = n_comp == 1
    period = _period(P > 0) if irreducible else 0
    ev, evec = np.linalg.eig(P.T)
    order = np.argsort(-np.abs(ev))
    pi = np.real(evec[:, order[0]])
    pi = pi / pi.sum()
    rho = float(np.abs(ev[order[1]])) if m > 1 else 0.0
    # for a Markov chain, the ratio in eq. (3) equals P^{l'}(a, b) / pi(b) with l' = n - m >= l,
    # hence psi(l) = sup_{l' >= l} max_{a,b} |P^{l'}(a,b)/pi(b) - 1| (running max from the tail)
    vals_psi = []
    Pl = np.eye(m)
    for _ in range(1, max_lag + 1):
        Pl = Pl @ P
        vals_psi.append(float(np.max(np.abs(Pl / np.maximum(pi, 1e-300)[None, :] - 1))))
    vals_psi = np.maximum.accumulate(np.asarray(vals_psi)[::-1])[::-1]
    rows_psi = [{"lag": lag, "psi_markov": v} for lag, v in zip(range(1, max_lag + 1), vals_psi)]
    return {"n_states": m, "n_rare_lumped": n_rare, "reliable": bool(len(codes) / max(m, 1) >= 20),
            "n_states_raw": int(len(vals)), "irreducible": bool(irreducible), "period": int(period),
            "aperiodic": bool(period == 1), "rho": rho,
            "relaxation_time": float(1 / (1 - rho)) if rho < 1 else np.inf,
            "pi_min": float(pi.min()), "share_rare": share_rare, "psi_markov": pd.DataFrame(rows_psi)}


def mixing_report(X, columns: Optional[Sequence] = None, max_lag: int = 30, random_state=None) -> Dict[str, object]:
    """Both diagnostics plus per-variable psi decay, in one call."""
    df = pd.DataFrame(X)
    per_var = []
    for c in df.columns:
        t = psi_coefficients(df[[c]], max_lag=max_lag, n_null=30, random_state=random_state)
        f = fit_mixing_rate(t)
        per_var.append({"variable": str(c), **{k: v for k, v in f.items()}})
    joint = None
    try:
        joint = markov_mixing(df if columns is None else df[list(columns)], max_lag=max_lag)
    except ValueError as exc:
        joint = {"error": str(exc)}
    return {"per_variable": pd.DataFrame(per_var), "markov": joint}
