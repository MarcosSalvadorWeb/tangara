"""Synthetic data with a known neighbourhood, for testing and teaching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ._parallel import default_rng as _default_rng
from ._parallel import resolve_random_state as _resolve_rs


@dataclass
class SimulatedMRF:
    """Container returned by :func:`simulate_binary_mrf`."""

    X: pd.DataFrame
    y: np.ndarray
    neighbors: list
    conditional_table: np.ndarray


def simulate_binary_mrf(
    n_samples: int = 1000,
    n_features: int = 10,
    neighbors: Sequence[int] = (0, 1),
    persistence: float = 0.0,
    table: Optional[Sequence[float]] = None,
    strength: float = 1.0,
    random_state: Optional[int] = None,
) -> SimulatedMRF:
    """Binary features and a binary target whose Markov neighbourhood is known.

    * each feature is a two-state Markov chain that keeps its previous value
      with probability ``0.5 + persistence / 2`` (``persistence=0`` gives
      i.i.d. fair coins), which mimics serial dependence in EEG states;
    * ``y_t ~ Bernoulli(table[config(x_{W,t})])`` independently of every other
      variable given ``x_W``.

    Parameters
    ----------
    table : sequence of 2**k probabilities, optional
        ``P(y = 1 | configuration)``; configurations are encoded with
        ``sum_i x_{W_i} 2**i``. When omitted, a logistic table
        ``logit P = sum_i beta_i (2 x_{W_i} - 1)`` with ``|beta_i| ~ strength``.
    """
    rng = _default_rng(random_state)
    neighbors = [int(j) for j in neighbors]
    k = len(neighbors)
    stay = 0.5 + persistence / 2.0
    X = np.empty((n_samples, n_features), dtype=np.int64)
    X[0] = rng.integers(0, 2, n_features)
    flips = rng.random((n_samples, n_features)) > stay
    for t in range(1, n_samples):
        X[t] = np.where(flips[t], 1 - X[t - 1], X[t - 1])
    if table is None:
        # logistic table: every neighbour has an effect of size ~strength on the logit
        beta = rng.choice([-1.0, 1.0], k) * strength * rng.uniform(0.8, 1.2, k)
        bits = (np.arange(2**k)[:, None] >> np.arange(k)) & 1
        table = 1.0 / (1.0 + np.exp(-((2 * bits - 1) @ beta)))
    table = np.asarray(table, dtype=float)
    if table.shape != (2**k,):
        raise ValueError(f"table must have {2**k} entries.")
    cfg = X[:, neighbors] @ (2 ** np.arange(k)) if k else np.zeros(n_samples, dtype=int)
    y = (rng.random(n_samples) < table[cfg]).astype(np.int64)
    cols = [f"x{j}" for j in range(n_features)]
    return SimulatedMRF(pd.DataFrame(X, columns=cols), y, [cols[j] for j in neighbors], table)


# ---------------------------------------------------------------------------
# DAG-based sampler for finite alphabets (port of mrfse.create.sampler)
# ---------------------------------------------------------------------------
@dataclass
class DAGMRFSample:
    """Container returned by :func:`simulate_dag_mrf`.

    ``moral`` is the moral graph of ``dag`` (the Markov graph of the field);
    ``neighborhoods[name]`` lists the true Markov neighbourhood of each node.
    """

    X: pd.DataFrame
    dag: np.ndarray
    moral: np.ndarray
    neighborhoods: dict
    conditional_tables: list


def random_dag(n_nodes: int, prob: float = 0.2, random_state=None) -> np.ndarray:
    """Random DAG (Erdős–Rényi on the lower triangle).

    ``dag[i, j] = 1`` means ``i -> j`` (``i`` is a parent of ``j``); only
    ``i > j`` edges are drawn, which guarantees acyclicity.
    """
    rng = _default_rng(random_state)
    adj = (rng.random((n_nodes, n_nodes)) < prob).astype(int)
    return np.tril(adj, k=-1)


def moral_graph(dag: np.ndarray) -> np.ndarray:
    """Moralise a DAG: marry parents of a common child and drop directions."""
    dag = np.asarray(dag, dtype=int)
    moral = dag.copy()
    for child in range(dag.shape[1]):
        parents = np.flatnonzero(dag[:, child])
        for a in parents:
            for b in parents:
                if a != b:
                    moral[a, b] = 1
    moral = ((moral + moral.T) > 0).astype(int)
    np.fill_diagonal(moral, 0)
    return moral


def topological_order(dag: np.ndarray) -> list:
    dag = np.asarray(dag, dtype=int)
    indeg = dag.sum(axis=0).copy()
    order, ready = [], [j for j in range(dag.shape[0]) if indeg[j] == 0]
    while ready:
        v = ready.pop(0)
        order.append(v)
        for c in np.flatnonzero(dag[v]):
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(int(c))
    if len(order) != dag.shape[0]:
        raise ValueError("The graph has a cycle.")
    return order


def simulate_dag_mrf(dag: np.ndarray, n_samples: int = 1000, alphabet_size: int = 3,
                     min_prob: Optional[float] = None, random_state=None) -> DAGMRFSample:
    """Sample a Markov random field through a Bayesian network (Carvalho, 2023, sec. 4.3).

    Each conditional distribution ``P(x_v | x_pa(v) = config)`` is a draw from
    ``Dirichlet(1, ..., 1)``, redrawn until every entry is at least
    ``min_prob`` (default ``1 / (3 A)``, as in mrfse); nodes are sampled in
    topological order. The moral graph of the DAG is the field's Markov graph.
    """
    rng = _default_rng(random_state)
    dag = np.asarray(dag, dtype=int)
    p = dag.shape[0]
    A = int(alphabet_size)
    min_prob = 1.0 / (3 * A) if min_prob is None else float(min_prob)
    tables = []
    for v in range(p):
        k = int(dag[:, v].sum())
        t = np.empty((A**k, A))
        for r in range(A**k):
            row = rng.dirichlet(np.ones(A))
            while row.min() < min_prob:
                row = rng.dirichlet(np.ones(A))
            t[r] = row
        tables.append(t)
    X = np.zeros((n_samples, p), dtype=np.int64)
    for v in topological_order(dag):
        parents = np.flatnonzero(dag[:, v])
        cfg = X[:, parents] @ (A ** np.arange(len(parents))) if len(parents) else np.zeros(n_samples, int)
        cum = np.cumsum(tables[v][cfg], axis=1)
        u = rng.random((n_samples, 1))
        X[:, v] = np.minimum((u > cum).sum(axis=1), A - 1)
    moral = moral_graph(dag)
    cols = [f"x{j}" for j in range(p)]
    nbh = {cols[v]: [cols[j] for j in np.flatnonzero(moral[v])] for v in range(p)}
    return DAGMRFSample(pd.DataFrame(X, columns=cols), dag, moral, nbh, tables)


# ---------------------------------------------------------------------------
# Glauber dynamics: time series whose stationary law is a Potts MRF on a known graph
# ---------------------------------------------------------------------------
@dataclass
class GraphTimeSeries:
    """Container returned by :func:`simulate_glauber` and the example generators.

    ``X`` is the observed multivariate series (rows = time), ``adjacency`` the
    true Markov graph (DataFrame), ``description`` a short text and ``meta``
    the generating parameters.
    """

    X: pd.DataFrame
    adjacency: pd.DataFrame
    description: str
    meta: dict

    @property
    def covariates(self):
        """Covariates of the example (e.g. the phase of play), for ``adjust_for``; ``None`` if none."""
        return self.meta.get("covariates") if isinstance(self.meta, dict) else None

    @property
    def edges(self):
        a = self.adjacency.to_numpy()
        n = list(self.adjacency.index)
        return [(n[i], n[j]) for i in range(len(n)) for j in range(i + 1, len(n)) if a[i, j]]


def simulate_glauber(adjacency, n_samples: int = 2000, alphabet_size: int = 2, coupling=0.8, field=None,
                     update_fraction: float = 0.3, burn_in: int = 500, names=None,
                     random_state=None) -> GraphTimeSeries:
    """Multivariate series from the Glauber dynamics of a Potts model on a graph.

    Model (Potts / Ising for ``A = 2``):

        pi(x) ∝ exp( sum_{(u,v) in E} J_uv 1{x_u = x_v} + sum_v h_v(x_v) )

    so the conditional law of a node is
    ``P(x_v = a | rest) ∝ exp( sum_{u ~ v} J_uv 1{x_u = a} + h_v(a) )``, which
    depends exactly on the graph neighbours (J != 0): the Markov graph of ``pi``
    is the given graph.

    Dynamics: at every time step, ``m = ceil(update_fraction * d)`` nodes are
    drawn at random and updated *sequentially* from their conditional law
    (random-scan Gibbs sampler). Each update leaves ``pi`` invariant, so after
    burn-in the recorded series ``X^(1), ..., X^(n)`` is a stationary,
    irreducible and aperiodic Markov chain with invariant law ``pi`` — hence
    psi-mixing at an exponential rate (see :mod:`tangara.diagnostics.mixing`).
    Small ``update_fraction`` gives slow mixing / strong persistence (EEG-like);
    ``update_fraction >= 1`` gives fast mixing (close to independent draws).

    Parameters
    ----------
    adjacency : (d, d) symmetric 0/1 array or DataFrame
    coupling : float or (d, d) array of J_uv (positive = agreement)
    field : None or (d, A) array of h_v(a)
    """
    rng = _default_rng(random_state)
    if isinstance(adjacency, pd.DataFrame):
        names = list(adjacency.index) if names is None else names
        adjacency = adjacency.to_numpy()
    adj = (np.asarray(adjacency) > 0).astype(int)
    d = adj.shape[0]
    names = names or [f"x{j}" for j in range(d)]
    A = int(alphabet_size)
    J = np.asarray(coupling, dtype=float) * adj if np.ndim(coupling) == 0 else np.asarray(coupling, float) * adj
    h = np.zeros((d, A)) if field is None else np.asarray(field, dtype=float)
    nbrs = [np.flatnonzero(adj[v]) for v in range(d)]
    x = rng.integers(0, A, d)
    m = max(1, int(np.ceil(update_fraction * d)))
    out = np.empty((n_samples, d), dtype=np.int64)
    for t in range(burn_in + n_samples):
        for v in rng.integers(0, d, m):
            e = h[v].copy()
            for u in nbrs[v]:
                e[x[u]] += J[v, u]
            pr = np.exp(e - e.max())
            pr /= pr.sum()
            x[v] = int(np.searchsorted(np.cumsum(pr), rng.random()))
        if t >= burn_in:
            out[t - burn_in] = x
    X = pd.DataFrame(np.minimum(out, A - 1), columns=names)
    return GraphTimeSeries(X, pd.DataFrame(adj, index=names, columns=names), "Glauber dynamics of a Potts model",
                           {"alphabet_size": A, "coupling": coupling, "update_fraction": update_fraction})


def _adj_from_edges(names, edges):
    idx = {n: i for i, n in enumerate(names)}
    a = np.zeros((len(names), len(names)), dtype=int)
    for u, v in edges:
        a[idx[u], idx[v]] = a[idx[v], idx[u]] = 1
    return pd.DataFrame(a, index=names, columns=names)


def social_network_opinions(n_samples: int = 3000, random_state=0) -> GraphTimeSeries:
    """Example 1 — opinion dynamics in a friendship network (binary).

    Twelve people in two friend groups joined by a bridge (Fabio–Gil). Each day
    a quarter of them reconsider whether they support an idea (1) or not (0),
    leaning towards the opinion of their friends (Ising model, J = 0.9).
    Moderate persistence: opinions change slowly.
    """
    names = ["Ana", "Bruno", "Carla", "Davi", "Elisa", "Fabio", "Gil", "Helena", "Igor", "Julia", "Kaio", "Lara"]
    edges = [("Ana", "Bruno"), ("Ana", "Carla"), ("Bruno", "Carla"), ("Carla", "Davi"), ("Davi", "Elisa"),
             ("Elisa", "Fabio"), ("Davi", "Fabio"), ("Fabio", "Gil"),
             ("Gil", "Helena"), ("Helena", "Igor"), ("Igor", "Julia"), ("Gil", "Julia"), ("Julia", "Kaio"),
             ("Kaio", "Lara"), ("Igor", "Lara")]
    adj = _adj_from_edges(names, edges)
    g = simulate_glauber(adj, n_samples, alphabet_size=2, coupling=0.9, update_fraction=0.25,
                         random_state=random_state)
    g.description = ("Opinion dynamics: 12 friends in two groups linked by Fabio-Gil; binary opinion; "
                     "Ising J = 0.9; 25% of people update per day.")
    return g


def stock_market_moves(n_samples: int = 3000, random_state=1) -> GraphTimeSeries:
    """Example 2 — daily moves of nine stocks in three sectors (ternary).

    Each stock is down (0), flat (1) or up (2). Stocks of the same sector tend
    to move together (Potts coupling 0.9 within sectors), with two cross-sector
    links (a bank financing an energy company, an energy–tech supplier link).
    Every stock is re-drawn each day (``update_fraction = 1``): weak serial
    dependence, as in daily returns.
    """
    names = ["BANK1", "BANK2", "BANK3", "OIL1", "OIL2", "OIL3", "TECH1", "TECH2", "TECH3"]
    edges = [("BANK1", "BANK2"), ("BANK2", "BANK3"), ("BANK1", "BANK3"),
             ("OIL1", "OIL2"), ("OIL2", "OIL3"),
             ("TECH1", "TECH2"), ("TECH2", "TECH3"), ("TECH1", "TECH3"),
             ("BANK3", "OIL1"), ("OIL3", "TECH1")]
    adj = _adj_from_edges(names, edges)
    J = 1.1 * adj.to_numpy()
    g = simulate_glauber(adj, n_samples, alphabet_size=3, coupling=J, update_fraction=1.0, random_state=random_state)
    g.description = ("Stock market: 9 stocks in 3 sectors, moves down/flat/up; Potts J = 1.1 on sector links and "
                     "two cross-sector links; all stocks updated daily (weak persistence).")
    return g


def eeg_like_activity(n_samples: int = 4000, random_state=2) -> GraphTimeSeries:
    """Example 3 — EEG-like binary activity on a 10-20 montage subset.

    Ten electrodes (F3, Fz, F4, C3, Cz, C4, P3, Pz, P4, Oz) interact with their
    spatial neighbours on the scalp; at each time step only 10% of the
    electrodes are updated, producing strong persistence (long runs), as in
    binarised EEG power. Mixing is slow: this is the hardest example.
    """
    names = ["F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "Oz"]
    edges = [("F3", "Fz"), ("Fz", "F4"), ("C3", "Cz"), ("Cz", "C4"), ("P3", "Pz"), ("Pz", "P4"),
             ("F3", "C3"), ("Fz", "Cz"), ("F4", "C4"), ("C3", "P3"), ("Cz", "Pz"), ("C4", "P4"), ("Pz", "Oz")]
    adj = _adj_from_edges(names, edges)
    g = simulate_glauber(adj, n_samples, alphabet_size=2, coupling=0.8, update_fraction=0.1,
                         random_state=random_state)
    g.description = ("EEG-like: 10 electrodes with scalp-neighbour interactions (Ising J = 0.8); 10% of electrodes "
                     "updated per step (strong persistence, slow mixing).")
    return g


# --------------------------------------------------------------------------- v0.6 examples
FOOTBALL_PLAYERS = ["GK", "LB", "CB1", "CB2", "RB", "DM", "CM", "AM", "LW", "ST", "RW"]

# passing networks (weights of the passer -> receiver choice); symmetric links are what the graph can see
_BUILD_UP = [("GK", "CB1", 3), ("GK", "CB2", 3), ("GK", "LB", 1), ("GK", "RB", 1), ("CB1", "CB2", 3),
             ("CB1", "LB", 2), ("CB2", "RB", 2), ("CB1", "DM", 2), ("CB2", "DM", 2), ("LB", "CM", 1),
             ("RB", "CM", 1), ("DM", "CM", 2)]
_ATTACK = [("DM", "CM", 2), ("CM", "AM", 3), ("AM", "ST", 3), ("AM", "LW", 2), ("AM", "RW", 2), ("LW", "ST", 2),
           ("RW", "ST", 2), ("CM", "LW", 1), ("CM", "RW", 1), ("LB", "LW", 1), ("RB", "RW", 1)]
# after the substitution at minute 60 the team plays down the wings: full-backs overlap, wingers cross
_ATTACK_WINGS = [("DM", "CM", 2), ("CM", "AM", 1), ("AM", "ST", 1), ("LB", "LW", 4), ("RB", "RW", 4),
                 ("LW", "ST", 3), ("RW", "ST", 3), ("CM", "LB", 2), ("CM", "RB", 2)]


def _pass_matrix(links, players):
    idx = {p: i for i, p in enumerate(players)}
    W = np.zeros((len(players), len(players)))
    for a, b, w in links:
        W[idx[a], idx[b]] += w
        W[idx[b], idx[a]] += w
    return W


def simulate_football(minutes: int = 90, slot_seconds: int = 15, change_minute: float = 60.0,
                      passes_per_slot: float = 3.0, loss: float = 0.10, n_matches: int = 1,
                      random_state=0) -> GraphTimeSeries:
    """Example 4 - passes of a football team over one match (binary, small).

    Eleven players (GK, LB, CB1, CB2, RB, DM, CM, AM, LW, ST, RW). The match is cut into slots of
    ``slot_seconds`` seconds (360 slots for 90 minutes); in each slot a player is ``1`` if he passed
    or received a pass and ``0`` otherwise. Each observation behind the table is a pass from one
    player to another (``meta["passes"]`` has the event list: minute, passer, receiver, phase).

    The team alternates between three phases (a Markov chain on the slots): the opponent has the ball
    (no passes), build-up from the back (goalkeeper, centre-backs, defensive midfielder) and attack
    (midfielders, wingers, striker). Who passes to whom follows the passing network of the phase; at
    ``change_minute`` the coach switches to play down the wings (full-backs overlap with the wingers,
    fewer passes through the attacking midfielder). About ``passes_per_slot`` passes are tried in a
    slot; possession is lost after each pass with probability ``loss``.

    What it illustrates:

    * the phase is a confounder: when the opponent has the ball nobody passes, so every pair of
      players looks dependent; ``fit_graph(X, adjust_for=data.covariates)`` removes it;
    * the dependence changes at minute 60 (``test_dependence_change(split=60)``);
    * the true graph (``data.adjacency``) is the union of the passing networks, and
      ``meta["adjacency_before"]`` / ``meta["adjacency_after"]`` are the two regimes.

    With ``n_matches > 1`` the matches are stacked (rows in match order; ``meta["match"]`` gives the
    match of every row and the index is still the minute): one match is enough to see the passing
    network, several are needed to detect the tactical change (use ``groups = minute >= 60``).

    Returns a :class:`GraphTimeSeries` whose ``X`` is indexed by the match minute (float) and with
    ``covariates`` (the phase of every slot) in ``meta["covariates"]`` and as ``data.covariates``.
    """
    if n_matches > 1:
        seeds = np.random.SeedSequence(_resolve_rs(random_state)).spawn(n_matches)
        parts = [simulate_football(minutes, slot_seconds, change_minute, passes_per_slot, loss, 1,
                                   np.random.default_rng(sd)) for sd in seeds]
        g = parts[0]
        X = pd.concat([p.X for p in parts])
        cov = pd.concat([p.covariates for p in parts])
        ev = pd.concat([p.meta["passes"].assign(match=k + 1) for k, p in enumerate(parts)], ignore_index=True)
        match = np.repeat(np.arange(1, n_matches + 1), [len(p.X) for p in parts])
        meta = dict(g.meta, passes=ev, covariates=cov, match=match)
        return GraphTimeSeries(X, g.adjacency, g.description.replace("one match", f"{n_matches} matches")
                               + f" {n_matches} matches stacked.", meta)
    rng = _default_rng(random_state)
    players = FOOTBALL_PLAYERS
    n = int(minutes * 60 // slot_seconds)
    nets = {"build-up": _pass_matrix(_BUILD_UP, players), "attack": _pass_matrix(_ATTACK, players),
            "attack (wings)": _pass_matrix(_ATTACK_WINGS, players)}
    # phase chain on slots: opponent -> build-up -> attack -> opponent
    T = {"opponent": [0.65, 0.35, 0.0], "build-up": [0.15, 0.45, 0.40], "attack": [0.35, 0.05, 0.60]}
    phases = ["opponent", "build-up", "attack"]
    starters = {"build-up": ["GK", "CB1", "CB2"], "attack": ["DM", "CM"]}
    idx = {p: i for i, p in enumerate(players)}
    state, holder = "opponent", None
    X = np.zeros((n, len(players)), dtype=np.int64)
    phase_of, events = [], []
    for t in range(n):
        minute = (t + 0.5) * slot_seconds / 60
        prev = state
        state = phases[int(rng.choice(3, p=T[state]))]
        phase_of.append(state)
        if state == "opponent":
            holder = None
            continue
        if holder is None or prev != state:
            holder = idx[str(rng.choice(starters[state]))]
        net = nets["attack (wings)" if state == "attack" and minute >= change_minute else state]
        for _ in range(rng.poisson(passes_per_slot)):
            w = net[holder]
            if w.sum() == 0:
                holder = idx[str(rng.choice(starters[state]))]
                continue
            to = int(rng.choice(len(players), p=w / w.sum()))
            X[t, holder] = X[t, to] = 1
            events.append({"minute": round(minute, 2), "passer": players[holder], "receiver": players[to],
                           "phase": state})
            holder = to
            if rng.random() < loss:
                holder = None
                break
        if holder is None:
            holder = idx[str(rng.choice(starters[state]))]
    index = pd.Index(np.round((np.arange(n) + 0.5) * slot_seconds / 60, 3), name="minute")
    Xdf = pd.DataFrame(X, columns=players, index=index)

    def adj(links_list):
        a = np.zeros((len(players), len(players)), dtype=int)
        for links in links_list:
            for u, v, _ in links:
                a[idx[u], idx[v]] = a[idx[v], idx[u]] = 1
        return pd.DataFrame(a, index=players, columns=players)

    before, after = adj([_BUILD_UP, _ATTACK]), adj([_BUILD_UP, _ATTACK_WINGS])
    union = ((before + after) > 0).astype(int)
    cov = pd.DataFrame({"phase": phase_of}, index=index)
    g = GraphTimeSeries(Xdf, union,
                        f"Football: 11 players, {minutes} minutes in {slot_seconds}-second slots; 1 = involved in a "
                        f"pass; phases opponent / build-up / attack; wing play from minute {change_minute:g}.",
                        {"passes": pd.DataFrame(events), "covariates": cov, "adjacency_before": before,
                         "adjacency_after": after, "change_minute": change_minute, "slot_seconds": slot_seconds})
    return g


def passes_to_table(events: pd.DataFrame, players=None, slot: float = 0.25, time: str = "minute",
                    source: str = "passer", target: str = "receiver", end: Optional[float] = None) -> pd.DataFrame:
    """Turn an event list of interactions (passes, messages, trades) into the 0/1 table of tangara.

    Time is cut into slots of length ``slot`` (in the unit of the ``time`` column); a node is ``1`` in a
    slot when it took part (as source or target) in at least one event. Slots without events are
    kept (all zeros), so the rows are equally spaced in time.

    Examples
    --------
    >>> ev = pd.DataFrame({"minute": [0.1, 0.2, 0.6], "passer": ["A", "B", "C"], "receiver": ["B", "C", "A"]})
    >>> passes_to_table(ev, slot=0.5).to_numpy().tolist()
    [[1, 1, 1], [1, 0, 1]]
    """
    ev = events.copy()
    players = list(players) if players is not None else sorted(set(ev[source]) | set(ev[target]))
    end = float(end if end is not None else ev[time].max() + 1e-9)
    n = int(np.ceil(end / slot))
    out = np.zeros((n, len(players)), dtype=np.int64)
    k = np.minimum((ev[time].to_numpy(float) // slot).astype(int), n - 1)
    pos = {p: i for i, p in enumerate(players)}
    for kk, a, b in zip(k, ev[source], ev[target]):
        for x in (a, b):
            if x in pos:
                out[kk, pos[x]] = 1
    return pd.DataFrame(out, columns=players, index=pd.Index(np.round(np.arange(n) * slot, 6), name=time))


#: general name of :func:`passes_to_table` for any event data (messages, trades, contacts)
def events_to_table(events: pd.DataFrame, nodes=None, slot: float = 1.0, time: str = "time", source: str = "source",
                    target: str = "target", end: Optional[float] = None) -> pd.DataFrame:
    """A list of interactions (``time``, ``source``, ``target``) -> 0/1 involvement of every node per time slot.

    Same as :func:`passes_to_table` with general column names. ``time`` must be numeric (minutes, hours, days
    since the start); convert dates first, e.g. ``(events.date - events.date.min()).dt.total_seconds() / 3600``.
    """
    if not pd.api.types.is_numeric_dtype(events[time]):
        raise ValueError(f"the time column {time!r} must be numeric (e.g. hours since the start); convert dates with "
                         "(events[time] - events[time].min()).dt.total_seconds() / 3600")
    return passes_to_table(events, nodes, slot, time, source, target, end)


def dated_markets(start: str = "2020-01-01", change: str = "2022-03-01", n_days: int = 1500,
                  random_state=3) -> GraphTimeSeries:
    """Example 5 - daily moves of six assets with a dated change of dependence (ternary).

    Business days from ``start`` (``n_days`` rows, DatetimeIndex). Each asset is down (0), flat (1) or
    up (2), stored as ordered categories ``"down" < "flat" < "up"`` (the labels appear in every
    table). Before ``change``: two blocks (EQ_US - EQ_EU - EQ_BR equities; BOND_US - BOND_EU bonds) and
    GOLD alone. From ``change`` on: the coupling EQ_EU - EQ_BR disappears and GOLD becomes linked to
    BOND_US (a flight-to-safety link), while every asset also becomes more volatile (more up and down
    days: a change of marginals that must not be mistaken for a change of dependence).

    Used in the tutorial "has the dependence changed?".
    """
    names = ["EQ_US", "EQ_EU", "EQ_BR", "BOND_US", "BOND_EU", "GOLD"]
    dates = pd.bdate_range(start, periods=n_days)
    k = int(np.searchsorted(dates, pd.Timestamp(change)))
    e1 = [("EQ_US", "EQ_EU"), ("EQ_EU", "EQ_BR"), ("EQ_US", "EQ_BR"), ("BOND_US", "BOND_EU")]
    e2 = [("EQ_US", "EQ_EU"), ("EQ_US", "EQ_BR"), ("BOND_US", "BOND_EU"), ("BOND_US", "GOLD")]
    a1, a2 = _adj_from_edges(names, e1), _adj_from_edges(names, e2)
    h1 = np.tile([0.0, 0.6, 0.0], (6, 1))
    h2 = np.tile([0.2, -0.3, 0.2], (6, 1))
    rs = np.random.SeedSequence(random_state).spawn(2)
    g1 = simulate_glauber(a1, k, 3, coupling=1.0, field=h1, update_fraction=0.8,
                          random_state=np.random.default_rng(rs[0]))
    g2 = simulate_glauber(a2, n_days - k, 3, coupling=1.0, field=h2, update_fraction=0.8,
                          random_state=np.random.default_rng(rs[1]))
    X = pd.concat([g1.X, g2.X], ignore_index=True)
    states = pd.CategoricalDtype(["down", "flat", "up"], ordered=True)
    X = X.apply(lambda c: pd.Categorical.from_codes(c.to_numpy(), dtype=states))
    X.index = dates
    X.index.name = "date"
    union = ((a1 + a2) > 0).astype(int)
    return GraphTimeSeries(X, union,
                           f"Dated markets: 6 assets, {n_days} business days from {start}; dependence changes on "
                           f"{change} (EQ_EU-EQ_BR off, BOND_US-GOLD on) together with higher volatility.",
                           {"change": pd.Timestamp(change), "adjacency_before": a1, "adjacency_after": a2})


EXAMPLES = {"social": social_network_opinions, "stocks": stock_market_moves, "eeg": eeg_like_activity,
            "football": simulate_football, "markets": dated_markets}


def load_example(name: str, **kwargs) -> GraphTimeSeries:
    """Load one of the built-in examples.

    ``"social"`` (opinions, 12 binary), ``"stocks"`` (9 ternary), ``"eeg"`` (10 binary, slow mixing),
    ``"football"`` (11 players, passes in 15-second slots over a match, with phases and a tactical change)
    and ``"markets"`` (6 assets, daily, dated change of dependence). Every example is simulated from a
    fixed seed, so the results in the documentation are reproducible; pass ``random_state`` to vary it.
    """
    if name not in EXAMPLES:
        raise ValueError(f"Unknown example {name!r}; choose from {sorted(EXAMPLES)}.")
    if "seed" in kwargs:
        kwargs["random_state"] = kwargs.pop("seed")
    return EXAMPLES[name](**kwargs)
