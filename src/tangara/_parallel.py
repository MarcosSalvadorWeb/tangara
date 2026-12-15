"""Parallel execution, progress bars and global options.

Every expensive loop of the package (bootstrap replicates, permutations, windows,
cross-validation folds) goes through :func:`run_tasks`, which

* runs the tasks in ``n_jobs`` processes with joblib (``n_jobs=-1`` uses all cores);
* shows a tqdm progress bar when asked (``progress=True``) or, with the default
  ``progress=None``, when the loop is long and the output is a terminal or a notebook;
* returns the results in task order, so the output does not depend on ``n_jobs``.

Random numbers are drawn *before* the tasks are dispatched (or from per-task seeds
spawned from one ``SeedSequence``), so results are reproducible and identical for any
number of jobs.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import Callable, Iterable, List, Optional

import numpy as np

_CONFIG = {"n_jobs": 1, "progress": None, "progress_min_tasks": 20}


_UNCHANGED = object()


def set_config(n_jobs: Optional[int] = None, progress=_UNCHANGED,
               progress_min_tasks: Optional[int] = None) -> dict:
    """Set package-wide defaults.

    Parameters
    ----------
    n_jobs : int, optional
        Default number of processes for bootstrap, permutation tests, windows and
        cross-validation (``-1`` = all cores). Functions called with an explicit
        ``n_jobs`` ignore this.
    progress : bool or None
        ``True`` always shows progress bars, ``False`` never, ``None`` (default)
        shows them for long loops in terminals and notebooks.
    progress_min_tasks : int
        Loops shorter than this get no bar when ``progress=None``.
    """
    if n_jobs is not None:
        if int(n_jobs) == 0:
            raise ValueError("n_jobs must be a positive number of processes or -1 (all cores), not 0")
        _CONFIG["n_jobs"] = int(n_jobs)
    if progress is not _UNCHANGED:
        _CONFIG["progress"] = progress
    if progress_min_tasks is not None:
        _CONFIG["progress_min_tasks"] = int(progress_min_tasks)
    return dict(_CONFIG)


_SEED = {"seed": None, "gen": None}


def set_seed(seed: Optional[int]) -> None:
    """Make every random step of the package reproducible from one number.

    After ``tg.set_seed(2025)`` every function called with ``random_state=None``
    takes its randomness from one package-wide generator started at ``2025``, so a
    script run twice from the top gives the same p-values, bootstrap bands and
    communities. Functions given an explicit ``random_state`` are not affected.
    ``tg.set_seed(None)`` returns to fresh (non-reproducible) randomness.

    Examples
    --------
    >>> import tangara as tg
    >>> tg.set_seed(7)
    >>> a = tg.default_rng().integers(1000); tg.set_seed(7)
    >>> a == tg.default_rng().integers(1000)
    True
    """
    _SEED["seed"] = None if seed is None else int(seed)
    _SEED["gen"] = None if seed is None else np.random.default_rng(int(seed))


def get_seed() -> Optional[int]:
    """The seed set with :func:`set_seed` (``None`` if none)."""
    return _SEED["seed"]


def resolve_random_state(random_state=None):
    """``random_state`` itself, or, when it is ``None`` and a global seed is set, a fresh integer drawn from
    the package generator (so successive calls differ but the whole script is reproducible)."""
    if random_state is None and _SEED["gen"] is not None:
        return int(_SEED["gen"].integers(2**63))
    return random_state


def default_rng(random_state=None) -> np.random.Generator:
    """A numpy ``Generator`` from ``random_state`` (int, Generator, SeedSequence or None), honouring
    :func:`set_seed` when ``random_state`` is None."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(resolve_random_state(random_state))


def get_config() -> dict:
    """Current package-wide defaults (see :func:`set_config`)."""
    return dict(_CONFIG)


@contextmanager
def config_context(**kwargs):
    """Temporarily change the defaults: ``with tg.config_context(n_jobs=-1): ...``."""
    old = dict(_CONFIG)
    set_config(**kwargs)
    try:
        yield
    finally:
        _CONFIG.clear()
        _CONFIG.update(old)


def resolve_n_jobs(n_jobs: Optional[int]) -> int:
    n = _CONFIG["n_jobs"] if n_jobs is None else int(n_jobs)
    if n < 0:
        try:
            from joblib import cpu_count
            total = cpu_count()
        except Exception:  # pragma: no cover
            total = os.cpu_count() or 1
        n = max(total + 1 + n, 1)
    return max(n, 1)


def _interactive() -> bool:
    if "ipykernel" in sys.modules:
        return True
    try:
        return sys.stderr.isatty()
    except Exception:  # pragma: no cover
        return False


def resolve_progress(progress: Optional[bool], n_tasks: int) -> bool:
    if progress is None:
        progress = _CONFIG["progress"]
    if progress is None:
        return n_tasks >= _CONFIG["progress_min_tasks"] and _interactive()
    return bool(progress)


def _bar(total: int, desc: Optional[str]):
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover - tqdm is a dependency, but stay safe
        return None
    return tqdm(total=total, desc=desc, leave=False, dynamic_ncols=True)


def run_tasks(fn: Callable, tasks: Iterable, n_jobs: Optional[int] = None, progress: Optional[bool] = None,
              desc: Optional[str] = None) -> List:
    """``[fn(t) for t in tasks]`` in parallel, with an optional progress bar."""
    tasks = list(tasks)
    n_jobs = min(resolve_n_jobs(n_jobs), max(len(tasks), 1))
    bar = _bar(len(tasks), desc) if resolve_progress(progress, len(tasks)) else None
    out = []
    try:
        if n_jobs == 1:
            for t in tasks:
                out.append(fn(t))
                if bar is not None:
                    bar.update(1)
        else:
            from joblib import Parallel, delayed

            gen = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(fn)(t) for t in tasks)
            for r in gen:
                out.append(r)
                if bar is not None:
                    bar.update(1)
    finally:
        if bar is not None:
            bar.close()
    return out


def spawn_seeds(random_state, n: int) -> List[np.random.SeedSequence]:
    """``n`` independent child seeds of ``random_state`` (int, None, SeedSequence or Generator)."""
    if isinstance(random_state, np.random.Generator):
        ss = np.random.SeedSequence(int(random_state.integers(2**63)))
    elif isinstance(random_state, np.random.SeedSequence):
        # a copy, so that the caller's SeedSequence is not advanced
        ss = np.random.SeedSequence(random_state.entropy, spawn_key=random_state.spawn_key,
                                    n_children_spawned=random_state.n_children_spawned)
    else:
        ss = np.random.SeedSequence(resolve_random_state(random_state))
    return ss.spawn(n)


def clear_caches() -> None:
    """Empty the caches of neighbourhood paths and node log-likelihoods (they hold results for recent data)."""
    from .graph import _LL_CACHE
    from .selection import _PATH_CACHE

    _PATH_CACHE.clear()
    _LL_CACHE.clear()
