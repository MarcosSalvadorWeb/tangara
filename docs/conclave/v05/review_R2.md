# Review R2: engineering, performance and API (tangara 0.5)

**Score: 7.5 / 10**

The 0.5 engineering is solid where it counts. Results are **bit-identical for n_jobs=1 and n_jobs=2**, and also **identical to v0.4**, across the whole main workflow. The cache keys are correct, and the single-core CPU cost of the workflow is down by about 37% (tuning is 3.3x faster). What keeps the score down is a cluster of robustness issues: a crash in plotting, memory that grows with n × n_boot, a gap in the shim, cache overhead at scale, and some inconsistent parallel APIs. None of these change a statistical result.

Method: I ran a scripted workflow (`tg.load_example("social").X`, 3000 × 12) on v0.4 (worktree at HEAD, with `mrfselect.__file__` checked to point at `/tmp/r2/v04`) and on v0.5 (working tree). Each output was hashed: adjacency, tuning table, bootstrap edge frequencies and Jaccard values, edge-test table, convergence table, scan profile and change index. I also ran targeted probes for communities, interaction, units, caches, the shim, palettes and 3.9 syntax. `tests/test_v05.py` passes (13 tests). Note that the tree was being edited by another job while I reviewed (`communities.py` became `community.py`), so the line numbers below are as of 2026-12-12 23:00.

## What is right

- **Determinism.** For the workflow, all 9 hashes are equal across v0.4, v0.5 with n_jobs=1 and v0.5 with n_jobs=2. Equality between n_jobs=1 and 2 also holds for `Communities.test`, `Communities.stability`, `test_dependence_change`, `UnitGraph.stability` and `graph_samples`. Drawing random numbers before dispatch, or using `spawn_seeds`, works as intended.
- **Cache keys** (`selection.py:112-124`). The key covers the data hash (shape, dtype and bytes of X, y and n_states), the candidate order, n_classes, k_min, k_max, alpha, the penalty *string* and the search method. Callable penalties, CV splits and annealing are excluded, and copies are returned and stored. I found no way to reuse a path with different parameters. Columns are relabelled before hashing (`graph.py:122`, `graph.py:238`), so the key reflects the coded data, not the raw labels. `_LL_CACHE` (`graph.py:33-41`) depends only on (Xc, alpha), which is correct.
- `joblib>=1.3` is the right floor for `return_as="generator"` (`_parallel.py:118`). The sources parse with `ast.parse(..., feature_version=(3, 9))` and contain no 3.10+ idioms. Old v0.4 pickles (`mrfselect.graph.GlobalGraphEstimator`) load as `tangara` classes.
- Lambdas and closures sent to loky are serialised by cloudpickle. Loky behaves the same under Linux, macOS and Windows spawn semantics. Nested selector parallelism inside a worker falls back to joblib's threading or sequential backend.

## Findings

### Medium

**M1. Plotting crash after `use_birds(<species>)`.** Species palettes have 5 colours, but `ACTIVE[:] = cols` (`palettes.py:180`) is indexed up to 7 in `plotting.py:675` (top 7 categories), and also with unbounded `g` at `:584`, `:702` and `:768`. Reproduced with `tg.use_birds("tucano_toco"); unit_graph.plot(color_by=<8 categories>)`, which raises `IndexError: list index out of range`.
*Fix:* add a single helper, `def _color(i): return PALETTE[i % len(PALETTE)]`, and use it everywhere. Alternatively, pad species palettes to 8 colours, or refuse `use_birds` for palettes with fewer than 8. Add a test that runs every plot under every palette.

**M2. Memory grows with n × n_boot.**
- `graph_bootstrap` now keeps every resampled index array in `extra["draws"]` (`inference.py:279,306`). That is new in 0.5 and amounts to n_boot × n/2 int64 values: 800 MB for n = 10⁶ and n_boot = 200. Every array is also pickled to the workers.
- `UnitGraph._replicate_adjacencies(scheme="noise")` pre-draws n_boot full Gaussian matrices of size n × d (`units.py:493`): 128 MB for 20k × 8 × 100.

*Fix:* pre-draw one `SeedSequence` per replicate (`spawn_seeds`) and regenerate the indices or noise inside the task. This keeps the "same result for any n_jobs" guarantee, pickles about 100 bytes per task, and lets `extra` store the seeds. Two older issues sit in the same spot: `list(combinations(range(n_boot), 2))` is built in full before it is subsampled (`inference.py:298`), and `mats` keeps a p × p boolean matrix per replicate even when p > 300.

**M3. Cache hashing scales badly, and the cache thrashes under resampling.** `compute_path` hashes the whole `X_{-i}` for every node (`selection.py:114`), which costs O(n·p²) per graph fit. Measured: `data_key` takes 0.23 s per call at 50k × 100, so about 23 s of pure hashing per nodewise fit at that size, hit or miss. After a single `bootstrap(100)`, `_PATH_CACHE` holds its maximum of 256 entries and `_LL_CACHE` its 16, none of which is ever reused, because every replicate is new data. On the social example, blake2b plus the two DataFrame copies cost about 3% of a fit (profile: 0.035 s of 1.35 s).
*Fix:* hash X once per estimator fit and pass the key down through a private keyword. Disable caching inside resampling tasks, with a `_no_cache()` context entered by `run_tasks` workers, or with a per-call flag in `graph_bootstrap`, `graph_convergence` and `graph_samples`.

**M4. Inconsistent parallel API.** `GraphResult.scan_change` and `test_change` accept `n_jobs` and `progress` (`api.py:369-376`). The top-level `scan_graph_change` (`change.py:689`) and `test_graph_change` (`change.py:456`) do not, even though they fit windows through `graph_samples`. The same holds for `find_communities`, `test_interaction`, `window_dependence` and `analyze_temporal`. `compute_path(n_jobs=)` takes a different route (a raw `Parallel` over chunks, `selection.py:69-72`) that ignores `set_config` and has no progress bar.
*Fix:* every function that resamples or refits should take `n_jobs=None, progress=None` and pass them through `run_tasks`.

**M5. `_show_details` mutates the object** (`_report.py:205-216`). The flag lives on the instance, so it has three problems:
- It is not thread-safe: two threads printing the same result with different `details` race.
- It is not re-entrant: a nested `_text()` resets the flag to `False` in its `finally` block.
- It fails on frozen or `__slots__` dataclasses, and it leaves `_show_details` in `__dict__`, so it gets pickled.

*Fix:* pass the flag explicitly, `_build_report(self, details=False)`. If the subclass signatures must stay as they are, use a module-level `contextvars.ContextVar` and read it from the `_details` property.

### Low

- **L1. Shim gap** (`src/mrfselect/__init__.py:19-24`). Only modules already loaded at shim time get aliased. `tangara.simulation` is not imported by `tangara/__init__`, so `import mrfselect.simulation` executes the file a **second time** and creates distinct class objects (`a is b` → False). Separately, `stacklevel=2` points the warning into importlib. *Fix:* alias every module listed by `pkgutil.walk_packages(tangara.__path__)`, or install a small `importlib.abc.MetaPathFinder` that maps `mrfselect.*` to `tangara.*`.
- **L2. `spawn_seeds` mutates a SeedSequence the user passes in** (`_parallel.py:129-137`). Calling `test_dependence_change` twice with the same `SeedSequence` gives different tables (verified). It also consumes a `Generator` passed in. *Fix:* spawn from a copy (`SeedSequence(ss.entropy, spawn_key=ss.spawn_key)`).
- **L3. Seeds depend on position.** Edge-test seeds are assigned by position in `todo` (`inference.py:557`), so an edge's p-value changes between `pairs="edges"` and `pairs="all"`. *Fix:* use `SeedSequence(entropy, spawn_key=(i, j))`.
- **L4. `set_config` details** (`_parallel.py:28`).
  - The annotation `progress: Optional[bool] = "unchanged"` is wrong. Use an `_UNSET = object()` sentinel instead.
  - `n_jobs=0` is silently turned into 1, where joblib raises an error.
  - `progress` is not validated.
  - `resolve_n_jobs` uses `os.cpu_count()` (`:73`), which ignores cgroup and affinity limits. Use `joblib.cpu_count()`.
- **L5. `LRUCache` is not thread-safe** (`_utils.py:105-116`). In `get`, the `in` check followed by `move_to_end` can race with eviction under the threading backend or on free-threaded 3.13t. I could not trigger it with the GIL (4 threads × 200k operations). *Fix:* add a `threading.Lock`. Two related gaps: there is no public `clear_caches()` and no `cache_size` setting, and `_LL_CACHE` values are unbounded dicts. Also, `del self._X, self._cache` (`graph.py:313`) is skipped when the fit raises; move it into a `finally`.
- **L6. Progress bars in notebooks.** `tqdm.auto` without `ipywidgets` (which is not a dependency) emits an `IProgress not found` warning in Jupyter for every loop of 20 or more tasks. *Fix:* check for ipywidgets and otherwise fall back to `tqdm.std`. Bars are correctly suppressed in non-TTY CI.
- **L7. Communities parallelism.** `Communities.stability` hard-codes `n_jobs=1` for the partition step (`community.py:368-370`, because of the lambda) and reuses `random_state` for both the bootstrap and the partition seeds. `test()` closes over `self`, so the whole `GraphResult` plus `X` is re-pickled for every joblib batch. Pass `W`, `method` and `resolution` explicitly instead.
- **L8. Overhead of n_jobs > 1.** The first parallel call costs about 0.5 s to start workers and import `tangara`. `bootstrap(4, n_jobs=2)` took 0.93 s against 0.46 s serial. This is worth documenting ("use n_jobs for ≥ 50 tasks").

## Benchmark (main workflow, social example, seconds)

Workflow: `fit_graph(tune=True)`, `bootstrap(100)`, `test_edges(999)`, `convergence_curve()`, `scan_change(n_windows=20, n_perm=499)`, each run in a fresh process. **Caveat:** the machine has 2 cores and other jobs were running, with a load average of 1.8 to 5.8. Wall-clock times varied by up to 2.5x between repeats. The CPU-time rows (`process_time`, n_jobs=1 only) are the most reliable comparison of v0.4 and v0.5.

| config | tune | bootstrap | edges | convergence | scan | **total** |
|---|---|---|---|---|---|---|
| v0.4, CPU time, rep 1 / rep 2 | 11.3 / 10.8 | 14.1 / 13.4 | 4.2 / 3.8 | 15.9 / 14.8 | 1.1 / 1.2 | **46.5 / 44.1** |
| v0.5 n_jobs=1, CPU time, rep 1 / rep 2 | 3.4 / 3.3 | 10.3 / 10.1 | 2.9 / 2.5 | 12.1 / 11.4 | 1.1 / 1.0 | **29.8 / 28.3** |
| v0.4, wall, load ≈ 1.8 | 10.4 | 12.4 | 3.8 | 15.4 | 1.2 | **43.0** |
| v0.5 n_jobs=1, wall, load ≈ 2 (2 reps) | 3.0 / 3.3 | 9.6 / 10.6 | 2.6 / 2.6 | 12.0 / 11.7 | 1.1 / 1.1 | **28.2 / 29.3** |
| v0.5 n_jobs=2, wall, load ≈ 2 (2 reps) | 2.9 / 4.9 | 8.8 / 9.1 | 2.3 / 1.4 | 5.8 / 7.4 | 0.6 / 0.6 | **20.5 / 23.6** |
| v0.4 / v0.5 n_jobs=1 / v0.5 n_jobs=2, wall, load ≈ 5 (rep A) | 16.1 / 10.3 / 11.7 | 25.2 / 24.7 / 28.1 | 7.3 / 5.8 / 7.1 | 31.2 / 25.9 / 34.0 | 3.9 / 2.1 / 3.4 | **83.6 / 68.8 / 84.4** |
| same, wall, load ≈ 5.5 (rep B) | 27.1 / 6.4 / 10.9 | 37.4 / 21.5 / 17.2 | 10.2 / 5.0 / 7.2 | 31.5 / 18.9 / 31.2 | 2.5 / 2.3 / 3.2 | **108.6 / 54.1 / 69.6** |

What the numbers show:
- Single-core, v0.5 is about **1.55x faster** overall. Tuning is **3.3x** faster, thanks to fold-level tasks and the shared path and log-likelihood caches. Edge tests are 1.5x faster from vectorised permutations. Bootstrap and convergence improve only 1.3x.
- With n_jobs=2 on a half-free machine, convergence and scan nearly double in speed. Bootstrap barely moves. Under full load, n_jobs=2 is *slower*, which is expected when there is oversubscription.
- Bootstrap plus convergence is now about 75% of the workflow, and that is where the next speed-up must come from (ideas 1 and 2).

Profile of one global fit on half the data: `_config_codes` 23%, `_batch_tables` 14%, `neighborhood_log_likelihoods` 9% self time, blake2b 3%.

## Ideas to improve (prioritised)

1. **Treat the bootstrap as weights instead of refits.** Half-sampling is a 0/1 weight on the rows, and the iid bootstrap is a multinomial count per row. The counts of every replicate can be computed in one pass with `np.bincount(cfg, weights=w_r)`, or as one sparse product of size (B × n_cfg) × (n × R) over the shared transposed codes. That turns 100 independent table builds into one batched build. Expect 5–20x on bootstrap and convergence, which are now the bottleneck.
2. **Optional numba kernel (`tangara[fast]`).** Fuse `_config_codes` and `bincount` into one pass over the rows per neighbourhood batch. This avoids materialising (B, n) code arrays, and with `prange` it gives thread parallelism without pickling. Expect 2–4x on the core. Keep the NumPy path as the reference and add an equivalence test.
3. **Build tables incrementally for forward and global search.** Adding variable x to neighbourhood S refines the codes: `cfg_S·K_x + x`. Cache `cfg_S` per (node, S) and extend it, instead of recomputing from scratch for every candidate and every global move.
4. **A better caching strategy.** Hash once per fit, as in M3. Turn caching off inside resampling tasks. Expose `tg.clear_caches()` and `set_config(cache_size=...)`, and add a lock. Consider caching *count tables* keyed by (data, columns), which bootstrap, edge tests and edge strength could all share, instead of only paths.
5. **Parallel plumbing.** Send seeds rather than index arrays (M2). Pass data as task arguments, not inside closures, so joblib memmaps large arrays. Use `return_as="generator_unordered"` with reordering for smoother progress bars. Use `joblib.cpu_count()`. Document the worker start-up cost and the `if __name__ == "__main__":` guard for scripts on Windows and macOS.
6. **Sparse tables for large alphabets.** When `prod(n_states) ≫ n`, the dense `B × n_cfg_max × K` table wastes memory. Switch to `np.unique` on the codes, which is sort-based and scales with the observed configurations.
7. **API polish.**
   - Give every resampling entry point a uniform `n_jobs` and `progress` (M4).
   - Pass `details` explicitly to `_build_report` (M5).
   - Use a single `_color(i)` palette accessor (M1).
   - Derive per-pair seeds from `spawn_key` (L3).
   - Use `Literal[...]` hints for `method`, `scheme` and `search`, and add a `_UNSET` sentinel in `set_config`.
   - Drop one of the three aliases `communities`, `community` (the module) and `find_communities`, or document the distinction.
8. **Regression guards.** Add a golden-hash test of the workflow against v0.4 outputs, which already match bit-for-bit, so that reproducibility is protected. Add a small `asv` or pytest-benchmark suite so that cache and vectorisation gains are tracked in CI.
