import os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)


def write_csv(name, rows):
    with open(os.path.join(RES, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def pmap(fn, items):
    """Order-preserving parallel map; every job is fully determined by its own seed, so results do not depend on the pool."""
    import multiprocessing as mp
    n = min(4, os.cpu_count() or 1)
    # The "fork" start method is POSIX-only. On Windows (and any host without
    # fork) run sequentially so the script still reproduces the same seeded
    # numbers instead of raising ValueError.
    if n == 1 or "fork" not in mp.get_all_start_methods():
        return [fn(i) for i in items]
    with mp.get_context("fork").Pool(n) as p:
        return p.map(fn, items, chunksize=max(1, len(items) // (4 * n)))


def nanmean(a):
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")
