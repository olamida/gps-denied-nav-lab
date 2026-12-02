"""E1: position error vs GNSS outage duration for (a) dead reckoning, (b) EKF+GNSS, (c) EKF+GNSS+landmarks; landmark density sweep."""
import time
import numpy as np
from common import write_csv, pmap
from gpsnav import sensors, sim
from gpsnav.attacks import Fault

N_RUNS, T, T0 = 40, 200.0, 60.0          # outage starts at 60 s, after the filter has converged
DURS = [0, 10, 20, 30, 60, 90, 120]
DENS = [0, 3, 6, 12, 24, 48]
DT = 0.1


def window(d):
    L = max(d, 10)                         # for d = 0 a 10 s reference window is used
    return int(round(T0 / DT)), int(round((T0 + L) / DT))


def job(args):
    kind, est, nl, d, seed = args
    ds = sensors.make_dataset(seed, kind=kind, n_landmarks=nl, T=T)
    a, b = window(d)
    if est == "dr":
        e = sim.run_dr(ds, k0=a)           # error from step a onward
        seg = e[: b - a]
    else:
        r = sim.run(ds, est, Fault("outage", t_start=T0, duration=d) if d > 0 else Fault())
        seg = r.err[a:b]               # excludes step b, where the first post-outage fix is fused
    return float(np.sqrt(np.mean(seg ** 2))), float(seg[-1])   # RMSE over the window, error just before the outage ends


def summarise(rows, kind, est, nl, d, out):
    rm = np.array([o[0] for o in out]); en = np.array([o[1] for o in out])
    rows.append(dict(trajectory=kind, estimator=est, n_landmarks=nl, outage_s=d, runs=len(out),
                     rmse_pooled=float(np.sqrt(np.mean(rm ** 2))), rmse_median=float(np.median(rm)),
                     end_err_median=float(np.median(en)), end_err_p95=float(np.percentile(en, 95)), end_err_max=float(en.max())))


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    seeds = range(N_RUNS)
    for kind in ("figure8", "lawnmower"):
        for d in DURS:
            for est, nl in (("dr", 12), ("ekf_gnss", 12), ("ekf_lm", 12)):
                summarise(rows, kind, est, nl, d, pmap(job, [(kind, est, nl, d, s) for s in seeds]))
    for d in (60, 120):
        for nl in DENS:
            summarise(rows, "figure8", "ekf_lm", nl, d, pmap(job, [("figure8", "ekf_lm", nl, d, s) for s in seeds]))
    write_csv("e1_outage.csv", rows)
    print(f"E1 done in {time.time() - t0:.1f} s")
