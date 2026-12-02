"""E2: how much landmark aiding is enough? 60 s GNSS outage on the figure-8; sweep landmark observation rate and detection probability."""
import dataclasses, time
import numpy as np
from common import write_csv, pmap
from gpsnav import sensors, sim
from gpsnav.attacks import Fault
from gpsnav.params import DEFAULT

N_RUNS, T, T0, D, DT = 40, 200.0, 60.0, 60.0, 0.1
EVERY = [5, 10, 20, 50, 100, 200]          # landmark epoch every k steps = 2, 1, 0.5, 0.2, 0.1, 0.05 Hz
PD = [0.1, 0.3, 0.6, 1.0]


def job(args):
    every, pd_, seed = args
    prm = dataclasses.replace(DEFAULT, lm_every=every, lm_pd=pd_)
    ds = sensors.make_dataset(seed, n_landmarks=12, T=T, params=prm)
    r = sim.run(ds, "ekf_lm", Fault("outage", t_start=T0, duration=D))
    a, b = int(T0 / DT), int((T0 + D) / DT)
    seg = r.err[a:b]
    n_obs = sum(len(v[0]) for k, v in ds.lm_epochs.items() if a < k <= b)
    return float(np.sqrt(np.mean(seg ** 2))), float(seg[-1]), n_obs / D


def agg(rows, label, every, pd_, out):
    rm = np.array([o[0] for o in out]); en = np.array([o[1] for o in out]); rate = np.array([o[2] for o in out])
    rows.append(dict(sweep=label, epoch_rate_hz=1.0 / (every * DT), lm_pd=pd_, runs=len(out),
                     obs_per_s_mean=float(rate.mean()), rmse_pooled=float(np.sqrt(np.mean(rm ** 2))),
                     rmse_median=float(np.median(rm)), end_err_median=float(np.median(en)), end_err_p95=float(np.percentile(en, 95))))


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    for e in EVERY:
        agg(rows, "epoch_rate", e, DEFAULT.lm_pd, pmap(job, [(e, DEFAULT.lm_pd, s) for s in range(N_RUNS)]))
    for p in PD:
        agg(rows, "detect_prob", DEFAULT.lm_every, p, pmap(job, [(DEFAULT.lm_every, p, s) for s in range(N_RUNS)]))
    write_csv("e2_aid_rate.csv", rows)
    print(f"E2 done in {time.time() - t0:.1f} s")
