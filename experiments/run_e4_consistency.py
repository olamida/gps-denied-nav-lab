"""E4: filter consistency. Average NEES against chi-square bounds, clean and during a 60 s outage, and the effect of the process-noise tuning q_scale."""
import dataclasses, time
import numpy as np
from common import write_csv, pmap
from gpsnav import sensors, sim, chi2
from gpsnav.attacks import Fault
from gpsnav.params import DEFAULT

N_RUNS, T, T0, D = 60, 200.0, 60.0, 60.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def job(args):
    est, scen, q, seed = args
    prm = dataclasses.replace(DEFAULT, q_scale=q)
    ds = sensors.make_dataset(seed, T=T, n_landmarks=12, params=prm)
    f = Fault("outage", t_start=T0, duration=D) if scen == "outage" else Fault()
    r = sim.run(ds, est, f, record_P=True)
    e = r.x - ds.x_true()
    e[:, 4] = wrap(e[:, 4])
    P = r.P
    pos = np.einsum("ni,nij,nj->n", e[:, :2], np.linalg.inv(P[:, :2, :2]), e[:, :2])
    full = np.einsum("ni,nij,nj->n", e, np.linalg.inv(P), e)
    return pos, full


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    dt = DEFAULT.dt
    wins = {"clean": [("t 30-200 s", 30, 200)], "outage": [("outage 60-120 s", 60, 120), ("recovery 120-200 s", 120, 200)]}
    for est in ("ekf_gnss", "ekf_lm"):
        for scen in ("clean", "outage"):
            for q in (1.0, 3.0):
                out = pmap(job, [(est, scen, q, s) for s in range(N_RUNS)])
                pos = np.mean([o[0] for o in out], 0)      # ANEES over runs, per time step
                full = np.mean([o[1] for o in out], 0)
                for name, a, b in wins[scen]:
                    ia, ib = int(a / dt), int(b / dt)
                    for lab, arr, dof in (("position (2 dof)", pos, 2), ("full state (8 dof)", full, 8)):
                        lo = chi2.ppf(0.025, N_RUNS * dof) / N_RUNS
                        hi = chi2.ppf(0.975, N_RUNS * dof) / N_RUNS
                        rows.append(dict(estimator=est, scenario=scen, q_scale=q, window=name, quantity=lab, dof=dof, runs=N_RUNS,
                                         anees=float(arr[ia:ib].mean()), bound_lo=lo, bound_hi=hi, expected=float(dof)))
    write_csv("e4_consistency.csv", rows)
    print(f"E4 done in {time.time() - t0:.1f} s")
