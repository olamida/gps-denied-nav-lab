"""E3: GNSS spoofing. (A) false alarms on clean data, (B) detection of ramp/jump spoofing for three monitor modes, (C) CUSUM threshold trade-off."""
import dataclasses, sys, time
import numpy as np
from common import write_csv, pmap, nanmean
from gpsnav import sensors, sim
from gpsnav.attacks import Fault
from gpsnav.monitor import MonitorConfig

N_RUNS, T, T0, DUR = 40, 240.0, 100.0, 80.0
FA_RUNS, FA_T = 60, 1200.0
MODES = ["none", "gate", "gate+cusum"]
RAMPS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
JUMPS = [5.0, 10.0, 30.0, 100.0]


def cfg(mode, h=None):
    return MonitorConfig(mode=mode) if h is None else MonitorConfig(mode=mode, cusum_h=h)


def fa_job(args):
    est, mode, h, seed = args
    ds = sensors.make_dataset(1000 + seed, T=FA_T, n_landmarks=12)
    r = sim.run(ds, est, Fault(), cfg(mode, h))
    return len(r.monitor.alarm_times), float(r.err[int(60 / ds.params.dt):].mean())


def atk_job(args):
    est, mode, h, kind, mag, seed = args
    f = Fault("ramp", t_start=T0, duration=DUR, rate=mag) if kind == "ramp" else Fault("jump", t_start=T0, duration=DUR, magnitude=mag)
    ds = sensors.make_dataset(seed, T=T, n_landmarks=12)
    r = sim.run(ds, est, f, cfg(mode, h))
    return sim.attack_metrics(r, ds, f)


def summarise(label, out):
    g = lambda k: np.array([o[k] for o in out], float)
    return dict(detect_rate=float(g("detected").mean()), delay_median=nanmean(np.nanmedian(g("delay"))) if np.isfinite(g("delay")).any() else float("nan"),
                err_at_detect_median=float(np.nanmedian(g("err_at_detect"))) if np.isfinite(g("err_at_detect")).any() else float("nan"),
                err_max_attack_median=float(np.median(g("err_max_attack"))), err_max_attack_p95=float(np.percentile(g("err_max_attack"), 95)),
                err_final_median=float(np.median(g("err_final"))), err_final_p95=float(np.percentile(g("err_final"), 95)),
                false_alarms_pre=int(g("false_alarms_pre").sum()))


if __name__ == "__main__":
    t0 = time.time()
    # (A) false alarms per hour on clean data
    rows = []
    hours = FA_RUNS * FA_T / 3600.0
    for est in ("ekf_gnss", "ekf_lm"):
        for mode, h in [("gate", None), ("gate+cusum", 10.0), ("gate+cusum", 20.0), ("gate+cusum", 30.0), ("gate+cusum", 50.0)]:
            out = pmap(fa_job, [(est, mode, h, s) for s in range(FA_RUNS)])
            n = sum(o[0] for o in out)
            rows.append(dict(estimator=est, mode=mode, cusum_h=(h if h is not None else float("nan")), hours=hours, alarms=n,
                             alarms_per_hour=n / hours, mean_pos_err=float(np.mean([o[1] for o in out]))))
    write_csv("e3a_false_alarms.csv", rows)
    # (B) attack matrix at the default configuration
    rows = []
    for est in ("ekf_gnss", "ekf_lm"):
        for kind, mags in (("ramp", RAMPS), ("jump", JUMPS)):
            for mag in mags:
                for mode in MODES:
                    out = pmap(atk_job, [(est, mode, None, kind, mag, s) for s in range(N_RUNS)])
                    rows.append(dict(estimator=est, attack=kind, magnitude=mag, mode=mode, runs=N_RUNS, **summarise(mode, out)))
    write_csv("e3b_attacks.csv", rows)
    # (C) CUSUM threshold trade-off at ramp 0.2 m/s
    rows = []
    for est in ("ekf_gnss", "ekf_lm"):
        for h in (10.0, 20.0, 30.0, 50.0, 80.0):
            out = pmap(atk_job, [(est, "gate+cusum", h, "ramp", 0.2, s) for s in range(N_RUNS)])
            rows.append(dict(estimator=est, cusum_h=h, runs=N_RUNS, **summarise("c", out)))
    write_csv("e3c_threshold.csv", rows)
    print(f"E3 done in {time.time() - t0:.1f} s")
