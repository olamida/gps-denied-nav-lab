"""Run one estimator over one seeded dataset, with an optional GNSS fault and integrity monitor."""
from dataclasses import dataclass, field
import numpy as np

from . import attacks, sensors
from .ekf import EKF, dead_reckon, wrap
from .monitor import Monitor, MonitorConfig
from .params import Params, DEFAULT
from .attacks import Fault

ESTIMATORS = ("ekf_gnss", "ekf_lm")


@dataclass
class Result:
    t: np.ndarray
    x: np.ndarray                 # (n+1, 8) estimate
    err: np.ndarray               # (n+1,) horizontal position error [m]
    P: np.ndarray | None = None   # (n+1, 8, 8) if requested
    gnss_log: list = field(default_factory=list)   # (t, nis, accepted)
    lm_nis: list = field(default_factory=list)
    monitor: Monitor | None = None


def nis2(nu, S):
    a, b, c, d = S[0, 0], S[0, 1], S[1, 0], S[1, 1]
    det = a * d - b * c
    return float((d * nu[0] * nu[0] - (b + c) * nu[0] * nu[1] + a * nu[1] * nu[1]) / det)


def run(ds, est="ekf_lm", fault: Fault = Fault(), monitor: MonitorConfig = MonitorConfig(), params: Params | None = None,
        record_P=False, dtype=np.float64) -> Result:
    if est not in ESTIMATORS:
        raise ValueError(est)
    prm = params or ds.params
    ekf = EKF(ds.x0_hat, ds.P0, prm, dtype=dtype)
    mon = Monitor(monitor)
    z, valid = attacks.apply(ds, fault)
    n = ds.n
    X = np.empty((n + 1, 8))
    Ps = np.empty((n + 1, 8, 8)) if record_P else None
    X[0] = ekf.x
    if record_P:
        Ps[0] = ekf.P
    fi = 0
    nfix = len(ds.fix_k)
    res = Result(ds.t, X, np.empty(n + 1), Ps, monitor=mon)
    use_lm = est == "ekf_lm"
    for k in range(n):
        ekf.predict(ds.f_m[k], ds.w_m[k])
        kk = k + 1
        if fi < nfix and ds.fix_k[fi] == kk:
            if valid[fi]:
                nu, S = ekf.gnss_innovation(z[fi])
                nis = nis2(nu.astype(float), S.astype(float))
                acc = mon.step(ds.t[kk], nis)
                res.gnss_log.append((ds.t[kk], nis, acc))
                if acc:
                    ekf.update_gnss(z[fi])
            fi += 1
        if use_lm and kk in ds.lm_epochs:
            ids, zz = ds.lm_epochs[kk]
            for j, i in enumerate(ids):
                _, _, nis_l = ekf.update_landmark(zz[j], ds.landmarks[i])
                res.lm_nis.append((ds.t[kk], nis_l))
        X[kk] = ekf.x
        if record_P:
            Ps[kk] = ekf.P
    res.err = np.hypot(*(X[:, :2] - ds.p).T)
    return res


def run_dr(ds, k0=0, seed_offset=99):
    """Uncalibrated dead reckoning from step k0: starts at the true state plus the same initial-error sigmas as the filters,
    zero bias estimate, no aiding. Returns the horizontal position error for steps k0..n."""
    P = ds.params
    r = np.random.default_rng(np.random.SeedSequence([ds.seed, seed_offset]))
    e_p, e_v, e_psi = r.normal(0, P.sig_p0, 2), r.normal(0, P.sig_v0, 2), r.normal(0, P.sig_psi0)
    x0 = np.concatenate([ds.p[k0] + e_p, ds.v[k0] + e_v, [ds.psi[k0] + e_psi]])
    if k0 == 0:
        x0 = ds.x0_hat[:5]
    pos = dead_reckon(x0, ds.f_m[k0:], ds.w_m[k0:], P)
    return np.hypot(*(pos - ds.p[k0:]).T)


def attack_metrics(res: Result, ds, fault: Fault):
    """Detection / damage summary for one run. Alarms before t_start are false alarms; alarms inside the attack window detect."""
    mon = res.monitor
    t0, t1 = fault.t_start, min(fault.t_start + fault.duration, ds.t[-1])
    al = np.array(mon.alarm_times) if mon.alarm_times else np.array([])
    false_alarms = int(np.sum(al < t0)) if al.size else 0
    inwin = al[(al >= t0) & (al < t1)] if al.size else al      # strict: the fix at t1 is genuine, an alarm there is the attack ending
    detected = inwin.size > 0
    td = float(inwin[0]) if detected else np.nan
    w = (ds.t >= t0) & (ds.t <= t1)
    rel = np.array(mon.release_times) if mon.release_times else np.array([])
    rel_in = int(np.sum((rel >= t0) & (rel <= t1))) if rel.size else 0       # latch released while the attack was still on
    rel_after = rel[rel > t1] if rel.size else rel
    return dict(
        reacq_in_attack=rel_in,
        reacq_delay_after_end=float(rel_after[0] - t1) if rel_after.size else np.nan,
        detected=int(detected),
        delay=(td - t0) if detected else np.nan,
        false_alarms_pre=false_alarms,
        err_at_detect=float(res.err[int(round(td / ds.params.dt))]) if detected else np.nan,
        err_end_attack=float(res.err[int(round(t1 / ds.params.dt))]),
        err_max_attack=float(res.err[w].max()),
        err_final=float(res.err[-1]),
        rmse_attack=float(np.sqrt(np.mean(res.err[w] ** 2))),
    )
