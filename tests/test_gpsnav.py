import dataclasses
import numpy as np
import pytest

from gpsnav import chi2, sensors, sim, trajectory, attacks
from gpsnav.attacks import Fault
from gpsnav.ekf import EKF, dead_reckon, kf_update, wrap
from gpsnav.monitor import Monitor, MonitorConfig
from gpsnav.params import DEFAULT


# ---------------------------------------------------------------- chi-square helper
def test_chi2_known_quantiles():
    assert chi2.ppf(0.95, 1) == pytest.approx(3.841459, abs=1e-5)
    assert chi2.ppf(0.95, 2) == pytest.approx(5.991465, abs=1e-5)
    assert chi2.ppf(0.99, 2) == pytest.approx(9.210340, abs=1e-5)
    assert chi2.ppf(0.975, 8) == pytest.approx(17.534546, abs=1e-4)


def test_chi2_cdf_ppf_roundtrip_and_scipy():
    for dof in (1, 2, 8, 120):
        for p in (0.025, 0.5, 0.99):
            assert chi2.cdf(chi2.ppf(p, dof), dof) == pytest.approx(p, abs=1e-9)
    sp = pytest.importorskip("scipy.stats")
    for dof in (2, 8, 120):
        assert chi2.ppf(0.975, dof) == pytest.approx(sp.chi2.ppf(0.975, dof), rel=1e-7)


def test_chi2_rejects_bad_p():
    with pytest.raises(ValueError):
        chi2.ppf(1.0, 2)


# ---------------------------------------------------------------- truth + sensors
def test_wrap_range():
    a = np.linspace(-20, 20, 1001)
    w = wrap(a)
    assert w.min() >= -np.pi and w.max() < np.pi
    assert np.allclose(np.cos(w), np.cos(a))


@pytest.mark.parametrize("kind", ["figure8", "lawnmower"])
def test_trajectory_derivatives_consistent(kind):
    t = np.arange(5.0, 100.0, 0.01)
    tr = trajectory.get(kind, t)
    v_num = np.gradient(tr["p"], 0.01, axis=0)
    assert np.max(np.abs(v_num[5:-5] - tr["v"][5:-5])) < 0.05


def test_dataset_deterministic_and_seed_sensitive():
    a, b, c = (sensors.make_dataset(s, T=30.0) for s in (3, 3, 4))
    assert np.array_equal(a.f_m, b.f_m) and np.array_equal(a.fix_noise, b.fix_noise)
    assert not np.array_equal(a.f_m, c.f_m)


def test_noise_free_dead_reckoning_recovers_truth():
    zero = dataclasses.replace(DEFAULT, sig_a=0.0, sig_g=0.0, sig_ba_rw=0.0, sig_bg_rw=0.0, sig_ba0=0.0, sig_bg0=0.0,
                               scale_sigma=0.0, sig_p0=0.0, sig_v0=0.0, sig_psi0=0.0)
    ds = sensors.make_dataset(1, T=30.0, params=zero, scale_sigma=0.0)
    pos = dead_reckon(ds.x0_hat[:5], ds.f_m, ds.w_m, zero)
    assert np.max(np.hypot(*(pos - ds.p).T)) < 0.1      # only midpoint-integration error remains


# ---------------------------------------------------------------- filter maths
def _ekf():
    ds = sensors.make_dataset(0, T=20.0)
    e = EKF(ds.x0_hat, ds.P0, ds.params)
    return ds, e


def test_predict_jacobian_matches_finite_difference():
    ds, e = _ekf()
    x = e.x.copy()
    f, w = ds.f_m[10], ds.w_m[10]

    def step(xx):
        q = EKF(xx, ds.P0, ds.params)
        q.predict(f, w)
        return q.x.copy()

    q0 = EKF(x, ds.P0, ds.params)
    q0.predict(f, w)
    F = q0._F
    for j in range(8):
        h = 1e-6
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        col = (step(xp) - step(xm)) / (2 * h)
        assert np.allclose(F[:, j], col, atol=1e-6), j


def test_landmark_jacobian_matches_finite_difference():
    ds, e = _ekf()
    lm = np.array([30.0, -20.0])
    h0, H = e.landmark_h(lm)
    for j in (0, 1, 4):
        d = 1e-6
        e1, e2 = EKF(e.x, ds.P0, ds.params), EKF(e.x, ds.P0, ds.params)
        e1.x[j] += d
        e2.x[j] -= d
        col = (e1.landmark_h(lm)[0] - e2.landmark_h(lm)[0]) / (2 * d)
        col[1] = float(wrap(col[1]))
        assert np.allclose(H[:, j], col, atol=1e-5), j


def test_update_keeps_covariance_symmetric_psd():
    ds, e = _ekf()
    for k in range(50):
        e.predict(ds.f_m[k], ds.w_m[k])
    e.update_gnss(ds.p[50] + np.array([1.0, -1.0]))
    assert np.allclose(e.P, e.P.T)
    assert np.linalg.eigvalsh(e.P).min() > -1e-12


def test_kf_update_matches_textbook_scalar_case():
    x, P = np.array([0.0]), np.array([[4.0]])
    x2, P2, nu, S = kf_update(x, P, np.array([2.0]), np.array([[1.0]]), np.array([[1.0]]))
    assert nu[0] == 2.0 and S[0, 0] == 5.0
    assert x2[0] == pytest.approx(1.6) and P2[0, 0] == pytest.approx(0.8)


# ---------------------------------------------------------------- estimators
def test_ekf_with_gnss_stays_close():
    errs = [sim.run(sensors.make_dataset(s, T=120.0), "ekf_gnss").err[300:].mean() for s in range(4)]
    assert max(errs) < 2.5


def test_landmarks_beat_gnss_only_during_outage():
    """Regression for the headline result: a 60 s outage hurts GNSS-only far more than landmark-aided navigation."""
    wins = 0
    for s in range(5):
        ds = sensors.make_dataset(s, T=200.0)
        f = Fault("outage", t_start=60.0, duration=60.0)
        a = sim.run(ds, "ekf_gnss", f).err[600:1200].mean()
        b = sim.run(ds, "ekf_lm", f).err[600:1200].mean()
        wins += b < 0.25 * a
    assert wins == 5


def test_run_is_deterministic():
    ds = sensors.make_dataset(2, T=60.0)
    a = sim.run(ds, "ekf_lm").err
    b = sim.run(ds, "ekf_lm").err
    assert np.array_equal(a, b)


def test_position_nees_is_consistent_when_tuned():
    """Averaged over runs, position NEES must sit near 2 dof when process noise is inflated (q_scale=3 is the tuned case)."""
    prm = dataclasses.replace(DEFAULT, q_scale=3.0)
    nees = []
    for s in range(20):
        ds = sensors.make_dataset(s, T=120.0, params=prm)
        r = sim.run(ds, "ekf_gnss", record_P=True)
        e = r.x[300:, :2] - ds.p[300:]
        nees.append(np.mean(np.einsum("ni,nij,nj->n", e, np.linalg.inv(r.P[300:, :2, :2]), e)))
    assert 1.4 < np.mean(nees) < 2.8


# ---------------------------------------------------------------- faults and monitor
def test_attack_models():
    ds = sensors.make_dataset(0, T=60.0)
    z0, v0 = attacks.apply(ds, Fault())
    assert v0.all()
    z1, v1 = attacks.apply(ds, Fault("outage", t_start=20.0, duration=10.0))
    assert (~v1[(ds.fix_t >= 20) & (ds.fix_t < 30)]).all() and v1[ds.fix_t < 20].all()
    z2, _ = attacks.apply(ds, Fault("jump", t_start=20.0, duration=1e9, magnitude=30.0))
    assert np.allclose(np.hypot(*(z2 - z0)[ds.fix_t >= 20].T), 30.0)
    z3, _ = attacks.apply(ds, Fault("ramp", t_start=20.0, duration=1e9, rate=0.5))
    k = np.argmax(ds.fix_t >= 40.0)
    assert np.hypot(*(z3 - z0)[k]) == pytest.approx(0.5 * (ds.fix_t[k] - 20.0), rel=1e-9)


def test_monitor_latch_and_release():
    m = Monitor(MonitorConfig(mode="gate+cusum"))
    t = 0.0
    for _ in range(5):
        t += 1.0
        assert m.step(t, 1.5)                       # clean fixes are accepted
    for _ in range(3):
        t += 1.0
        m.step(t, 50.0)                             # three gate failures -> alarm
    assert m.latched and len(m.alarm_times) == 1
    assert not m.step(t + 1, 0.5)                   # latched: even a good fix is rejected
    for i in range(10):
        m.step(t + 2 + i, 0.5)
    assert not m.latched and len(m.release_times) == 1


def test_gate_false_rejection_rate_near_nominal():
    rej = tot = 0
    for s in range(10):
        ds = sensors.make_dataset(500 + s, T=600.0)
        r = sim.run(ds, "ekf_lm", monitor=MonitorConfig(mode="gate"))
        nis = np.array([g[1] for g in r.gnss_log])
        rej += int(np.sum(nis > r.monitor.gamma))
        tot += len(nis)
        assert not r.monitor.alarm_times            # no alarms on clean data (3 consecutive rejections)
    assert rej / tot < 0.03                         # nominal alpha is 0.01


def test_fast_attacks_are_detected_and_slow_ones_are_stealthy():
    gate = MonitorConfig(mode="gate")
    for s in range(5):
        ds = sensors.make_dataset(s, T=240.0)
        for f, must in ((Fault("jump", t_start=100.0, duration=80.0, magnitude=30.0), True),
                        (Fault("ramp", t_start=100.0, duration=80.0, rate=1.0), True),
                        (Fault("ramp", t_start=100.0, duration=80.0, rate=0.05), False)):
            m = sim.attack_metrics(sim.run(ds, "ekf_gnss", f, gate), ds, f)
            assert bool(m["detected"]) == must, (s, f.label())
            if must:
                assert m["delay"] < 15.0


def test_alarm_at_attack_end_is_not_a_detection():
    """Regression: when a spoofer stops, the return of the true fix looks like a jump and raises an alarm at t1.
    That alarm must not be scored as detecting the attack."""
    from types import SimpleNamespace
    ds = sensors.make_dataset(0, T=240.0)
    f = Fault("ramp", t_start=100.0, duration=80.0, rate=0.2)
    mon = SimpleNamespace(alarm_times=[180.0], release_times=[])
    res = SimpleNamespace(monitor=mon, err=np.ones(ds.n + 1))
    assert sim.attack_metrics(res, ds, f)["detected"] == 0
    mon.alarm_times = [179.9]
    assert sim.attack_metrics(res, ds, f)["detected"] == 1
