"""Truth + sensor simulation for one seeded run.

Truth state per step k (time t_k = k*dt): position p, velocity v, heading psi, gyro bias bg, accel bias ba (body frame).
IMU sample k covers [t_k, t_k + dt]; it is evaluated at the interval midpoint:
    f_m = (1 + s) * R(psi_mid)^T a_mid + ba + n_a        (s: per-axis scale error, constant per run)
    w_m = omega_mid + bg + n_g
The vehicle is a point mass: tilt, gravity and vertical motion are not simulated (2-D simplification).
"""
from dataclasses import dataclass, field
import numpy as np

from . import trajectory
from .params import Params, DEFAULT


def rot(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]])          # body -> nav (N, E)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Dataset:
    params: Params
    kind: str
    n: int                      # number of steps
    t: np.ndarray               # (n+1,)
    p: np.ndarray               # (n+1,2) true position
    v: np.ndarray
    psi: np.ndarray
    bg: np.ndarray              # (n+1,)
    ba: np.ndarray              # (n+1,2)
    f_m: np.ndarray             # (n,2) IMU specific force (body)
    w_m: np.ndarray             # (n,)
    x0_hat: np.ndarray          # initial estimate (8,)
    P0: np.ndarray              # initial covariance (8,8)
    fix_k: np.ndarray           # step index of each GNSS fix
    fix_t: np.ndarray
    fix_p: np.ndarray           # true position at fix times
    fix_noise: np.ndarray       # receiver noise draws (K,2)
    landmarks: np.ndarray       # (L,2)
    lm_epochs: dict = field(default_factory=dict)   # step k -> (ids (m,), z (m,2) = [range, bearing])
    seed: int = 0

    def truth_at(self, times):
        return trajectory.get(self.kind, np.asarray(times, float))["p"]

    def x_true(self):
        return np.column_stack([self.p, self.v, self.psi, self.bg, self.ba])


def _rngs(seed):
    ss = np.random.SeedSequence(int(seed))
    return [np.random.default_rng(s) for s in ss.spawn(5)]   # init, imu, gnss, landmarks-layout, landmarks-meas


def make_dataset(seed, kind="figure8", n_landmarks=12, T=240.0, params: Params = DEFAULT, scale_sigma=None) -> Dataset:
    P = params
    s_sig = P.scale_sigma if scale_sigma is None else scale_sigma
    r_init, r_imu, r_gnss, r_lmap, r_lmeas = _rngs(seed)
    n = int(round(T / P.dt))
    t = np.arange(n + 1) * P.dt
    tm = t[:-1] + P.dt / 2
    tr = trajectory.get(kind, t)
    trm = trajectory.get(kind, tm)
    # biases: initial draw + random walk
    bg0 = r_init.normal(0, P.sig_bg0)
    ba0 = r_init.normal(0, P.sig_ba0, 2)
    scale = r_init.normal(0, s_sig, 2)
    e_p0 = r_init.normal(0, P.sig_p0, 2)
    e_v0 = r_init.normal(0, P.sig_v0, 2)
    e_psi0 = r_init.normal(0, P.sig_psi0)
    bg = bg0 + np.concatenate([[0], np.cumsum(r_imu.normal(0, P.sig_bg_rw * np.sqrt(P.dt), n))])
    ba = ba0 + np.vstack([np.zeros(2), np.cumsum(r_imu.normal(0, P.sig_ba_rw * np.sqrt(P.dt), (n, 2)), 0)])
    n_a = r_imu.normal(0, P.sig_a, (n, 2))
    n_g = r_imu.normal(0, P.sig_g, n)
    # IMU
    psim = trm["psi"]
    c, s = np.cos(psim), np.sin(psim)
    a = trm["a"]
    f_body = np.stack([c * a[:, 0] + s * a[:, 1], -s * a[:, 0] + c * a[:, 1]], 1)   # R^T a
    f_m = (1 + scale) * f_body + ba[:-1] + n_a
    w_m = trm["omega"] + bg[:-1] + n_g
    # GNSS
    fix_k = np.arange(P.gnss_every, n + 1, P.gnss_every)
    fix_noise = r_gnss.normal(0, P.gnss_sigma, (len(fix_k), 2))
    # landmarks
    N0, N1, E0, E1 = P.lm_box
    L = np.column_stack([r_lmap.uniform(N0, N1, n_landmarks), r_lmap.uniform(E0, E1, n_landmarks)]) if n_landmarks else np.zeros((0, 2))
    epochs = {}
    ks = np.arange(P.lm_every, n + 1, P.lm_every)
    u = r_lmeas.random((len(ks), max(n_landmarks, 1)))
    nr = r_lmeas.normal(0, P.lm_sig_r, (len(ks), max(n_landmarks, 1)))
    nb = r_lmeas.normal(0, P.lm_sig_b, (len(ks), max(n_landmarks, 1)))
    for i, k in enumerate(ks):
        if not n_landmarks:
            break
        d = L - tr["p"][k]
        rng_ = np.hypot(d[:, 0], d[:, 1])
        det = (rng_ <= P.lm_radius) & (u[i, :n_landmarks] < P.lm_pd)
        if det.any():
            ids = np.nonzero(det)[0]
            z = np.column_stack([rng_[ids] + nr[i, ids], wrap(np.arctan2(d[ids, 1], d[ids, 0]) - tr["psi"][k] + nb[i, ids])])
            epochs[int(k)] = (ids, z)
    x0 = np.concatenate([tr["p"][0] + e_p0, tr["v"][0] + e_v0, [tr["psi"][0] + e_psi0], [0.0], [0.0, 0.0]])
    P0 = np.diag([P.sig_p0**2] * 2 + [P.sig_v0**2] * 2 + [P.sig_psi0**2, P.sig_bg0**2, P.sig_ba0**2, P.sig_ba0**2])
    return Dataset(P, kind, n, t, tr["p"], tr["v"], tr["psi"], bg, ba, f_m, w_m, x0, P0,
                   fix_k, t[fix_k], tr["p"][fix_k], fix_noise, L, epochs, seed=int(seed))
