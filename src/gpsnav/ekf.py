"""8-state error-tolerant EKF for 2-D navigation (equations are written out in the README).

State x = [pN, pE, vN, vE, psi, bg, baX, baY]   (heading, gyro bias, body-frame accelerometer bias)
Not modelled: accelerometer scale error, tilt, gravity, vertical axis, wind/aerodynamics.
"""
import numpy as np

from .params import Params, DEFAULT

N = 8


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def kf_update(x, P, z, H, R):
    """Plain linear Kalman measurement update (Joseph form); returns x, P, nu, S."""
    nu = z - H @ x
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    I = np.eye(len(x))
    A = I - K @ H
    return x + K @ nu, A @ P @ A.T + K @ R @ K.T, nu, S


class EKF:
    def __init__(self, x0, P0, params: Params = DEFAULT, dtype=np.float64):
        self.dtype = dtype
        self.x = np.array(x0, dtype=dtype)
        self.P = np.array(P0, dtype=dtype)
        self.prm = params
        dt, q = params.dt, params.q_scale
        sa2, sg2 = params.sig_a**2 * q, params.sig_g**2 * q
        Q = np.zeros((N, N))
        for i in (0, 1):                                  # white accel noise -> p, v (rotation invariant)
            Q[i, i] = 0.25 * dt**4 * sa2
            Q[i, i + 2] = Q[i + 2, i] = 0.5 * dt**3 * sa2
            Q[i + 2, i + 2] = dt**2 * sa2
        Q[4, 4] = dt**2 * sg2                             # gyro white noise -> heading
        Q[5, 5] = params.sig_bg_rw**2 * dt * q            # gyro bias random walk
        Q[6, 6] = Q[7, 7] = params.sig_ba_rw**2 * dt * q  # accel bias random walk
        self.Q = Q.astype(dtype)
        self.I = np.eye(N, dtype=dtype)
        self.Rg = np.eye(2, dtype=dtype) * params.gnss_sigma**2
        self.Rl = np.diag([params.lm_sig_r**2, params.lm_sig_b**2]).astype(dtype)

    # ---------------------------------------------------------------- process model
    def predict(self, f_m, w_m):
        dt = self.prm.dt
        x = self.x
        psi, bg = float(x[4]), float(x[5])
        psim = psi + 0.5 * (w_m - bg) * dt
        c, s = np.cos(psim), np.sin(psim)
        u0, u1 = f_m[0] - x[6], f_m[1] - x[7]
        aN, aE = c * u0 - s * u1, s * u0 + c * u1
        daN, daE = -s * u0 - c * u1, c * u0 - s * u1        # d a / d psi_mid
        F = self.I.copy()
        F[0, 2] = F[1, 3] = dt
        h2 = 0.5 * dt * dt
        F[0, 4], F[1, 4], F[2, 4], F[3, 4] = h2 * daN, h2 * daE, dt * daN, dt * daE
        F[4, 5] = -dt
        F[0, 5], F[1, 5], F[2, 5], F[3, 5] = -0.5 * dt * h2 * daN, -0.5 * dt * h2 * daE, -0.5 * dt * dt * daN, -0.5 * dt * dt * daE
        F[0, 6], F[0, 7], F[1, 6], F[1, 7] = -h2 * c, h2 * s, -h2 * s, -h2 * c
        F[2, 6], F[2, 7], F[3, 6], F[3, 7] = -dt * c, dt * s, -dt * s, -dt * c
        x[0] += x[2] * dt + h2 * aN
        x[1] += x[3] * dt + h2 * aE
        x[2] += dt * aN
        x[3] += dt * aE
        x[4] = psi + (w_m - bg) * dt
        self.P = F @ self.P @ F.T + self.Q
        self.P = 0.5 * (self.P + self.P.T)
        self._F = F

    # ---------------------------------------------------------------- measurement models
    def gnss_innovation(self, z):
        """Return (nu, S) for a GNSS position fix without updating."""
        nu = np.asarray(z, self.dtype) - self.x[:2]
        S = self.P[:2, :2] + self.Rg
        return nu, S

    def update_gnss(self, z):
        H = np.zeros((2, N), self.dtype)
        H[0, 0] = H[1, 1] = 1
        return self._update(np.asarray(z, self.dtype) - self.x[:2], H, self.Rg)

    def landmark_h(self, lm):
        """Predicted [range, bearing] and Jacobian H (2x8) for landmark at lm=(N,E)."""
        dN, dE = lm[0] - self.x[0], lm[1] - self.x[1]
        r2 = dN * dN + dE * dE
        r2 = max(r2, 1e-6)                                  # guard: a landmark exactly at the vehicle
        r = np.sqrt(r2)
        h = np.array([r, wrap(np.arctan2(dE, dN) - self.x[4])], self.dtype)
        H = np.zeros((2, N), self.dtype)
        H[0, 0], H[0, 1] = -dN / r, -dE / r
        H[1, 0], H[1, 1], H[1, 4] = dE / r2, -dN / r2, -1.0
        return h, H

    def update_landmark(self, z, lm):
        h, H = self.landmark_h(lm)
        nu = np.array([z[0] - h[0], wrap(z[1] - h[1])], self.dtype)
        return self._update(nu, H, self.Rl)

    def _update(self, nu, H, R):
        S = H @ self.P @ H.T + R
        Sinv = np.linalg.inv(S)
        K = self.P @ H.T @ Sinv
        A = self.I - K @ H
        self.x = self.x + K @ nu
        self.x[4] = wrap(self.x[4])
        self.P = A @ self.P @ A.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return nu, S, float(nu @ Sinv @ nu)


def dead_reckon(x0, f_seq, w_seq, params: Params = DEFAULT):
    """Plain strapdown integration with no bias estimate: x0=(pN,pE,vN,vE,psi); returns positions (len+1, 2)."""
    dt = params.dt
    p = np.array(x0[:2], float)
    v = np.array(x0[2:4], float)
    psi = float(x0[4])
    out = np.empty((len(f_seq) + 1, 2))
    out[0] = p
    for k in range(len(f_seq)):
        psim = psi + 0.5 * w_seq[k] * dt
        c, s = np.cos(psim), np.sin(psim)
        a = np.array([c * f_seq[k, 0] - s * f_seq[k, 1], s * f_seq[k, 0] + c * f_seq[k, 1]])
        p = p + v * dt + 0.5 * a * dt * dt
        v = v + a * dt
        psi += w_seq[k] * dt
        out[k + 1] = p
    return out
