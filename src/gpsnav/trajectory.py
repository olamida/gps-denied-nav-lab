"""Smooth reference trajectories (truth). Return dict of arrays: p (n,2), v, a, psi (unwrapped), omega."""
import numpy as np


def figure_eight(t, a_n=70.0, a_e=45.0, period=120.0):
    """Lissajous 1:2 figure-eight, analytic derivatives. Nose-forward heading psi = atan2(vE, vN)."""
    t = np.asarray(t, float)
    w = 2 * np.pi / period
    p = np.stack([a_n * np.sin(w * t), a_e * np.sin(2 * w * t)], 1)
    v = np.stack([a_n * w * np.cos(w * t), 2 * a_e * w * np.cos(2 * w * t)], 1)
    a = np.stack([-a_n * w**2 * np.sin(w * t), -4 * a_e * w**2 * np.sin(2 * w * t)], 1)
    s2 = np.sum(v**2, 1)
    omega = (v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]) / s2
    psi = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    return dict(p=p, v=v, a=a, psi=psi, omega=omega)


def lawnmower(t, leg=70.0, lanes=(-45.0, -15.0, 15.0, 45.0), speed=4.0, smooth_s=3.0, dt_fine=0.05):
    """Boustrophedon sweep, corners smoothed with a Gaussian window (std smooth_s seconds).
    The nose is held at north (psi = 0), as for a fixed-forward camera; derivatives are numerical."""
    t = np.asarray(t, float)
    wp = []                                   # sweep north/south along each lane, step east between lanes
    for i, e in enumerate(lanes):
        wp += [(-leg if i % 2 == 0 else leg, e), (leg if i % 2 == 0 else -leg, e)]
    wp = np.array(wp + wp[::-1][1:])          # out and back, so the path is long enough for any T used here
    seg = np.hypot(*np.diff(wp, axis=0).T)
    tw = np.concatenate([[0], np.cumsum(seg)]) / speed
    tf = np.arange(-4 * smooth_s, max(t.max(), tw[-1]) + 4 * smooth_s, dt_fine)
    raw = np.stack([np.interp(tf, tw, wp[:, k]) for k in (0, 1)], 1)
    k = np.arange(-int(4 * smooth_s / dt_fine), int(4 * smooth_s / dt_fine) + 1) * dt_fine
    g = np.exp(-0.5 * (k / smooth_s) ** 2)
    g /= g.sum()
    pad = len(g) // 2
    sm = np.stack([np.convolve(np.pad(raw[:, j], pad, mode="edge"), g, mode="valid") for j in (0, 1)], 1)
    vf = np.gradient(sm, dt_fine, axis=0)
    af = np.gradient(vf, dt_fine, axis=0)
    out = {}
    for name, arr in (("p", sm), ("v", vf), ("a", af)):
        out[name] = np.stack([np.interp(t, tf, arr[:, j]) for j in (0, 1)], 1)
    out["psi"] = np.zeros(len(t))
    out["omega"] = np.zeros(len(t))
    return out


def get(kind, t):
    if kind == "figure8":
        return figure_eight(t)
    if kind == "lawnmower":
        return lawnmower(t)
    raise ValueError(kind)
