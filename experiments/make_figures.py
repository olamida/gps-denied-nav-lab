"""Figures from results/*.csv (plus one illustrative single run for the hero panel)."""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
from gpsnav import sensors, sim
from gpsnav.attacks import Fault
from gpsnav.monitor import MonitorConfig

C = {"dr": "#8a8f98", "ekf_gnss": "#c0392b", "ekf_lm": "#1f6f8b", "ink": "#1b2a41", "warn": "#d98e04"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 100})


def load(name):
    with open(os.path.join(RES, name)) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def fig_hero():
    seed, T0, D = 7, 60.0, 90.0
    ds = sensors.make_dataset(seed, T=200.0)
    out = Fault("outage", t_start=T0, duration=D)
    r_g, r_l = sim.run(ds, "ekf_gnss", out), sim.run(ds, "ekf_lm", out)
    e_dr = sim.run_dr(ds, k0=int(T0 / 0.1))
    t = ds.t
    fig = plt.figure(figsize=(12.5, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0])
    a, b = int(T0 / 0.1), int((T0 + D) / 0.1)
    ax.plot(ds.p[:, 1], ds.p[:, 0], color="#c9ced6", lw=6, solid_capstyle="round", label="true path", zorder=1)
    ax.plot(r_g.x[a:b, 1], r_g.x[a:b, 0], color=C["ekf_gnss"], lw=1.6, label="EKF, GNSS only", zorder=3)
    ax.plot(r_l.x[a:b, 1], r_l.x[a:b, 0], color=C["ekf_lm"], lw=1.6, label="EKF + landmarks", zorder=4)
    ax.scatter(ds.landmarks[:, 1], ds.landmarks[:, 0], marker="^", s=38, color=C["warn"], zorder=5, label="landmarks (known map)")
    ax.set_aspect("equal")
    ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]")
    ax.set_title(f"Position estimate inside a {D:.0f} s GNSS outage")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax2 = fig.add_subplot(gs[1])
    tt = t[a:b + 1] - T0
    ax2.plot(tt, e_dr[: b - a + 1], color=C["dr"], lw=1.6, label="dead reckoning (no bias estimate)")
    ax2.plot(tt, r_g.err[a:b + 1], color=C["ekf_gnss"], lw=1.8, label="EKF, GNSS only")
    ax2.plot(tt, r_l.err[a:b + 1], color=C["ekf_lm"], lw=1.8, label="EKF + landmarks")
    ax2.set_xlabel("time since GNSS loss [s]"); ax2.set_ylabel("horizontal position error [m]")
    ax2.set_title("Error growth: inertial drift vs landmark aiding")
    ax2.legend(loc="upper left", frameon=False)
    fig.suptitle(f"One seeded run (seed {seed}), figure-eight path", x=0.02, ha="left", color=C["ink"], fontsize=10)
    fig.savefig(os.path.join(FIG, "fig_hero.png"), dpi=170)
    plt.close(fig)


def fig_outage():
    rows = [r for r in load("e1_outage.csv") if r["n_landmarks"] == 12 and r["outage_s"] > 0]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True, sharey=True)
    for ax, kind in zip(axs, ("figure8", "lawnmower")):
        for est, lab in (("dr", "dead reckoning"), ("ekf_gnss", "EKF, GNSS only"), ("ekf_lm", "EKF + landmarks")):
            rr = sorted([r for r in rows if r["trajectory"] == kind and r["estimator"] == est], key=lambda r: r["outage_s"])
            x = [r["outage_s"] for r in rr]
            ax.plot(x, [r["end_err_median"] for r in rr], "-o", color=C[est], label=lab, ms=4)
            ax.fill_between(x, [r["end_err_median"] for r in rr], [r["end_err_p95"] for r in rr], color=C[est], alpha=0.12, lw=0)
        ax.set_yscale("log"); ax.set_xlabel("GNSS outage duration [s]")
        ax.set_title({"figure8": "Figure-eight path", "lawnmower": "Lawn-mower sweep"}[kind])
    axs[0].set_ylabel("position error at end of outage [m]\n(line: median, band: median to 95th pct.)")
    axs[0].legend(loc="upper left", frameon=False)
    fig.savefig(os.path.join(FIG, "fig_outage.png"), dpi=170)
    plt.close(fig)


def fig_aid():
    rows = load("e2_aid_rate.csv")
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)
    rr = [r for r in rows if r["sweep"] == "epoch_rate"]
    axs[0].plot([r["obs_per_s_mean"] for r in rr], [r["end_err_median"] for r in rr], "-o", color=C["ekf_lm"], label="median")
    axs[0].plot([r["obs_per_s_mean"] for r in rr], [r["end_err_p95"] for r in rr], "--s", color=C["ekf_gnss"], label="95th percentile")
    axs[0].set_xscale("log"); axs[0].set_xlabel("landmark observations per second"); axs[0].set_ylabel("error at end of 60 s outage [m]")
    axs[0].set_title("Aiding rate"); axs[0].legend(frameon=False, loc="upper right")
    rr = [r for r in rows if r["sweep"] == "detect_prob"]
    axs[1].plot([r["lm_pd"] for r in rr], [r["end_err_median"] for r in rr], "-o", color=C["ekf_lm"], label="median")
    axs[1].plot([r["lm_pd"] for r in rr], [r["end_err_p95"] for r in rr], "--s", color=C["ekf_gnss"], label="95th percentile")
    axs[1].set_xlabel("detection probability per landmark per epoch"); axs[1].set_title("Detection probability"); axs[1].legend(frameon=False)
    e1 = sorted([r for r in load("e1_outage.csv") if r["trajectory"] == "figure8" and r["estimator"] == "ekf_lm" and r["outage_s"] == 60],
                key=lambda r: r["n_landmarks"])
    e1 = [r for r in e1]
    axs[2].plot([max(r["n_landmarks"], 0.7) for r in e1], [r["end_err_median"] for r in e1], "-o", color=C["ekf_lm"], label="median")
    axs[2].plot([max(r["n_landmarks"], 0.7) for r in e1], [r["end_err_p95"] for r in e1], "--s", color=C["ekf_gnss"], label="95th percentile")
    axs[2].set_xscale("log"); axs[2].set_xticks([0.7, 3, 6, 12, 24, 48]); axs[2].set_xticklabels(["0", "3", "6", "12", "24", "48"])
    axs[2].set_xlabel("landmarks in the 20 400 m² region"); axs[2].set_title("Landmark density"); axs[2].legend(frameon=False)
    fig.savefig(os.path.join(FIG, "fig_aid.png"), dpi=170)
    plt.close(fig)


def fig_spoof():
    rows = [r for r in load("e3b_attacks.csv") if r["attack"] == "ramp"]
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 5.6), constrained_layout=True)
    mc = {"none": "#8a8f98", "gate": "#d98e04", "gate+cusum": "#1b6e3c"}
    for est, ls in (("ekf_gnss", "-"), ("ekf_lm", "--")):
        for mode in ("gate", "gate+cusum"):
            rr = sorted([r for r in rows if r["estimator"] == est and r["mode"] == mode], key=lambda r: r["magnitude"])
            axs[0].plot([r["magnitude"] for r in rr], [r["detect_rate"] for r in rr], ls, marker="o", ms=4, color=mc[mode],
                        label=f"{'GNSS-only' if est == 'ekf_gnss' else '+landmarks'}, {mode}")
    axs[0].set_xscale("log"); axs[0].set_xlabel("spoofing ramp rate [m/s]"); axs[0].set_ylabel("detection rate (40 runs)")
    axs[0].set_ylim(-0.03, 1.05); axs[0].set_title("Does the monitor notice?")
    axs[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
    for est, ls in (("ekf_gnss", "-"), ("ekf_lm", "--")):
        for mode in ("none", "gate+cusum"):
            rr = sorted([r for r in rows if r["estimator"] == est and r["mode"] == mode], key=lambda r: r["magnitude"])
            axs[1].plot([r["magnitude"] for r in rr], [r["err_max_attack_median"] for r in rr], ls, marker="o", ms=4, color=mc[mode],
                        label=f"{'GNSS-only' if est == 'ekf_gnss' else '+landmarks'}, {'no monitor' if mode == 'none' else mode}")
    axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("spoofing ramp rate [m/s]")
    axs[1].set_ylabel("max position error during the 80 s attack [m]"); axs[1].set_title("How much damage is done?")
    axs[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
    th = load("e3c_threshold.csv"); fa = load("e3a_false_alarms.csv")
    for est, col in (("ekf_gnss", C["ekf_gnss"]), ("ekf_lm", C["ekf_lm"])):
        t = sorted([r for r in th if r["estimator"] == est], key=lambda r: r["cusum_h"])
        axs[2].plot([r["cusum_h"] for r in t], [r["detect_rate"] for r in t], "-o", ms=4, color=col,
                    label=f"{'GNSS-only' if est == 'ekf_gnss' else '+landmarks'}: detection of 0.2 m/s ramp")
    axs[2].set_xlabel("CUSUM threshold h"); axs[2].set_ylabel("detection rate"); axs[2].set_ylim(-0.03, 1.05)
    axs[2].set_title("Threshold trade-off")
    ax3 = axs[2].twinx()
    for est, col in (("ekf_gnss", C["ekf_gnss"]), ("ekf_lm", C["ekf_lm"])):
        f = sorted([r for r in fa if r["estimator"] == est and r["mode"] == "gate+cusum"], key=lambda r: r["cusum_h"])
        ax3.plot([r["cusum_h"] for r in f], [max(r["alarms_per_hour"], 0.01) for r in f], ":s", ms=4, color=col, alpha=0.8)
    ax3.set_yscale("log"); ax3.set_ylabel("false alarms per hour (dotted)"); ax3.spines["right"].set_visible(True); ax3.grid(False)
    axs[2].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
    fig.savefig(os.path.join(FIG, "fig_spoof.png"), dpi=170)
    plt.close(fig)


def fig_consistency():
    rows = [r for r in load("e4_consistency.csv") if r["quantity"].startswith("position")]
    labels, vals, lo, hi = [], {}, None, None
    fig, ax = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)
    keys = [("clean", "t 30-200 s", "clean"), ("outage", "outage 60-120 s", "during outage"), ("outage", "recovery 120-200 s", "after outage")]
    x = np.arange(len(keys)); w = 0.2
    series = [("ekf_gnss", 1.0, "GNSS-only, q×1", "#e6a9a3"), ("ekf_gnss", 3.0, "GNSS-only, q×3", C["ekf_gnss"]),
              ("ekf_lm", 1.0, "+landmarks, q×1", "#9cc3d1"), ("ekf_lm", 3.0, "+landmarks, q×3", C["ekf_lm"])]
    for i, (est, q, lab, col) in enumerate(series):
        v = [[r["anees"] for r in rows if r["estimator"] == est and r["q_scale"] == q and r["scenario"] == s and r["window"] == wn][0] for s, wn, _ in keys]
        ax.bar(x + (i - 1.5) * w, v, w, color=col, label=lab)
    lo, hi = rows[0]["bound_lo"], rows[0]["bound_hi"]
    ax.axhspan(lo, hi, color="#2e8b57", alpha=0.15, lw=0, label="95% consistency band")
    ax.axhline(2, color="#2e8b57", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([k[2] for k in keys]); ax.set_ylabel("average position NEES (ideal = 2)")
    ax.set_title("Filter consistency: is the covariance honest about the error?")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(os.path.join(FIG, "fig_consistency.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_hero(); fig_outage(); fig_aid(); fig_spoof(); fig_consistency()
    print("figures written")
