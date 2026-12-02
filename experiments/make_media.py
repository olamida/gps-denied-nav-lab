"""Infographic and animated replay for gps-denied-nav-lab. Numbers come from results/*.csv; the animation replays seeded run 7."""
import os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from media_kit import *
from gpsnav import sensors, sim
from gpsnav.attacks import Fault
FIG = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results")


def rows(n):
    return list(csv.DictReader(open(os.path.join(RES, n))))


def info():
    e1 = [r for r in rows("e1_outage.csv") if r["trajectory"] == "figure8" and r["n_landmarks"] == "12" and r["outage_s"] == "60"]
    rm = {r["estimator"]: float(r["rmse_pooled"]) for r in e1}
    e3 = {(r["estimator"], r["attack"], r["magnitude"], r["mode"]): r for r in rows("e3b_attacks.csv")}
    g = e3[("ekf_gnss", "ramp", "0.1000", "gate+cusum")]; l = e3[("ekf_lm", "ramp", "0.1000", "gate+cusum")]
    stats = [(f"{rm['ekf_lm']:.2f} m", f"position RMSE with landmarks in a 60 s GPS outage (dead reckoning alone: {rm['dr']:.1f} m)"),
             (f"{float(g['detect_rate'])*100:.0f}%", f"of slow 0.1 m/s spoofing ramps flagged by a GPS-only filter, while the error reached {float(g['err_max_attack_median']):.1f} m"),
             (f"{float(l['detect_rate'])*100:.0f}%", f"flagged once landmarks are in the filter, after a median {float(l['delay_median']):.1f} s")]
    return stats


def make_infographic():
    infographic(os.path.join(FIG, "infographic.png"), kicker="gps-denied-nav-lab  |  navigation",
        title="When the satellites go quiet, how far off does a drone get, and can it tell it is being lied to?",
        story="Picture a drone flying a pipeline route. Its GPS is jammed, or worse, quietly spoofed: the fixes still look sensible, but they pull the drone off course a few centimetres every second. "
              "The inertial sensors keep it flying, but their errors add up. This lab measures how fast, how much a few known landmarks help, and whether the filter's own surprise at each fix can raise the alarm.",
        steps=[("Fly and drift", "An extended Kalman filter fuses a noisy IMU with 1 Hz GPS. Remove GPS and watch the error grow."),
               ("Look around", "Range and bearing to known landmarks give the filter something to correct against."),
               ("Watch the surprise", "A chi-square gate and a CUSUM on the innovations flag fixes the filter finds too odd to be luck.")],
        stats=info(),
        caveat="A flat 2-D world with abstract landmark detections (no camera, no data-association errors), generic sensor noise and an oblivious attacker. Thresholds are tuned on the same simulator they are tested on. "
               "It shows the mechanism and the size of the effect, not the performance of a real flight stack.",
        accent="teal", repo="github.com/olamida/gps-denied-nav-lab")


def make_animation():
    seed, T0, D, TA, TB = 7, 60.0, 90.0, 45.0, 165.0
    ds = sensors.make_dataset(seed, T=200.0)
    out = Fault("outage", t_start=T0, duration=D)
    rg, rl = sim.run(ds, "ekf_gnss", out), sim.run(ds, "ekf_lm", out)
    edr = sim.run_dr(ds, k0=int(T0 / 0.1))
    dt = 0.1; step = 10
    ks = list(range(int(TA / dt), int(TB / dt) + 1, step))
    fig, _, _ = stage(10.4, 5.6, "Lost GPS, found landmarks", "Replay of one seeded run (seed 7). The grey line is the true path.")
    axm = fig.add_axes([0.04, 0.16, 0.40, 0.68]); axe = fig.add_axes([0.56, 0.20, 0.40, 0.58])
    axm.set_aspect("equal"); axm.set_xlim(-62, 62); axm.set_ylim(-92, 92); axm.set_xticks([]); axm.set_yticks([])
    for s in axm.spines.values(): s.set_visible(False)
    axm.plot(ds.p[:, 1], ds.p[:, 0], color="#d5d0c4", lw=7, solid_capstyle="round", zorder=1)
    axm.scatter(ds.landmarks[:, 1], ds.landmarks[:, 0], marker="^", s=55, color=ACC["amber"], zorder=4)
    (lg,) = axm.plot([], [], color=ACC["coral"], lw=2.2, zorder=5); (ll,) = axm.plot([], [], color=ACC["teal"], lw=2.2, zorder=6)
    (dg,) = axm.plot([], [], "o", color=ACC["coral"], ms=8, zorder=7); (dl,) = axm.plot([], [], "o", color=ACC["teal"], ms=8, zorder=8)
    (dv,) = axm.plot([], [], "o", color=INK, ms=5, zorder=9)
    beams = [axm.plot([], [], color=ACC["amber"], lw=1.2, alpha=.8, zorder=3)[0] for _ in range(6)]
    badge = axm.text(0, 84, "", ha="center", va="center", fontsize=12, fontweight="bold", color="white",
                     bbox=dict(boxstyle="round,pad=0.4", fc=ACC["green"], ec="none"), zorder=10)
    axe.set_xlim(TA - T0, TB - T0); axe.set_ylim(0, 36); axe.grid(alpha=.25)
    axe.set_xlabel("time since GPS loss [s]"); axe.set_ylabel("position error [m]")
    axe.axvspan(0, D, color="#f3d9d9", alpha=.55, lw=0); axe.text(D / 2, 34, "GPS lost", ha="center", va="top", fontsize=9, color=ACC["coral"])
    t = ds.t
    (eg,) = axe.plot([], [], color=ACC["coral"], lw=2, label="EKF, GPS only"); (el,) = axe.plot([], [], color=ACC["teal"], lw=2, label="EKF + landmarks")
    (ed,) = axe.plot([], [], color="#8a8f9c", lw=1.6, label="dead reckoning"); axe.legend(loc="upper left", frameon=False, fontsize=9)
    ct = caption(fig, "")
    k0 = int(T0 / dt)

    def upd(i):
        k = ks[min(i, len(ks) - 1)]; tt = k * dt
        a = max(int(TA / dt), 0)
        lg.set_data(rg.x[a:k + 1, 1], rg.x[a:k + 1, 0]); ll.set_data(rl.x[a:k + 1, 1], rl.x[a:k + 1, 0])
        dg.set_data([rg.x[k, 1]], [rg.x[k, 0]]); dl.set_data([rl.x[k, 1]], [rl.x[k, 0]]); dv.set_data([ds.p[k, 1]], [ds.p[k, 0]])
        for b in beams: b.set_data([], [])
        for j, kk in enumerate(range(k - 4, k + 1)):
            if kk in ds.lm_epochs:
                ids, _ = ds.lm_epochs[kk]
                for q, lid in enumerate(list(ids)[:len(beams)]):
                    beams[q].set_data([ds.p[k, 1], ds.landmarks[lid, 1]], [ds.p[k, 0], ds.landmarks[lid, 0]])
                break
        out_now = T0 <= tt < T0 + D
        badge.set_text("GPS LOST" if out_now else "GPS OK"); badge.get_bbox_patch().set_facecolor(ACC["coral"] if out_now else ACC["green"])
        m = (t >= TA) & (t <= tt)
        eg.set_data(t[m] - T0, rg.err[m]); el.set_data(t[m] - T0, rl.err[m])
        mm = (t >= T0) & (t <= tt)
        ed.set_data(t[mm] - T0, edr[: mm.sum()])
        e1, e2 = rg.err[k], rl.err[k]
        ct.set_text(f"t = {tt:5.1f} s   |   GPS-only error {e1:4.1f} m   |   with landmarks {e2:4.1f} m")
    sz = render_gif(fig, upd, len(ks), os.path.join(FIG, "anim_outage.gif"), fps=10, colors=80, hold_last=12)
    print("gif bytes", sz)


if __name__ == "__main__":
    make_infographic(); make_animation()
