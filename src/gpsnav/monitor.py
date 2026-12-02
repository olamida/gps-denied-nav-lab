"""GNSS integrity monitor driven by the normalised innovation squared (NIS) of each fix.

modes
  none         every fix is fused (no monitor)
  gate         a fix is rejected if NIS > gamma = chi2_ppf(1 - alpha, 2). Alarm = `m_consec` consecutive rejections. No latch.
  gate+cusum   gate as above, plus a one-sided CUSUM on the clipped NIS (Page 1954):
                   g_k = max(0, g_{k-1} + min(NIS_k, clip) - 2 - kappa),  alarm if g_k > h  or  m_consec rejections.
               An alarm latches: all fixes are rejected (the filter coasts on IMU + landmarks) until `reacq_n`
               consecutive fixes pass the gate, which also resets g. NIS is still computed on rejected fixes
               (against the coasting estimate) so that re-acquisition can be judged.
"""
from dataclasses import dataclass
from . import chi2


@dataclass(frozen=True)
class MonitorConfig:
    mode: str = "none"        # none | gate | gate+cusum
    alpha: float = 1e-2       # per-fix false-rejection probability of the gate
    m_consec: int = 3         # consecutive rejections that raise an alarm
    cusum_kappa: float = 1.0  # allowance: detects a sustained rise of mean NIS from 2 to about 2 + 2*kappa
    cusum_h: float = 30.0     # alarm threshold; calibrated on clean runs, see experiments/run_e3_spoofing.py
    nis_clip: float = 25.0    # per-fix NIS clip so one outlier cannot trip the CUSUM alone
    reacq_n: int = 10         # consecutive passing fixes needed to release a latched alarm
    dof: int = 2


class Monitor:
    def __init__(self, cfg: MonitorConfig):
        if cfg.mode not in ("none", "gate", "gate+cusum"):
            raise ValueError(cfg.mode)
        self.cfg = cfg
        self.gamma = chi2.ppf(1.0 - cfg.alpha, cfg.dof)
        self.consec = 0
        self.g = 0.0
        self.g_max = 0.0
        self.latched = False
        self.good = 0
        self.alarm_times = []      # rising edges of the alarm state
        self.release_times = []
        self.alarm_sources = []
        self.n_rejected = 0
        self._alarm_now = False

    def step(self, t, nis):
        """Feed the NIS of the fix at time t; returns True if the fix may be fused."""
        c = self.cfg
        if c.mode == "none":
            return True
        fail = nis > self.gamma
        self.consec = self.consec + 1 if fail else 0
        use_cusum = c.mode == "gate+cusum"
        if use_cusum:
            self.g = max(0.0, self.g + min(nis, c.nis_clip) - c.dof - c.cusum_kappa)
            self.g_max = max(self.g_max, self.g)
        if c.mode == "gate":
            alarm = self.consec >= c.m_consec
            if alarm and not self._alarm_now:
                self.alarm_times.append(t)
                self.alarm_sources.append("gate")
            self._alarm_now = alarm
            if fail:
                self.n_rejected += 1
            return not fail
        # gate+cusum with latch
        if not self.latched:
            src = "gate" if self.consec >= c.m_consec else ("cusum" if self.g > c.cusum_h else None)
            if src:
                self.latched = True
                self.good = 0
                self.alarm_times.append(t)
                self.alarm_sources.append(src)
        else:
            self.good = 0 if fail else self.good + 1
            if self.good >= c.reacq_n:
                self.latched = False
                self.g = 0.0
                self.consec = 0
                self.release_times.append(t)
        accept = (not fail) and (not self.latched)
        if not accept:
            self.n_rejected += 1
        return accept
