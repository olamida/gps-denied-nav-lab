"""GNSS fault / attack models. They act on the stream of fixes only (the receiver output); the IMU is untouched."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Fault:
    kind: str = "none"            # none | outage | jump | ramp | replay
    t_start: float = 100.0        # s
    duration: float = 1e9         # s (outage length, or attack length)
    magnitude: float = 30.0       # jump size [m]
    rate: float = 0.5             # ramp rate [m/s]
    delay: float = 15.0           # replay delay [s]
    direction: tuple = (0.6, 0.8)  # unit vector (N, E) for jump / ramp

    def label(self):
        return {"none": "clean", "outage": f"outage {self.duration:g}s", "jump": f"jump {self.magnitude:g}m",
                "ramp": f"ramp {self.rate:g}m/s", "replay": f"replay {self.delay:g}s"}[self.kind]


def apply(ds, fault: Fault):
    """Return (z, valid): GNSS fixes (K,2) seen by the estimator and a validity mask (False = no fix delivered).
    ds.fix_t are fix times, ds.fix_p true positions at those times, ds.fix_noise the receiver noise draws."""
    t = ds.fix_t
    z = ds.fix_p + ds.fix_noise
    valid = np.ones(len(t), bool)
    active = (t >= fault.t_start) & (t < fault.t_start + fault.duration)
    d = np.asarray(fault.direction, float)
    d = d / np.hypot(*d)
    if fault.kind == "none":
        pass
    elif fault.kind == "outage":
        valid[active] = False
    elif fault.kind == "jump":
        z[active] += fault.magnitude * d
    elif fault.kind == "ramp":
        z[active] += (fault.rate * (t[active] - fault.t_start))[:, None] * d
    elif fault.kind == "replay":
        # The receiver outputs the vehicle's own true trajectory delayed by `delay` (a recorded signal re-broadcast).
        z[active] = ds.truth_at(t[active] - fault.delay) + ds.fix_noise[active]
    else:
        raise ValueError(fault.kind)
    return z, valid
