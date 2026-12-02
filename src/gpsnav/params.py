"""All simulation constants in one place. Units: m, s, rad. Frame: north (N) / east (E); heading psi from north toward east."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    dt: float = 0.1               # IMU / filter step [s] (10 Hz; real strapdown loops run faster, see README)
    gnss_every: int = 10          # GNSS fix every 10 steps = 1 Hz
    gnss_sigma: float = 1.5       # per-axis GNSS position noise [m]
    sig_a: float = 0.01           # accelerometer white noise per sample [m/s^2]
    sig_g: float = 0.002          # gyro white noise per sample [rad/s]
    sig_ba_rw: float = 5e-4       # accel bias random walk [m/s^2/sqrt(s)]
    sig_bg_rw: float = 5e-5       # gyro bias random walk [rad/s/sqrt(s)]
    sig_ba0: float = 0.02         # initial accel bias sigma [m/s^2]
    sig_bg0: float = 0.002        # initial gyro bias sigma [rad/s]
    scale_sigma: float = 0.01     # accel scale-factor error sigma (per axis, constant per run); NOT modelled by the filter
    sig_p0: float = 1.5           # initial position error [m]
    sig_v0: float = 0.1           # initial velocity error [m/s]
    sig_psi0: float = 0.02        # initial heading error [rad] (~1.1 deg)
    lm_every: int = 5             # landmark detection epoch every 5 steps = 2 Hz
    lm_radius: float = 40.0       # detection radius [m]
    lm_pd: float = 0.6            # detection probability per landmark per epoch
    lm_sig_r: float = 0.5         # landmark range noise [m]
    lm_sig_b: float = 0.02        # landmark bearing noise [rad]
    lm_box: tuple = (-85.0, 85.0, -60.0, 60.0)   # landmark region (N0, N1, E0, E1) [m]; area 20400 m^2
    q_scale: float = 1.0          # filter process-noise tuning multiplier


DEFAULT = Params()
