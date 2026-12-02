# gps-denied-nav-lab

![ci](https://github.com/olamida/gps-denied-nav-lab/actions/workflows/ci.yml/badge.svg)

**Question:** when satellite navigation is lost or quietly spoofed, how fast does a drone or ground robot drift, how much does a few landmark observations
cut that drift, and can a statistical monitor on the filter's own innovations catch a slow spoofing ramp before the position error becomes dangerous? Simulation only.

![Position error during a 90 s GNSS outage](figures/fig_hero.png)

## At a glance
![One-page explainer](figures/infographic.png)

![Animated replay of a GNSS outage](figures/anim_outage.gif)
*Replay of one seeded run (seed 7): the vehicle, the GPS-only filter (red) and the landmark-aided filter (teal).*

## Research context
**Problem.** GNSS jamming and spoofing are now routine threats to drones, vehicles and timing systems, and low-cost inertial sensors drift fast without it.
A navigation stack needs two things: a bound on how bad dead reckoning gets, and a way to notice that the satellite fixes themselves are wrong.
A slow "pull-off" spoof is the hard case, because the filter follows it and the innovations stay plausible.

**Methods used.** An error-state-style extended Kalman filter (position, velocity, heading and IMU biases) with GNSS and range-bearing landmark updates;
chi-square gating on the normalised innovation squared (NIS) and a one-sided CUSUM on NIS (Page 1954); filter-consistency checks with the average NEES (Bar-Shalom, Li and Kirubarajan).

**Industry tools this maps to (next steps, not used here).** PX4 or ArduPilot EKF2 with Gazebo SITL for a full flight stack, ROS 2 for the landmark front end,
and a visual-inertial pipeline in place of the abstract landmark detections.

**Open questions.** (1) Do these margins survive a real vision front end with data-association errors? (2) What is the best monitor against an attacker who knows the filter?
(3) Can the CUSUM be tuned online without clean calibration data?

## Method
* 2-D vehicle on a figure-eight or lawnmower path; IMU at 10 Hz with white noise, bias random walk and an unmodelled scale-factor error; GNSS at 1 Hz with 1.5 m noise.
* Three estimators: **dead reckoning** (no bias estimation), **EKF with GNSS only**, **EKF with GNSS and landmarks** (range and bearing to known landmarks within 40 m, detection probability 0.6 per epoch at 2 Hz).
* Faults on the GNSS stream: outage, jump, ramp (pull-off), replay.
* Monitors: none; gate; gate + CUSUM with alarm latching and re-acquisition. Thresholds are calibrated on 20 h of clean runs (`e3a_false_alarms.csv`).

## Results (`results/*.csv`, 40 seeded runs per cell unless stated)
1. **Drift in a 60 s outage, figure-eight path, 12 landmarks** (pooled position RMSE, `e1_outage.csv`): dead reckoning 14.2 m, GNSS-only EKF 7.9 m, **EKF with landmarks 0.79 m**.
   Median end-of-outage error 18.5 m, 10.6 m and 0.20 m respectively. At 120 s the landmark EKF stays at 0.64 m RMSE while the GNSS-only EKF reaches 12.9 m.
2. **How many landmarks?** In the 60 s outage the pooled RMSE falls from 7.9 m with none to 2.1 m (3 landmarks), 1.25 m (6), 0.79 m (12), 0.18 m (24) and 0.13 m (48).
   Three landmarks often suffice for the median (0.50 m) but the worst run is 9.0 m, so the tail needs more.
3. **Observation rate** (`e2_aid_rate.csv`, 12 landmarks): median end error 0.20 m at 2 Hz epochs, 0.42 m at 0.5 Hz, 0.92 m at 0.1 Hz and 2.3 m at 0.05 Hz.
4. **Slow spoofing is the dangerous case for a GNSS-only filter** (`e3b_attacks.csv`). A 0.1 m/s ramp is flagged in 5% of runs while the error reaches 8.4 m (median maximum);
   a 0.2 m/s ramp in 5% of runs with a 16 m maximum error. Fast attacks are caught: 0.5 m/s in 100% of runs after a median 15.5 s, 1 m/s after 7 s, jumps of 10 m or more within one fix.
5. **Independent aiding turns the same slow attack into a detectable one.** With landmarks in the filter, ramps of 0.05, 0.1 and 0.2 m/s are flagged in 97.5%, 100% and 100% of runs after medians of 54, 31.5 and 20 s,
   with a worst-case median error of about 0.8 m during the attack, against 4.5, 8.4 and 16 m for GNSS-only.
6. **False alarms:** zero in 20 h of clean data with the gate alone; gate + CUSUM at h = 30 gave 0.25 alarms per hour (GNSS-only) and 0.05 per hour (landmark EKF); h = 10 gave about 20 per hour (`e3a_false_alarms.csv`).
   The threshold trades detection delay for false alarms (`e3c_threshold.csv`).
7. **Consistency** (`e4_consistency.csv`): with the nominal process noise the GNSS-only filter's position ANEES was 2.34 against a two-sided bound of 1.53 to 2.54 (consistent), but the full-state ANEES was 12.6 against 7.0 to 9.0 (optimistic);
   tripling process noise brought it to 7.4. A filter can look accurate and still overstate its own confidence.

## Limitations
* A 2-D kinematic model with a point vehicle; no attitude dynamics, wind, or altitude. No camera, so "landmarks" are abstract range and bearing detections with known data association.
* Sensor noise levels are plausible but generic, not a specific IMU; the IMU runs at 10 Hz, far slower than a real strapdown loop.
* The spoofer is oblivious (fixed ramp, jump or replay); it does not adapt to the monitor. Results are not a security guarantee.
* The CUSUM threshold is calibrated on the same simulator it is evaluated on, so the false-alarm numbers describe this model, not a real receiver.
* 40 runs per cell: rates such as 2.5% rest on one or two runs.

## Reproduce
```bash
pip install numpy matplotlib pytest
PYTHONPATH=src python -m pytest -q tests                  # 21 passed
python experiments/make_media.py                          # infographic + animation
for e in experiments/run_e*.py; do python $e; done && python experiments/make_figures.py
```


## How this connects
`stc-corridors` and `pipeline-patrol-swarm` (the platforms that would depend on this navigation), `counter-uav-acoustic-lab` (cueing a response), `embedded-autonomy-sim` (fixed-point implementation of the same kind of control loop).

## References
* Bar-Shalom, Y., Li, X. R. and Kirubarajan, T. (2001). *Estimation with Applications to Tracking and Navigation*. Wiley.
* Page, E. S. (1954). Continuous inspection schemes. *Biometrika* 41.
* Solà, J. (2017). Quaternion kinematics for the error-state Kalman filter. arXiv:1711.02508.

MIT licensed.
