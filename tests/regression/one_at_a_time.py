#!/usr/bin/env python
# coding: utf-8
"""
ln L minus the exact ln L when one parameter at a time differs from the injection, for MAIN, UPSTREAM, FIXED, this checkout and the
higher-mode class.    one_at_a_time.py FRAME

Zero-noise signal of 2 s in three detectors; the fiducial parameters are those of the injection.
Fails if the error is above 0.01 for this checkout, or above 0.05 for the higher modes, where ln L is within 100 of the peak.
"""
import sys

from common import *


def main(frame):
    time_key = "H1_time" if frame == "H1" else "geocent_time"
    injection = dict(chirp_mass=28.0, mass_ratio=0.8, chi_1=0.1, chi_2=-0.1, luminosity_distance=900.0, theta_jn=0.6, phase=1.1, psi=0.7, ra=1.3, dec=-0.4)
    injection[time_key] = T0
    shifts = [{}] + [{"ra": v} for v in (0.05, 0.2, -0.2, 2.0)] + [{"dec": v} for v in (0.05, 0.2, -0.2, 1.0)] + [{time_key: v} for v in (3e-4, -3e-4, 2e-3, -8e-3)]
    shifts += [{"chirp_mass": v} for v in (0.1, -0.1, 0.5)] + [{"mass_ratio": -0.1}, {"chi_1": 0.1}, {"chi_2": 0.2}, {"mass_ratio": -0.1, "chi_1": 0.1}, {"ra": 0.1, "dec": -0.1, time_key: 5e-4}]
    shifts += [{"theta_jn": 1.0}, {"phase": 0.5}, {"psi": 0.5}, {"luminosity_distance": 300.0}]
    points = [dict(injection, **{k: injection[k] + v for k, v in s.items()}) for s in shifts]
    bins = dict(epsilon=(1.0, 0.3), spacing=[2, 5, 100], spacing_times=[0.02, 0.05], split=-0.02)
    codes = {w: load(w, frame) for w in ("main", "upstream", "fixed", "branch")}
    differences = {}
    exact = lnl(build(codes["branch"].E, 2, injection), points)
    for which, m in codes.items():
        differences[which] = lnl(build(m.R, 2, injection, fiducial=injection, **bins), points) - exact
    new = codes["branch"]
    exact_hm = lnl(build(new.E, 2, injection, modes_to_activate=ALL_MODES), points)
    differences["higher modes"] = lnl(build(new.H, 2, injection, fiducial=injection), points) - exact_hm
    print(f"{frame}: ln L minus the exact ln L\n{'':44s}{'exact':>10s}" + "".join(f"{k:>14s}" for k in differences))
    for i, s in enumerate(shifts):
        print(f"{', '.join(f'{k} {v:+g}' for k, v in s.items()) or 'injection':44s}{exact[i]:10.2f}" + "".join(f"{d[i]:+14.4f}" for d in differences.values()))
    near, near_hm = exact > exact[0] - 100, exact_hm > exact_hm[0] - 100
    worst, worst_hm = np.abs(differences["branch"][near]).max(), np.abs(differences["higher modes"][near_hm]).max()
    print(f"largest error within 100 of the peak: {worst:.1e} for the (2, 2) mode, {worst_hm:.1e} with higher modes; anywhere: {np.abs(differences['branch']).max():.1e}, {np.abs(differences['higher modes']).max():.1e}")
    return int(worst > 0.01) + int(worst_hm > 0.05)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]) > 0)
