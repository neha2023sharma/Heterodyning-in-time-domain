#!/usr/bin/env python
# coding: utf-8
"""
ln L of the (2, 2) classes against the exact likelihood for random configurations: masses, spins, SNR, segment length, fmin, noise,
fiducial parameters, number of detectors, bin settings and spline degree. FIXED, the piecewise-linear method, is tested as well.

    accuracy.py FRAME SEED NUMBER [OUTPUT.csv]

Fails if, for points within 50 of the peak, the error of the cubic splines is above 0.01 and larger than the error of FIXED.
Also fails if ln L is not finite or above (d|d)/2.
"""
import csv
import sys
import time

from common import *

FIELDS = ["frame", "seed", "case", "seconds", "chirp_mass", "mass_ratio", "chi_1", "chi_2", "snr", "fmin", "noise", "offset", "detectors", "epsilon", "spacing", "split", "bins",
          "starts_inside", "points_near", "code", "degree", "error_injection", "near_median", "near_max", "all_median", "all_max", "above_bound"]


def configuration(g, frame, case):
    seconds = int(g.choice([2, 2, 2, 4, 4, 8]))
    low = {2: 14, 4: 9, 8: 5}[seconds]
    injection = random_injection(g, frame, chirp_mass=(low, {2: 80, 4: 30, 8: 15}[seconds]))
    detectors = [("H1", "L1", "V1"), ("L1", "H1"), ("H1",), ("H1",)][g.integers(4)]
    if frame != "H1" and g.uniform() < 0.2:
        detectors = ("L1", "V1")
    epsilon, spacing = [((0.5, 0.1), (1, 1, 100)), ((0.5, 0.1), (1, 10, 100)), ((1.0, 0.5), (4, 8, 100)), ((1.0, 1.0), (2, 4, 50)), ((0.3, 0.3), (2, 20, 200))][g.integers(5)]
    # A large fmin makes the signal start inside the segment for the heavier systems
    settings = dict(fmin=float(g.choice([4, 6, 10, 15])), fref=20, epsilon=epsilon, spacing=list(spacing), spacing_times=[0.02, 0.05] if g.uniform() < 0.7 else [0.1, 0.2],
                    split=float(g.choice([-0.1, -0.02, -0.3])))
    return seconds, injection, detectors, settings, bool(g.integers(2)), bool(g.integers(2)), float(g.uniform(10, 50))


def main(frame, seed, number, output=None):
    new, old = load("branch", frame), load("fixed", frame)
    rows, failures, start = [], 0, time.time()
    for case in range(number):
        g = np.random.default_rng([seed, case])
        seconds, injection, detectors, settings, with_noise, offset, snr = configuration(g, frame, case)
        noise_seed = int(g.integers(10 ** 6)) if with_noise else None
        exact_settings = dict(detectors=detectors, fmin=settings["fmin"], fref=20)
        injection = set_snr(new.E, seconds, injection, snr, **exact_settings)
        fiducial = offset_fiducial(injection, g) if offset else injection
        points = [injection] + draw(injection, 30, g, 0.01, 0.2) + draw(injection, 20, g, 0.2, 1.5)
        e = build(new.E, seconds, injection, noise_seed=noise_seed, modes_to_activate=[(2, 2)], **exact_settings)
        exact, bound = lnl(e, points), half_dd(e)
        near = exact > exact.max() - 50
        codes = [("branch", new.R, dict(spline_degree=3)), ("fixed", old.R, {})]
        if case == 0 and seconds < 8:
            codes += [("branch", new.R, dict(spline_degree=d)) for d in (1, 2, 4, 5)]
        result = {}
        for code, cls, extra in codes:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = build(cls, seconds, injection, fiducial=fiducial, detectors=detectors, noise_seed=noise_seed, **settings, **extra)
            values = lnl(r, points)
            d = np.abs(values - exact)
            degree = extra.get("spline_degree", 0)
            stats = [d[0], np.median(d[near]), d[near].max(), np.median(d), d.max(), values.max() > bound * (1 + 1e-9)]
            result[code, degree] = stats
            inside = any(h[0] == 0 for h in r.h_injection.values())
            rows.append([frame, seed, case, seconds, *(round(injection[k], 4) for k in ("chirp_mass", "mass_ratio", "chi_1", "chi_2")), round(snr, 1), settings["fmin"], int(with_noise),
                         int(offset), "".join(detectors), settings["epsilon"], settings["spacing"], settings["split"], r.number_of_bins["H1" if "H1" in detectors else detectors[0]], int(inside),
                         near.sum(), code, degree, *stats])
        cubic = result["branch", 3]
        bad = not np.isfinite(cubic[4]) or cubic[5]
        reference = result["fixed", 0]
        if np.isfinite(reference[2]):
            bad |= cubic[2] > max(0.01, reference[2])
        failures += bool(bad)  # a numpy integer or bool would give the wrong exit code
        if bad:
            print("FLAG", dict(zip(FIELDS, rows[-1][:19])), {k: [f"{v:.1e}" for v in s] for k, s in result.items()}, flush=True)
    if output:
        with open(output, "w", newline="") as f:
            csv.writer(f).writerows([FIELDS] + rows)
    print(f"{frame} seed {seed}: {number} configurations, {failures} flagged, {time.time() - start:.0f} s")
    return failures


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:]) > 0)
