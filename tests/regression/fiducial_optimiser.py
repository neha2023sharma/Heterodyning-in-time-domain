#!/usr/bin/env python
# coding: utf-8
"""
Set_Fiducial_parameters must give the same result as on MAIN for the same seed, bit by bit, and fiducial_parameters=None must take the
fiducial parameters from the priors.    fiducial_optimiser.py FRAME [NUMBER]
"""
import sys

import bilby

from common import *


def priors(injection, frame):
    p = {k: bilby.core.prior.DeltaFunction(v) for k, v in injection.items()}
    p["chirp_mass"] = bilby.core.prior.Uniform(injection["chirp_mass"] - 1, injection["chirp_mass"] + 1)
    p["mass_ratio"] = bilby.core.prior.Uniform(1 / 6, 1)
    return bilby.core.prior.PriorDict(p)


def main(frame, number=3):
    new, old, failures = load("branch", frame), load("main", frame), 0
    for case in range(number):
        g = np.random.default_rng([13, case])
        detectors = [("H1",), ("H1", "L1"), ("H1", "L1", "V1")][case % 3]
        injection = set_snr(new.E, 2, random_injection(g, frame, chirp_mass=(20, 45)), 20, detectors=detectors, fmin=6)
        start = dict(injection, chirp_mass=injection["chirp_mass"] + 0.3, mass_ratio=float(np.clip(injection["mass_ratio"] - 0.1, 0.2, 1)))
        p, results = priors(injection, frame), []
        for m, extra in ((old, {}), (new, {}), (new, dict(modes_to_activate=ALL_MODES))):
            if "frame" in arguments(m.S):
                extra = dict(extra, frame=frame)
            s = build(m.S, 2, injection, fiducial=start, detectors=detectors, noise_seed=case, fmin=6, priors=p, **extra)
            np.random.seed(case)  # differential_evolution uses the global random state
            with quiet():
                best = s.optimize_fiducial_parameters(iterations=2)
            results.append((best, lnl(s, [best])[0]))
        same = results[0] == results[1]
        failures += not same
        print(f"{frame} case {case}: same as main: {same}; ln L at the result {results[1][1]:.3f} (main {results[0][1]:.3f}; five modes in the template {results[2][1]:.3f})")
        # fiducial_parameters=None: a draw from the priors, the same on both for the same seed
        draws = []
        for m, cls in ((old, "R"), (new, "R"), (new, "H")):
            bilby.core.utils.random.seed(case)
            r = build(getattr(m, cls), 2, injection, fiducial=None, detectors=("H1",), fmin=6, priors=p, **({} if cls == "H" else dict(epsilon=(2, 1), spacing=[4, 8, 100])))
            draws.append((r.fiducial_parameters, lnl(r, [injection])[0]))
        ok = draws[0][0] == draws[1][0] == draws[2][0] and all(np.isfinite(d[1]) for d in draws[1:])
        failures += not ok
        print(f"   fiducial_parameters=None: same draw {draws[0][0] == draws[1][0] == draws[2][0]}, ln L at the injection {[round(float(d[1]), 3) for d in draws]} (main, 22, higher modes)")
    return failures


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], *map(int, sys.argv[2:])) > 0)
