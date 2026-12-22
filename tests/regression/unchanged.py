#!/usr/bin/env python
# coding: utf-8
"""
The parts of the (2, 2) classes that the splines do not touch must be bit-identical to an earlier commit: SNRs, data products, waveforms,
noise_log_likelihood and the bins. Also prints which attributes and arguments changed.

    unchanged.py REFERENCE [FRAME...]        REFERENCE: main, upstream or fixed

The bins of the geocentric frame are wrong in MAIN and UPSTREAM, so they are compared only with FIXED. FIXED itself must give the same
ln L as MAIN in the H1 frame, bit by bit.
"""
import sys

from common import *


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def main(reference, frames=("H1", "geocent"), n=12):
    failures = cases = 0
    for frame in frames:
        old, fixed, new = load(reference, frame), load("fixed", frame), load("branch", frame)
        g = np.random.default_rng(3)
        for i in range(n):
            seconds = (2, 4)[i % 2]
            detectors = (("H1", "L1", "V1"), ("H1", "L1"), ("H1",))[i % 3]
            injection = random_injection(g, frame)
            kwargs = dict(fiducial=offset_fiducial(injection, g), detectors=detectors, noise_seed=None if i % 4 == 0 else i, epsilon=(5, 2), spacing=[8, 20, 100],
                          split=-0.05, fmin=(5, 10, 15)[i % 3], fref=(10, 20, 40)[i % 3])
            a, b = build(new.R, seconds, injection, **kwargs), build(old.R, seconds, injection, **kwargs)
            names = ["Time_array_per_detector", "data_times_C_inv", "data_times_C_inv_times_data", "h22_fiducial", "h_injection", "t_delay_injection_dict",
                     "Data_list", "injection_parameters", "fiducial_parameters"]
            if frame == "H1" or reference == "fixed":
                names += ["bin_edge_index", "time_on_edge", "bin_centre", "bin_width", "number_of_bins"]
            checks = {k: same(getattr(a, k), getattr(b, k)) for k in names}
            checks["compute_SNR_TD_and_waveform_data"] = same(a.compute_SNR_TD_and_waveform_data(), b.compute_SNR_TD_and_waveform_data())
            checks["noise_log_likelihood"] = a.noise_log_likelihood() == b.noise_log_likelihood()
            points = draw(injection, 20, g)
            exact = [build(m.E, seconds, injection, detectors=detectors, noise_seed=kwargs["noise_seed"], fmin=kwargs["fmin"], fref=kwargs["fref"]) for m in (new, old)]
            checks["exact ln L"] = same(*(lnl(e, points) for e in exact))
            if reference == "main" and frame == "H1":
                checks["ln L of FIXED"] = same(lnl(b, points), lnl(build(fixed.R, seconds, injection, **kwargs), points))
            # Data given by the user must be used as they are
            data = {k: g.normal(size=seconds * FS) * 1e-22 for k in detectors}
            with quiet():
                users = [cls(time_array(seconds), {k: Detector(k) for k in detectors}, injection, injection, dict(data), a.x, a.y, a.Noise,
                             epsilon_array_per_detector={k: np.array([5.0, 2.0]) for k in detectors}, spacing=[8, 20, 100]) for cls in (new.R, old.R)]
            checks["Data_list given by the user"] = all(same(u.Data_list, data) for u in users) and users[0].noise_log_likelihood() == users[1].noise_log_likelihood()
            cases += len(checks)
            wrong = [k for k, ok in checks.items() if not ok]
            failures += len(wrong)
            if wrong:
                print("FAIL", reference, frame, i, wrong)
        print(f"{frame}: attributes only on {reference} {sorted(vars(b).keys() - vars(a).keys())}, only here {sorted(vars(a).keys() - vars(b).keys())}")
        print(f"   Summary_data_dict['H1']: {reference} {[v.shape for v in b.Summary_data_dict['H1']]}, here {[v.shape for v in a.Summary_data_dict['H1']]}")
        for name in ("R", "E", "S"):
            p, q = ([str(v) for v in arguments(getattr(m, name)).values()] for m in (old, new))
            print(f"   {name}: arguments only on {reference}: {[v for v in p if v not in q]}, only here: {[v for v in q if v not in p]}, same order: {[v.split('=')[0] for v in q[:len(p)]] == [v.split('=')[0] for v in p]}")
        methods = lambda c: {k for k in dir(c) if not k.startswith("__")}
        print(f"   methods only on {reference}: {sorted(methods(old.R) - methods(new.R))}, only here: {sorted(methods(new.R) - methods(old.R))}")
    print(f"{reference}: {cases} comparisons, {failures} different")
    return failures


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], *[sys.argv[2:]] if sys.argv[2:] else []) > 0)
