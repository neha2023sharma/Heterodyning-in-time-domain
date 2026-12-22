#!/usr/bin/env python
# coding: utf-8
"""
Higher-mode classes against the exact likelihood with the same modes.

    higher_modes.py random FRAME SEED NUMBER [OUTPUT.csv]    random systems, mode subsets and orders, equal masses
    higher_modes.py long SECONDS CHIRP_MASS                  long segment, with set-up time and memory
    higher_modes.py consistency [FRAME...]                   (2, 2) alone against the 22-mode class, order of the modes, pickling

Fails if the error within 50 of the peak is above 0.1, or ln L is not finite or above (d|d)/2. The signals start before the segment.
"""
import csv
import resource
import sys
import time

from common import *


def compare(new, frame, seconds, injection, fiducial, modes, g, **kwargs):
    exact_settings = {k: v for k, v in kwargs.items() if k in ("detectors", "noise_seed", "fmin")}
    e = build(new.E, seconds, injection, modes_to_activate=modes, **exact_settings)
    start = time.perf_counter()
    r = build(new.H, seconds, injection, fiducial=fiducial, modes_to_activate=modes, **kwargs)
    setup = time.perf_counter() - start
    points = [injection] + draw(injection, 30, g, 0.01, 0.2) + draw(injection, 15, g, 0.2, 1.5)
    exact, relative, bound = lnl(e, points), lnl(r, points), half_dd(e)
    d, near = np.abs(relative - exact), exact > exact.max() - 50
    stats = dict(bins=list(r.number_of_bins.values())[0], points_near=int(near.sum()), error_injection=d[0], near_median=np.median(d[near]), near_max=d[near].max(), all_max=d.max(),
                 above_bound=int((relative > bound * (1 + 1e-9)).sum()), starts_inside=int(any(h[0] == 0 for h in r.h_injection.values())), setup_s=setup)
    return stats, r, e, points


def bad(stats):
    return bool(not np.isfinite(stats["all_max"]) or stats["above_bound"] > 0 or (stats["near_max"] > 0.1 and not stats["starts_inside"]))


def random_systems(frame, seed, number, output=None):
    new, rows, failures = load("branch", frame), [], 0
    subsets = [ALL_MODES, [(5, 5), (4, 4), (3, 3), (2, 1), (2, 2)], [(2, 2), (3, 3)], [(2, 1), (2, 2)], [(3, 3)], [(4, 4), (2, 2)], [(2, 1)], ALL_MODES]
    for case in range(number):
        g = np.random.default_rng([11, seed, case])
        seconds = int(g.choice([2, 2, 4]))
        injection = random_injection(g, frame, chirp_mass=(18, 60) if seconds == 2 else (10, 30))
        kind = ("", "equal masses", "equal masses and spins", "")[g.integers(4)]
        if kind:
            injection["mass_ratio"] = 1.0
        if kind == "equal masses and spins":
            injection["chi_2"] = injection["chi_1"]
        modes = subsets[g.integers(len(subsets))]
        if kind == "equal masses and spins" and modes in ([(3, 3)], [(2, 1)]):
            modes = [(2, 2)] + modes  # these modes are zero on their own
        settings = dict(detectors=[("H1", "L1", "V1"), ("H1", "L1"), ("H1",)][g.integers(3)], fmin=4 if seconds == 2 else 6)
        injection = set_snr(new.E, seconds, injection, g.uniform(10, 50), modes_to_activate=modes, **settings)
        noise_seed = int(g.integers(10 ** 6)) if g.uniform() < 0.5 else None
        fiducial = offset_fiducial(injection, g) if g.uniform() < 0.5 else injection
        stats = compare(new, frame, seconds, injection, fiducial, modes, g, noise_seed=noise_seed, **settings)[0]
        row = dict(frame=frame, seed=seed, case=case, seconds=seconds, **{k: round(injection[k], 3) for k in ("chirp_mass", "mass_ratio", "chi_1", "chi_2", "theta_jn")}, kind=kind,
                   modes=" ".join(f"{l}{m}" for l, m in modes), detectors="".join(settings["detectors"]), noise=int(noise_seed is not None), offset=int(fiducial is not injection), **stats)
        rows.append(row)
        if bad(stats):
            failures += 1
            print("FLAG", row, flush=True)
    if output:
        with open(output, "w", newline="") as f:
            out = csv.DictWriter(f, rows[0])
            out.writeheader()
            out.writerows(rows)
    print(f"{frame} seed {seed}: {number} systems, {failures} flagged; error within 50 of the peak: median of the maxima {np.median([r['near_max'] for r in rows]):.1e}, largest {max(r['near_max'] for r in rows):.1e}")
    return failures


def long(seconds, chirp_mass):
    new, g = load("branch"), np.random.default_rng(5)
    injection = random_injection(g, chirp_mass=(chirp_mass, chirp_mass), mass_ratio=0.6, chi_1=0.3, chi_2=-0.2, theta_jn=1.0)
    settings = dict(detectors=("H1", "L1", "V1"), fmin=10)
    injection = set_snr(new.E, seconds, injection, 25, modes_to_activate=ALL_MODES, **settings)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats, r, e, points = compare(new, "H1", seconds, injection, offset_fiducial(injection, g), ALL_MODES, g, noise_seed=1, **settings)
    unit = 2 ** 30 if sys.platform == "darwin" else 2 ** 20
    start = time.perf_counter()
    lnl(r, points)
    call = (time.perf_counter() - start) / len(points)
    summary = sum(v.nbytes for pair in r.Summary_data_dict.values() for v in pair) / 2 ** 20
    print(f"{seconds} s, Mc {chirp_mass}: {stats}; peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit:.2f} GiB (before the set-up {before / unit:.2f}), summary data {summary:.0f} MiB, {call * 1e3:.2f} ms per call")
    return bad(stats)


def consistency(frames=("H1", "geocent")):
    import dill
    failures = 0
    for frame in frames:
        new, g = load("branch", frame), np.random.default_rng(6)
        injection = random_injection(g, frame, chirp_mass=(30, 30), mass_ratio=0.5, luminosity_distance=600.0)
        points = [injection] + draw(injection, 30, g, 0.01, 0.5)
        bins = dict(epsilon=(0.5, 0.1), spacing=[1, 1, 100], spacing_times=[0.02, 0.05], fmin=6)
        safe = sys.modules["Relative_HM"].get_safe_fiducial_parameters(injection)
        a = build(new.R, 2, injection, fiducial=safe, split=-0.1, **bins)
        b = build(new.H, 2, injection, fiducial=safe, modes_to_activate=[(2, 2)], split=-0.1, **bins)
        checks = {"(2, 2) alone and the 22-mode class": (lnl(a, points), lnl(b, points), 1e-6)}
        c = build(new.H, 2, injection, fiducial=injection, fmin=6)
        d = build(new.H, 2, injection, fiducial=injection, fmin=6, modes_to_activate=[(5, 5), (2, 1), (4, 4), (2, 2), (3, 3)])
        base = lnl(c, points)
        checks["order of the modes"] = (base, lnl(d, points), 1e-6)
        checks["modes given as lists"] = (base, lnl(build(new.H, 2, injection, fiducial=injection, fmin=6, modes_to_activate=[list(m) for m in ALL_MODES]), points), 0)
        checks["pickle"] = (base, lnl(pickle.loads(pickle.dumps(c)), points), 0)
        checks["dill"] = (base, lnl(dill.loads(dill.dumps(c)), points), 0)
        checks["pickle of the 22-mode class"] = (lnl(a, points), lnl(pickle.loads(pickle.dumps(a)), points), 0)
        for name, (u, v, tolerance) in checks.items():
            difference = np.abs(u - v).max()
            failures += not difference <= tolerance
            print(f"{frame}: {name}: largest difference {difference:.1e} ({'ok' if difference <= tolerance else 'FAIL'})")
    return failures


if __name__ == "__main__":
    task, arguments = sys.argv[1], sys.argv[2:]
    if task == "random":
        sys.exit(random_systems(arguments[0], int(arguments[1]), int(arguments[2]), *arguments[3:]) > 0)
    sys.exit((long(int(arguments[0]), float(arguments[1])) if task == "long" else consistency(*[arguments] if arguments else [])) > 0)
