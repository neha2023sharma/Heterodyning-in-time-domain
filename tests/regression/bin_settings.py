#!/usr/bin/env python
# coding: utf-8
"""
Settings of the bins, segments and time arrays that MAIN accepts must not raise here.

    bin_settings.py FRAME SEED NUMBER [CONFIRM]

First the bin edges of MAIN and of this checkout are computed for many random settings, without waveforms. The edges that MAIN
accepts but the splines do not are grouped by error message. Then the full classes are set up for the first CONFIRM (default 25) of the
settings that MAIN accepts, with at most 4096 points and 400 bins: this checkout must not raise, and must give a finite ln L if MAIN does.
"""
import collections
import sys

from common import *


def edges_of(cls, time, split, epsilon, spacing, spacing_times):
    r = object.__new__(cls)
    r.gamma, r.chi, r.spacing, r.spacing_times = np.array([5 / 8, 3 / 8, 1 / 4, -3 / 8]), 1, spacing, spacing_times
    return r.setup_bins(time, split, np.array(epsilon))[2]


def attempt(function):
    try:
        return function(), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def confirm(frame, new, old, accepted):
    """Set up the full classes with one detector, and compare ln L with the exact likelihood at points near the injection."""
    g = np.random.default_rng(0)
    failures, worse, errors = 0, [], []
    for size, end, settings in accepted:
        injection = random_injection(g, frame, chirp_mass=(20, 40), theta_jn=0.5)
        points = [injection] + draw(injection, 10, g, 0.01, 0.1)
        common = dict(detectors=("H1",), end=end, fmin=4)
        exact = lnl(build(new.E, size / FS, injection, modes_to_activate=[(2, 2)], **common), points)
        values = {}
        for name, m in (("main", old), ("branch", new)):
            values[name], error = attempt(lambda: lnl(build(m.R, size / FS, injection, fiducial=injection, **common, **settings), points))
            if error:
                values[name] = error
        a, b = values["main"], values["branch"]
        if not isinstance(a, str) and (isinstance(b, str) or (np.isfinite(a).all() and not np.isfinite(b).all())):
            failures += 1
            print("  FAIL", size, end, settings, b)
        elif not isinstance(a, str) and np.isfinite(a).all():
            da, db = np.abs(a - exact).max(), np.abs(b - exact).max()
            errors.append((da, db))
            if frame == "H1" and db > max(0.01, da):
                worse.append((size, end, settings, f"main {da:.1e}, here {db:.1e}"))
    errors = np.array(errors)
    print(f"  full classes: {len(accepted)} settings, {len(errors)} with finite ln L on main, {failures} fail only here; largest error main {errors[:, 0].max():.1e}, here {errors[:, 1].max():.1e}; "
          f"{len(worse)} further from exact than main and above 0.01")
    for w in worse:
        print("    worse:", *w)
    return failures


def main(frame, seed, number, n_confirm=25):
    old, new = load("main", frame), load("branch", frame)
    get_spline_basis = sys.modules["Spline_summary_data"].get_spline_basis
    g = np.random.default_rng(seed)
    count, groups, accepted = collections.Counter(), collections.defaultdict(list), []
    for _ in range(number):
        size = int(10 ** g.uniform(1.0, 4.2))
        end = float(g.choice([0.5, 0.1, 0.03, 0.01, 0.002, 1.0, g.uniform(0, 1), 1 / FS, 0, -0.05]))
        time = np.arange(size) / FS - size / FS + min(end, 0.9 * size / FS)
        epsilon = 10 ** g.uniform(-2, 1.5, 2)
        spacing = [int(10 ** g.uniform(0, 2.7)) for _ in range(3)]
        spacing_times = sorted(10 ** g.uniform(-3, 0, 2))
        split = -float(10 ** g.uniform(-3, 0.5))
        settings = dict(split=split, epsilon=epsilon.round(3).tolist(), spacing=spacing, spacing_times=[round(v, 4) for v in spacing_times])
        edges, error = attempt(lambda: edges_of(old.R, time, split, epsilon, spacing, spacing_times))
        edges_new, error_new = attempt(lambda: edges_of(new.R, time, split, epsilon, spacing, spacing_times))
        assert error == error_new and np.array_equal(edges, edges_new), settings
        if error:
            count["rejected by the bin code of both"] += 1
            continue
        if np.any(np.diff(edges) <= 0):
            count["main: repeated bin edges, ln L is NaN"] += 1
            continue
        count["accepted by main"] += 1
        if size <= 4096 and len(edges) <= 400 and len(accepted) < n_confirm:
            accepted.append((size, float(time[-1] + 1 / FS), dict(split=split, epsilon=epsilon, spacing=spacing, spacing_times=spacing_times)))
        for degree in (1, 3):
            _, error = attempt(lambda: get_spline_basis(edges, size, degree))
            if error:
                message = "".join(c for c in error if not c.isdigit())
                groups[degree, message].append((size, round(float(time[-1]), 4), len(edges), int(edges[0]), int(edges[-1]) - size + 1, settings))
    print(f"{frame}: {number} random settings:", dict(count))
    for (degree, message), cases in groups.items():
        print(f"  degree {degree}: {len(cases)} accepted by main fail here with {message}\n     first cases (size, end, edges, first edge, last edge - last point, settings):")
        for c in cases[:4]:
            print("      ", c)
    return len(groups) + confirm(frame, new, old, accepted)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:])) > 0)
