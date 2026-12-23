#!/usr/bin/env python
# coding: utf-8
"""
The warning for templates that start inside the segment during sampling (warn_if_template_starts_in_segment).

    template_warning.py CLASS FRAME          CLASS: 22 or hm

The injection starts before the segment, so there is no warning when the likelihood is set up. The chirp mass above which templates start
inside the segment is found from the waveform. BEFORE is the subject of the last commit without the warning; ln L must be bit-identical to it.
"""
import sys
import time
import timeit

from common import *

BEFORE = "Add spline summary data and higher modes to relative binning"


def caught(function):
    """Result of the function and the messages of the warnings about a start inside the segment."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = function()
    return result, [str(v.message) for v in w if "inside the time segment" in str(v.message)]


def starts_inside(r, p):
    """Whether the template is zero at the first bin edge of a detector."""
    first = min(r.time_on_edge.values(), key=lambda t: t[0])[:2]
    return r.waveform_22_modes(p, first)[0] == 0


def main(kind, frame):
    failures = 0

    def check(name, ok):
        nonlocal failures
        failures += not ok
        print(f"{kind} {frame}: {name}: {'ok' if ok else 'FAIL'}")

    # The current classes are loaded last, because pickle looks them up by the name of the module
    before, new, g = load(BEFORE, frame), load("branch", frame), np.random.default_rng(2)
    detectors = ("H1", "L1", "V1")
    injection = random_injection(g, frame, chirp_mass=(50, 50), mass_ratio=0.8, chi_1=0.1, chi_2=-0.1, theta_jn=0.8)
    kwargs = dict(fiducial=injection, detectors=detectors, fmin=10)
    if kind == "22":
        kwargs.update(epsilon=(0.5, 0.1), spacing=[1, 1, 100], spacing_times=[0.02, 0.05])
    make = lambda m: build(m.R if kind == "22" else m.H, 2, injection, **kwargs)
    r, messages = caught(lambda: make(new))
    check("no warning when the likelihood is set up", not messages)

    masses = np.arange(50, 80, 0.25)
    inside = np.array([starts_inside(r, dict(injection, chirp_mass=m)) for m in masses])
    threshold = masses[np.argmax(inside)]
    print(f"   templates start inside the segment from chirp mass {threshold} (the injection has 50, the segment starts at {r.time[0]} s, fmin is 10 Hz)")
    check("the injection starts before the segment, and heavier templates inside", not inside[0] and inside[masses >= threshold].all())
    early = [dict(p, chirp_mass=min(p["chirp_mass"], 50.5)) for p in draw(injection, 30, g, 0.01, 0.3)]
    late = [dict(injection, chirp_mass=float(m)) for m in threshold + np.array([1, 3, 5, 8])]

    _, messages = caught(lambda: lnl(r, early))
    check("no warning for templates that start before the segment", not messages and not r.template_start_warned)
    copy_before = pickle.loads(pickle.dumps(r))
    values, messages = caught(lambda: lnl(r, late))
    check(f"one warning for {len(late)} templates that start inside", len(messages) == 1 and r.template_start_warned)
    print("  ", messages[0])
    check("the message has the detector, the chirp mass of the template and fmin", f"{late[0]['chirp_mass']:.2f}" in messages[0] and "fmin=10" in messages[0] and any(k in messages[0] for k in detectors))
    _, messages = caught(lambda: lnl(r, late))
    check("no further warning from the same object", not messages)
    _, messages = caught(lambda: lnl(pickle.loads(pickle.dumps(r)), late))
    check("no further warning after a pickle round trip", not messages)
    after_pickle, messages = caught(lambda: lnl(copy_before, late))
    check("one warning from a copy that was pickled before the warning", len(messages) == 1 and np.array_equal(after_pickle, values))

    if kind == "hm":
        equal = dict(injection, mass_ratio=1.0, chi_1=0.1, chi_2=0.1)
        _, messages = caught(lambda: lnl(make(new), [equal]))
        check("no warning for equal masses, where the modes with odd m vanish", not messages)
        odd = build(new.H, 2, injection, modes_to_activate=[(2, 1), (3, 3)], **kwargs)
        _, messages = caught(lambda: lnl(odd, [equal]))
        check("no warning if all the modes vanish because m is odd and the masses are equal", not messages)
        _, messages = caught(lambda: lnl(odd, late[:1]))
        check("one warning with odd-m modes that start inside", len(messages) == 1)

    old = make(before)
    points = early + late
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check(f"ln L is bit-identical to the commit before the warning at {len(points)} points", np.array_equal(lnl(old, points), lnl(r, points)))
        # Time per call, alternating between the two, before the warning was given
        fresh, times = make(new), {}
        for _ in range(60):
            for name, l in (("before", old), ("now", fresh)):
                start = time.perf_counter()
                lnl(l, early)
                times.setdefault(name, []).append((time.perf_counter() - start) / len(early) * 1e6)
    a, b = min(times["before"]), min(times["now"])
    # The two times scatter by more than 10 % on a busy machine, so the check itself is timed for the pass criterion
    k = detectors[0]
    template = fresh.waveform_22_modes(injection, fresh.time_on_edge[k]) if kind == "22" else fresh.waveform_lm_modes(injection, fresh.time_on_edge[k])
    warn = sys.modules["Spline_summary_data"].warn_if_template_starts_in_segment
    one = min(timeit.repeat(lambda: warn(fresh, template, injection, k), number=1000, repeat=20)) / 1000 * 1e6
    print(f"   time per call: {a:.1f} us before, {b:.1f} us now ({100 * (b / a - 1):+.1f} %), smallest of 60 repeats; the check takes {one:.3f} us per detector")
    check("the check takes less than 0.5 % of the time per call", one * len(detectors) < 0.005 * a)
    return failures


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]) > 0)
