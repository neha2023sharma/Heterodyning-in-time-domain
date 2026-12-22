#!/usr/bin/env python
# coding: utf-8
"""
Points far from the fiducial parameters: thousands of draws from the priors of the example script. ln L must be finite and at most (d|d)/2,
and no point may beat the ln L of the injection by more than the exact likelihood does, because the sampler would find a false peak there.

    far_points.py FRAME CLASS SEED NUMBER [OUTPUT.csv]        CLASS: 22, hm or main
"""
import csv
import sys

from common import *

SYSTEMS = [(2, 28.0, 10), (2, 60.0, 4), (4, 12.0, 10), (2, 20.0, 10), (4, 25.0, 6), (2, 40.0, 6)]


def main(frame, kind, seed, number, output=None):
    seconds, chirp_mass, fmin = SYSTEMS[seed % len(SYSTEMS)]
    g = np.random.default_rng([7, seed])
    new = load("branch", frame)
    modes = ALL_MODES if kind == "hm" else [(2, 2)]
    kwargs = dict(detectors=("H1", "L1"), fmin=fmin)
    injection = random_injection(g, frame, chirp_mass=(chirp_mass, chirp_mass), mass_ratio=float(g.uniform(0.3, 1)))
    injection = set_snr(new.E, seconds, injection, g.uniform(15, 40), modes_to_activate=modes, **kwargs)
    kwargs["noise_seed"] = None if seed % 2 else seed
    e = build(new.E, seconds, injection, modes_to_activate=modes, **kwargs)
    cls = {"22": new.R, "hm": new.H, "main": load("main", frame).R}[kind]
    r = build(cls, seconds, injection, fiducial=offset_fiducial(injection, g), **kwargs,
              **({} if kind == "hm" else dict(epsilon=(0.5, 0.1), spacing=[1, 1, 100], spacing_times=[0.02, 0.05])))
    points = [injection] + draw_prior(injection, number, g)
    # Corners of the prior
    for q in (1 / 6, 1.0):
        for c1 in (-0.99, 0.99):
            for c2 in (-0.99, 0.99):
                for dm in (-2, 2):
                    points.append(dict(injection, mass_ratio=q, chi_1=c1, chi_2=c2, chirp_mass=chirp_mass + dm, luminosity_distance=10.0))
    exact, relative, bound = lnl(e, points), lnl(r, points), half_dd(e)
    error = np.abs(relative - exact)
    finite = np.isfinite(relative)
    above = int(np.sum(relative[finite] > bound * (1 + 1e-9)))
    close = exact > exact[0] - 50
    false_peaks = int(np.sum(relative[1:] > max(exact.max(), 0) + 1))
    # At 10 Mpc |ln L| is up to 1e6, so the error relative to the size of ln L is given as well
    print(f"{frame} {kind} seed {seed}: {seconds} s, Mc {chirp_mass}, fmin {fmin}, {len(points)} points, {int(np.sum(~finite))} not finite, {above} above (d|d)/2 = {bound:.0f}, "
          f"{false_peaks} false peaks; median error {np.nanmedian(error):.1e}, relative to |ln L| median {np.nanmedian(error / np.abs(exact)):.1e} max {np.nanmax(error / np.abs(exact)):.1e}; "
          f"largest ln L away from the injection: exact {exact[1:].max():.1f}, here {np.nanmax(relative[1:]):.1f}; within 50 of the injection ({close.sum()}): max error {np.nanmax(error[close]):.1e}")
    if output:
        with open(output, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["exact", "relative", *points[0]])
            out.writerows([a, b, *p.values()] for a, b, p in zip(exact, relative, points))
    return int(np.sum(~finite)) + above + false_peaks


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), *sys.argv[5:]) > 0)
