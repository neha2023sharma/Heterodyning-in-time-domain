#!/usr/bin/env python
# coding: utf-8
"""
Short sampling runs in the H1 frame with the same injection, noise and priors for the exact likelihood, MAIN and this checkout.

    sampling.py run KIND SEED FOLDER       KIND: exact, main, upstream, 22, exact_geocent, 22_geocent or hm (all modes)
    sampling.py compare FOLDER             compares the posteriors and evidences, and reweights the samples to the exact likelihood

The fiducial parameters are offset from the injection, and the data have noise.
"""
import json
import sys
import time

import bilby

from common import *

SAMPLED = ("chirp_mass", "mass_ratio", "chi_1", "luminosity_distance", "theta_jn", "time")


def problem(kind):
    frame = "geocent" if kind.endswith("geocent") else "H1"
    tkey = "H1_time" if frame == "H1" else "geocent_time"
    injection = dict(chirp_mass=28.0, mass_ratio=0.7, chi_1=0.1, chi_2=-0.1, luminosity_distance=900.0, theta_jn=0.7, phase=1.1, psi=0.7, ra=1.3, dec=-0.4)
    injection[tkey] = T0
    fiducial = dict(injection, chirp_mass=28.2, mass_ratio=0.6, chi_1=0.2, chi_2=0.0, ra=1.32, dec=-0.38)
    fiducial[tkey] += 3e-4
    U = bilby.core.prior.Uniform
    priors = bilby.core.prior.PriorDict(dict(injection))
    priors.update(chirp_mass=U(26, 30), mass_ratio=U(1 / 6, 1), chi_1=U(-0.99, 0.99), luminosity_distance=U(100, 3000), theta_jn=bilby.core.prior.Sine())
    priors[tkey] = U(T0 - 0.01, T0 + 0.01)
    settings = dict(detectors=("H1", "L1"), noise_seed=42, fmin=10)
    return frame, injection, fiducial, priors, settings


def make(kind):
    frame, injection, fiducial, _, settings = problem(kind)
    m = load(kind if kind in ("main", "upstream") else "branch", frame)
    if kind.startswith("exact"):
        return build(m.E, 2, injection, modes_to_activate=ALL_MODES if kind == "exact_hm" else [(2, 2)], **settings)
    if kind == "hm":
        return build(m.H, 2, injection, fiducial=fiducial, **settings)
    return build(m.R, 2, injection, fiducial=fiducial, epsilon=(0.5, 0.1), spacing=[1, 1, 100], spacing_times=[0.02, 0.05], **settings)


def run(kind, seed, folder):
    bilby.core.utils.setup_logger(log_level="ERROR")
    likelihood, priors = make(kind), problem(kind)[3]
    start = time.time()
    with quiet(), contextlib.redirect_stderr(io.StringIO()):
        result = bilby.run_sampler(likelihood, priors, sampler="dynesty", nlive=200, dlogz=0.1, sample="rwalk", walks=40, outdir=os.path.join(folder, f"dynesty_{kind}_{seed}"),
                                   label=kind, seed=seed, npool=1, resume=False, save=False, check_point_plot=False)
    names = [k for k in priors if not isinstance(priors[k], bilby.core.prior.DeltaFunction)]
    with open(os.path.join(folder, f"{kind}_{seed}.json"), "w") as f:
        json.dump(dict(kind=kind, seed=seed, log_evidence=result.log_evidence, error=result.log_evidence_err, evaluations=int(result.num_likelihood_evaluations),
                       seconds=time.time() - start, ln_l=result.posterior["log_likelihood"].tolist(), names=names, posterior={k: result.posterior[k].tolist() for k in problem(kind)[1]}), f)
    print(kind, seed, f"{time.time() - start:.0f} s, {len(result.posterior)} samples, {result.num_likelihood_evaluations} evaluations")


def js_divergence(a, b):
    """Jensen-Shannon divergence in bits between two sets of samples, from kernel density estimates."""
    from scipy.stats import gaussian_kde
    grid = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 300)
    p, q = (gaussian_kde(s)(grid) for s in (a, b))
    p, q = p / p.sum(), q / q.sum()
    kl = lambda u, v: np.sum(u * np.log2(np.where(u > 0, u, 1) / v), where=u > 0)
    return 0.5 * (kl(p, (p + q) / 2) + kl(q, (p + q) / 2))


def compare(folder):
    results = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json") and name[:-5].rsplit("_", 1)[-1].isdigit():
            r = json.load(open(os.path.join(folder, name)))
            results[r["kind"], r["seed"]] = r
    failures = 0
    for (kind, seed), r in results.items():
        geocent = kind.endswith("geocent")
        points = [dict(zip(r["posterior"], v)) for v in zip(*r["posterior"].values())]
        exact_kind = "exact_hm" if kind == "hm" else "exact_geocent" if geocent else "exact"
        text = f"{kind} seed {seed}: ln Z {r['log_evidence']:.2f} +- {r['error']:.2f}, {len(points)} samples, {r['evaluations']} evaluations in {r['seconds']:.0f} s"
        if not kind.startswith("exact"):
            # reweighting to the exact likelihood
            d = lnl(make(exact_kind), points) - lnl(make(kind), points)
            w = np.exp(d - d.max())
            efficiency = w.sum() ** 2 / (w ** 2).sum() / len(w)
            text += f"; exact - relative: median |d| {np.median(np.abs(d)):.1e}, max {np.abs(d).max():.1e}, reweighting efficiency {efficiency:.6f}"
            failures += bool(kind not in ("main", "upstream") and efficiency < 0.99)
        base = results.get((exact_kind, min(s for k, s in results if k == exact_kind))) if any(k == exact_kind for k, _ in results) else None
        if base is not None and base is not r:
            js = {k: js_divergence(np.array(r["posterior"][k]), np.array(base["posterior"][k])) for k in r["names"]}
            text += f"; JS divergence from the exact posterior (bits): " + ", ".join(f"{k} {v:.4f}" for k, v in js.items())
        print(text, flush=True)
    return failures


if __name__ == "__main__":
    if sys.argv[1] == "run":
        os.makedirs(sys.argv[4], exist_ok=True)
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        sys.exit(compare(sys.argv[2]) > 0)
