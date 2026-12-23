#!/usr/bin/env python
# coding: utf-8
"""
Regression test of waveform_backend="lalsimulation": every output must be bit-identical to that of the classes
of another checkout which call lalsimulation directly (main before the backends were added). It needs the modified lalsuite.

python tests/compare_with_main.py OTHER_CHECKOUT/Relative_binning_class waveforms|likelihoods NUMBER [SEED]
"""
import contextlib
import io
import sys
import warnings
from collections import Counter
import numpy as np
from comparison_tools import (
    ALL_MODES,
    INJECTION,
    Detector,
    draw_parameters,
    inverse_covariance,
    load_classes,
)

warnings.filterwarnings("ignore")
RELATIVE = {
    "Relative_22_H1_frame": "RelativeBinningTimeDomainH1detectorframe",
    "Relative_22_geocent_time": "RelativeBinningTimeDomainGeocentTimeFrame",
}
HIGHER_MODES = {"Relative_HM": "RelativeBinningLikelihoodHM"}
EXACT = {
    "Exact_H1_frame": "ExactLikelihoodTimeDomainH1detectorframe",
    "Exact_geocent_time": "ExactLikelihoodTimeDomainGeocentTimeFrame",
}


def differences(a, b, path=""):
    """
    Paths at which two nested structures are not bit-identical, and the number of values compared.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return [path + ".keys"], 0
        pairs = [(a[k], b[k], f"{path}[{k}]") for k in a]
    elif isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == len(b):
        pairs = [(p, q, f"{path}[{i}]") for i, (p, q) in enumerate(zip(a, b))]
    elif isinstance(a, (np.ndarray, float, int, complex, np.generic)):
        p, q = np.asarray(a), np.asarray(b)
        same = p.dtype == q.dtype and p.shape == q.shape and p.tobytes() == q.tobytes()
        return ([] if same else [path]), p.size
    else:
        return ([] if a is b or a == b else [path]), 1
    results = [differences(*pair) for pair in pairs]
    return sum((r[0] for r in results), []), sum(r[1] for r in results)


def run(function, *args, **kwargs):
    """Result of a call, or the type of its exception."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*args, **kwargs)
    except Exception as error:
        return "raised " + type(error).__name__


def random_times(rng):
    kind = rng.choice(["segment", "irregular", "edges", "single"], p=[0.4, 0.3, 0.25, 0.05])
    if kind == "segment":
        end, rate = rng.uniform(-0.1, 0.5), rng.choice([1024.0, 2048.0, 4096.0])
        return np.arange(end - rng.choice([0.25, 0.5, 1, 2, 4]), end, 1 / rate)
    if kind == "irregular":
        return np.sort(rng.uniform(-10, 0.5, rng.integers(2, 800)))
    if kind == "edges":
        early = -np.geomspace(rng.uniform(1, 500), 1e-4, rng.integers(10, 400))
        return np.concatenate((early, np.linspace(0, rng.uniform(0.01, 0.5), rng.integers(2, 200))))
    return rng.uniform(-5, 0.2, 1)


def random_modes(rng):
    chosen = [mode for mode in ALL_MODES if rng.uniform() < 0.5]
    return chosen or [ALL_MODES[rng.integers(5)]]


def compare_waveforms(old, new, number, rng):
    count = Counter()
    failures = []
    backend = run(sys.modules["Waveform_backends"].get_waveform_backend, "lalsimulation")
    for i in range(number):
        parameters = draw_parameters(rng)
        if i % 10 == 0:
            parameters["mass_ratio"] = 1.0
        fmin = rng.uniform(5, 30)
        fref = rng.choice([fmin, fmin * rng.uniform(0.3, 1), fmin * rng.uniform(1, 4)])
        times, dT = random_times(rng), 1 / rng.choice([2048.0, 4096.0, 16384.0])
        modes = random_modes(rng)
        for module, name in {**RELATIVE, **EXACT, **HIGHER_MODES}.items():
            objects = []
            for classes in (old, new):
                likelihood_class = getattr(classes[module], name)
                likelihood = likelihood_class.__new__(likelihood_class)
                likelihood.fmin, likelihood.fref = fmin, fref
                likelihood.modes_to_activate = modes
                likelihood.waveform_backend = backend
                objects.append(likelihood)
            methods = [("waveform", {})]
            if module in RELATIVE:
                methods += [("waveform_22_modes", {}), ("waveform_22_modes_fiducial", {})]
            else:
                run(objects[0].create_lalparams_with_modes)
            if module in HIGHER_MODES:
                methods += [("waveform_lm_modes", dict(truncate=truncate)) for truncate in (True, False)]
            for method, arguments in methods:
                a, b = (run(getattr(o, method), parameters, times, dT=dT, **arguments) for o in objects)
                different, size = differences(a, b)
                count["calls"] += 1
                count["values"] += size
                count["both raise"] += isinstance(a, str)
                if different:
                    failures.append((i, name, method, parameters, fmin, fref))
    return count, failures


def compare_likelihoods(old, new, number, rng):
    count = Counter()
    failures = []
    ignored = {"waveform_backend", "lalParams", "lalParams_positive_m", "Detectors_list"}
    for i in range(number):
        duration = float(rng.choice([0.5, 1.0]))
        names = [("H1",), ("H1", "L1"), ("H1", "L1", "V1")][rng.integers(3)]
        x, y = inverse_covariance(duration, names)
        injection = draw_parameters(rng, chirp_mass=(8, 80))
        fiducial = dict(injection, chirp_mass=injection["chirp_mass"] * (1 + 1e-3 * rng.normal()))
        n = int(duration * 4096)
        noise = {k: rng.choice([0, 1]) * 1e-22 * rng.normal(size=n) for k in names}
        fmin = rng.uniform(5, 25)
        end = rng.choice([0.05, 0.15, 0.3])
        common = dict(
            time=end - duration + np.arange(n) / 4096.0,
            Detectors_list={k: Detector(k) for k in names},
            injection_parameters=injection,
            x=x,
            y=y,
            Noise=noise,
            fmin=fmin,
            fref=fmin * rng.choice([0.7, 1, 2]),
        )
        given_data = {k: 1e-22 * rng.normal(size=n) for k in names} if i % 4 == 3 else {}
        settings = dict(
            fiducial_parameters=fiducial,
            epsilon_array_per_detector={k: rng.uniform([1, 0.3], [5, 2]) for k in names},
            spacing=np.array([rng.integers(3, 12), rng.integers(5, 20), rng.integers(40, 120)]),
            spacing_times=np.array([0.02, 0.05]) * rng.uniform(0.5, 2),
            time_split_per_detector={k: -rng.uniform(0.02, 0.15) for k in names},
        )
        steps = [
            {key: rng.normal() for key in ("chirp_mass", "mass_ratio", "chi_1", "phase", "ra", "time")}
            for _ in range(8)
        ]
        cases = [(module, name, settings) for module, name in RELATIVE.items()]
        cases += [(module, name, dict(modes_to_activate=random_modes(rng))) for module, name in EXACT.items()]
        cases += [
            (module, name, dict(settings, frame=frame, modes_to_activate=random_modes(rng)))
            for module, name in HIGHER_MODES.items()
            for frame in ("H1", "geocent")
        ]
        cases += [
            (module, "Set_Fiducial_parameters", dict(fiducial_parameters=fiducial, priors={}))
            for module in RELATIVE
        ]
        for module, name, arguments in cases:
            pair = []
            for classes, extra in ((old, {}), (new, {"waveform_backend": "lalsimulation"})):
                data = {k: v.copy() for k, v in given_data.items()}
                likelihood = run(getattr(classes[module], name), Data_list=data, **common, **arguments, **extra)
                if isinstance(likelihood, str):
                    pair.append(likelihood)
                    continue
                result = {k: v for k, v in vars(likelihood).items() if k not in ignored}
                result["SNR"] = likelihood.compute_SNR_TD_and_waveform_data()
                result["noise"] = likelihood.noise_log_likelihood()
                result["log_likelihood"] = []
                for step in steps:
                    parameters = dict(injection)
                    parameters["chirp_mass"] *= 1 + 2e-3 * step["chirp_mass"]
                    parameters["mass_ratio"] = min(1, parameters["mass_ratio"] * (1 + 0.02 * step["mass_ratio"]))
                    parameters["chi_1"] = np.clip(parameters["chi_1"] + 0.02 * step["chi_1"], -0.99, 0.99)
                    parameters["phase"] += 0.1 * step["phase"]
                    parameters["ra"] += 0.01 * step["ra"]
                    for key in ("H1_time", "geocent_time"):
                        parameters[key] += 3e-4 * step["time"]
                    result["log_likelihood"] += [likelihood.log_likelihood_ratio(parameters), likelihood.log_likelihood(parameters)]
                pair.append(result)
            different, size = differences(*pair)
            count["likelihood objects"] += 1
            count["values"] += size
            count["both raise"] += isinstance(pair[0], str)
            if different:
                failures.append((i, name, different[:5], pair[0] if isinstance(pair[0], str) else ""))
    return count, failures


if __name__ == "__main__":
    other_directory, what, number = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    with contextlib.redirect_stdout(io.StringIO()):
        old, new = load_classes(other_directory), load_classes()
    compare = {"waveforms": compare_waveforms, "likelihoods": compare_likelihoods}[what]
    count, failures = compare(old, new, number, np.random.default_rng(seed))
    print(what, "seed", seed, dict(count), "different:", len(failures))
    for failure in failures[:10]:
        print("  ", failure)
    sys.exit(bool(failures))
