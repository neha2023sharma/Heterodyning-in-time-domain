#!/usr/bin/env python
# coding: utf-8
"""
Compares phenomxpy with the modified lalsuite for random parameters over the full prior.

python tests/compare_waveform_backends.py NUMBER [SEED] [OUTPUT.npz]
"""
import contextlib
import io
import sys
import warnings
from collections import Counter
import numpy as np
from comparison_tools import ALL_MODES, CLASS_DIRECTORY, draw_parameters

sys.path.insert(0, CLASS_DIRECTORY)
from Waveform_backends import LALSimulationBackend, PhenomxpyBackend

warnings.filterwarnings("ignore")
MTSUN = 4.925490947641267e-06
DT = 1 / 4096.0
SETS = ("general", "equal masses", "high spin", "low mass", "high mass")


def draw(rng, i):
    """
    Parameters for draw i. Half of them cover the full prior, the others its corners.
    """
    name = SETS[max(0, i % 8 - 3)]
    if name == "low mass":
        return name, draw_parameters(rng, chirp_mass=(0.9, 3.0))
    if name == "high mass":
        return name, draw_parameters(rng, chirp_mass=(80.0, 200.0))
    parameters = draw_parameters(rng)
    if name == "equal masses":
        parameters["mass_ratio"] = 1.0
        if i % 16 >= 8:
            parameters["chi_2"] = parameters["chi_1"]
    if name == "high spin":
        parameters["chi_1"], parameters["chi_2"] = 0.99 * rng.choice([-1, 1], 2)
    return name, parameters


def which_raise(parameters, fmin, fref, backends):
    """
    Names of the backends that raise an error, and the messages.
    """
    errors = {}
    for backend in backends:
        try:
            backend.mode_22(parameters, np.linspace(-0.1, 0.1, 10), fmin, fref, DT)
        except (RuntimeError, ValueError) as error:
            errors[backend.name] = str(error)
    return errors


def compare(parameters, fmin, fref, phenomxpy, lalsimulation):
    M = MTSUN * parameters["chirp_mass"] * (1 + parameters["mass_ratio"]) ** 1.2 / parameters["mass_ratio"] ** 0.6
    # The model is needed only to choose times that cover the start and the end of the waveform
    phenomxpy.mode_22(parameters, np.zeros(1), fmin, fref, DT)
    tmin = -phenomxpy._model.pWF.tmin * M
    times = np.concatenate(
        (-np.geomspace(1.5 * tmin, 1e-3 * M, 1500), np.linspace(0, 700 * M, 700))
    )
    a, b = (backend.mode_22(parameters, times, fmin, fref, DT) for backend in (phenomxpy, lalsimulation))
    zero_a, zero_b = a == 0, b == 0
    early, late = times < 0, times >= 0
    result = dict(
        start_differs=np.sum(zero_a[early] != zero_b[early]),
        end_differs=np.sum(zero_a[late] != zero_b[late]),
        duration=tmin,
    )
    full = [backend.mode_22(parameters, times, fmin, fref, DT, truncate=False) for backend in (phenomxpy, lalsimulation)]
    result["untruncated_zeros"] = sum(np.sum(h == 0) for h in full)
    # Phase and amplitude where the waveform is not negligible
    used = ~zero_a & ~zero_b & (np.abs(b) > 1e-3 * np.max(np.abs(b)))
    phase = np.unwrap(np.angle(a[used] * np.conj(b[used])))
    offset = phase[np.argmin(np.abs(times[used]))]
    result["phase_offset"] = np.angle(np.exp(1j * offset))
    result["phase_error"] = np.max(np.abs(phase - offset))
    result["amplitude_error"] = np.max(np.abs(np.abs(a[used] / b[used]) - 1))
    # All modes. The offset of the 22 mode is a shift in phase, known up to half a turn.
    weights = np.sqrt(np.gradient(times)) * (~zero_a & ~zero_b)
    reference = weights * lalsimulation.strain(parameters, times, fmin, fref, DT, modes=ALL_MODES)
    errors = []
    for half_turn in (0, np.pi):
        shifted = dict(parameters, phase=parameters["phase"] + offset / 2 + half_turn)
        h = weights * phenomxpy.strain(shifted, times, fmin, fref, DT, modes=ALL_MODES)
        errors.append(np.linalg.norm(h - reference) / np.linalg.norm(reference))
    result["strain_error"] = min(errors)
    return result


if __name__ == "__main__":
    number = int(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = np.random.default_rng(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        backends = PhenomxpyBackend(), LALSimulationBackend()
    rows, errors = [], []
    for i in range(number):
        name, parameters = draw(rng, i)
        fmin = rng.uniform(5, 30)
        fref = fmin * rng.choice([1, rng.uniform(1, 4)])
        raised = which_raise(parameters, fmin, fref, backends)
        if raised:
            errors.append(dict(parameters, set=name, fmin=fmin, fref=fref, raised=" and ".join(raised), message=raised.get("phenomxpy", "")))
            continue
        result = compare(parameters, fmin, fref, *backends)
        rows.append(dict(parameters, set=name, fmin=fmin, fref=fref, **result))
    data = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    if len(sys.argv) > 3:
        raised = {f"raised_{key}": np.array([error[key] for error in errors]) for key in (errors or [{}])[0]}
        np.savez(sys.argv[3], **data, **raised)
    print(f"seed {seed}: {len(rows)} draws compared, {len(errors)} raised")
    for name, count in Counter(error["raised"] for error in errors).items():
        chosen = [error for error in errors if error["raised"] == name]
        print(f"   by {name}: {count}, chirp mass from {min(e['chirp_mass'] for e in chosen):.0f}, e.g. {chosen[0]['message']!r}")
    for name in SETS:
        used = data["set"] == name
        print(f"{name} ({used.sum()} draws, durations up to {data['duration'][used].max():.0f} s)")
        for key in ("phase_error", "amplitude_error", "strain_error"):
            values = data[key][used]
            print(f"   {key}: median {np.median(values):.1e}, 99% {np.quantile(values, 0.99):.1e}, max {values.max():.1e}")
        for key in ("start_differs", "end_differs", "untruncated_zeros"):
            print(f"   {key}: at most {data[key][used].max()} samples, in {np.sum(data[key][used] > 0)} draws")
