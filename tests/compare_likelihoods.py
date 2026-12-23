#!/usr/bin/env python
# coding: utf-8
"""
Relative against exact log likelihood with each waveform backend, and the log likelihoods of the backends against each other,
for zero-noise injections. The bins have the default settings. It needs the modified lalsuite.
With `hm`, the likelihoods have all the modes of IMRPhenomTHM instead of the 22 mode only.

python tests/compare_likelihoods.py [H1|geocent] [hm] [CONFIGURATION ...] [OUTPUT.npz]
"""
import contextlib
import io
import sys
import warnings
import numpy as np
from comparison_tools import ALL_MODES, CLASS_DIRECTORY, INJECTION, Detector, inverse_covariance

sys.path.insert(0, CLASS_DIRECTORY)
from exact import ExactLikelihoodTimeDomain
from relative_binning import RelativeBinningLikelihood22
from Relative_HM import RelativeBinningLikelihoodHM

warnings.filterwarnings("ignore")
HL, HLV = ("H1", "L1"), ("H1", "L1", "V1")
# Changes to INJECTION, duration, detectors, fmin, fref, and the offset of the fiducial chirp mass in units of its width
CONFIGURATIONS = {
    "default": ({}, 2, HLV, 10, 20, 0),
    "fiducial offset": ({}, 2, HL, 10, 20, 1),
    "fref=fmin": ({}, 2, HL, 10, 10, 0),
    "low mass ratio": (dict(chirp_mass=20.0, mass_ratio=0.2), 2, HL, 15, 20, 0),
    "high spin": (dict(chi_1=0.95, chi_2=0.9), 2, HL, 10, 20, 0),
    "anti-aligned": (dict(chi_1=-0.9, chi_2=-0.8), 2, HL, 10, 20, 0),
    "high mass": (dict(chirp_mass=70.0, luminosity_distance=2000.0), 2, HL, 8, 10, 0),
    "edge-on": (dict(theta_jn=1.5, luminosity_distance=150.0), 2, HL, 10, 20, 0),
    "loud": (dict(luminosity_distance=80.0), 2, HL, 10, 20, 0),
    "chirp mass 15, 4 s": (dict(chirp_mass=15.0), 4, ("H1",), 10, 20, 0),
    "starts in the segment": ({}, 2, HL, 20, 20, 0),
}
NUMBER = 100


def phase_offset(exact, times, parameters):
    """
    Phase of the 22 mode of phenomxpy relative to that of lalsimulation.
    """
    h = {name: likelihood.waveform_backend.mode_22(parameters, times, likelihood.fmin, likelihood.fref, 1 / 4096.0) for name, likelihood in exact.items()}
    return np.angle(np.vdot(h["lalsimulation"], h["phenomxpy"]))


def compare(name, frame="H1", higher_modes=False):
    change, duration, detectors, fmin, fref, fiducial_offset = CONFIGURATIONS[name]
    injection = dict(INJECTION, **change)
    x, y = inverse_covariance(duration, detectors)
    times = np.arange(-duration + 0.5, 0.5, 1 / 4096.0)
    arguments = dict(
        time=times,
        Detectors_list={k: Detector(k) for k in detectors},
        injection_parameters=injection,
        Data_list={},
        x=x,
        y=y,
        Noise={k: 0 for k in detectors},
        fmin=fmin,
        fref=fref,
        frame=frame,
    )
    exact, relative = {}, {}
    relative_class = RelativeBinningLikelihoodHM if higher_modes else RelativeBinningLikelihood22
    modes = ALL_MODES if higher_modes else [(2, 2)]
    width = None
    for backend in ("phenomxpy", "lalsimulation"):
        with contextlib.redirect_stdout(io.StringIO()):
            exact[backend] = ExactLikelihoodTimeDomain(waveform_backend=backend, modes_to_activate=modes, **arguments)
            if width is None:
                snr = exact[backend].compute_SNR_TD_and_waveform_data()[1]
                width = 1.2e-3 * injection["chirp_mass"] ** (8 / 3) / snr
            fiducial = dict(injection, chirp_mass=injection["chirp_mass"] + fiducial_offset * width)
            relative[backend] = relative_class(
                fiducial_parameters=fiducial, waveform_backend=backend, **arguments
            )
    rng = np.random.default_rng(5)
    offset_injection = phase_offset(exact, times, injection)
    rows = []
    for i in range(NUMBER):
        # The injection, then parameters at distances of about 0.02 to 5 posterior widths
        scale = 0 if i == 0 else 10 ** rng.uniform(-1.7, 0.7)
        g = scale * rng.normal(size=8)
        parameters = dict(
            injection,
            chirp_mass=injection["chirp_mass"] + width * g[0],
            mass_ratio=np.clip(injection["mass_ratio"] + 0.01 * g[1], 1 / 6, 1),
            chi_1=np.clip(injection["chi_1"] + 0.01 * g[2], -0.99, 0.99),
            chi_2=np.clip(injection["chi_2"] + 0.01 * g[3], -0.99, 0.99),
            theta_jn=injection["theta_jn"] + 0.03 * g[4],
            phase=injection["phase"] + 0.03 * g[5],
            ra=injection["ra"] + 0.003 * g[6],
            H1_time=injection["H1_time"] + 1e-4 * g[7],
            geocent_time=injection["geocent_time"] + 1e-4 * g[7],
        )
        # phenomxpy with the phase shifted by the change of the reference phase between the injection and these parameters
        offset = phase_offset(exact, times, parameters) - offset_injection
        offset = np.angle(np.exp(1j * offset))
        aligned = dict(parameters, phase=parameters["phase"] + offset / 2)
        row = [offset]
        for likelihood, point in (
            (exact["phenomxpy"], parameters),
            (relative["phenomxpy"], parameters),
            (exact["lalsimulation"], parameters),
            (relative["lalsimulation"], parameters),
            (exact["phenomxpy"], aligned),
        ):
            row.append(likelihood.log_likelihood_ratio(point))
        rows.append(row)
    return snr, np.array(rows)


if __name__ == "__main__":
    frame = "geocent" if "geocent" in sys.argv else "H1"
    higher_modes = "hm" in sys.argv
    names = [name for name in sys.argv[1:] if name in CONFIGURATIONS]
    output = {}
    for name in names or CONFIGURATIONS:
        snr, rows = compare(name, frame, higher_modes)
        offset, exact_p, relative_p, exact_l, relative_l, aligned_p = rows.T
        output[name] = rows
        near = exact_l > exact_l[0] - 15
        largest = lambda values: f"{np.max(np.abs(values)[near]):.3g}"
        print(
            f"{name}, {'all modes' if higher_modes else '22 mode'}, {frame} frame: SNR {snr:.0f}, {near.sum()} of {len(rows)} within 15 of the peak. Largest |difference| of these: "
            f"relative - exact {largest(relative_p - exact_p)} (phenomxpy), {largest(relative_l - exact_l)} (lalsimulation); "
            f"phenomxpy - lalsimulation {largest(exact_p - exact_l)}, with the phase aligned {largest(aligned_p - exact_l)}. "
            f"At the injection: relative - exact {relative_p[0] - exact_p[0]:+.2g} (phenomxpy), {relative_l[0] - exact_l[0]:+.2g} (lalsimulation)",
            flush=True,
        )
    if sys.argv[-1].endswith(".npz"):
        np.savez(sys.argv[-1], **output)
