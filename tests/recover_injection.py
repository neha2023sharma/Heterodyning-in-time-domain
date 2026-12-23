#!/usr/bin/env python
# coding: utf-8
"""
Samples a zero-noise injection with the relative likelihood in the H1 frame and compares the posterior with the injected values.

python tests/recover_injection.py DATA_BACKEND TEMPLATE_BACKEND OUTPUT.npz [CLASS_DIRECTORY]

The backends are "phenomxpy" or "lalsimulation". With the directory of another checkout (main), its classes are used for
both, without the argument waveform_backend.
"""
import contextlib
import io
import os
import sys
import tempfile
import warnings
import bilby
import numpy as np
from bilby.core.prior import PriorDict, Uniform
from comparison_tools import INJECTION, Detector, inverse_covariance, load_classes

warnings.filterwarnings("ignore")
# Low enough in total mass times fref that the reference phases of the two backends differ
PARAMETERS = dict(INJECTION, chirp_mass=10.0, mass_ratio=0.7, luminosity_distance=250.0)
WIDTHS = dict(chirp_mass=0.02, mass_ratio=0.3, chi_1=0.4, phase=np.pi / 2, H1_time=2e-3)
FMIN = FREF = 10


def make_likelihood(classes, backend, data):
    times = np.arange(-1.5, 0.5, 1 / 4096.0)
    x, y = inverse_covariance(2, ("H1", "L1"))
    arguments = {} if backend is None else dict(waveform_backend=backend)
    with contextlib.redirect_stdout(io.StringIO()):
        return classes["Relative_22_H1_frame"].RelativeBinningTimeDomainH1detectorframe(
            time=times,
            Detectors_list={k: Detector(k) for k in x},
            fiducial_parameters=PARAMETERS,
            injection_parameters=PARAMETERS,
            Data_list=data,
            x=x,
            y=y,
            Noise={k: 0 for k in x},
            fmin=FMIN,
            fref=FREF,
            # Coarser bins than the default, for speed
            epsilon_array_per_detector={k: np.array([1.5, 0.4]) for k in x},
            spacing=np.array([3, 10, 100]),
            spacing_times=np.array([0.02, 0.05]),
            **arguments
        )


if __name__ == "__main__":
    data_backend, template_backend, output = sys.argv[1:4]
    with contextlib.redirect_stdout(io.StringIO()):
        classes = load_classes(*sys.argv[4:5])
    if len(sys.argv) > 4:
        data_backend = template_backend = None
    likelihood = make_likelihood(classes, data_backend, {})
    if template_backend != data_backend:
        likelihood = make_likelihood(classes, template_backend, likelihood.Data_list)
    snr = likelihood.compute_SNR_TD_and_waveform_data()[1]
    print(f"SNR {snr:.3f}, log likelihood ratio at the injected values {likelihood.log_likelihood_ratio(PARAMETERS):.3f}")
    priors = PriorDict(dict(PARAMETERS))
    for key, width in WIDTHS.items():
        low, high = PARAMETERS[key] - width, PARAMETERS[key] + width
        priors[key] = Uniform(low, min(high, 1.0) if key == "mass_ratio" else high, key)
    # bilby ignores its argument seed for dynesty
    bilby.core.utils.random.seed(3)
    with tempfile.TemporaryDirectory() as directory:
        result = bilby.run_sampler(
            likelihood, priors, sampler="dynesty", nlive=150, dlogz=0.5, sample="acceptance-walk", naccept=5, rstate=np.random.default_rng(3),
            outdir=directory, label="recovery", resume=False, plot=False, save=False,
        )
    posterior = {key: result.posterior[key].values for key in (*WIDTHS, "log_likelihood")}
    np.savez(output, snr=snr, log_evidence=result.log_evidence, **posterior)
    print(f"{result.num_likelihood_evaluations} evaluations, log evidence {result.log_evidence:.3f} +- {result.log_evidence_err:.3f}")
    for key in WIDTHS:
        difference = posterior[key] - PARAMETERS[key]
        print(f"{key} - injected: {np.mean(difference):+.3g} +- {np.std(difference):.2g}")
