#!/usr/bin/env python
# coding: utf-8
"""
Inputs for the comparison scripts in this folder: detectors, noise, random parameters and the likelihood classes of a checkout.
"""
import importlib
import os
import sys
import numpy as np
import bilby
import lal
from scipy.linalg import solve_toeplitz

CLASS_DIRECTORY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "Relative_binning_class"
)
MODULES = (
    "Exact_H1_frame",
    "Exact_geocent_time",
    "Relative_22_H1_frame",
    "Relative_22_geocent_time",
    "Relative_HM",
)
ALL_MODES = [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)]
INJECTION = dict(
    chirp_mass=28.0,
    mass_ratio=0.8,
    chi_1=0.3,
    chi_2=-0.2,
    luminosity_distance=400.0,
    theta_jn=0.7,
    phase=1.1,
    psi=0.6,
    ra=1.3,
    dec=-0.4,
    H1_time=1126259462.4,
    geocent_time=1126259462.4,
)


class Detector:
    """Detector with the methods of pycbc.detector.Detector that the likelihood classes use, computed with lal."""

    def __init__(self, name):
        self.name = name

    @property
    def detector(self):
        return lal.cached_detector_by_prefix[self.name]

    def time_delay_from_earth_center(self, right_ascension, declination, t_gps):
        return lal.TimeDelayFromEarthCenter(
            self.detector.location, right_ascension, declination, lal.LIGOTimeGPS(t_gps)
        )

    def time_delay_from_detector(self, other_detector, right_ascension, declination, t_gps):
        return lal.ArrivalTimeDiff(
            self.detector.location,
            other_detector.detector.location,
            right_ascension,
            declination,
            lal.LIGOTimeGPS(t_gps),
        )

    def antenna_pattern(self, right_ascension, declination, polarization, t_gps):
        gmst = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(t_gps))
        return lal.ComputeDetAMResponse(
            self.detector.response, right_ascension, declination, polarization, gmst
        )


def load_classes(directory=CLASS_DIRECTORY):
    """
    Import the likelihood modules of a checkout, so that those of several checkouts can be used in one process.
    """
    for name in MODULES + ("base", "exact", "relative_binning", "Spline_summary_data", "Waveform_backends"):
        sys.modules.pop(name, None)
    sys.path.insert(0, directory)
    try:
        # Older checkouts do not have Relative_HM.py
        names = [name for name in MODULES if os.path.exists(os.path.join(directory, name + ".py"))]
        return {name: importlib.import_module(name) for name in names}
    finally:
        sys.path.remove(directory)


_noise = {}


def inverse_covariance(duration, detectors, sampling_frequency=4096):
    """
    First and last columns x and y of the inverse noise covariance matrix, from the design sensitivities in bilby.
    """
    x, y = {}, {}
    for name in detectors:
        if (duration, name) not in _noise:
            interferometer = bilby.gw.detector.get_empty_interferometer(name)
            interferometer.minimum_frequency = 0
            frequency = np.arange(0, sampling_frequency / 2 + 1 / 64, 1 / 64)
            psd = interferometer.power_spectral_density.get_power_spectral_density_array(frequency)
            undefined = ~np.isfinite(psd) | (frequency < 20)
            psd[undefined] = 0
            psd[undefined] = psd.max()
            acf = 0.5 * np.fft.irfft(psd) * sampling_frequency
            n = int(duration * sampling_frequency)
            _noise[duration, name] = solve_toeplitz(acf[:n], np.eye(1, n)[0])
        x[name] = _noise[duration, name]
        y[name] = x[name][::-1]
    return x, y


def draw_parameters(rng, chirp_mass=(1.2, 120.0), minimum_mass_ratio=1 / 6, maximum_spin=0.99):
    """
    Random parameters: log-uniform chirp mass, uniform mass ratio and spins, isotropic orientation and sky position.
    """
    return dict(
        chirp_mass=np.exp(rng.uniform(*np.log(chirp_mass))),
        mass_ratio=rng.uniform(minimum_mass_ratio, 1),
        chi_1=rng.uniform(-maximum_spin, maximum_spin),
        chi_2=rng.uniform(-maximum_spin, maximum_spin),
        luminosity_distance=np.exp(rng.uniform(np.log(10), np.log(5000))),
        theta_jn=np.arccos(rng.uniform(-1, 1)),
        phase=rng.uniform(0, 2 * np.pi),
        psi=rng.uniform(0, np.pi),
        ra=rng.uniform(0, 2 * np.pi),
        dec=np.arcsin(rng.uniform(-1, 1)),
        H1_time=INJECTION["H1_time"],
        geocent_time=INJECTION["geocent_time"],
    )
