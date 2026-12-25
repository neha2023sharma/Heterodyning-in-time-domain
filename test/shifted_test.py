import importlib.util
import os
import unittest

import numpy as np
from heterodyning_td import (
    RelativeBinningTimeDomainGravitationalWaveTransient,
    ShiftedWaveformTimeDomainGravitationalWaveTransient,
    TimeDomainGravitationalWaveTransient,
    TimeDomainWaveformGenerator,
    inject_time_domain_signal,
)
from heterodyning_td.detector import get_time_domain_detector_response, place_time_domain_signal
from heterodyning_td.source import PRECESSING_APPROXIMANTS, TIDAL_APPROXIMANTS

from .utils import PARAMETERS, get_covariances, get_interferometers

PRECESSING = dict(a_1=0.6, a_2=0.5, tilt_1=1.1, tilt_2=0.7, phi_12=1.3, phi_jl=0.4)


def get_surrogate_path(name):
    if importlib.util.find_spec("gwsurrogate") is None:
        return ""
    import gwsurrogate

    return os.path.join(gwsurrogate.catalog.download_path(), f"{name}.h5")


def is_available(approximant):
    if approximant.startswith("NR"):
        return os.path.exists(get_surrogate_path(approximant))
    module = {"T": "EOBRun_module", "S": "pyseobnr", "I": "phenomxpy"}[approximant[0]]
    return importlib.util.find_spec(module) is not None


def get_setup(approximant):
    parameters = dict(PARAMETERS)
    arguments = dict(waveform_approximant=approximant, minimum_frequency=9.0, reference_frequency=20.0)
    if approximant in PRECESSING_APPROXIMANTS:
        del parameters["chi_1"], parameters["chi_2"]
        parameters.update(PRECESSING)
    if approximant == "NRHybSur2dq15":
        parameters["chi_2"] = 0.0
    if approximant.startswith("NRSur7dq4"):
        # These start 4300 total masses before the peak, which has to be before the data
        parameters["chirp_mass"] = 45.0
    if approximant in TIDAL_APPROXIMANTS:
        parameters.update(
            chirp_mass=1.2, chi_1=0.05, chi_2=0.02, luminosity_distance=20.0, lambda_1=400.0, lambda_2=700.0
        )
        arguments.update(minimum_frequency=60.0, reference_frequency=80.0)
    return parameters, TimeDomainWaveformGenerator(waveform_arguments=arguments)


class TestPlacement(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(400) / 400

    def signal(self, times):
        return np.exp(-0.5 * ((times - 0.5) / 0.04) ** 2) * np.cos(2 * np.pi * 30 * times)

    def test_shift_by_a_fraction_of_a_sample(self):
        for position in (0.0, 7.3, -20.6, 0.5):
            placed = place_time_domain_signal(self.signal(self.times), position, 400)
            np.testing.assert_allclose(placed, self.signal(self.times - position / 400), atol=1e-9)

    def test_nearest(self):
        placed = place_time_domain_signal(self.signal(self.times), 7.3, 400, "nearest")
        np.testing.assert_allclose(placed, self.signal(self.times - 7 / 400), atol=1e-9)

    def test_ends_are_cut(self):
        signal = np.arange(1.0, 6.0)
        np.testing.assert_array_equal(place_time_domain_signal(signal, 2, 4, "nearest"), [0, 0, 1, 2])
        np.testing.assert_array_equal(place_time_domain_signal(signal, -3, 4, "nearest"), [4, 5, 0, 0])
        np.testing.assert_array_equal(place_time_domain_signal(signal, 50, 4, "nearest"), 0)
        np.testing.assert_array_equal(place_time_domain_signal(signal, -50, 4), 0)

    def test_unknown_placement_raises(self):
        with self.assertRaises(ValueError):
            place_time_domain_signal(np.ones(4), 0, 4, "model_time")


class _ShiftedTest:
    # Largest difference of the signals relative to the peak, and of ln L
    signal_tolerance, likelihood_tolerance = 2e-3, 0.1

    def setUp(self):
        self.parameters, self.waveform_generator = get_setup(self.approximant)
        self.interferometers = get_interferometers(("H1", "V1"))

    def check_signal(self, parameters):
        for interferometer in self.interferometers:
            expected = get_time_domain_detector_response(interferometer, self.waveform_generator, parameters)
            signal = get_time_domain_detector_response(
                interferometer, self.waveform_generator, parameters, "fd_shift"
            )
            np.testing.assert_allclose(
                signal, expected, rtol=0, atol=self.signal_tolerance * np.max(np.abs(expected))
            )

    def test_signal(self):
        self.check_signal(self.parameters)

    def test_exchanged_objects(self):
        parameters = {
            key: value for key, value in self.parameters.items() if key not in ("chirp_mass", "mass_ratio")
        }
        parameters.update(mass_1=50.0, mass_2=70.0)
        if self.approximant == "NRHybSur2dq15":
            parameters.update(chi_1=0.0, chi_2=0.3)
        self.check_signal(parameters)

    def test_likelihoods_agree(self):
        inject_time_domain_signal(self.interferometers, self.parameters, self.waveform_generator, "fd_shift")
        arguments = self.interferometers, self.waveform_generator
        covariances = get_covariances(("H1", "V1"))
        shifted = ShiftedWaveformTimeDomainGravitationalWaveTransient(*arguments, noise_covariances=covariances)
        others = (
            TimeDomainGravitationalWaveTransient(*arguments, noise_covariances=covariances),
            RelativeBinningTimeDomainGravitationalWaveTransient(
                *arguments, noise_covariances=covariances, fiducial_parameters=self.parameters
            ),
        )
        rng = np.random.default_rng(3)
        changes = dict(chirp_mass=0.05, mass_ratio=0.02, theta_jn=0.1, phase=0.1, geocent_time=2e-4)
        if self.approximant in TIDAL_APPROXIMANTS:
            changes.update(chirp_mass=5e-5, geocent_time=5e-5)
        for _ in range(3):
            changed = {
                key: value + changes.get(key, 0) * rng.uniform(-1, 1) for key, value in self.parameters.items()
            }
            expected = shifted.log_likelihood_ratio(changed)
            for likelihood in others:
                self.assertAlmostEqual(
                    likelihood.log_likelihood_ratio(changed), expected, delta=self.likelihood_tolerance
                )


def _make_test(approximant):
    attributes = dict(approximant=approximant)
    if approximant == "TEOBResumS":
        # The peak of its amplitude has a small kink, so its time depends on the grid by up to about 1e-5 s. This is the
        # same as a change of geocent_time. The SNR is about 30 here.
        attributes.update(signal_tolerance=2e-2, likelihood_tolerance=1.0)
    if approximant in TIDAL_APPROXIMANTS:
        # It ends abruptly at the merger, see docs/usage.md
        attributes.update(signal_tolerance=0.6, likelihood_tolerance=2.0, test_exchanged_objects=None)
    test = type(f"Test{approximant}", (_ShiftedTest, unittest.TestCase), attributes)
    return unittest.skipUnless(is_available(approximant), f"needs the package or data of {approximant}")(test)


for _approximant in (
    "IMRPhenomT", "IMRPhenomTHM", "IMRPhenomTP", "IMRPhenomTPHM", "NRHybSur3dq8", "NRHybSur2dq15", "NRSur7dq4",
    "NRSur7dq4v2", "TEOBResumS", "TEOBResumSTidal", "SEOBNRv5HM", "SEOBNRv5PHM",
):
    globals()[f"Test{_approximant}"] = _make_test(_approximant)


@unittest.skipUnless(is_available("IMRPhenomT"), "needs phenomxpy")
class TestLikelihood(unittest.TestCase):
    def setUp(self):
        self.parameters, self.waveform_generator = get_setup("IMRPhenomTHM")
        self.interferometers = get_interferometers(("H1", "L1"))
        self.arguments = dict(noise_covariances=get_covariances(("H1", "L1")))

    def test_waveform_is_generated_once_for_all_interferometers(self):
        likelihood = ShiftedWaveformTimeDomainGravitationalWaveTransient(
            self.interferometers, self.waveform_generator, **self.arguments
        )
        generate, calls = likelihood.waveform_generator.native_strain, []
        likelihood.waveform_generator.native_strain = lambda *args: calls.append(1) or generate(*args)
        first = likelihood.log_likelihood_ratio(dict(self.parameters))
        self.assertEqual(len(calls), 1)
        other = likelihood.log_likelihood_ratio(dict(self.parameters, chirp_mass=30.0))
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(first, other)
        self.assertEqual(likelihood.log_likelihood_ratio(dict(self.parameters)), first)

    def test_unknown_placement_raises(self):
        with self.assertRaises(ValueError):
            ShiftedWaveformTimeDomainGravitationalWaveTransient(
                self.interferometers, self.waveform_generator, placement="model_time", **self.arguments
            )

    def test_mode_array(self):
        for modes in ([(2, 2)], [(3, 3), (2, 1)]):
            waveform_generator = TimeDomainWaveformGenerator(waveform_arguments=dict(
                waveform_approximant="IMRPhenomTHM", mode_array=modes, minimum_frequency=9.0, reference_frequency=20.0
            ))
            expected, signal = (
                get_time_domain_detector_response(
                    self.interferometers[0], waveform_generator, self.parameters, placement
                )
                for placement in (None, "fd_shift")
            )
            np.testing.assert_allclose(signal, expected, rtol=0, atol=2e-3 * np.max(np.abs(expected)))


del _approximant
