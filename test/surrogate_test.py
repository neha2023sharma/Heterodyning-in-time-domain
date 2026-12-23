import os
import pickle
import unittest

import numpy as np
from heterodyning_td import (
    RelativeBinningTimeDomainGravitationalWaveTransient,
    TimeDomainGravitationalWaveTransient,
    TimeDomainWaveformGenerator,
    inject_time_domain_signal,
)
from heterodyning_td.likelihood.relative import get_scaled_modes
from heterodyning_td.source import get_mode_array, phenomt_binary_black_hole, phenomt_binary_black_hole_modes
from heterodyning_td.surrogates import SOLAR_MASS_IN_SECONDS, SURROGATE_MODES
from heterodyning_td.waveform_backends import get_waveform_backend

from .utils import PARAMETERS, get_covariances, get_interferometers

APPROXIMANT = "NRHybSur3dq8"
SOURCE_PARAMETERS = dict(
    mass_1=40.0, mass_2=25.0, chi_1=0.3, chi_2=-0.2, luminosity_distance=400.0, theta_jn=0.8, phase=0.6
)
ARGUMENTS = dict(waveform_approximant=APPROXIMANT, minimum_frequency=10.0, reference_frequency=15.0)


def surrogate_is_available(name):
    try:
        import gwsurrogate
    except ImportError:
        return False
    return os.path.exists(os.path.join(gwsurrogate.catalog.download_path(), f"{name}.h5"))


class TestWithoutSurrogateData(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(get_mode_array(APPROXIMANT), SURROGATE_MODES[APPROXIMANT])
        self.assertEqual(get_mode_array(APPROXIMANT, [(2, 2), (2, -2), (2, 0)]), [(2, 2), (2, 0)])
        with self.assertRaises(ValueError):
            get_mode_array("NRHybSur2dq15", [(2, 0)])

    def test_approximant_determines_the_backend(self):
        self.assertEqual(get_waveform_backend(approximant="IMRPhenomT").name, "phenomxpy")
        with self.assertRaises(ValueError):
            get_waveform_backend("phenomxpy", APPROXIMANT)
        with self.assertRaises(ValueError):
            get_waveform_backend("gwsurrogate", "IMRPhenomT")

    def test_scaled_modes_after_the_end_of_the_waveform(self):
        h22 = np.exp(-0.3j * np.arange(50)) * np.linspace(1, 0.1, 50)
        h22[40:] = 0
        scaled = get_scaled_modes(h22, [(2, 2), (2, 0), (4, 4)])
        np.testing.assert_allclose(scaled[0, :40], h22[:40], atol=1e-12)
        np.testing.assert_allclose(scaled[2, :40], h22[:40] ** 2 / np.abs(h22[:40]), atol=1e-12)
        np.testing.assert_allclose(np.abs(scaled[:, 40:]), np.abs(h22[39]))
        np.testing.assert_allclose(scaled[1].imag, 0)


@unittest.skipUnless(surrogate_is_available(APPROXIMANT), f"needs gwsurrogate and the data of {APPROXIMANT}")
class TestNRHybSur3dq8(unittest.TestCase):
    def test_agrees_with_gwsurrogate(self):
        import gwsurrogate

        total_mass = SOURCE_PARAMETERS["mass_1"] + SOURCE_PARAMETERS["mass_2"]
        # gwsurrogate needs the time of the reference frequency and times before the end of the surrogate
        times = np.arange(-6, 130 * total_mass * SOLAR_MASS_IN_SECONDS, 1 / 16384)
        modes = phenomt_binary_black_hole_modes(times, **SOURCE_PARAMETERS, truncate=False, **ARGUMENTS)
        arguments = dict(
            q=1.6, chiA0=[0, 0, 0.3], chiB0=[0, 0, -0.2], M=total_mass, dist_mpc=400.0, f_low=5.0, f_ref=15.0,
            units="mks",
        )
        surrogate = gwsurrogate.LoadSurrogate(APPROXIMANT)
        expected = surrogate(times=times.copy(), **arguments)[1]
        peak = np.max(np.abs(expected[2, 2]))
        # The phase of gwsurrogate is zero at the time closest to the reference frequency, and not exactly at it
        offset = np.angle(np.vdot(modes[2, 2], expected[2, 2]))
        self.assertLess(abs(offset), 0.01)
        for (ell, m), mode in modes.items():
            np.testing.assert_allclose(
                mode, expected[ell, m] * np.exp(-0.5j * m * offset), rtol=0, atol=2e-5 * peak
            )

        polarizations = phenomt_binary_black_hole(times, **SOURCE_PARAMETERS, **ARGUMENTS)
        strain = polarizations["plus"] - 1j * polarizations["cross"]
        expected = surrogate(
            times=times.copy(), inclination=SOURCE_PARAMETERS["theta_jn"],
            phi_ref=SOURCE_PARAMETERS["phase"] + offset / 2, **arguments
        )[1]
        inside = strain != 0
        self.assertGreater(np.sum(inside), 10000)
        np.testing.assert_allclose(strain[inside], expected[inside], rtol=0, atol=5e-5 * peak)

    def test_modes_do_not_depend_on_the_other_times(self):
        times = np.arange(-1.5, 0.5, 1 / 4096)
        modes = phenomt_binary_black_hole_modes(times, **SOURCE_PARAMETERS, **ARGUMENTS)
        few = phenomt_binary_black_hole_modes(times[::-97], **SOURCE_PARAMETERS, **ARGUMENTS)
        for mode in modes:
            np.testing.assert_allclose(few[mode], modes[mode][::-97], rtol=0, atol=1e-12 * np.max(np.abs(modes[2, 2])))

    def test_exchange_of_objects(self):
        times = np.arange(-0.5, 0.1, 1 / 2048)
        exchanged = dict(SOURCE_PARAMETERS, mass_1=25.0, mass_2=40.0, chi_1=-0.2, chi_2=0.3)
        one = phenomt_binary_black_hole_modes(times, **SOURCE_PARAMETERS, **ARGUMENTS)
        other = phenomt_binary_black_hole_modes(times, **exchanged, **ARGUMENTS)
        for mode in one:
            np.testing.assert_array_equal(one[mode], other[mode])

    def test_outside_the_limits_raises(self):
        for change in (dict(mass_2=3.0), dict(chi_1=1.1)):
            with self.assertRaises(ValueError):
                phenomt_binary_black_hole(np.zeros(1), **dict(SOURCE_PARAMETERS, **change), **ARGUMENTS)

    def test_relative_binning_is_close_to_exact(self):
        interferometers = get_interferometers(("H1", "V1"))
        # (2, 0) does not oscillate and is added once, (3, 2) is not in IMRPhenomTHM
        waveform_generator = TimeDomainWaveformGenerator(
            waveform_arguments=dict(ARGUMENTS, mode_array=[(2, 2), (2, 1), (2, 0), (3, 3), (3, 2)])
        )
        inject_time_domain_signal(interferometers, PARAMETERS, waveform_generator)
        arguments = dict(noise_covariances=get_covariances(("H1", "V1")))
        exact = TimeDomainGravitationalWaveTransient(interferometers, waveform_generator, **arguments)
        relative = RelativeBinningTimeDomainGravitationalWaveTransient(
            interferometers, waveform_generator, fiducial_parameters=PARAMETERS, **arguments
        )
        rng = np.random.default_rng(4)
        for _ in range(8):
            parameters = dict(PARAMETERS)
            for key, change in dict(chirp_mass=0.05, mass_ratio=0.03, chi_1=0.03, theta_jn=0.1, phase=0.2).items():
                parameters[key] += change * rng.uniform(-1, 1)
            self.assertAlmostEqual(
                relative.log_likelihood_ratio(parameters), exact.log_likelihood_ratio(parameters), delta=0.1
            )
        copy = pickle.loads(pickle.dumps(relative))
        self.assertEqual(copy.log_likelihood_ratio(PARAMETERS), relative.log_likelihood_ratio(PARAMETERS))
