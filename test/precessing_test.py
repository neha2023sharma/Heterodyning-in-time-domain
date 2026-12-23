import pickle
import unittest

import bilby
import numpy as np
from bilby.gw.conversion import chirp_mass_and_mass_ratio_to_component_masses
from heterodyning_td import (
    RelativeBinningTimeDomainGravitationalWaveTransient,
    TimeDomainGravitationalWaveTransient,
    TimeDomainWaveformGenerator,
    inject_time_domain_signal,
)
from heterodyning_td.likelihood.relative import get_aligned_spin_parameters
from heterodyning_td.source import (
    get_mode_array,
    phenomt_binary_black_hole,
    phenomtp_binary_black_hole,
    phenomtp_binary_black_hole_modes,
)
from heterodyning_td.utils import get_inclination_and_spin_components
from heterodyning_td.waveform_backends import load_phenomxpy

from .source_test import lalsimulation_backend_is_available
from .utils import ALL_MODES, PARAMETERS, get_covariances, get_interferometers

TIMES = np.arange(-1.5, 0.5, 1 / 4096)
MASS_1, MASS_2 = chirp_mass_and_mass_ratio_to_component_masses(28.0, 0.5)
SOURCE_PARAMETERS = dict(
    mass_1=MASS_1, mass_2=MASS_2, a_1=0.7, a_2=0.4, tilt_1=1.1, tilt_2=0.6, phi_12=1.7, phi_jl=0.4,
    luminosity_distance=400.0, theta_jn=0.7, phase=1.1,
)
ARGUMENTS = dict(minimum_frequency=10.0, reference_frequency=20.0)
PRECESSING_PARAMETERS = {
    key: value for key, value in PARAMETERS.items() if key not in ("chi_1", "chi_2")
} | {
    key: SOURCE_PARAMETERS[key] for key in ("a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl")
} | dict(mass_ratio=0.5)
CHANGES = dict(
    chirp_mass=0.02, mass_ratio=0.02, a_1=0.05, a_2=0.2, tilt_1=0.05, tilt_2=0.3, phi_12=0.5, phi_jl=0.1,
    luminosity_distance=20, theta_jn=0.05, phase=0.1, psi=0.05, ra=0.005, dec=0.005, geocent_time=0.0001,
)


def get_exact_likelihood(approximant, backend, names=("H1", "V1")):
    interferometers = get_interferometers(names)
    waveform_generator = TimeDomainWaveformGenerator(
        waveform_arguments=dict(ARGUMENTS, waveform_approximant=approximant, waveform_backend=backend)
    )
    inject_time_domain_signal(interferometers, PRECESSING_PARAMETERS, waveform_generator)
    return TimeDomainGravitationalWaveTransient(
        interferometers, waveform_generator, noise_covariances=get_covariances(names)
    )


class TestSpinConversion(unittest.TestCase):
    ANGLES = {key: SOURCE_PARAMETERS[key] for key in ("theta_jn", "phi_jl", "tilt_1", "tilt_2", "phi_12", "phase")}

    def test_invariants(self):
        iota, spin_1, spin_2 = get_inclination_and_spin_components(
            **self.ANGLES, a_1=0.7, a_2=0.4, mass_1=MASS_1, mass_2=MASS_2, reference_frequency=20.0
        )
        self.assertAlmostEqual(np.linalg.norm(spin_1), 0.7)
        self.assertAlmostEqual(np.linalg.norm(spin_2), 0.4)
        self.assertAlmostEqual(spin_1[2], 0.7 * np.cos(1.1))
        self.assertAlmostEqual(spin_2[2], 0.4 * np.cos(0.6))
        difference = np.arctan2(spin_2[1], spin_2[0]) - np.arctan2(spin_1[1], spin_1[0])
        self.assertAlmostEqual(difference % (2 * np.pi), 1.7)
        self.assertTrue(0 < iota < np.pi)

    def test_aligned_spins(self):
        iota, spin_1, spin_2 = get_inclination_and_spin_components(
            **dict(self.ANGLES, tilt_1=0.0, tilt_2=np.pi), a_1=0.7, a_2=0.4, mass_1=MASS_1, mass_2=MASS_2,
            reference_frequency=20.0
        )
        self.assertAlmostEqual(iota, 0.7)
        np.testing.assert_allclose(spin_1, [0, 0, 0.7], atol=1e-12)
        np.testing.assert_allclose(spin_2, [0, 0, -0.4], atol=1e-12)


class PrecessingTests:
    """Tests for one waveform backend"""

    backend = None

    def assertSameWaveform(self, one, other, tolerance):
        for mode in ("plus", "cross"):
            np.testing.assert_allclose(one[mode], other[mode], rtol=0, atol=tolerance * np.max(np.abs(other[mode])))

    def get_polarizations(self, times=TIMES, **kwargs):
        return phenomtp_binary_black_hole(
            times, **{**SOURCE_PARAMETERS, **ARGUMENTS, "waveform_backend": self.backend, **kwargs}
        )

    def test_aligned_spin_limit(self):
        parameters = dict(SOURCE_PARAMETERS, tilt_1=0.0, tilt_2=np.pi)
        aligned = get_aligned_spin_parameters(parameters)
        for approximant, precessing_approximant in (("IMRPhenomT", "IMRPhenomTP"), ("IMRPhenomTHM", "IMRPhenomTPHM")):
            self.assertSameWaveform(
                self.get_polarizations(**parameters, waveform_approximant=precessing_approximant),
                phenomt_binary_black_hole(
                    TIMES, **aligned, **ARGUMENTS, waveform_approximant=approximant, waveform_backend=self.backend
                ),
                tolerance=1e-3,
            )

    def test_TP_is_TPHM_with_22_mode(self):
        self.assertSameWaveform(
            self.get_polarizations(waveform_approximant="IMRPhenomTP"),
            self.get_polarizations(mode_array=[(2, 2)]), tolerance=1e-12,
        )

    def test_times_in_any_order(self):
        rng = np.random.default_rng(0)
        # With repeated times, and some before the start of the waveform
        order = np.concatenate((rng.permutation(len(TIMES)), rng.integers(len(TIMES), size=100)))
        arguments = dict(minimum_frequency=30.0, reference_frequency=30.0)
        ordered = self.get_polarizations(**arguments)
        self.assertEqual(ordered["plus"][0], 0)
        self.assertSameWaveform(
            self.get_polarizations(TIMES[order], **arguments),
            {mode: values[order] for mode, values in ordered.items()}, tolerance=1e-10,
        )

    def test_few_times(self):
        full = self.get_polarizations()
        for indices in ([0], [6200], [100, 6143, 6144, 6300], [-1]):
            some = self.get_polarizations(TIMES[indices])
            for mode in full:
                np.testing.assert_allclose(
                    some[mode], full[mode][indices], rtol=0, atol=1e-6 * np.max(np.abs(full[mode]))
                )

    def test_exchange_of_objects(self):
        # As in lalsimulation, the spin components are exchanged with the masses. This is the same binary if the
        # spins are aligned.
        parameters = dict(SOURCE_PARAMETERS, tilt_1=0.0, tilt_2=0.0)
        swapped = dict(parameters, mass_1=MASS_2, mass_2=MASS_1, a_1=parameters["a_2"], a_2=parameters["a_1"])
        self.assertSameWaveform(
            self.get_polarizations(**swapped), self.get_polarizations(**parameters), tolerance=1e-6
        )

    def test_equal_masses(self):
        modes = phenomtp_binary_black_hole_modes(
            TIMES, **dict(SOURCE_PARAMETERS, mass_1=30.0, mass_2=30.0, a_1=0.0, a_2=0.0), **ARGUMENTS,
            waveform_backend=self.backend,
        )
        self.assertEqual(list(modes), ALL_MODES)
        self.assertLess(np.max(np.abs(modes[3, 3][0])), 1e-10 * np.max(np.abs(modes[2, 2][0])))

    def test_relative_binning_is_close_to_exact(self):
        for approximant in ("IMRPhenomTP", "IMRPhenomTPHM"):
            exact = get_exact_likelihood(approximant, self.backend)
            relative = RelativeBinningTimeDomainGravitationalWaveTransient(
                exact.interferometers, exact.waveform_generator, fiducial_parameters=PRECESSING_PARAMETERS,
                noise_covariances=exact.noise_covariances,
            )
            rng = np.random.default_rng(4)
            for _ in range(10):
                parameters = {
                    key: value + CHANGES[key] * rng.uniform(-1, 1) for key, value in PRECESSING_PARAMETERS.items()
                }
                self.assertAlmostEqual(
                    relative.log_likelihood_ratio(parameters), exact.log_likelihood_ratio(parameters), delta=0.1
                )
            copy = pickle.loads(pickle.dumps(relative))
            self.assertEqual(
                copy.log_likelihood_ratio(PRECESSING_PARAMETERS), relative.log_likelihood_ratio(PRECESSING_PARAMETERS)
            )


class TestPrecessingPhenomxpy(PrecessingTests, unittest.TestCase):
    backend = "phenomxpy"

    def test_agrees_with_polarizations_of_phenomxpy(self):
        phenomxpy = load_phenomxpy()
        arguments = {
            key: SOURCE_PARAMETERS[key]
            for key in ("theta_jn", "phi_jl", "tilt_1", "tilt_2", "phi_12", "a_1", "a_2", "mass_1", "mass_2", "phase")
        }
        iota, spin_1, spin_2 = get_inclination_and_spin_components(**arguments, reference_frequency=20.0)
        model = phenomxpy.IMRPhenomTPHM(
            eta=MASS_1 * MASS_2 / (MASS_1 + MASS_2) ** 2, total_mass=MASS_1 + MASS_2, s1=list(spin_1), s2=list(spin_2),
            distance=400.0, f_min=10.0, f_ref=20.0, inclination=iota, phi_ref=1.1,
        )
        h_plus, h_cross, _ = model.compute_polarizations(TIMES)
        self.assertSameWaveform(self.get_polarizations(), dict(plus=h_plus, cross=h_cross), tolerance=1e-5)

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            self.get_polarizations(waveform_approximant="IMRPhenomT")
        with self.assertRaises(ValueError):
            phenomt_binary_black_hole(
                TIMES, **get_aligned_spin_parameters(SOURCE_PARAMETERS), waveform_approximant="IMRPhenomTPHM"
            )
        with self.assertRaises(ValueError):
            phenomtp_binary_black_hole_modes(TIMES, **SOURCE_PARAMETERS, truncate=False)
        self.assertEqual(get_mode_array("IMRPhenomTP"), [(2, 2)])
        self.assertEqual(get_mode_array("IMRPhenomTPHM"), ALL_MODES)

    def test_waveform_is_computed_once_for_all_interferometers(self):
        exact = get_exact_likelihood("IMRPhenomTP", self.backend)
        generator = exact.waveform_generator
        calls = []
        strain_at_times = generator.strain_at_times

        def count(times, parameters):
            calls.append(len(times))
            return strain_at_times(times, parameters)

        count.__name__ = "strain_at_times"
        generator.strain_at_times = count
        first = exact.log_likelihood_ratio(PRECESSING_PARAMETERS)
        self.assertEqual(calls, [2 * 8192])
        changed = exact.log_likelihood_ratio(dict(PRECESSING_PARAMETERS, phase=1.2))
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(first, changed)
        generator.waveform_arguments["reference_frequency"] = 21.0
        self.assertNotEqual(exact.log_likelihood_ratio(dict(PRECESSING_PARAMETERS, phase=1.2)), changed)


@unittest.skipUnless(lalsimulation_backend_is_available(), "needs the modified lalsuite")
class TestPrecessingLALSimulation(PrecessingTests, unittest.TestCase):
    backend = "lalsimulation"

    def test_warning_about_wide_bins(self):
        exact = get_exact_likelihood("IMRPhenomTP", self.backend)

        def get_messages(**kwargs):
            with self.assertLogs("bilby", level="INFO") as logs:
                RelativeBinningTimeDomainGravitationalWaveTransient(
                    exact.interferometers, exact.waveform_generator, fiducial_parameters=PRECESSING_PARAMETERS,
                    noise_covariances=exact.noise_covariances, **kwargs
                )
            return "".join(logs.output)

        self.assertNotIn("needs more bins", get_messages())
        self.assertIn("needs more bins", get_messages(spacing=(4, 8, 100)))
        self.assertIn("needs more bins", get_messages(epsilon=(0.6, 0.6)))
        self.assertIn("needs more bins", get_messages(epsilon=dict(H1=(1.0, 0.5), V1=(0.5, 0.1))))

    def test_spin_conversion(self):
        solar_mass = bilby.core.utils.solar_mass
        rng = np.random.default_rng(1)
        for _ in range(100):
            angles = rng.uniform(0, np.pi, 6)
            spins = rng.uniform(0, 1, 2)
            masses = np.sort(rng.uniform(5, 80, 2))[::-1]
            theta_jn, phi_jl, tilt_1, tilt_2, phi_12, phase = map(float, angles)
            expected = bilby.gw.conversion.bilby_to_lalsimulation_spins(
                theta_jn, phi_jl, tilt_1, tilt_2, phi_12, *map(float, spins), *map(float, masses * solar_mass), 20.0,
                phase
            )
            iota, spin_1, spin_2 = get_inclination_and_spin_components(
                theta_jn, phi_jl, tilt_1, tilt_2, phi_12, *spins, *masses, 20.0, phase
            )
            np.testing.assert_allclose([iota, *spin_1, *spin_2], expected, atol=1e-3)

    def test_agrees_with_phenomxpy(self):
        self.assertSameWaveform(
            self.get_polarizations(delta_time=1 / 16384), self.get_polarizations(waveform_backend="phenomxpy"),
            tolerance=0.03,
        )


if __name__ == "__main__":
    unittest.main()
