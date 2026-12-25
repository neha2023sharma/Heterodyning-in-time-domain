import importlib.util
import unittest

import numpy as np
from heterodyning_td import (
    RelativeBinningTimeDomainGravitationalWaveTransient,
    TimeDomainGravitationalWaveTransient,
    TimeDomainWaveformGenerator,
    inject_time_domain_signal,
)
from heterodyning_td.eob import EOB_MODES, _get_orbital_phase, _Table
from heterodyning_td.source import (
    get_mode_array,
    phenomt_binary_black_hole,
    phenomt_binary_black_hole_modes,
    phenomtp_binary_black_hole,
    tidal_binary_neutron_star,
    tidal_binary_neutron_star_modes,
)
from heterodyning_td.utils import get_inclination_and_spin_components

from .utils import PARAMETERS, get_covariances, get_interferometers

TIMES = np.arange(-1.2, 0.015, 1 / 4096)
ALIGNED_PARAMETERS = dict(
    mass_1=45.0, mass_2=30.0, chi_1=0.3, chi_2=-0.2, luminosity_distance=400.0, theta_jn=0.8, phase=0.6
)
PRECESSING_PARAMETERS = dict(
    mass_1=60.0, mass_2=30.0, a_1=0.6, a_2=0.5, tilt_1=1.1, tilt_2=0.7, phi_12=1.3, phi_jl=0.4,
    luminosity_distance=400.0, theta_jn=0.9, phase=0.6,
)
FREQUENCIES = dict(minimum_frequency=9.0, reference_frequency=20.0)


def is_installed(module):
    return importlib.util.find_spec(module) is not None


def get_strain(source_model, parameters, approximant, times=TIMES):
    polarizations = source_model(times, **parameters, waveform_approximant=approximant, **FREQUENCIES)
    return polarizations["plus"] - 1j * polarizations["cross"]


def get_overlap(a, b):
    return np.real(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b)


def check_modes_of_teobresums(test_case, modes, times, parameters, minimum_frequency):
    """Compare modes with those of the package on its uniform grid, after a change of the time and the phase"""
    import EOBRun_module
    from scipy.interpolate import CubicSpline

    mass_1, mass_2 = parameters["mass_1"], parameters["mass_2"]
    package_times, _, _, computed, _ = EOBRun_module.EOBRunPy(dict(
        M=mass_1 + mass_2, q=mass_1 / mass_2, chi1=parameters["chi_1"], chi2=parameters["chi_2"],
        LambdaAl2=parameters.get("lambda_1", 0.0), LambdaBl2=parameters.get("lambda_2", 0.0), distance=1.0,
        initial_frequency=minimum_frequency, inclination=0.0, coalescence_angle=0.0, use_spins=1, domain=0,
        use_geometric_units="no", interp_uniform_grid="yes", srate_interp=131072.0, output_hpc="no", arg_out="yes",
        use_mode_lm=[0, 1, 4, 8, 13],
    ))
    amplitude, phase = computed["1"]
    peak = np.argmax(amplitude)
    near = slice(peak - 1, peak + 2)
    quadratic = np.polynomial.Polynomial.fit(package_times[near] - package_times[peak], amplitude[near], 2)
    package_times = package_times - package_times[peak] - np.real(quadratic.deriv().roots()[0])
    largest = np.max(np.abs(modes[2, 2]))
    numbers = {(2, 1): 0, (2, 2): 1, (3, 3): 4, (4, 4): 8, (5, 5): 13}
    expected = {
        mode: CubicSpline(package_times, computed[str(number)][0] * np.exp(-1j * computed[str(number)][1]))(times)
        for mode, number in numbers.items()
    }
    ratio = np.vdot(expected[2, 2], modes[2, 2]) / np.vdot(expected[2, 2], expected[2, 2])
    # The sign of the modes is different, see heterodyning_td.eob
    angle = np.angle(-ratio) / 2
    test_case.assertLess(min(
        max(
            np.max(np.abs(modes[ell, m] + np.abs(ratio) * expected[ell, m] * np.exp(1j * m * phase)))
            for ell, m in modes
        )
        for phase in (angle, angle + np.pi)
    ), 3e-3 * largest)


class TestWithoutPackages(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(get_mode_array("TEOBResumS"), EOB_MODES["TEOBResumS"])
        self.assertIn((3, 2), get_mode_array("SEOBNRv5PHM"))
        with self.assertRaises(ValueError):
            get_mode_array("SEOBNRv5HM", [(5, 5)])

    def test_table(self):
        def phase(times):
            return 0.02 * (-times + 50) ** 0.9 * -1

        times = np.arange(-1000, 20, 0.5)
        table = _Table(times, phase(times), True)
        some_times = np.random.default_rng(0).uniform(-999, 19, 50)
        np.testing.assert_allclose(table.interpolate(table.phase, some_times), phase(some_times), atol=1e-9)
        uneven = np.sort(np.random.default_rng(1).uniform(-1000, 20, 1500))
        for each in (table, _Table(uneven, phase(uneven), False)):
            # The frequency of the (2, 2) mode is that of the orbit times two
            frequency = 0.02 * 0.9 * 350 ** -0.1 / np.pi
            self.assertAlmostEqual(each.get_phase_at_frequency(frequency), phase(-300.0), places=4)
        with self.assertRaises(ValueError):
            table.get_phase_at_frequency(1.0)

    def test_orbital_phase_starts_close_to_zero(self):
        phase = np.linspace(-0.05, 40, 1000)
        np.testing.assert_allclose(_get_orbital_phase(-np.exp(-2j * phase)), phase)


class _EOBTest:
    def test_similar_to_phenom(self):
        # This checks the signs of the modes and the phase, since nothing is maximized
        expected = get_strain(self.source_model, self.parameters, self.similar_approximant)
        strain = get_strain(self.source_model, self.parameters, self.approximant)
        self.assertGreater(get_overlap(strain, expected), 0.95)

    def test_does_not_depend_on_the_other_times(self):
        strain = get_strain(self.source_model, self.parameters, self.approximant)
        some = np.random.default_rng(0).permutation(len(TIMES))[:200]
        few = get_strain(self.source_model, self.parameters, self.approximant, TIMES[some])
        np.testing.assert_allclose(few, strain[some], rtol=0, atol=1e-9 * np.max(np.abs(strain)))

    def test_zero_outside_the_waveform(self):
        strain = get_strain(self.source_model, self.parameters, self.approximant, np.array([-1000.0, 5.0]))
        np.testing.assert_array_equal(strain, 0)

    def test_reference_frequency_below_the_minimum_raises(self):
        with self.assertRaises(ValueError):
            self.source_model(
                TIMES, **self.parameters, waveform_approximant=self.approximant, minimum_frequency=20.0,
                reference_frequency=10.0,
            )

    def test_relative_binning_is_close_to_exact(self):
        interferometers = get_interferometers(("H1", "V1"))
        parameters = dict(PARAMETERS)
        changes = dict(chirp_mass=0.05, mass_ratio=0.03, theta_jn=0.1, phase=0.2)
        if "a_1" in self.parameters:
            for key in ("chi_1", "chi_2"):
                del parameters[key]
            parameters.update({
                key: self.parameters[key] for key in ("a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl")
            })
            changes.update(a_1=0.03, tilt_1=0.05, phi_jl=0.1)
        else:
            changes.update(chi_1=0.03)
        waveform_generator = TimeDomainWaveformGenerator(
            waveform_arguments=dict(FREQUENCIES, waveform_approximant=self.approximant)
        )
        inject_time_domain_signal(interferometers, parameters, waveform_generator)
        arguments = dict(noise_covariances=get_covariances(("H1", "V1")))
        exact = TimeDomainGravitationalWaveTransient(interferometers, waveform_generator, **arguments)
        relative = RelativeBinningTimeDomainGravitationalWaveTransient(
            interferometers, waveform_generator, fiducial_parameters=parameters, **arguments
        )
        rng = np.random.default_rng(4)
        for _ in range(5):
            changed = {key: value + changes.get(key, 0) * rng.uniform(-1, 1) for key, value in parameters.items()}
            self.assertAlmostEqual(
                relative.log_likelihood_ratio(changed), exact.log_likelihood_ratio(changed), delta=0.1
            )


@unittest.skipUnless(is_installed("EOBRun_module"), "needs teobresums")
class TestTEOBResumS(_EOBTest, unittest.TestCase):
    approximant, similar_approximant = "TEOBResumS", "IMRPhenomTHM"
    source_model, parameters = staticmethod(phenomt_binary_black_hole), ALIGNED_PARAMETERS

    def test_modes_agree_with_teobresums(self):
        modes = phenomt_binary_black_hole_modes(
            TIMES, **ALIGNED_PARAMETERS, waveform_approximant="TEOBResumS", **FREQUENCIES
        )
        check_modes_of_teobresums(self, modes, TIMES, ALIGNED_PARAMETERS, 9.0)


@unittest.skipUnless(is_installed("EOBRun_module"), "needs teobresums")
class TestTEOBResumSTidal(unittest.TestCase):
    # The waveform ends about 0.2 ms after the merger
    times = np.arange(-7, 0.0001, 1 / 8192)
    parameters = dict(
        mass_1=1.6, mass_2=1.2, chi_1=0.05, chi_2=-0.02, lambda_1=300.0, lambda_2=900.0, luminosity_distance=100.0,
        theta_jn=0.8, phase=0.6,
    )
    arguments = dict(waveform_approximant="TEOBResumSTidal", minimum_frequency=60.0, reference_frequency=80.0)

    def test_modes_agree_with_teobresums(self):
        modes = tidal_binary_neutron_star_modes(self.times, **self.parameters, **self.arguments)
        check_modes_of_teobresums(self, modes, self.times, self.parameters, 60.0)

    def test_without_tides(self):
        parameters = dict(self.parameters, lambda_1=0.0, lambda_2=0.0)
        tidal = tidal_binary_neutron_star(self.times, **parameters, **self.arguments)
        del parameters["lambda_1"], parameters["lambda_2"]
        black_holes = phenomt_binary_black_hole(
            self.times, **parameters, **dict(self.arguments, waveform_approximant="TEOBResumS")
        )
        np.testing.assert_array_equal(tidal["plus"], black_holes["plus"])

    def test_exchange_of_objects(self):
        exchanged = dict(
            self.parameters, mass_1=1.2, mass_2=1.6, chi_1=-0.02, chi_2=0.05, lambda_1=900.0, lambda_2=300.0
        )
        one = tidal_binary_neutron_star(self.times, **self.parameters, **self.arguments)
        other = tidal_binary_neutron_star(self.times, **exchanged, **self.arguments)
        np.testing.assert_allclose(other["plus"], one["plus"], rtol=0, atol=1e-6 * np.max(np.abs(one["plus"])))

    def test_relative_binning_is_close_to_exact(self):
        interferometers = get_interferometers(("H1", "V1"))
        # lambda_tilde and delta_lambda_tilde are converted to lambda_1 and lambda_2
        parameters = dict(
            PARAMETERS, chirp_mass=1.2, chi_1=0.05, chi_2=0.02, luminosity_distance=20.0, lambda_tilde=500.0,
            delta_lambda_tilde=30.0,
        )
        waveform_generator = TimeDomainWaveformGenerator(waveform_arguments=self.arguments)
        inject_time_domain_signal(interferometers, parameters, waveform_generator)
        arguments = dict(noise_covariances=get_covariances(("H1", "V1")))
        exact = TimeDomainGravitationalWaveTransient(interferometers, waveform_generator, **arguments)
        relative = RelativeBinningTimeDomainGravitationalWaveTransient(
            interferometers, waveform_generator, fiducial_parameters=parameters, **arguments
        )
        changes = dict(chirp_mass=1e-4, mass_ratio=0.02, lambda_tilde=100.0, theta_jn=0.1, phase=0.2)
        rng = np.random.default_rng(4)
        values = []
        for _ in range(5):
            changed = {key: value + changes.get(key, 0) * rng.uniform(-1, 1) for key, value in parameters.items()}
            values.append(exact.log_likelihood_ratio(changed))
            self.assertAlmostEqual(relative.log_likelihood_ratio(changed), values[-1], delta=0.1)
        self.assertGreater(max(values), 50)


@unittest.skipUnless(is_installed("pyseobnr"), "needs pyseobnr")
class TestSEOBNRv5HM(_EOBTest, unittest.TestCase):
    approximant, similar_approximant = "SEOBNRv5HM", "IMRPhenomTHM"
    source_model, parameters = staticmethod(phenomt_binary_black_hole), ALIGNED_PARAMETERS

    def test_modes_agree_with_pyseobnr(self):
        from pyseobnr.generate_waveform import GenerateWaveform
        from scipy.interpolate import CubicSpline

        times, expected = GenerateWaveform(dict(
            mass1=45.0, mass2=30.0, spin1z=0.3, spin2z=-0.2, deltaT=1 / 16384, f22_start=9.0, f_ref=20.0,
            distance=400.0, approximant="SEOBNRv5HM", convention_t0_set_to_0_at_coprecessing_amplitude22_peak=True,
        )).generate_td_modes()
        modes = phenomt_binary_black_hole_modes(
            TIMES, **ALIGNED_PARAMETERS, waveform_approximant="SEOBNRv5HM", **FREQUENCIES
        )
        expected = {mode: CubicSpline(times, expected[mode])(TIMES) for mode in modes}
        # pyseobnr has another phase at the reference frequency
        angle = np.angle(np.vdot(expected[2, 2], modes[2, 2])) / 2
        differences = [
            max(np.max(np.abs(modes[ell, m] - expected[ell, m] * np.exp(1j * m * phase))) for ell, m in modes)
            for phase in (angle, angle + np.pi)
        ]
        self.assertLess(min(differences), 5e-3 * np.max(np.abs(modes[2, 2])))


@unittest.skipUnless(is_installed("pyseobnr"), "needs pyseobnr")
class TestSEOBNRv5PHM(_EOBTest, unittest.TestCase):
    approximant, similar_approximant = "SEOBNRv5PHM", "IMRPhenomTPHM"
    source_model, parameters = staticmethod(phenomtp_binary_black_hole), PRECESSING_PARAMETERS

    def test_agrees_with_pyseobnr(self):
        from pyseobnr.generate_waveform import GenerateWaveform
        from scipy.interpolate import CubicSpline

        parameters = self.parameters
        iota, spin_1, spin_2 = get_inclination_and_spin_components(
            *(parameters[key] for key in (
                "theta_jn", "phi_jl", "tilt_1", "tilt_2", "phi_12", "a_1", "a_2", "mass_1", "mass_2"
            )), 20.0, parameters["phase"]
        )
        arguments = {f"spin{i}{axis}": spin[j] for i, spin in ((1, spin_1), (2, spin_2)) for j, axis in enumerate("xyz")}
        plus, cross = GenerateWaveform(dict(
            arguments, mass1=60.0, mass2=30.0, deltaT=1 / 16384, f22_start=9.0, f_ref=20.0,
            phi_ref=parameters["phase"], inclination=iota, distance=400.0, approximant="SEOBNRv5PHM",
            convention_t0_set_to_0_at_coprecessing_amplitude22_peak=True,
            convention_coprecessing_phase22_set_to_0_at_reference_frequency=True,
        )).generate_td_polarizations()
        times = float(plus.epoch) + plus.deltaT * np.arange(plus.data.length)
        expected = CubicSpline(times, plus.data.data - 1j * cross.data.data)(TIMES)
        strain = get_strain(self.source_model, parameters, self.approximant)
        np.testing.assert_allclose(strain, expected, rtol=0, atol=5e-3 * np.max(np.abs(expected)))
