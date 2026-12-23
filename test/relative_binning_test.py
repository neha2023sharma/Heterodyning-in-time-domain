import json
import os
import pickle
import unittest

import bilby
import numpy as np
from heterodyning_td import (
    RelativeBinningHigherModesTimeDomainGravitationalWaveTransient,
    RelativeBinningTimeDomainGravitationalWaveTransient,
    TimeDomainGravitationalWaveTransient,
    inject_time_domain_signal,
)
from heterodyning_td.likelihood.relative import get_safe_fiducial_parameters

from .utils import (
    ALL_MODES,
    PARAMETERS,
    get_covariance_of_earlier_code,
    get_exact_likelihood,
    get_interferometers,
    get_waveform_generator,
)

CASES = {
    "22": (RelativeBinningTimeDomainGravitationalWaveTransient, [(2, 2)]),
    "higher_modes": (RelativeBinningHigherModesTimeDomainGravitationalWaveTransient, ALL_MODES),
}
# Changes for which the log likelihood ratio, about 1700 at its maximum, is lower by up to a few tens
CHANGES = dict(
    chirp_mass=0.02, mass_ratio=0.01, chi_1=0.01, chi_2=0.01, luminosity_distance=20, theta_jn=0.05, phase=0.05,
    psi=0.05, ra=0.005, dec=0.005, geocent_time=0.0001,
)


def get_relative_likelihood(exact, name, fiducial_parameters=PARAMETERS, **kwargs):
    return CASES[name][0](
        exact.interferometers, exact.waveform_generator, fiducial_parameters=fiducial_parameters,
        noise_covariances=exact.noise_covariances, **kwargs
    )


class TestReferenceValues(unittest.TestCase):
    """
    Comparison with values from the code before the rewrite, see the file for its version

    The data segment starts at a small GPS time, so that rounding errors of the times do not matter.
    """

    def test_reference_values(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "reference_log_likelihoods.json")
        with open(path) as file:
            reference = json.load(file)
        injection_parameters = reference["injection_parameters"]
        name = reference["interferometer"]
        time_delay = bilby.gw.detector.get_empty_interferometer(name).time_delay_from_geocenter(
            *(injection_parameters[key] for key in ("ra", "dec", "geocent_time"))
        )
        for case, expected in reference["log_likelihood_ratio"].items():
            with self.subTest(case=case):
                interferometers = get_interferometers(
                    [name], start_time=injection_parameters["geocent_time"] + time_delay - 1.5
                )
                waveform_generator = get_waveform_generator(CASES[case][1])
                inject_time_domain_signal(interferometers, injection_parameters, waveform_generator)
                exact = TimeDomainGravitationalWaveTransient(
                    interferometers, waveform_generator, noise_covariances={name: get_covariance_of_earlier_code(name)}
                )
                relative = get_relative_likelihood(exact, case, reference["fiducial_parameters"])
                np.testing.assert_array_equal(relative.bin_edge_indices[name], expected["bin_edge_indices"])
                self.assertAlmostEqual(exact.noise_log_likelihood(), expected["noise_log_likelihood"], 5)
                for likelihood, key in ((exact, "exact"), (relative, "relative")):
                    values = [likelihood.log_likelihood_ratio(p) for p in reference["parameters"]]
                    np.testing.assert_allclose(values, expected[key], rtol=0, atol=1e-5)


class TestRelativeBinning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bilby.core.utils.random.seed(3)
        cls.exact = {
            name: get_exact_likelihood(modes, names=("H1", "L1", "V1"), zero_noise=False)
            for name, (_, modes) in CASES.items()
        }
        cls.relative = {name: get_relative_likelihood(cls.exact[name], name) for name in CASES}

    def assertCloseToExact(self, exact, relative, delta, number=20):
        rng = np.random.default_rng(4)
        for _ in range(number):
            parameters = {
                key: value + CHANGES[key] * rng.uniform(-1, 1) for key, value in PARAMETERS.items()
            }
            self.assertAlmostEqual(
                relative.log_likelihood_ratio(parameters), exact.log_likelihood_ratio(parameters), delta=delta
            )

    def test_close_to_exact(self):
        for name in CASES:
            with self.subTest(name=name):
                self.assertCloseToExact(self.exact[name], self.relative[name], delta=0.1)

    def test_both_classes_agree_for_22_mode(self):
        exact = self.exact["22"]
        self.assertCloseToExact(exact, get_relative_likelihood(exact, "higher_modes"), delta=0.1)

    def test_linear_interpolation(self):
        relative = get_relative_likelihood(self.exact["22"], "22", spline_degree=1)
        self.assertCloseToExact(self.exact["22"], relative, delta=0.5)

    def test_bins_cover_the_data(self):
        for relative in self.relative.values():
            for edges in relative.bin_edge_indices.values():
                self.assertEqual((edges[0], edges[-1]), (0, 8191))
                self.assertTrue(np.all(np.diff(edges) > 0))

    def test_bins_do_not_depend_on_position_of_peak_between_samples(self):
        relative = self.relative["22"]
        interferometer = relative.interferometers[0]
        sizes = {
            len(relative.setup_bins(
                interferometer, dict(PARAMETERS, geocent_time=PARAMETERS["geocent_time"] + shift / 4096)
            )) for shift in np.linspace(0, 1, 7)
        }
        self.assertLessEqual(max(sizes) - min(sizes), 2)

    def test_peak_outside_the_data_raises(self):
        with self.assertRaises(ValueError):
            get_relative_likelihood(
                self.exact["22"], "22", dict(PARAMETERS, geocent_time=PARAMETERS["geocent_time"] + 1)
            )

    def test_22_class_with_higher_modes_raises(self):
        with self.assertRaises(ValueError):
            get_relative_likelihood(self.exact["higher_modes"], "22")

    def test_no_fiducial_parameters_raises(self):
        with self.assertRaises(ValueError):
            get_relative_likelihood(self.exact["22"], "22", None)

    def test_equal_masses(self):
        # The modes with odd m vanish, so the fiducial parameters must be changed
        exact = self.exact["higher_modes"]
        relative = get_relative_likelihood(
            exact, "higher_modes", dict(PARAMETERS, mass_ratio=1.0, chi_1=0.0, chi_2=0.0)
        )
        self.assertAlmostEqual(
            relative.log_likelihood_ratio(PARAMETERS), exact.log_likelihood_ratio(PARAMETERS), delta=0.1
        )

    def test_safe_fiducial_parameters(self):
        parameters = dict(mass_1=30.0, mass_2=30.0, chi_1=0.4, chi_2=0.0, phase=1.0)
        safe = get_safe_fiducial_parameters(parameters)
        self.assertAlmostEqual(safe["mass_2"] / safe["mass_1"], 0.99)
        self.assertEqual(safe["chi_1"], safe["chi_2"])
        self.assertEqual(safe["phase"], 1.0)
        chirp_mass = bilby.gw.conversion.component_masses_to_chirp_mass
        self.assertAlmostEqual(chirp_mass(safe["mass_1"], safe["mass_2"]), chirp_mass(30.0, 30.0))
        safe = get_safe_fiducial_parameters(dict(parameters, mass_2=15.0))
        self.assertEqual((safe["mass_1"], safe["mass_2"]), (30.0, 15.0))

    def test_can_be_pickled(self):
        for relative in self.relative.values():
            copy = pickle.loads(pickle.dumps(relative))
            self.assertEqual(copy.log_likelihood_ratio(PARAMETERS), relative.log_likelihood_ratio(PARAMETERS))

    def test_warning_if_signal_starts_in_segment(self):
        exact = self.exact["22"]
        waveform_generator = get_waveform_generator([(2, 2)], minimum_frequency=20.0)
        with self.assertLogs("bilby", level="WARNING") as logs:
            RelativeBinningTimeDomainGravitationalWaveTransient(
                exact.interferometers, waveform_generator, fiducial_parameters=PARAMETERS,
                noise_covariances=exact.noise_covariances,
            )
        self.assertTrue(any("inside the data segment" in message for message in logs.output))

    def test_update_fiducial_parameters(self):
        exact = self.exact["22"]
        relative = get_relative_likelihood(
            exact, "22", dict(PARAMETERS, chirp_mass=28.4), update_fiducial_parameters=True,
            parameter_bounds=dict(chirp_mass=[27.0, 29.0], mass_ratio=[0.5, 1.0]),
            maximization_kwargs=dict(maxiter=15, popsize=8, seed=1),
        )
        updated = relative.fiducial_parameters
        self.assertAlmostEqual(updated["chirp_mass"], 28.0, delta=0.4)
        self.assertGreater(exact.log_likelihood_ratio(updated), exact.log_likelihood_ratio(PARAMETERS) - 1)
        for key in ("chi_1", "ra", "geocent_time"):
            self.assertEqual(updated[key], PARAMETERS[key])


if __name__ == "__main__":
    unittest.main()
