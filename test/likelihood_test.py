import os
import pickle
import tempfile
import unittest

import bilby
import numpy as np
from bilby.gw.conversion import compute_snrs, generate_mass_parameters
from heterodyning_td import TimeDomainGravitationalWaveTransient

from .utils import ALL_MODES, PARAMETERS, get_covariances, get_exact_likelihood, get_interferometers


class TestTimeDomainGravitationalWaveTransient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.likelihood = get_exact_likelihood(ALL_MODES)
        cls.maximum = cls.likelihood.log_likelihood_ratio(PARAMETERS)

    def test_zero_noise_at_injection(self):
        optimal_snr_squared = 0
        for interferometer in self.likelihood.interferometers:
            snrs = self.likelihood.calculate_snrs({}, interferometer, parameters=PARAMETERS)
            self.assertAlmostEqual(snrs.complex_matched_filter_snr / snrs.optimal_snr_squared**0.5, 1, 8)
            optimal_snr_squared += snrs.optimal_snr_squared
        np.testing.assert_allclose(self.maximum, optimal_snr_squared / 2, rtol=1e-8)
        np.testing.assert_allclose(self.likelihood.noise_log_likelihood(), -optimal_snr_squared / 2, rtol=1e-8)
        self.assertAlmostEqual(self.likelihood.log_likelihood(PARAMETERS), 0, 5)

    def test_injection_is_the_maximum(self):
        for key, change in dict(chirp_mass=0.3, mass_ratio=0.1, ra=0.1, geocent_time=0.001, psi=0.3).items():
            for sign in (1, -1):
                parameters = dict(PARAMETERS, **{key: PARAMETERS[key] + sign * change})
                self.assertLess(self.likelihood.log_likelihood_ratio(parameters), self.maximum)

    def test_parameters_are_not_changed(self):
        parameters = PARAMETERS.copy()
        self.likelihood.log_likelihood_ratio(parameters)
        self.assertEqual(parameters, PARAMETERS)

    def test_time_reference(self):
        likelihood = TimeDomainGravitationalWaveTransient(
            self.likelihood.interferometers, self.likelihood.waveform_generator, time_reference="H1",
            noise_covariances=self.likelihood.noise_covariances,
        )
        parameters = PARAMETERS.copy()
        geocent_time = parameters.pop("geocent_time")
        parameters["H1_time"] = geocent_time + likelihood.interferometers[0].time_delay_from_geocenter(
            parameters["ra"], parameters["dec"], geocent_time
        )
        np.testing.assert_allclose(likelihood.log_likelihood_ratio(parameters), self.maximum, rtol=1e-6)

    def test_component_masses_and_chirp_mass_are_equivalent(self):
        parameters = generate_mass_parameters(PARAMETERS)
        for key in ("chirp_mass", "mass_ratio", "total_mass", "symmetric_mass_ratio"):
            parameters.pop(key)
        np.testing.assert_allclose(self.likelihood.log_likelihood_ratio(parameters), self.maximum)

    def test_per_detector_log_likelihoods(self):
        sample = self.likelihood.compute_per_detector_log_likelihood(PARAMETERS.copy())
        self.assertAlmostEqual(sample["H1_log_likelihood"] + sample["L1_log_likelihood"], self.maximum, 6)

    def test_can_be_pickled(self):
        copy = pickle.loads(pickle.dumps(self.likelihood))
        self.assertAlmostEqual(copy.log_likelihood_ratio(PARAMETERS), self.maximum, 8)

    def test_injection_with_bilby_raises(self):
        # Signals must be injected in the time domain, with inject_time_domain_signal
        with self.assertRaises(NotImplementedError):
            get_interferometers(["H1"])[0].inject_signal_from_waveform_generator(
                PARAMETERS, self.likelihood.waveform_generator
            )

    def test_covariance_of_wrong_length_raises(self):
        interferometers = bilby.gw.detector.InterferometerList(["H1"])
        interferometers.set_strain_data_from_zero_noise(sampling_frequency=4096, duration=1)
        with self.assertRaises(ValueError):
            TimeDomainGravitationalWaveTransient(
                interferometers, self.likelihood.waveform_generator, noise_covariances=get_covariances(["H1"])
            )


class TestDistanceMarginalization(unittest.TestCase):
    def test_marginalized_likelihood_and_reconstruction(self):
        bilby.core.utils.random.seed(2)
        likelihood = get_exact_likelihood(ALL_MODES, zero_noise=False)
        prior = bilby.gw.prior.UniformSourceFrame(minimum=100, maximum=1500, name="luminosity_distance")
        with tempfile.TemporaryDirectory() as directory:
            marginalized = TimeDomainGravitationalWaveTransient(
                likelihood.interferometers, likelihood.waveform_generator, distance_marginalization=True,
                priors=bilby.core.prior.PriorDict(dict(luminosity_distance=prior)),
                noise_covariances=likelihood.noise_covariances,
                distance_marginalization_lookup_table=os.path.join(directory, "table.npz"),
            )
        parameters = dict(PARAMETERS, luminosity_distance=marginalized._ref_dist)
        d_inner_h, h_inner_h = np.sum(
            [likelihood.calculate_inner_products(ifo, parameters) for ifo in likelihood.interferometers], axis=0
        )
        distances = np.linspace(100, 1500, 20001)
        scale = parameters["luminosity_distance"] / distances
        ln_l = d_inner_h * scale - h_inner_h * scale**2 / 2
        integral = np.sum(np.exp(ln_l - ln_l.max()) * prior.prob(distances)) * (distances[1] - distances[0])
        self.assertAlmostEqual(
            marginalized.log_likelihood_ratio(parameters), np.log(integral) + ln_l.max(), delta=0.05
        )

        # Post-processing with bilby
        sample = marginalized.generate_posterior_sample_from_marginalized_likelihood(parameters.copy())
        self.assertNotEqual(sample["luminosity_distance"], parameters["luminosity_distance"])
        self.assertAlmostEqual(sample["luminosity_distance"], 400, delta=150)
        compute_snrs(sample, marginalized)
        self.assertGreater(sample["H1_optimal_snr"], 5)


if __name__ == "__main__":
    unittest.main()
