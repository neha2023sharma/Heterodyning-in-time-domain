import unittest

import bilby
import numpy as np
from heterodyning_td.covariance import (
    ToeplitzNoiseCovariance,
    autocorrelation_from_power_spectral_density,
    fill_power_spectral_density_outside_band,
)
from scipy.linalg import toeplitz


class TestToeplitzNoiseCovariance(unittest.TestCase):
    def setUp(self):
        lags = np.arange(300)
        self.matrix = toeplitz(0.9**lags + 0.1 * (lags == 0))
        self.covariance = ToeplitzNoiseCovariance(self.matrix[0])
        self.rng = np.random.default_rng(0)

    def test_inverse_product(self):
        real = self.rng.normal(size=300)
        for v in (real, real + 1j * real[::-1], self.rng.normal(size=(300, 4))):
            np.testing.assert_allclose(
                self.covariance.inverse_product(v), np.linalg.solve(self.matrix, v), rtol=1e-8, atol=1e-10
            )

    def test_inner_product(self):
        a, b = self.rng.normal(size=(2, 300))
        self.assertAlmostEqual(self.covariance.inner_product(a, b), a @ np.linalg.solve(self.matrix, b))
        self.assertAlmostEqual(self.covariance.inner_product(a, b), self.covariance.inner_product(b, a))
        self.assertGreater(self.covariance.inner_product(a, a), 0)

    def test_white_noise(self):
        # Noise with the one-sided power spectral density S has the variance S * f_s / 2
        autocorrelation = autocorrelation_from_power_spectral_density(np.full(1025, 3.0), 2048)
        self.assertAlmostEqual(autocorrelation[0], 3.0 * 2048 / 2)
        np.testing.assert_allclose(autocorrelation[1:], 0, atol=1e-9)

    def test_fill_outside_band(self):
        frequencies = np.arange(8.0)
        psd = np.array([np.inf, 9.0, 7.0, 2.0, np.nan, 1.0, 3.0, 4.0])
        filled = fill_power_spectral_density_outside_band(frequencies, psd, 3, 5)
        np.testing.assert_array_equal(filled, [900, 900, 900, 2, 900, 1, 400, 400])
        # Not defined below the band: the maximum over all frequencies is used
        filled = fill_power_spectral_density_outside_band(frequencies[3:], psd[3:], 5, 6, fill_multiplier=10)
        np.testing.assert_array_equal(filled, [20, 20, 1, 3, 40])
        psd[:3] = np.nan
        filled = fill_power_spectral_density_outside_band(frequencies, psd, 3, np.inf)
        np.testing.assert_array_equal(filled, [400, 400, 400, 2, 400, 1, 3, 4])
        filled = fill_power_spectral_density_outside_band(frequencies, psd, 3, 5, fill_value=6)
        np.testing.assert_array_equal(filled, [6, 6, 6, 2, 6, 1, 6, 6])
        with self.assertRaises(ValueError):
            fill_power_spectral_density_outside_band(frequencies, psd, 0, 2)

    def test_noise_below_band_is_ignored(self):
        # Noise at 15 Hz with the large amplitude it has in a real detector adds little to the inner product
        interferometer = bilby.gw.detector.get_empty_interferometer("H1")
        interferometer.set_strain_data_from_zero_noise(sampling_frequency=2048, duration=4)
        psd = interferometer.power_spectral_density.get_power_spectral_density_array(np.array([15.0]))[0]
        noise = np.sqrt(psd * 4) * np.sin(2 * np.pi * 15 * interferometer.time_array)
        covariance = ToeplitzNoiseCovariance.from_interferometer(interferometer)
        self.assertLess(covariance.inner_product(noise, noise), 1)

    def test_short_psd_duration_raises(self):
        interferometer = bilby.gw.detector.get_empty_interferometer("H1")
        interferometer.set_strain_data_from_zero_noise(sampling_frequency=1024, duration=4)
        with self.assertRaises(ValueError):
            ToeplitzNoiseCovariance.from_interferometer(interferometer, psd_duration=4)

    def test_noise_from_bilby_has_expected_norm(self):
        bilby.core.utils.random.seed(1)
        interferometer = bilby.gw.detector.get_empty_interferometer("H1")
        interferometer.set_strain_data_from_power_spectral_density(sampling_frequency=2048, duration=4)
        covariance = ToeplitzNoiseCovariance.from_interferometer(interferometer)
        strain = interferometer.time_domain_strain
        # d^T C^-1 d / N has mean 1 and standard deviation 0.016. The noise of bilby is periodic
        # and has no power below 20 Hz, so it is slightly different.
        self.assertAlmostEqual(covariance.inner_product(strain, strain) / len(strain), 1, delta=0.08)


if __name__ == "__main__":
    unittest.main()
