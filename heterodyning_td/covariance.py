"""
Inverse noise covariance matrix of stationary Gaussian noise in the time domain.

The covariance matrix C of stationary noise is a symmetric Toeplitz matrix, fixed
by the autocorrelation function (ACF) of the noise. The Gohberg-Semencul
representation gives products with its inverse from the first column of C^-1 alone,
see https://arxiv.org/abs/2601.11239.
"""
import numpy as np
from scipy.linalg import matmul_toeplitz, solve_toeplitz


def autocorrelation_from_power_spectral_density(power_spectral_density_array, sampling_frequency):
    """
    Compute the autocorrelation function from a one-sided power spectral density

    Parameters
    ==========
    power_spectral_density_array: array_like
        Power spectral density at uniformly spaced frequencies from zero to the
        Nyquist frequency
    sampling_frequency: float
        Sampling frequency in Hz

    Returns
    =======
    array_like: The autocorrelation function
    """
    return 0.5 * np.real(np.fft.irfft(power_spectral_density_array)) * sampling_frequency


class ToeplitzNoiseCovariance(object):
    """
    Covariance matrix of stationary noise, used through products with its inverse

    Parameters
    ==========
    autocorrelation: array_like
        Autocorrelation function of the noise at the time lags of the data
        segment, which is the first column of the covariance matrix
    """

    def __init__(self, autocorrelation):
        autocorrelation = np.asarray(autocorrelation, dtype=float)
        unit_vector = np.zeros(len(autocorrelation))
        unit_vector[0] = 1
        self.x = solve_toeplitz((autocorrelation, autocorrelation), unit_vector)
        self.y = self.x[::-1]

    def __len__(self):
        return len(self.x)

    def __repr__(self):
        return f"{self.__class__.__name__}(number of samples={len(self)})"

    @classmethod
    def from_power_spectral_density(
        cls, power_spectral_density, sampling_frequency, duration, minimum_frequency=20, psd_duration=1024
    ):
        """
        Set up the covariance matrix from a power spectral density

        Below the minimum frequency, and wherever it is not finite, the power
        spectral density is replaced by its maximum over the other frequencies.

        Parameters
        ==========
        power_spectral_density: bilby.gw.detector.PowerSpectralDensity
            The power spectral density
        sampling_frequency: float
            Sampling frequency of the data in Hz
        duration: float
            Duration of the data segment in seconds
        minimum_frequency: float, optional
            Frequency in Hz below which the power spectral density is replaced
        psd_duration: float, optional
            Inverse of the frequency spacing, in seconds, at which the power
            spectral density is evaluated. It must be much longer than the duration.

        Returns
        =======
        ToeplitzNoiseCovariance: The covariance matrix for the data segment
        """
        if psd_duration < 2 * duration:
            raise ValueError(
                f"psd_duration={psd_duration} s must be at least twice the duration of the data, {duration} s."
            )
        number_of_frequencies = int(round(psd_duration * sampling_frequency)) // 2 + 1
        frequency_array = np.linspace(0, sampling_frequency / 2, number_of_frequencies)
        psd_array = np.array(
            power_spectral_density.get_power_spectral_density_array(frequency_array), dtype=float
        )
        replaced = ~np.isfinite(psd_array) | (frequency_array < minimum_frequency)
        psd_array[replaced] = 0
        psd_array[replaced] = np.max(psd_array)
        autocorrelation = autocorrelation_from_power_spectral_density(psd_array, sampling_frequency)
        return cls(autocorrelation[:int(round(duration * sampling_frequency))])

    @classmethod
    def from_interferometer(cls, interferometer, psd_duration=1024):
        """
        Set up the covariance matrix for the data and power spectral density of an interferometer

        Parameters
        ==========
        interferometer: bilby.gw.detector.Interferometer
            The interferometer, with its data set. Its minimum frequency is used.
        psd_duration: float, optional
            See :code:`from_power_spectral_density`

        Returns
        =======
        ToeplitzNoiseCovariance: The covariance matrix for the data segment
        """
        return cls.from_power_spectral_density(
            power_spectral_density=interferometer.power_spectral_density,
            sampling_frequency=interferometer.sampling_frequency,
            duration=interferometer.duration,
            minimum_frequency=interferometer.minimum_frequency,
            psd_duration=psd_duration,
        )

    def inverse_product(self, vector):
        """
        Multiply a vector, or each column of a matrix, by the inverse covariance matrix

        This uses the Gohberg-Semencul representation

            C^-1 v = (1 / x[0]) [L(x) L(x)^T v - L(z) L(z)^T v],

        where x is the first column of C^-1, z = (0, y[0], ..., y[-2]) with y the
        reverse of x, and L(w) is the lower triangular Toeplitz matrix with first
        column w. The products with Toeplitz matrices use FFTs.

        Parameters
        ==========
        vector: array_like
            Vector, or matrix with one vector per column

        Returns
        =======
        array_like: The product, of the same shape as the input
        """
        x, y = self.x, self.y
        first = np.concatenate(([x[0]], np.zeros(len(x) - 1)))
        shifted = np.concatenate(([0.0], y[:-1]))
        zeros = np.zeros(len(x))
        return (1.0 / x[0]) * (
            matmul_toeplitz((x, first), matmul_toeplitz((first, x), vector))
            - matmul_toeplitz((shifted, zeros), matmul_toeplitz((zeros, shifted), vector))
        )

    def inner_product(self, a, b):
        """
        Compute the noise-weighted inner product a^T C^-1 b

        Parameters
        ==========
        a, b: array_like
            Time series

        Returns
        =======
        float: The inner product
        """
        return np.dot(a, self.inverse_product(b))
