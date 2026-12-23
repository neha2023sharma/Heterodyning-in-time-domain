import numpy as np
from bilby.gw.likelihood import GravitationalWaveTransient

from ..covariance import ToeplitzNoiseCovariance
from ..detector import get_time_domain_detector_response


class TimeDomainGravitationalWaveTransient(GravitationalWaveTransient):
    """
    A gravitational-wave transient likelihood object in the time domain

    The noise is assumed to be stationary and Gaussian. Its covariance matrix C is a
    symmetric Toeplitz matrix, and the inner products <a, b> = a^T C^-1 b use the
    Gohberg-Semencul representation of the inverse, see https://arxiv.org/abs/2601.11239.
    The log likelihood ratio is <d, h> - <h, h> / 2.

    The data are the :code:`time_domain_strain` of the interferometers. If the data were
    set in the frequency domain, :code:`bilby` removes them below the minimum frequency
    of the interferometer.

    Parameters
    ==========
    interferometers: bilby.gw.detector.InterferometerList
        The interferometers, which contain the data and power spectral densities
    waveform_generator: heterodyning_td.waveform_generator.TimeDomainWaveformGenerator
        An object which computes the time-domain strain of the signal, given some
        set of parameters
    noise_covariances: dict, optional
        The :code:`heterodyning_td.covariance.ToeplitzNoiseCovariance` of each
        interferometer, labelled by its name. By default they are computed from the power
        spectral densities and minimum frequencies of the interferometers. Pass
        the attribute :code:`noise_covariances` of another likelihood to avoid
        computing them again.
    distance_marginalization: bool, optional
        If true, marginalize over distance in the likelihood, see
        :code:`bilby.gw.likelihood.GravitationalWaveTransient`
    priors: dict, optional
        If given, used in the distance marginalization. The distance prior is
        then replaced by a fixed reference distance.
    distance_marginalization_lookup_table: (dict, str), optional
        See :code:`bilby.gw.likelihood.GravitationalWaveTransient`
    reference_frame: (str, bilby.gw.detector.InterferometerList, list), optional
        Definition of the reference frame for the sky location, see
        :code:`bilby.gw.likelihood.GravitationalWaveTransient`
    time_reference: str, optional
        Name of the reference for the sampled time parameter: "geocenter" (default)
        to sample in geocent_time, or, for example, "H1" to sample in H1_time

    Notes
    =====
    Time, phase and calibration marginalization are not supported.
    """

    def __init__(
        self,
        interferometers,
        waveform_generator,
        noise_covariances=None,
        distance_marginalization=False,
        priors=None,
        distance_marginalization_lookup_table=None,
        reference_frame="sky",
        time_reference="geocenter",
    ):
        super().__init__(
            interferometers=interferometers,
            waveform_generator=waveform_generator,
            distance_marginalization=distance_marginalization,
            priors=priors,
            distance_marginalization_lookup_table=distance_marginalization_lookup_table,
            jitter_time=False,
            reference_frame=reference_frame,
            time_reference=time_reference,
        )
        if noise_covariances is None:
            noise_covariances = {
                interferometer.name: ToeplitzNoiseCovariance.from_interferometer(interferometer)
                for interferometer in self.interferometers
            }
        self.noise_covariances = noise_covariances
        self.weighted_data = dict()
        for interferometer in self.interferometers:
            name = interferometer.name
            strain = interferometer.time_domain_strain
            if len(noise_covariances[name]) != len(strain):
                raise ValueError(
                    f"The noise covariance matrix of {name} is for {len(noise_covariances[name])} samples, "
                    f"but the data have {len(strain)}."
                )
            self.weighted_data[name] = noise_covariances[name].inverse_product(strain)

    def _calculate_noise_log_likelihood(self):
        return -0.5 * sum(
            np.dot(self.weighted_data[interferometer.name], interferometer.time_domain_strain)
            for interferometer in self.interferometers
        )

    def calculate_inner_products(self, interferometer, parameters):
        """
        Compute the inner products of the signal with the data and with itself

        Parameters
        ==========
        interferometer: bilby.gw.detector.Interferometer
            The interferometer
        parameters: dict
            Parameters of the signal, including ra, dec and geocent_time

        Returns
        =======
        d_inner_h, h_inner_h: float
            The inner products
        """
        signal = get_time_domain_detector_response(interferometer, self.waveform_generator, parameters)
        d_inner_h = np.dot(self.weighted_data[interferometer.name], signal)
        h_inner_h = self.noise_covariances[interferometer.name].inner_product(signal, signal)
        return d_inner_h, h_inner_h

    def calculate_snrs(self, waveform_polarizations, interferometer, *, return_array=True, parameters):
        """
        Compute the snrs

        Parameters
        ==========
        waveform_polarizations: dict
            Not used. It is an argument for compatibility with :code:`bilby`.
        interferometer: bilby.gw.detector.Interferometer
            The bilby interferometer object
        return_array: bool
            Not used. It is an argument for compatibility with :code:`bilby`.
        parameters: dict
            Parameters of the signal, including ra, dec and geocent_time

        Returns
        =======
        calculated_snrs: _CalculatedSNRs
            An object containing the SNR quantities
        """
        d_inner_h, h_inner_h = self.calculate_inner_products(interferometer, parameters)
        with np.errstate(divide="ignore", invalid="ignore"):
            matched_filter_snr = np.divide(d_inner_h, np.sqrt(h_inner_h))
        return self._CalculatedSNRs(
            d_inner_h=d_inner_h,
            optimal_snr_squared=h_inner_h,
            complex_matched_filter_snr=matched_filter_snr,
        )
