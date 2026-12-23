import numpy as np
from bilby.gw.likelihood import GravitationalWaveTransient

from ..covariance import ToeplitzNoiseCovariance
from ..detector import get_antenna_response, get_times_from_peak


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
        spectral densities and frequency bands of the interferometers. Pass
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
        self._last_waveforms = (None, None)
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

    def _evaluate_waveform(self, waveform_function, interferometer, parameters, indices=None):
        """
        Evaluate the waveform at the times of an interferometer

        The waveform is computed at once for the times of all interferometers, and kept for the
        other interferometers, since most of the cost can be independent of the number of times.

        Parameters
        ==========
        waveform_function: func
            Method of the waveform generator with the arguments times and parameters, that
            returns a dictionary of arrays with the times along the last axis
        interferometer: bilby.gw.detector.Interferometer
            The interferometer
        parameters: dict
            Parameters of the signal, including ra, dec and geocent_time
        indices: dict, optional
            Indices of the samples of each interferometer, labelled by its name. The
            default is all the samples.

        Returns
        =======
        dict: The output of waveform_function at the times of the interferometer
        """
        key = (waveform_function.__name__, parameters, self.waveform_generator.waveform_arguments)
        if self._last_waveforms[0] != key:
            times = [
                get_times_from_peak(ifo, parameters, None if indices is None else indices[ifo.name])
                for ifo in self.interferometers
            ]
            waveform = waveform_function(np.concatenate(times), parameters)
            ends = np.cumsum([len(ifo_times) for ifo_times in times])
            waveforms = {
                ifo.name: {name: values[..., end - len(ifo_times):end] for name, values in waveform.items()}
                for ifo, ifo_times, end in zip(self.interferometers, times, ends)
            }
            self._last_waveforms = ((key[0], parameters.copy(), key[2].copy()), waveforms)
        return self._last_waveforms[1][interferometer.name]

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
        polarizations = self._evaluate_waveform(self.waveform_generator.strain_at_times, interferometer, parameters)
        f_plus, f_cross = get_antenna_response(interferometer, parameters)
        signal = f_plus * polarizations["plus"] + f_cross * polarizations["cross"]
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
