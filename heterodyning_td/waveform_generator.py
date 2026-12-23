from bilby.gw.waveform_generator import WaveformGenerator

from . import source


class _NoFrequencyDomainPolarizations(dict):
    """
    Empty dictionary that raises an error if it is projected on an interferometer
    """

    def keys(self):
        raise NotImplementedError(
            "TimeDomainWaveformGenerator has no frequency-domain polarizations. "
            "Use heterodyning_td.inject_time_domain_signal to inject a signal."
        )


class TimeDomainWaveformGenerator(WaveformGenerator):
    """
    Waveform generator that evaluates time-domain source models at any times

    The signal arrives at a different time in each interferometer, so the likelihoods
    evaluate the waveform at the times of the data relative to the peak in each of them.

    Parameters
    ==========
    time_domain_source_model: func, optional
        Function that returns the polarizations, with the times relative to the
        peak as its first argument. The default depends on the waveform_approximant in
        the waveform_arguments: :code:`heterodyning_td.source.phenomtp_binary_black_hole`
        for IMRPhenomTP and IMRPhenomTPHM, and otherwise
        :code:`heterodyning_td.source.phenomt_binary_black_hole`.
    mode_source_model: func, optional
        Function that returns the separate modes, used for relative binning. The
        default is the function with the suffix :code:`_modes`.
    kwargs: dict
        See :code:`bilby.gw.waveform_generator.WaveformGenerator`. The
        waveform_arguments are described in
        :code:`heterodyning_td.source.phenomt_binary_black_hole`.
    """

    def __init__(self, time_domain_source_model=None, mode_source_model=None, **kwargs):
        if kwargs.get("frequency_domain_source_model") is not None:
            raise ValueError("TimeDomainWaveformGenerator needs a time-domain source model.")
        approximant = (kwargs.get("waveform_arguments") or dict()).get("waveform_approximant")
        precessing = approximant in source.PRECESSING_APPROXIMANTS
        if time_domain_source_model is None:
            time_domain_source_model = (
                source.phenomtp_binary_black_hole if precessing else source.phenomt_binary_black_hole
            )
        if mode_source_model is None:
            mode_source_model = (
                source.phenomtp_binary_black_hole_modes if precessing else source.phenomt_binary_black_hole_modes
            )
        self.mode_source_model = mode_source_model
        super().__init__(time_domain_source_model=time_domain_source_model, **kwargs)

    def get_source_parameters(self, parameters):
        """
        Convert parameters to those of the source model

        Parameters
        ==========
        parameters: dict
            Parameters in any basis that the parameter conversion supports

        Returns
        =======
        dict: The parameters of the source model, without the waveform arguments
        """
        source_parameters = self._format_parameters(parameters)
        return {key: source_parameters[key] for key in self.source_parameter_keys}

    def strain_at_times(self, times, parameters):
        """
        Evaluate the polarizations

        Parameters
        ==========
        times: array_like
            Times in seconds relative to the peak of the (2, 2) mode
        parameters: dict
            Parameters of the signal

        Returns
        =======
        dict: The plus and cross polarizations
        """
        return self.time_domain_source_model(times, **self._format_parameters(parameters))

    def modes_at_times(self, times, parameters, truncate=True):
        """
        Evaluate the separate modes

        Parameters
        ==========
        times: array_like
            Times in seconds relative to the peak of the (2, 2) mode
        parameters: dict
            Parameters of the signal
        truncate: bool, optional
            Whether the modes are zero before the signal reaches the minimum
            frequency and after the end of the ringdown

        Returns
        =======
        dict: The modes h_lm, labelled by (l, m) with positive m. For precessing spins, see
            :code:`heterodyning_td.source.phenomtp_binary_black_hole_modes`.
        """
        return self.mode_source_model(times, truncate=truncate, **self._format_parameters(parameters))

    def frequency_domain_strain(self, parameters=None, *, xp=None):
        """
        Return an empty dictionary, since there are no frequency-domain polarizations

        :code:`bilby` calls this method and passes the result on to
        :code:`calculate_snrs` of the likelihood. The likelihoods in this package do
        not use it, and evaluate the waveform at the times of each interferometer instead.
        Injecting a signal with the methods of :code:`bilby` raises an error.
        """
        return _NoFrequencyDomainPolarizations()
