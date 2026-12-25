from bilby.gw.conversion import convert_to_lal_binary_neutron_star_parameters
from bilby.gw.waveform_generator import WaveformGenerator

from . import source
from .native_waveforms import get_native_polarizations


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
    Waveform generator that evaluates time-domain source models at given times

    Parameters
    ==========
    time_domain_source_model: func, optional
        Function that returns the polarizations, with the times relative to the
        peak as its first argument. The default depends on the waveform_approximant,
        see :code:`heterodyning_td.source`.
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
        if approximant in source.PRECESSING_APPROXIMANTS:
            defaults = source.phenomtp_binary_black_hole, source.phenomtp_binary_black_hole_modes
        elif approximant in source.TIDAL_APPROXIMANTS:
            defaults = source.tidal_binary_neutron_star, source.tidal_binary_neutron_star_modes
            if kwargs.get("parameter_conversion") is None:
                # This also converts lambda_tilde and delta_lambda_tilde
                kwargs["parameter_conversion"] = convert_to_lal_binary_neutron_star_parameters
        else:
            defaults = source.phenomt_binary_black_hole, source.phenomt_binary_black_hole_modes
        if time_domain_source_model is None:
            time_domain_source_model = defaults[0]
        if mode_source_model is None:
            mode_source_model = defaults[1]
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

    def native_strain(self, parameters, sampling_frequency):
        """
        Polarizations on the uniform time grid of the waveform package

        Parameters
        ==========
        parameters: dict
            Parameters of the signal
        sampling_frequency: float
            Sampling frequency in Hz

        Returns
        =======
        dict: The plus and cross polarizations and the epoch, see
            :code:`heterodyning_td.native_waveforms.get_native_polarizations`
        """
        # The time step only matters for functions that evaluate the waveform at given times
        arguments = {key: value for key, value in self.waveform_arguments.items() if key != "delta_time"}
        if self.time_domain_source_model is source.phenomtp_binary_black_hole:
            arguments.setdefault("waveform_approximant", "IMRPhenomTPHM")
        return get_native_polarizations(self.get_source_parameters(parameters), 1 / sampling_frequency, **arguments)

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

        :code:`bilby` passes it to the likelihood, which does not use it.
        """
        return _NoFrequencyDomainPolarizations()
