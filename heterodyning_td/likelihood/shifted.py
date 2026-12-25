import numpy as np

from ..detector import PLACEMENTS, get_antenna_response, project_and_place
from .base import TimeDomainGravitationalWaveTransient


class ShiftedWaveformTimeDomainGravitationalWaveTransient(TimeDomainGravitationalWaveTransient):
    """
    An exact time-domain likelihood that shifts the waveform to each interferometer

    The waveform is generated once on the uniform time grid of its package, projected on
    each interferometer, and shifted by the time delay to the samples of the data.

    Parameters
    ==========
    placement: str, optional
        How the waveform is shifted:

        - "fd_shift" (default): by whole samples, and by the remaining fraction of a
          sample with a Fourier phase shift
        - "nearest": by the closest whole number of samples

    See :code:`TimeDomainGravitationalWaveTransient` for the other parameters.
    """

    def __init__(self, interferometers, waveform_generator, *args, placement="fd_shift", **kwargs):
        if placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {PLACEMENTS}, not {placement!r}.")
        super().__init__(interferometers, waveform_generator, *args, **kwargs)
        self.placement = placement
        self._last_polarizations = (None, None)

    def _get_native_polarizations(self, parameters, sampling_frequency):
        """
        Polarizations on the grid of the waveform package, kept for the other interferometers
        """
        key = (parameters, sampling_frequency, self.waveform_generator.waveform_arguments)
        if self._last_polarizations[0] != key:
            polarizations = self.waveform_generator.native_strain(parameters, sampling_frequency)
            self._last_polarizations = ((parameters.copy(), sampling_frequency, key[2].copy()), polarizations)
        return self._last_polarizations[1]

    def calculate_inner_products(self, interferometer, parameters):
        """
        Compute the inner products of the signal with the data and with itself

        See :code:`TimeDomainGravitationalWaveTransient.calculate_inner_products`.
        """
        polarizations = self._get_native_polarizations(parameters, interferometer.sampling_frequency)
        signal = project_and_place(
            interferometer, polarizations, parameters, get_antenna_response(interferometer, parameters), self.placement
        )
        d_inner_h = np.dot(self.weighted_data[interferometer.name], signal)
        h_inner_h = self.noise_covariances[interferometer.name].inner_product(signal, signal)
        return d_inner_h, h_inner_h
