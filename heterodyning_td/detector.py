"""
Projection of time-domain waveforms on the interferometers

The waveform is evaluated at the times of the data relative to the arrival of the peak
in each interferometer, or shifted to them from its own time grid.
"""
import numpy as np
from bilby.core.utils import logger
from scipy.fft import next_fast_len

# Zeros added before and after a signal before it is shifted by a fraction of a sample
PADDING = 32
PLACEMENTS = ("fd_shift", "nearest")


def get_times_from_peak(interferometer, parameters, indices=None):
    """
    Times of the data relative to the arrival of the peak of the signal in an interferometer

    Parameters
    ==========
    interferometer: bilby.gw.detector.Interferometer
        The interferometer, with its data set
    parameters: dict
        Parameters of the signal, including ra, dec and geocent_time
    indices: array_like, optional
        Indices of the samples. The default is all the samples of the data.

    Returns
    =======
    array_like: The times in seconds
    """
    time_delay = interferometer.time_delay_from_geocenter(
        parameters["ra"], parameters["dec"], parameters["geocent_time"]
    )
    # Subtract the two GPS times first, since they are ~1e9 s, and only then add small numbers
    peak_time = (parameters["geocent_time"] - interferometer.start_time) + time_delay
    if indices is None:
        indices = np.arange(int(round(interferometer.duration * interferometer.sampling_frequency)))
    return indices / interferometer.sampling_frequency - peak_time


def get_antenna_response(interferometer, parameters):
    """
    Antenna response to the plus and cross polarizations

    Parameters
    ==========
    interferometer: bilby.gw.detector.Interferometer
        The interferometer
    parameters: dict
        Parameters of the signal, including ra, dec, psi and geocent_time

    Returns
    =======
    f_plus, f_cross: float
        The antenna response functions
    """
    if interferometer.reference_time is None:
        antenna_time = parameters["geocent_time"]
    else:
        antenna_time = interferometer.reference_time
    return tuple(
        interferometer.antenna_response(
            parameters["ra"], parameters["dec"], antenna_time, parameters["psi"], mode
        )
        for mode in ("plus", "cross")
    )


def shift_by_fraction_of_sample(signal, fraction, padding=PADDING):
    """
    Delay a time series by a fraction of a sample with a Fourier phase shift

    Parameters
    ==========
    signal: array_like
        The time series
    fraction: float
        The delay in samples
    padding: int
        The number of zeros added before and after the signal

    Returns
    =======
    array_like: The delayed time series, of length len(signal) + 2 * padding
    """
    length = next_fast_len(len(signal) + 2 * padding)
    padded = np.zeros(length)
    padded[padding:padding + len(signal)] = signal
    phase = np.exp(-2j * np.pi * np.fft.rfftfreq(length) * fraction)
    return np.fft.irfft(np.fft.rfft(padded) * phase, n=length)[:len(signal) + 2 * padding]


def place_time_domain_signal(signal, position, number_of_samples, placement="fd_shift"):
    """
    Move a signal, sampled at the sampling frequency of the data, to the samples of the data

    Samples of the signal outside the data are dropped, and the data outside the signal are zero.

    Parameters
    ==========
    signal: array_like
        The signal on its own time grid
    position: float
        Position of the first sample of the signal in the data, in samples
    number_of_samples: int
        The number of samples of the data
    placement: str
        "fd_shift" or "nearest", see
        :code:`heterodyning_td.likelihood.ShiftedWaveformTimeDomainGravitationalWaveTransient`

    Returns
    =======
    array_like: The signal on the samples of the data
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}, not {placement!r}.")
    offset = int(np.floor(position + 0.5))
    if placement == "fd_shift":
        signal = shift_by_fraction_of_sample(signal, position - offset)
        offset -= PADDING
    placed = np.zeros(number_of_samples)
    first, last = max(0, -offset), min(len(signal), number_of_samples - offset)
    if last > first:
        placed[offset + first:offset + last] = signal[first:last]
    return placed


def project_and_place(interferometer, polarizations, parameters, antenna_response, placement="fd_shift"):
    """
    Signal in an interferometer from polarizations on their own time grid

    Parameters
    ==========
    interferometer: bilby.gw.detector.Interferometer
        The interferometer, with its data set
    polarizations: dict
        Output of :code:`heterodyning_td.native_waveforms.get_native_polarizations`, with the time step of the data
    parameters: dict
        Parameters of the signal, including ra, dec and geocent_time
    antenna_response: tuple
        Output of :code:`get_antenna_response`
    placement: str
        See :code:`place_time_domain_signal`

    Returns
    =======
    array_like: The time-domain signal at the times of the data
    """
    f_plus, f_cross = antenna_response
    signal = f_plus * polarizations["plus"] + f_cross * polarizations["cross"]
    first_time = get_times_from_peak(interferometer, parameters, indices=np.array([0]))[0]
    position = (polarizations["epoch"] - first_time) * interferometer.sampling_frequency
    number_of_samples = int(round(interferometer.duration * interferometer.sampling_frequency))
    return place_time_domain_signal(signal, position, number_of_samples, placement)


def get_time_domain_detector_response(interferometer, waveform_generator, parameters, placement=None):
    """
    Signal in an interferometer at the times of its data

    Parameters
    ==========
    interferometer: bilby.gw.detector.Interferometer
        The interferometer, with its data set
    waveform_generator: heterodyning_td.waveform_generator.TimeDomainWaveformGenerator
        The waveform generator
    parameters: dict
        Parameters of the signal
    placement: str, optional
        By default the waveform is evaluated at the times of the data. With "fd_shift" or "nearest" it is
        generated on its own time grid and moved to them, see :code:`place_time_domain_signal`.

    Returns
    =======
    array_like: The time-domain signal
    """
    if placement is not None:
        return project_and_place(
            interferometer, waveform_generator.native_strain(parameters, interferometer.sampling_frequency),
            parameters, get_antenna_response(interferometer, parameters), placement,
        )
    polarizations = waveform_generator.strain_at_times(
        get_times_from_peak(interferometer, parameters), parameters
    )
    f_plus, f_cross = get_antenna_response(interferometer, parameters)
    return f_plus * polarizations["plus"] + f_cross * polarizations["cross"]


def inject_time_domain_signal(interferometers, parameters, waveform_generator, placement=None):
    """
    Add a signal to the time-domain data of interferometers

    Use this function instead of :code:`inject_signal` of the interferometers, which
    injects in the frequency domain, removes the signal below the minimum
    frequency, and wraps it around the ends of the data segment.

    Parameters
    ==========
    interferometers: bilby.gw.detector.InterferometerList
        The interferometers, with their data set, for example to zero noise
    parameters: dict
        Parameters of the signal, including ra, dec, psi and geocent_time
    waveform_generator: heterodyning_td.waveform_generator.TimeDomainWaveformGenerator
        The waveform generator
    placement: str, optional
        See :code:`get_time_domain_detector_response`

    Returns
    =======
    dict: The injected time-domain signal in each interferometer
    """
    signals = dict()
    for interferometer in interferometers:
        if not interferometer.strain_data.time_within_data(parameters["geocent_time"]):
            logger.warning(
                f"Injecting signal outside segment, start_time={interferometer.start_time}, "
                f"merger time={parameters['geocent_time']}."
            )
        signal = get_time_domain_detector_response(interferometer, waveform_generator, parameters, placement)
        interferometer.strain_data.set_from_time_domain_strain(
            interferometer.time_domain_strain + signal,
            sampling_frequency=interferometer.sampling_frequency,
            duration=interferometer.duration,
            start_time=interferometer.start_time,
        )
        interferometer.meta_data["parameters"] = parameters
        signals[interferometer.name] = signal
        logger.info(f"Injected signal in {interferometer.name}: {parameters}")
    return signals
