"""
Projection of time-domain waveforms on bilby interferometers.

The waveform is evaluated directly at the times of the data, relative to the arrival
of the peak in each interferometer. No Fourier transform is involved, unlike in
:code:`bilby.gw.detector.Interferometer.get_detector_response`.
"""
import numpy as np
from bilby.core.utils import logger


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


def get_time_domain_detector_response(interferometer, waveform_generator, parameters):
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

    Returns
    =======
    array_like: The time-domain signal
    """
    polarizations = waveform_generator.strain_at_times(
        get_times_from_peak(interferometer, parameters), parameters
    )
    f_plus, f_cross = get_antenna_response(interferometer, parameters)
    return f_plus * polarizations["plus"] + f_cross * polarizations["cross"]


def inject_time_domain_signal(interferometers, parameters, waveform_generator):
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
        signal = get_time_domain_detector_response(interferometer, waveform_generator, parameters)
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
