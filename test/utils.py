import bilby
import numpy as np
from heterodyning_td import (
    TimeDomainGravitationalWaveTransient,
    TimeDomainWaveformGenerator,
    ToeplitzNoiseCovariance,
    inject_time_domain_signal,
)

ALL_MODES = [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)]
DURATION = 2
SAMPLING_FREQUENCY = 4096
PARAMETERS = dict(
    chirp_mass=28.0, mass_ratio=0.8, chi_1=0.3, chi_2=-0.2, luminosity_distance=400.0, theta_jn=0.7,
    phase=1.1, psi=0.6, ra=1.3, dec=-0.4, geocent_time=1126259462.4,
)
_covariances = dict()


def get_waveform_generator(modes, **kwargs):
    arguments = dict(
        waveform_approximant="IMRPhenomTHM", mode_array=modes, minimum_frequency=10.0, reference_frequency=20.0
    )
    arguments.update(kwargs)
    return TimeDomainWaveformGenerator(waveform_arguments=arguments)


def get_interferometers(names, start_time=PARAMETERS["geocent_time"] - 1.5, zero_noise=True):
    interferometers = bilby.gw.detector.InterferometerList(list(names))
    arguments = dict(sampling_frequency=SAMPLING_FREQUENCY, duration=DURATION, start_time=start_time)
    if zero_noise:
        interferometers.set_strain_data_from_zero_noise(**arguments)
    else:
        interferometers.set_strain_data_from_power_spectral_densities(**arguments)
    return interferometers


def get_covariances(names):
    """Noise covariance matrices, computed only once since they do not depend on the data"""
    for name in names:
        if name not in _covariances:
            _covariances[name] = ToeplitzNoiseCovariance.from_interferometer(get_interferometers([name])[0])
    return {name: _covariances[name] for name in names}


def get_covariance_of_earlier_code(name):
    """Noise covariance matrix with the maximum of the power spectral density in the band used below 20 Hz"""
    interferometer = get_interferometers([name])[0]
    psd = interferometer.power_spectral_density
    frequencies = np.linspace(0, SAMPLING_FREQUENCY / 2, 1024 * SAMPLING_FREQUENCY // 2 + 1)
    in_band = psd.get_power_spectral_density_array(frequencies)[frequencies >= 20]
    return ToeplitzNoiseCovariance.from_interferometer(
        interferometer, fill_value=np.max(in_band[np.isfinite(in_band)])
    )


def get_exact_likelihood(modes, names=("H1", "L1"), zero_noise=True):
    """Exact likelihood of data that contain a signal with the given modes"""
    interferometers = get_interferometers(names, zero_noise=zero_noise)
    waveform_generator = get_waveform_generator(modes)
    inject_time_domain_signal(interferometers, PARAMETERS, waveform_generator)
    return TimeDomainGravitationalWaveTransient(
        interferometers, waveform_generator, noise_covariances=get_covariances(names)
    )
