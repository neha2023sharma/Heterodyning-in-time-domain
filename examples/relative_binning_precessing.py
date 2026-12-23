#!/usr/bin/env python
"""
Parameter estimation with time-domain relative binning and IMRPhenomTPHM, for an
injected precessing binary black hole.

This samples in the geocentric time and marginalizes over the distance.
"""
import bilby
import numpy as np
from heterodyning_td import (
    RelativeBinningTimeDomainGravitationalWaveTransient,
    TimeDomainWaveformGenerator,
    inject_time_domain_signal,
)

duration = 2.0
sampling_frequency = 4096.0
post_trigger_duration = 0.5
outdir = "outdir"
label = "relative_binning_precessing"
bilby.core.utils.setup_logger(outdir=outdir, label=label)
bilby.core.utils.random.seed(88170235)

injection_parameters = dict(
    chirp_mass=28.0,
    mass_ratio=0.4,
    a_1=0.7,
    a_2=0.4,
    tilt_1=1.1,
    tilt_2=0.6,
    phi_12=1.7,
    phi_jl=0.4,
    luminosity_distance=1000.0,
    theta_jn=1.0,
    psi=2.659,
    phase=1.3,
    geocent_time=1126259642.413,
    ra=1.375,
    dec=-1.2108,
)

# The signal must reach the minimum frequency before the start of the data
waveform_generator = TimeDomainWaveformGenerator(
    waveform_arguments=dict(
        waveform_approximant="IMRPhenomTPHM",
        minimum_frequency=10.0,
        reference_frequency=20.0,
    )
)

# The noise covariance matrices use the power spectral densities and minimum frequencies
# of the interferometers
ifos = bilby.gw.detector.InterferometerList(["H1", "L1", "V1"])
ifos.set_strain_data_from_power_spectral_densities(
    sampling_frequency=sampling_frequency,
    duration=duration,
    start_time=injection_parameters["geocent_time"] + post_trigger_duration - duration,
)
inject_time_domain_signal(
    interferometers=ifos, parameters=injection_parameters, waveform_generator=waveform_generator
)

priors = bilby.core.prior.PriorDict(
    dict(
        chirp_mass=bilby.core.prior.Uniform(26, 30, "chirp_mass"),
        mass_ratio=bilby.core.prior.Uniform(1 / 6, 1, "mass_ratio"),
        a_1=bilby.core.prior.Uniform(0, 0.99, "a_1"),
        a_2=bilby.core.prior.Uniform(0, 0.99, "a_2"),
        tilt_1=bilby.core.prior.Sine(name="tilt_1"),
        tilt_2=bilby.core.prior.Sine(name="tilt_2"),
        phi_12=bilby.core.prior.Uniform(0, 2 * np.pi, "phi_12", boundary="periodic"),
        phi_jl=bilby.core.prior.Uniform(0, 2 * np.pi, "phi_jl", boundary="periodic"),
        luminosity_distance=bilby.gw.prior.UniformSourceFrame(100, 5000, name="luminosity_distance"),
        theta_jn=bilby.core.prior.Sine(name="theta_jn"),
        ra=bilby.core.prior.Uniform(0, 2 * np.pi, "ra", boundary="periodic"),
        dec=bilby.core.prior.Cosine(name="dec"),
        psi=bilby.core.prior.Uniform(0, np.pi, "psi", boundary="periodic"),
        phase=bilby.core.prior.Uniform(0, 2 * np.pi, "phase", boundary="periodic"),
        geocent_time=bilby.core.prior.Uniform(
            injection_parameters["geocent_time"] - 0.01, injection_parameters["geocent_time"] + 0.01, "geocent_time"
        ),
    )
)

likelihood = RelativeBinningTimeDomainGravitationalWaveTransient(
    interferometers=ifos,
    waveform_generator=waveform_generator,
    fiducial_parameters=injection_parameters,
    distance_marginalization=True,
    priors=priors,
)
# The likelihood fixes the distance in priors to a reference value. It is reconstructed after the run.

if __name__ == "__main__":
    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        nlive=500,
        sample="acceptance-walk",
        naccept=60,
        npool=16,
        injection_parameters=injection_parameters,
        outdir=outdir,
        label=label,
    )
    samples = bilby.gw.conversion.generate_posterior_samples_from_marginalized_likelihood(
        result.posterior, likelihood, npool=1
    )
    result.posterior = samples
    result.save_to_file(overwrite=True)
    result.plot_corner()
