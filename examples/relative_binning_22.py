#!/usr/bin/env python
"""
Parameter estimation with time-domain relative binning and the (2, 2) mode, for an
injected aligned-spin binary black hole.

This samples in the time of arrival at H1.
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
label = "relative_binning_22"
bilby.core.utils.setup_logger(outdir=outdir, label=label)
bilby.core.utils.random.seed(88170235)

injection_parameters = dict(
    chirp_mass=28.0,
    mass_ratio=0.8,
    chi_1=0.3,
    chi_2=-0.2,
    luminosity_distance=1000.0,
    theta_jn=0.4,
    psi=2.659,
    phase=1.3,
    geocent_time=1126259642.413,
    ra=1.375,
    dec=-1.2108,
)

# The signal must reach the minimum frequency before the start of the data
waveform_generator = TimeDomainWaveformGenerator(
    waveform_arguments=dict(
        waveform_approximant="IMRPhenomT",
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

injection_parameters["H1_time"] = injection_parameters["geocent_time"] + ifos[0].time_delay_from_geocenter(
    injection_parameters["ra"], injection_parameters["dec"], injection_parameters["geocent_time"]
)

priors = bilby.core.prior.PriorDict(
    dict(
        chirp_mass=bilby.core.prior.Uniform(26, 30, "chirp_mass"),
        mass_ratio=bilby.core.prior.Uniform(1 / 6, 1, "mass_ratio"),
        chi_1=bilby.core.prior.Uniform(-0.99, 0.99, "chi_1"),
        chi_2=bilby.core.prior.Uniform(-0.99, 0.99, "chi_2"),
        luminosity_distance=bilby.gw.prior.UniformSourceFrame(10, 5000, name="luminosity_distance"),
        theta_jn=bilby.core.prior.Sine(name="theta_jn"),
        ra=bilby.core.prior.Uniform(0, 2 * np.pi, "ra", boundary="periodic"),
        dec=bilby.core.prior.Cosine(name="dec"),
        psi=bilby.core.prior.Uniform(0, np.pi, "psi", boundary="periodic"),
        phase=bilby.core.prior.Uniform(0, 2 * np.pi, "phase", boundary="periodic"),
        H1_time=bilby.core.prior.Uniform(
            injection_parameters["H1_time"] - 0.01, injection_parameters["H1_time"] + 0.01, "H1_time"
        ),
    )
)

# With noise, the injected parameters may not be the best fiducial parameters. Set
# update_fiducial_parameters=True to maximize the likelihood over the chirp mass and mass ratio.
likelihood = RelativeBinningTimeDomainGravitationalWaveTransient(
    interferometers=ifos,
    waveform_generator=waveform_generator,
    fiducial_parameters=injection_parameters,
    update_fiducial_parameters=False,
    priors=priors,
    time_reference="H1",
    epsilon=(0.5, 0.1),
    spacing=(1, 1, 100),
    spacing_times=(0.02, 0.05),
)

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
    result.plot_corner()
