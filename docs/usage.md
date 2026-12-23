# heterodyning_td

Time-domain gravitational-wave likelihoods with relative binning (heterodyning), built on [bilby](https://github.com/bilby-dev/bilby). The method is described in [arXiv:2601.11239](https://arxiv.org/abs/2601.11239). The waveforms are IMRPhenomT and IMRPhenomTHM, for aligned spins.

The structure and style follow bilby at commit `8ee582ac16e4d77edbb9cf1955c3870fb6a8623c`.

## Installation

```bash
uv pip install -e .
```

## Contents

| Module | Contents |
|---|---|
| `likelihood/base.py` | `TimeDomainGravitationalWaveTransient`, the exact likelihood |
| `likelihood/relative.py` | `RelativeBinningTimeDomainGravitationalWaveTransient` for the (2, 2) mode, and `RelativeBinningHigherModesTimeDomainGravitationalWaveTransient` |
| `likelihood/summary_data.py` | Spline summary data |
| `covariance.py` | `ToeplitzNoiseCovariance`: autocorrelation function and Gohberg-Semencul products |
| `detector.py` | Projection on the interferometers and `inject_time_domain_signal` |
| `waveform_generator.py` | `TimeDomainWaveformGenerator` |
| `source.py`, `waveform_backends.py` | Waveforms |

## Example

```python
import bilby
from heterodyning_td import (
    RelativeBinningTimeDomainGravitationalWaveTransient,
    TimeDomainWaveformGenerator,
    inject_time_domain_signal,
)

waveform_generator = TimeDomainWaveformGenerator(
    waveform_arguments=dict(
        waveform_approximant="IMRPhenomT", minimum_frequency=10.0, reference_frequency=20.0
    )
)
ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
ifos.set_strain_data_from_power_spectral_densities(
    sampling_frequency=4096, duration=2, start_time=parameters["geocent_time"] - 1.5
)
inject_time_domain_signal(ifos, parameters, waveform_generator)
likelihood = RelativeBinningTimeDomainGravitationalWaveTransient(
    ifos, waveform_generator, fiducial_parameters=parameters
)
likelihood.log_likelihood_ratio(parameters)
```

The scripts in `examples` run the full parameter estimation.

## Things to know

- **Injections:** use `inject_time_domain_signal`. The injection methods of bilby work in the frequency domain, remove the signal below `minimum_frequency` of the interferometer and wrap it around the ends of the data. They raise an error with `TimeDomainWaveformGenerator`.
- **Two minimum frequencies:** `minimum_frequency` of the interferometer sets the lower edge of the analysis band, 20 Hz by default. In the noise covariance matrix, the power spectral density outside the band is replaced by 100 times its maximum there, as in bilby PR #1161, so noise outside the band is ignored. The factor is the argument `fill_multiplier` of `ToeplitzNoiseCovariance.from_interferometer`. `minimum_frequency` in the waveform arguments is where the waveform starts. The signal should reach it before the start of the data, and a warning is given if it does not.
- **Noise:** the noise and the covariance matrix must agree. The likelihood computes the covariance matrix from the power spectral density and frequency band that the interferometer has at that moment, so set these first.
- **Real data:** set the time-domain data directly, for example with `strain_data.set_from_time_domain_strain`. The likelihood uses them without a window.
- **Time parameter:** `time_reference="H1"` samples in `H1_time`, and the default samples in `geocent_time`.
- **Marginalization:** only over distance.
- **Several likelihoods for the same data:** pass `noise_covariances=likelihood.noise_covariances` to compute the covariance matrices only once.

## Waveform backends

Set `waveform_backend` in the waveform arguments:

- `"phenomxpy"` (default): [phenomxpy](https://gitlab.com/imrphenom-dev/phenomxpy). It needs `reference_frequency >= minimum_frequency`.
- `"lalsimulation"`: the `ModelTimes` functions of the [modified lalsuite](https://github.com/neha2023sharma/lalsuite) (branch `bilby-td-waveforms`), built with `scripts/build_lal_wheels.sh`. The tests of this backend are skipped if these functions are not installed.

The (2, 2) modes of the two agree to about 1e-5. However, lalsimulation finds the time of the reference frequency only to a relative accuracy of 1e-4, so its phase jumps by up to about 0.01 rad for some parameters. Use one backend for the injection, the fiducial waveform and the templates.

## Differences from the earlier code

The mathematics is unchanged, except for the power spectral density outside the band. `test/relative_binning_test.py` compares the log likelihood ratios with stored values from the earlier code, using its covariance matrix. These differences remain:

- **Power spectral density below 20 Hz:** the earlier code replaced it by its maximum above 20 Hz, which is much smaller than the noise of a real detector below 20 Hz. It is now 100 times its maximum below 20 Hz. This lowers SNR² by about 1.3% for a total mass of about 65 solar masses and a waveform from 10 Hz.
- **Data segment:** all interferometers have the same start time, as in bilby. Before, the data of each interferometer were shifted by the time delay of the injection.
- **H1 time:** antenna patterns and time delays are evaluated at the geocentric time that corresponds to `H1_time`, as in bilby, and not at `H1_time`. The log likelihood ratio changes by less than 1e-3 near the maximum, for an SNR of about 20.
- **GPS times:** bilby converts `H1_time` to a geocentric GPS time, which is rounded to about 1e-7 s.
- **Bins:** they are set up around the fiducial signal, and not around the injection, so they also work for real data.
- **Names:** `epsilon_array_per_detector` is now `epsilon`, `time_split_per_detector` is `time_split`, `fmin` and `fref` are waveform arguments, and `Set_Fiducial_parameters` is `update_fiducial_parameters=True`.

## Tests

```bash
python -m pytest test
```
