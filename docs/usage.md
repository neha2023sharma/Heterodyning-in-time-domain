# heterodyning_td

Time-domain gravitational-wave likelihoods with relative binning (heterodyning), built on [bilby](https://github.com/bilby-dev/bilby). The method is described in [arXiv:2601.11239](https://arxiv.org/abs/2601.11239). The waveforms are IMRPhenomT and IMRPhenomTHM for aligned spins, and IMRPhenomTP and IMRPhenomTPHM for precessing spins.

The structure and style follow bilby at commit `8ee582ac16e4d77edbb9cf1955c3870fb6a8623c`.

## Installation

```bash
uv pip install -e .
```

## Contents

| Module | Contents |
|---|---|
| `likelihood/base.py` | `TimeDomainGravitationalWaveTransient`, the exact likelihood |
| `likelihood/relative.py` | `RelativeBinningTimeDomainGravitationalWaveTransient`, for all waveforms |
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

## Usage notes

- **Injections:** use `inject_time_domain_signal`. The injection methods of bilby work in the frequency domain, remove the signal below `minimum_frequency` of the interferometer and wrap it around the ends of the data. They raise an error with `TimeDomainWaveformGenerator`.
- **Two minimum frequencies:** `minimum_frequency` of the interferometer sets the lower edge of the analysis band, 20 Hz by default. In the noise covariance matrix, the power spectral density outside the band is replaced by 100 times its maximum there, as in bilby PR #1161, so noise outside the band is ignored. The factor is the argument `fill_multiplier` of `ToeplitzNoiseCovariance.from_interferometer`. `minimum_frequency` in the waveform arguments is where the waveform starts. The signal should reach it before the start of the data, and a warning is given if it does not.
- **Noise:** the noise and the covariance matrix must agree. The likelihood computes the covariance matrix from the power spectral density and frequency band that the interferometer has at that moment, so set these first.
- **Real data:** set the time-domain data directly, for example with `strain_data.set_from_time_domain_strain`. The likelihood uses them without a window.
- **Time parameter:** `time_reference="H1"` samples in `H1_time`, and the default samples in `geocent_time`.
- **Marginalization:** only over distance.
- **Several likelihoods for the same data:** pass `noise_covariances=likelihood.noise_covariances` to compute the covariance matrices only once.

## Precessing spins

Set `waveform_approximant` to `"IMRPhenomTP"` or `"IMRPhenomTPHM"` in the waveform arguments, and use the spin parameters of bilby: `a_1`, `a_2`, `tilt_1`, `tilt_2`, `phi_12` and `phi_jl`, defined at `reference_frequency`. The likelihoods are the same as for aligned spins, see `examples/relative_binning_precessing.py`.

In the co-precessing frame the modes h_lm are similar to those for aligned spins, and h_plus - i h_cross = sum_lm Z_lm(t) h_lm(t). The factors Z_lm contain the rotation from the co-precessing frame. Relative binning interpolates the product of Z_lm, the antenna patterns and the ratio of h_lm to a fiducial mode with aligned spins, so the summary data are the same as for aligned spins.

Use phenomxpy for precessing spins. The precession angles of lalsimulation, also in its standard functions, change by finite amounts when the parameters change by rounding errors, and depend on `delta_time`. This changes ln L by up to several units.

## NR surrogates

The `waveform_approximant` is the name of the surrogate.

| Surrogate | Spins | Data file |
|---|---|---|
| NRHybSur3dq8 | aligned | 213 MB |
| NRHybSur2dq15 | aligned, zero for the lighter object | 20 MB |
| NRSur7dq4 | precessing | 17 MB |
| NRSur7dq4v2 | precessing, with a better merger and ringdown and the l = 5 modes | 78 MB |

They need `pip install gwsurrogate`, and the data file, which is downloaded once with

```
python -c "import gwsurrogate; gwsurrogate.catalog.pull('NRSur7dq4')"
```

NRSur7dq4 and NRSur7dq4v2 start 4300 total masses before the peak, which is 1.3 s for 60 solar masses and 2.1 s for 100 (in the detector frame). The data have to start after that for all the masses in the prior, and the `reference_frequency` has to be reached after that, otherwise there is an error that gives the allowed range.

## Effective-one-body waveforms and tides

The `waveform_approximant` is one of these names.

| Waveform | Objects | Package |
|---|---|---|
| TEOBResumS | black holes, aligned spins | `teobresums` |
| TEOBResumSTidal | neutron stars, aligned spins, `lambda_1` and `lambda_2` (or `lambda_tilde` and `delta_lambda_tilde`) | `teobresums` |
| SEOBNRv5HM | black holes, aligned spins | `pyseobnr` |
| SEOBNRv5PHM | black holes, precessing spins | `pyseobnr` |

These packages compute the whole waveform for each call, so relative binning saves less time than for the other waveforms. The time of a waveform on one core was about 13 ms for TEOBResumS, 20 ms for TEOBResumSTidal (160 s long), 40 to 60 ms for SEOBNRv5HM and 70 to 90 ms for SEOBNRv5PHM. The gain is small for SEOBNRv5, and large for long signals of neutron stars.

- **Time 0** is the peak of the (2, 2) mode. The signal of TEOBResumSTidal ends at the merger.
- **SEOBNRv5** changes by up to 0.5% of its peak if a parameter changes by a rounding error. TEOBResumS has jumps of a few percent at some parameters.
- **Neutron stars** need long data. The setup of the noise covariance matrix takes about 20 s per detector for 32 s of data at 4096 Hz, and grows with the square of the duration.

Both packages need the GSL library. For example, with GSL from conda, on macOS with Python 3.13:

```
CFLAGS="-Wno-int-conversion -I$CONDA_PREFIX/include" LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib" pip install teobresums
echo "setuptools<80" > constraints.txt
CFLAGS="-DPyInt_FromLong=PyLong_FromLong -DPyInt_AsLong=PyLong_AsLong -DPyInt_Check=PyLong_Check" GSL_CONFIG=$CONDA_PREFIX/bin/gsl-config PIP_CONSTRAINT=constraints.txt pip install pyseobnr
```

## Two exact likelihoods

| Class | Waveform |
|---|---|
| `TimeDomainGravitationalWaveTransient` | evaluated at the times of the data in each interferometer. Relative binning uses the same functions, at the edges of the bins. |
| `ShiftedWaveformTimeDomainGravitationalWaveTransient` | generated once by the package on its own time grid, then projected and moved to each interferometer |

The second one does not evaluate waveforms at given times, so it is an independent test of the first one and of relative binning. The data, noise covariance matrices and inner products are the same.

```python
likelihood = ShiftedWaveformTimeDomainGravitationalWaveTransient(
    interferometers, waveform_generator, placement="fd_shift"
)
inject_time_domain_signal(interferometers, parameters, waveform_generator, placement="fd_shift")
```

- `placement="fd_shift"` (default) moves the signal by whole samples, and by the rest with a Fourier phase shift.
- `placement="nearest"` moves it to the closest sample. The error of up to half a sample changed ln L by 1 to 40 near its maximum at 4096 Hz, for SNRs from 12 to 40, so use it only for tests.

Differences of ln L between the two exact likelihoods with `fd_shift`, for 8 signals with SNRs from 12 to 40 and 13 templates each, within 20 of the maximum:

| Waveform | Largest difference | Reason |
|---|---|---|
| IMRPhenomT, THM, TP, TPHM | 0.005 | |
| IMRPhenomTP, IMRPhenomTPHM with lalsimulation | 0.02 | |
| SEOBNRv5PHM, NRSur7dq4, NRSur7dq4v2 | 0.03 | |
| NRHybSur3dq8, NRHybSur2dq15 | 0.08 | phase at the reference frequency, up to 5e-4 rad |
| TEOBResumS, SEOBNRv5HM | 0.2 | time of the peak, up to 1e-5 s, and rounding errors in the package |
| TEOBResumSTidal | 1.4 | the signal ends abruptly at the merger, which 4096 Hz can not represent. With 2 s of data, the largest difference was 2.0 at 4096 Hz, 0.3 at 8192 Hz and 0.12 at 16384 Hz. |

## Note on the bins of relative binning

The default bins depend on the waveform. The number of bins is for H1 and 4 s of data at 2048 Hz.

| Waveform | `epsilon` | `spacing` | `spacing_times` | Bins |
|---|---|---|---|---|
| IMRPhenomT, IMRPhenomTHM | (1.0, 0.5) | (4, 8, 100) | (0.02, 0.05) | about 85 |
| IMRPhenomTP, IMRPhenomTPHM with phenomxpy | (0.6, 0.6) | (1, 5, 100) | (0.03, 0.1) | about 167 |
| IMRPhenomTP, IMRPhenomTPHM with lalsimulation | (0.5, 0.1) | (1, 5, 100) | (0.03, 0.1) | about 195 |
| NRHybSur3dq8, NRHybSur2dq15, TEOBResumS, TEOBResumSTidal, SEOBNRv5HM | (0.6, 0.6) | (1, 5, 100) | (0.03, 0.1) | about 167 |
| NRSur7dq4, NRSur7dq4v2, SEOBNRv5PHM | (0.2, 0.2) | (1, 5, 100) | (0.03, 0.1) | about 200, for 1.5 to 2 s of data |

The first setting is from Aditya Vijaykumar's code for higher modes. To use other bins, pass `epsilon`, `spacing` and `spacing_times` to the likelihood.

These are the largest errors of ln L for IMRPhenom waveforms, for at least 31 signals with 20 templates each, at the templates whose ln L is within 20 of the maximum. The defaults are in bold:

| Bins | T | THM | TP, phenomxpy | TPHM, phenomxpy | TP, lalsimulation | TPHM, lalsimulation |
|---|---|---|---|---|---|---|
| 85 | **0.008** | **0.07** | 0.11 | 0.11 | 1.0 | 1.0 |
| 167 | 0.001 | 0.004 | **0.005** | **0.006** | 0.15 | 0.15 |
| 195 | 0.001 | 0.001 | 0.004 | 0.004 | **0.005** | **0.005** |

- **Precessing spins** need bins that are one sample wide just after the peak. With lalsimulation these waveforms are not smooth, and the likelihood gives a warning if its bins are wider than the default.
- **Higher modes** make the number of bins matter for the speed, since a matrix with all the modes and bins is multiplied in each call. For IMRPhenomTHM, three detectors and 2 s of data at 4096 Hz, a call takes about 0.7 ms with the default (84 bins there) and 2.4 to 3 ms with the setting for 167 bins (236 bins there).
- **The surrogates** were tested with 12 signals and 15 templates each. The largest errors with 167 bins are 0.08 for NRHybSur3dq8 and 0.03 for NRHybSur2dq15, and with 85 bins 2.3 and 0.06.
- **NRSur7dq4** has modes that oscillate at the orbital frequency, so it needs several bins per orbit in the inspiral. With the default, the largest errors for 12 signals and 15 templates each are 0.06 for both. With the setting for 167 bins, they were up to 0.4.
- **The effective-one-body waveforms** were tested with 12 signals and 15 templates each, and TEOBResumSTidal with 8 signals of neutron stars and 13 templates each. The largest errors with the default are 0.001 for TEOBResumS and TEOBResumSTidal, 0.003 for SEOBNRv5HM and 0.014 for SEOBNRv5PHM. SEOBNRv5PHM had errors up to 0.5 with the setting for 167 bins.
- **The number of bins depends on the sampling frequency**, since `spacing` is a number of samples.
- **Signals that start inside the data** are not included here. Relative binning is not accurate for them with any bins, and the likelihood gives a warning.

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
- **Bins:** they are set up around the fiducial signal, and not around the injection, so they also work for real data. The default bins are different, see the note above. The earlier code used about 327 for the (2, 2) mode.
- **Names:** `epsilon_array_per_detector` is now `epsilon`, `time_split_per_detector` is `time_split`, `fmin` and `fref` are waveform arguments, and `Set_Fiducial_parameters` is `update_fiducial_parameters=True`.

## Tests

```bash
python -m pytest test
```
