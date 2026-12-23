# Heterodyning in the Time Domain

Time-domain gravitational-wave likelihood using **relative binning (heterodyning)**, implemented for aligned-spin binary black holes with the IMRPhenomT waveform family.

This code accompanies the paper:

> **Rapid inference of gravitational-wave signals in the time domain using a heterodyned likelihood**  
> Neha Sharma, Aditya Vijaykumar, Prayush Kumar  
> [arXiv:2601.11239](https://arxiv.org/abs/2601.11239)

---

## Overview

Standard time-domain matched filtering requires evaluating the likelihood as an inner product `<d | h>` of strain data `d` against a template `h` via `C⁻¹`, the inverse noise covariance. For stationary Gaussian noise this is a symmetric Toeplitz matrix, inverted efficiently in O(N log N) via the **Gohberg–Semencul (GS) formula**.

**Relative binning** (heterodyning) reduces the cost of repeated likelihood evaluations during parameter estimation. Rather than re-evaluating `h` at every time sample, the waveform ratio `r(t) = h_test(t) / h_fiducial(t)` is interpolated between the edges of frequency-adaptive time bins, with cubic splines by default (`spline_degree=1` gives the piecewise-linear ratio of the paper). Pre-computed **summary data** absorb the expensive C⁻¹ operations at construction time, leaving each likelihood call as a cheap dot product over O(N_bins) ≪ O(N) terms.

The binning strategy, including bin placement criteria, is described in [arXiv:1806.08792](https://arxiv.org/abs/1806.08792) and [arXiv:2601.11239](https://arxiv.org/abs/2601.11239).

---

## Repository layout

```
Relative_binning_class/
    base.py                  # Shared base class (GS solver, binning, SNR)
    exact.py                 # Exact time-domain likelihood
    relative_binning.py      # Relative-binning likelihood (22 mode)
    Relative_HM.py           # Relative-binning likelihood with higher modes
    Spline_summary_data.py   # Summary data for the spline interpolation of r(t)
    Waveform_backends.py     # IMRPhenomT waveforms from phenomxpy or lalsimulation
    Exact_H1_frame.py        # Backward-compatible alias
    Exact_geocent_time.py    # Backward-compatible alias
    Relative_22_H1_frame.py  # Backward-compatible alias
    Relative_22_geocent_time.py

ACF_noise_and_covariance_matrix_data/
    Compute_x_and_y.py       # Generates GS vectors (x, y) from a PSD
    x_and_y_2_sec.pkl        # Pre-computed GS vectors (aLIGO O4 / AdV, 2 s)
    Noise.py

Examples/
    PE_relative_binning_22_mode_H1_time.py   # Full PE run (relbin)
    Exact_PE.py                              # Full PE run (exact)

Notebooks/
    Comparison_between_relbin_and_exact_log_likelihood.ipynb
    Geocent_to_H1_time_conversion.ipynb
    Time_dependent_antenna_patterns.ipynb
    Comparison_between_various_waveform_models.ipynb

scripts/
    build_lal_wheels.sh      # Build custom lalsuite fork + wire into uv env (optional)

tests/
    test_math.py             # Unit tests (no LAL): GS math, binning geometry
    test_likelihood.py       # Integration tests: full likelihood end-to-end
    test_spline_summary_data.py  # Unit tests (no LAL): summary data against direct sums
    test_waveform_backends.py    # Tests of both waveform backends
    compare_*.py, recover_injection.py    # Longer comparisons of the backends, run as scripts
    conftest.py              # Sets DYLD_LIBRARY_PATH for lal shared libs
```

---

## Key classes

### `RelativeBinningLikelihood22` (`relative_binning.py`)

The main likelihood class. Parameterised by `frame`:

| `frame` | Time parameter sampled | Use case |
|---|---|---|
| `'H1'` | `H1_time` (arrival at LIGO-Hanford) | Paper results, recommended |
| `'geocent'` | `geocent_time` (geocentre) | General use |

```python
from relative_binning import RelativeBinningLikelihood22

likelihood = RelativeBinningLikelihood22(
    time=Time_array,
    Detectors_list={"H1": Detector("H1"), "L1": Detector("L1"), "V1": Detector("V1")},
    fiducial_parameters=fiducial_params,
    injection_parameters=injection_params,
    Data_list={},          # populated automatically at injection if empty
    x=x, y=y,             # GS vectors from Compute_x_and_y.py
    Noise={"H1": 0, "L1": 0, "V1": 0},
    fmin=10, fref=20,
    frame="H1",
)
snr_dict, network_snr, *_ = likelihood.compute_SNR_TD_and_waveform_data()
```

Backward-compatible class names are preserved:
- `RelativeBinningTimeDomainH1detectorframe` → `frame='H1'`
- `RelativeBinningTimeDomainGeocentTimeFrame` → `frame='geocent'`

The ratio to the fiducial waveform is interpolated between the bin edges with splines of degree `spline_degree` (default 3, from 1 to 5).

### `RelativeBinningLikelihoodHM` (`Relative_HM.py`)

Relative binning with the modes (2, 2), (2, 1), (3, 3), (4, 4) and (5, 5) of IMRPhenomTHM. It takes the same arguments as `RelativeBinningLikelihood22`, and `modes_to_activate` to choose the modes, for example `modes_to_activate=[(2, 2), (3, 3)]`. The ratio is interpolated separately for each mode. `RelativeBinningTimeDomainHMH1detectorframe` and `RelativeBinningTimeDomainHMGeocentTimeFrame` set `frame` to `'H1'` and `'geocent'`.

### `ExactLikelihoodTimeDomain` (`exact.py`)

Exact (non-approximated) time-domain likelihood. Same interface, no `fiducial_parameters`. Used to validate the relative binning approximation.

---

## Waveforms

The likelihood classes use IMRPhenomT and IMRPhenomTHM. The argument `waveform_backend` selects the code that generates them:

| `waveform_backend` | Code | Installation |
|---|---|---|
| `"phenomxpy"` (default) | [phenomxpy](https://gitlab.com/imrphenom-dev/phenomxpy) | `pip install phenomxpy` |
| `"lalsimulation"` | [Custom lalsuite fork](https://github.com/neha2023sharma/lalsuite/blob/a13e410022d5db89c64983c2bf9c1c1da54f7cdb/lalsimulation/lib/LALSimIMRPhenomTHM.c#L794) | `scripts/build_lal_wheels.sh`. A standard lalsuite does not have the functions needed. |

- **Use one backend per analysis.** The two define the reference phase differently, by an amount that depends on the masses and spins. The data (injection), the fiducial waveform and the templates must come from the same one, including in `Set_Fiducial_parameters`. At the same `phase` the log likelihoods of the two are different, but the difference is a shift in `phase`.
- **`fref` must not be below `fmin`** with phenomxpy.
- **Import order:** the classes make phenomxpy use one thread, which is much faster for the few hundred times at the bin edges. This has no effect if phenomxpy was imported before them. In that case, set the environment variable `NUMBA_USE_PARALLEL=0`.
- **Speed:** phenomxpy sets up each new set of masses and spins in Python. A relative-binning likelihood call with three detectors takes about 0.3 ms longer than with lalsimulation for the (2, 2) mode (1.15 instead of 0.87 ms), and 1.2 ms longer for all five modes (1.6 instead of 0.4 ms). For long runs with `RelativeBinningLikelihoodHM`, consider `"lalsimulation"`.

---

## Installation

### Dependencies

- Python ≥ 3.10
- [bilby](https://github.com/bilby-dev/bilby) ≥ 2.3
- [pycbc](https://pycbc.org) ≥ 2.3
- [phenomxpy](https://gitlab.com/imrphenom-dev/phenomxpy) for the default waveforms
- Only for `waveform_backend="lalsimulation"`: a custom fork of **lalsuite** with the `IMRPhenomT_neha` waveform functions (not on PyPI, see below)

### 1. Install Python dependencies

```bash
uv sync --group test-integration
```

### 2. Build the custom lalsuite fork (optional)

```bash
bash scripts/build_lal_wheels.sh
```

This clones the fork, builds `lal` and `lalsimulation` via autotools, and wires them into the `uv` virtual environment via a `.pth` file. It also generates `tests/conftest.py` with the correct `DYLD_LIBRARY_PATH`. It is needed only for `waveform_backend="lalsimulation"`.

### 3. Pre-compute GS vectors (optional — pre-computed file included)

The file `ACF_noise_and_covariance_matrix_data/x_and_y_2_sec.pkl` contains GS vectors computed from aLIGO O4 and AdV design PSDs for a 2-second data segment at 4096 Hz. To regenerate (e.g. for a different PSD or duration):

```bash
cd ACF_noise_and_covariance_matrix_data
uv run python Compute_x_and_y.py
```

---

## Running the tests

```bash
# Unit tests only (no LAL required)
uv run --group test pytest tests/test_math.py tests/test_spline_summary_data.py -v

# Full integration tests, with the default waveforms from phenomxpy
uv run --group test-integration pytest tests/test_likelihood.py -v

# Both waveform backends. The tests with lalsimulation are skipped without the lalsuite build
uv run --group test-integration pytest tests/test_waveform_backends.py -v

# Everything
uv run --group test-integration pytest tests/ -v
```

172 tests total: 45 unit tests covering GS math, binning geometry and the summary data, 108 integration tests covering both exact and relative-binning likelihoods in H1-frame and geocentric-frame configurations, and 19 tests of the waveform backends.

The scripts in `tests/regression` compare the relative likelihoods with the exact one and with earlier commits, and are run one by one. They need the lalsuite build, and use it for the waveforms unless `RB_BACKEND=phenomxpy` is set.

---

## Running the examples

Both examples expect an injection parameter file as a JSON argument:

```bash
uv run --group test-integration python Examples/PE_relative_binning_22_mode_H1_time.py injection.json
uv run --group test-integration python Examples/Exact_PE.py injection.json
```

The JSON file should contain the injection parameters including `H1_time` (arrival time at LIGO-Hanford). See `Examples/PE_relative_binning_22_mode_H1_time.py` for the full set of expected keys. Both scripts use [bilby](https://github.com/bilby-dev/bilby) + dynesty for sampling.

---

## Notebooks

| Notebook | Description |
|---|---|
| `Comparison_between_relbin_and_exact_log_likelihood.ipynb` | Main validation: relbin vs exact LLR over 500 H1_time samples |
| `Geocent_to_H1_time_conversion.ipynb` | Prior reweighting from geocent_time to H1_time |
| `Time_dependent_antenna_patterns.ipynb` | Timing benchmark of time-dependent antenna patterns |
| `Comparison_between_various_waveform_models.ipynb` | IMRPhenomT variants and mode comparison (requires `gwsurrogate`) |

Run notebooks with:

```bash
uv run --group test-integration jupyter notebook
```

---

## Method summary

The log-likelihood ratio takes the form

$$\ln \mathcal{L}(\theta) - \ln \mathcal{L}_n = \langle d \,|\, h(\theta) \rangle - \frac{1}{2}\langle h(\theta) \,|\, h(\theta) \rangle$$

where the inner product $\langle a \,|\, b \rangle = a^\top C^{-1} b$ is computed via the GS formula. In relative binning, the waveform ratio $r(t) = h_\text{test}(t)/h_\text{fid}(t)$ is interpolated with splines between its values $r_j$ at the edges of $N_\text{bins}$ time bins, and the inner products reduce to

$$\langle d \,|\, h \rangle \approx \sum_j A_j r_j, \qquad \langle h \,|\, h \rangle \approx \sum_{ij} r_i B_{ij} r_j$$

where $A$ and $B$ are the **summary data** pre-computed once from the fiducial waveform and the noise covariance (see `Spline_summary_data.py`, also for the inner product with $h^*$).

---

## Citation

If you use this code, please cite:

```bibtex
@article{sharma2026heterodyning,
  title   = {Rapid inference of gravitational-wave signals in the time domain using a heterodyned likelihood},
  author  = {Sharma, Neha and Vijaykumar, Aditya and Kumar, Prayush},
  journal = {arXiv preprint},
  year    = {2026},
  eprint  = {2601.11239},
  url     = {https://arxiv.org/abs/2601.11239}
}
```

---

## License

See [LICENSE](LICENSE).
