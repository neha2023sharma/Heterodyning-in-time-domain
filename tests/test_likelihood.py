#!/usr/bin/env python
# coding: utf-8
"""
Tests for Relative_binning_class refactored modules.

Unit tests (no LAL): test GS math, binning geometry, frame dispatch.
Integration tests (LAL required): test full likelihood construction and values.

Run with:
    pytest tests/test_likelihood.py -v
    pytest tests/test_likelihood.py -v -m unit        # unit only
    pytest tests/test_likelihood.py -v -m integration # integration only
"""
import sys
import os
import warnings
import bilby
import numpy as np
import pytest
from scipy.linalg import toeplitz, solve_toeplitz
from pycbc.detector import Detector

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Relative_binning_class'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ACF_noise_and_covariance_matrix_data'))

from base import TimeDomainLikelihoodBase
from exact import ExactLikelihoodTimeDomain
from relative_binning import RelativeBinningLikelihood22, Set_Fiducial_parameters
from Relative_HM import RelativeBinningLikelihoodHM

# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)

FS = 4096.0          # Hz
DURATION = 1.0       # seconds — short enough to be fast
N = int(FS * DURATION)

# Canonical injection parameters (non-spinning BBH, geocent frame)
INJECTION_PARAMS_GEOCENT = {
    "chirp_mass": 28.3,
    "mass_ratio": 0.9,
    "chi_1": 0.0,
    "chi_2": 0.0,
    "luminosity_distance": 500.0,
    "theta_jn": 0.4,
    "phase": 1.3,
    "psi": 0.7,
    "ra": 1.375,
    "dec": -1.2108,
    "geocent_time": 1126259462.4,
}

DETECTORS = {"H1": Detector("H1"), "L1": Detector("L1")}

INJECTION_PARAMS_H1 = INJECTION_PARAMS_GEOCENT.copy()
_t_delay_h1 = DETECTORS["H1"].time_delay_from_earth_center(
    right_ascension=INJECTION_PARAMS_GEOCENT["ra"],
    declination=INJECTION_PARAMS_GEOCENT["dec"],
    t_gps=INJECTION_PARAMS_GEOCENT["geocent_time"],
)
INJECTION_PARAMS_H1["H1_time"] = INJECTION_PARAMS_GEOCENT["geocent_time"] + _t_delay_h1
INJECTION_PARAMS_H1.pop("geocent_time")

# Exponentially decaying ACF scaled to GW strain level (~1e-22 at 500 Mpc).
# Without scaling, the noise variance (1) vastly exceeds the GW signal amplitude
# (~1e-22), giving SNR ~ 1e-21 and LLR values drowning in floating-point noise.
_DECAY = 0.99
_NOISE_VAR = 1e-44   # noise rms ~ 1e-22, comparable to GW strain
_ACF = _NOISE_VAR * _DECAY ** np.arange(N)

def _gs_vectors(acf):
    e1 = np.zeros(len(acf))
    e1[0] = 1.0
    x = solve_toeplitz((acf, acf), e1)
    return x, x[::-1]

_X, _Y = _gs_vectors(_ACF)
XY = {"H1": (_X, _Y), "L1": (_X, _Y)}
X = {k: v[0] for k, v in XY.items()}
Y = {k: v[1] for k, v in XY.items()}
NOISE = {k: np.zeros(N) for k in DETECTORS}

TIME = np.arange(-DURATION + 1.0 / FS, 1.0 / FS, 1.0 / FS, dtype=np.float64)

# ---------------------------------------------------------------------------
# Unit tests — no LAL required
# ---------------------------------------------------------------------------

class TestGSMath:
    """Inner_product_C_inv_vector correctness against numpy."""

    def _make_base(self):
        # Minimal concrete subclass
        class Concrete(TimeDomainLikelihoodBase):
            def log_likelihood_ratio(self, **parameters):
                return 0.0
        obj = Concrete()
        obj._time_key = "geocent_time"
        obj.Detectors_list = DETECTORS
        return obj

    def test_vector_matches_numpy(self):
        base = self._make_base()
        C = toeplitz(_ACF)
        v = RNG.standard_normal(N)
        got = base.Inner_product_C_inv_vector(_X, _Y, v)
        ref = np.linalg.solve(C, v)
        np.testing.assert_allclose(got, ref, rtol=1e-5)

    def test_matrix_matches_numpy(self):
        base = self._make_base()
        C = toeplitz(_ACF)
        V = RNG.standard_normal((N, 4))
        got = base.Inner_product_C_inv_vector(_X, _Y, V)
        ref = np.linalg.solve(C, V)
        np.testing.assert_allclose(got, ref, rtol=1e-5)

    def test_weighted_inner_product_symmetry(self):
        base = self._make_base()
        h1 = RNG.standard_normal(N)
        h2 = RNG.standard_normal(N)
        ip12 = base.weighted_inner_product(_X, _Y, h1, h2)
        ip21 = base.weighted_inner_product(_X, _Y, h2, h1)
        np.testing.assert_allclose(ip12, ip21, rtol=1e-10)

    def test_weighted_inner_product_positive_definite(self):
        base = self._make_base()
        h = RNG.standard_normal(N)
        ip = base.weighted_inner_product(_X, _Y, h, h)
        assert ip > 0


class TestFrameDispatch:
    """_time_delay and _antenna_pattern dispatch on frame."""

    def _exact(self, frame):
        return ExactLikelihoodTimeDomain(
            time=TIME,
            Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_GEOCENT if frame == "geocent" else INJECTION_PARAMS_H1,
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame=frame,
        )

    def test_geocent_time_key(self):
        obj = ExactLikelihoodTimeDomain.__new__(ExactLikelihoodTimeDomain)
        obj.frame = "geocent"
        obj._time_key = "geocent_time"
        assert obj._time_key == "geocent_time"

    def test_h1_time_key(self):
        obj = ExactLikelihoodTimeDomain.__new__(ExactLikelihoodTimeDomain)
        obj.frame = "H1"
        obj._time_key = "H1_time"
        assert obj._time_key == "H1_time"

    def test_invalid_frame_raises(self):
        with pytest.raises(ValueError, match="frame must be"):
            ExactLikelihoodTimeDomain(
                time=TIME, Detectors_list=DETECTORS,
                injection_parameters=INJECTION_PARAMS_GEOCENT,
                Data_list={}, x=X, y=Y, Noise=NOISE, frame="bad",
            )

    def test_time_delay_geocent_returns_float(self):
        base = TimeDomainLikelihoodBase.__new__(TimeDomainLikelihoodBase)
        base._time_key = "geocent_time"
        base.Detectors_list = DETECTORS
        td = base._time_delay(INJECTION_PARAMS_GEOCENT, DETECTORS["H1"])
        assert np.isscalar(td) or td.ndim == 0

    def test_time_delay_h1_returns_float(self):
        base = TimeDomainLikelihoodBase.__new__(TimeDomainLikelihoodBase)
        base._time_key = "H1_time"
        base.Detectors_list = DETECTORS
        td = base._time_delay(INJECTION_PARAMS_H1, DETECTORS["L1"])
        assert np.isscalar(td) or td.ndim == 0

    def test_antenna_pattern_returns_two_floats(self):
        base = TimeDomainLikelihoodBase.__new__(TimeDomainLikelihoodBase)
        base._time_key = "geocent_time"
        Fp, Fc = base._antenna_pattern(INJECTION_PARAMS_GEOCENT, DETECTORS["H1"])
        assert np.isfinite(Fp) and np.isfinite(Fc)


class TestBinning:
    """setup_bins_inspiral / setup_bins / setup_bins_per_detector — pure numpy."""

    @pytest.fixture
    def relbin(self):
        return RelativeBinningLikelihood22(
            time=TIME,
            Detectors_list=DETECTORS,
            fiducial_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="geocent",
        )

    def test_bin_edges_monotone(self, relbin):
        for k in DETECTORS:
            edges = relbin.bin_edge_index[k]
            assert np.all(np.diff(edges) > 0), f"Non-monotone bin edges for {k}"

    def test_bin_edges_cover_full_array(self, relbin):
        for k in DETECTORS:
            edges = relbin.bin_edge_index[k]
            assert edges[0] == 0 or edges[0] >= 0
            assert edges[-1] == N - 1

    def test_bin_width_positive(self, relbin):
        for k in DETECTORS:
            assert np.all(relbin.bin_width[k] > 0)

    def test_number_of_bins_consistent(self, relbin):
        for k in DETECTORS:
            assert relbin.number_of_bins[k] == len(relbin.bin_centre[k])
            assert relbin.number_of_bins[k] == len(relbin.bin_width[k])
            assert len(relbin.bin_edge_index[k]) == relbin.number_of_bins[k] + 1

    def test_setup_bins_inspiral_directly(self, relbin):
        t = TIME[TIME < 0]
        n_bins, edges, centres, widths, t_edges = relbin.setup_bins_inspiral(
            t, time_split=-0.1, epsilon_array=np.array([0.5, 0.1])
        )
        assert n_bins == len(centres)
        assert len(edges) == n_bins + 1
        assert np.all(widths > 0)


# ---------------------------------------------------------------------------
# Integration tests — require LAL / lalsimulation
# ---------------------------------------------------------------------------

class TestExactLikelihood:
    """ExactLikelihoodTimeDomain end-to-end."""

    @pytest.fixture(scope="class")
    @classmethod
    def exact_geocent(cls):
        return ExactLikelihoodTimeDomain(
            time=TIME,
            Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="geocent",
        )

    @pytest.fixture(scope="class")
    @classmethod
    def exact_h1(cls):
        return ExactLikelihoodTimeDomain(
            time=TIME,
            Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="H1",
        )

    def test_constructs_geocent(self, exact_geocent):
        assert exact_geocent is not None
        assert "H1" in exact_geocent.data_times_C_inv
        assert "L1" in exact_geocent.data_times_C_inv

    def test_constructs_h1(self, exact_h1):
        assert exact_h1 is not None

    def test_snr_positive(self, exact_geocent):
        snrs, net_snr, *_ = exact_geocent.compute_SNR_TD_and_waveform_data()
        assert net_snr > 0
        for snr in snrs.values():
            assert snr > 0

    def test_noise_log_likelihood_negative(self, exact_geocent):
        assert exact_geocent.noise_log_likelihood() < 0

    def test_noise_log_likelihood_cached(self, exact_geocent):
        # Second call should return exactly the same object (cached)
        v1 = exact_geocent.noise_log_likelihood()
        v2 = exact_geocent.noise_log_likelihood()
        assert v1 is v2 or v1 == v2

    def test_log_likelihood_ratio_at_injection_positive(self, exact_geocent):
        # At injection, signal matches data → ratio should be positive
        ratio = exact_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        assert ratio > 0

    def test_log_likelihood_ratio_zero_noise_approx_half_snr_sq(self, exact_geocent):
        # Zero-noise: ln L(θ_inj) ≈ SNR²/2
        ratio = exact_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        _, net_snr, *_ = exact_geocent.compute_SNR_TD_and_waveform_data()
        # Allow generous tolerance — time-domain discretisation causes small deviations
        assert abs(ratio - 0.5 * net_snr ** 2) / (0.5 * net_snr ** 2) < 0.05

    def test_log_likelihood_ratio_far_params_lower(self, exact_geocent):
        # A very different chirp mass should give a lower likelihood
        ratio_inj = exact_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        far_params = INJECTION_PARAMS_GEOCENT.copy()
        far_params["chirp_mass"] = 10.0
        ratio_far = exact_geocent.log_likelihood_ratio(**far_params)
        assert ratio_inj > ratio_far

    def test_geocent_and_h1_frames_give_same_snr(self, exact_geocent, exact_h1):
        _, net_geocent, *_ = exact_geocent.compute_SNR_TD_and_waveform_data()
        _, net_h1, *_ = exact_h1.compute_SNR_TD_and_waveform_data()
        np.testing.assert_allclose(net_geocent, net_h1, rtol=1e-4)

    def test_backward_compat_geocent_alias(self):
        from exact import ExactLikelihoodTimeDomainGeocentTimeFrame
        obj = ExactLikelihoodTimeDomainGeocentTimeFrame(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={}, x=X, y=Y, Noise=NOISE,
        )
        assert obj.frame == "geocent"
        assert isinstance(obj, ExactLikelihoodTimeDomain)

    def test_backward_compat_h1_alias(self):
        from exact import ExactLikelihoodTimeDomainH1detectorframe
        obj = ExactLikelihoodTimeDomainH1detectorframe(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={}, x=X, y=Y, Noise=NOISE,
        )
        assert obj.frame == "H1"
        assert isinstance(obj, ExactLikelihoodTimeDomain)


class TestRelativeBinningLikelihood:
    """RelativeBinningLikelihood22 end-to-end."""

    @pytest.fixture(scope="class")
    @classmethod
    def relbin_geocent(cls):
        return RelativeBinningLikelihood22(
            time=TIME,
            Detectors_list=DETECTORS,
            fiducial_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="geocent",
        )

    @pytest.fixture(scope="class")
    @classmethod
    def relbin_h1(cls):
        return RelativeBinningLikelihood22(
            time=TIME,
            Detectors_list=DETECTORS,
            fiducial_parameters=INJECTION_PARAMS_H1.copy(),
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="H1",
        )

    def test_constructs_geocent(self, relbin_geocent):
        assert relbin_geocent is not None
        assert hasattr(relbin_geocent, "Summary_data_dict")

    def test_summary_data_shapes(self, relbin_geocent):
        for k in DETECTORS:
            A, B, B_conj = relbin_geocent.Summary_data_dict[k]
            n = relbin_geocent.number_of_bins[k] + 1  # number of bin edges
            assert A.shape == (n,)
            assert B.shape == (n, n)
            assert B_conj.shape == (n, n)

    def test_log_likelihood_ratio_at_injection_positive(self, relbin_geocent):
        ratio = relbin_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        assert ratio > 0

    def test_relbin_close_to_exact_at_injection(self, relbin_geocent):
        # At injection (fiducial = injection), relbin ratio should match exact closely
        exact = ExactLikelihoodTimeDomain(
            time=TIME,
            Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="geocent",
        )
        ratio_rb = relbin_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        ratio_ex = exact.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        # Relative binning is approximate; allow 1% error at injection
        np.testing.assert_allclose(ratio_rb, ratio_ex, rtol=0.01)

    def test_log_likelihood_ratio_far_params_lower(self, relbin_geocent):
        # Use parameters close but not equal to fiducial: relative binning
        # approximation breaks down when parameters differ by >~10% from fiducial.
        ratio_inj = relbin_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        far = INJECTION_PARAMS_GEOCENT.copy()
        far["chirp_mass"] = INJECTION_PARAMS_GEOCENT["chirp_mass"] * 1.05  # 5% off
        ratio_far = relbin_geocent.log_likelihood_ratio(**far)
        assert ratio_inj > ratio_far

    def test_geocent_and_h1_give_consistent_ratio(self, relbin_geocent, relbin_h1):
        ratio_geocent = relbin_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        ratio_h1 = relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        # Same physical signal → same likelihood ratio
        np.testing.assert_allclose(ratio_geocent, ratio_h1, rtol=1e-3)

    def test_backward_compat_geocent_alias(self):
        from relative_binning import RelativeBinningTimeDomainGeocentTimeFrame
        obj = RelativeBinningTimeDomainGeocentTimeFrame(
            time=TIME, Detectors_list=DETECTORS,
            fiducial_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={}, x=X, y=Y, Noise=NOISE,
        )
        assert obj.frame == "geocent"
        assert isinstance(obj, RelativeBinningLikelihood22)

    def test_backward_compat_h1_alias(self):
        from relative_binning import RelativeBinningTimeDomainH1detectorframe
        obj = RelativeBinningTimeDomainH1detectorframe(
            time=TIME, Detectors_list=DETECTORS,
            fiducial_parameters=INJECTION_PARAMS_H1.copy(),
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={}, x=X, y=Y, Noise=NOISE,
        )
        assert obj.frame == "H1"
        assert isinstance(obj, RelativeBinningLikelihood22)

    def test_h1_frame_at_injection_positive(self, relbin_h1):
        ratio = relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        assert ratio > 0

    def test_relbin_h1_close_to_exact_h1_at_injection(self, relbin_h1):
        exact_h1 = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={}, x=X, y=Y, Noise=NOISE, frame="H1",
        )
        np.testing.assert_allclose(
            relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1),
            exact_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1),
            rtol=0.01,
        )

    def test_geocent_time_shift_lowers_llr(self, relbin_geocent):
        # Shifting geocent_time by 50 ms should reduce the LLR.
        ratio_inj = relbin_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        shifted = INJECTION_PARAMS_GEOCENT.copy()
        shifted["geocent_time"] += 0.05
        ratio_shifted = relbin_geocent.log_likelihood_ratio(**shifted)
        assert ratio_inj > ratio_shifted

    def test_log_likelihood_is_ratio_plus_noise(self, relbin_geocent):
        llr = relbin_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        noise_ll = relbin_geocent.noise_log_likelihood()
        ll = relbin_geocent.log_likelihood(**INJECTION_PARAMS_GEOCENT)
        np.testing.assert_allclose(ll, llr + noise_ll, rtol=1e-12)

    def test_summary_data_A0_nonzero(self, relbin_geocent):
        for k in DETECTORS:
            A0, *_ = relbin_geocent.Summary_data_dict[k]
            assert np.abs(A0).max() > 0

    def test_summary_data_B0_symmetric(self, relbin_geocent):
        # B[i,j] = h22_i^T C^{-1} h22_j; since C is real-symmetric, B = B^T (not Hermitian)
        for k in DETECTORS:
            _, B, _ = relbin_geocent.Summary_data_dict[k]
            np.testing.assert_allclose(B, B.T, atol=1e-6)

    def test_snr_consistent_with_llr(self, relbin_geocent):
        # At injection with zero noise: LLR ≈ 0.5 * SNR^2
        exact = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={}, x=X, y=Y, Noise=NOISE, frame="geocent",
        )
        _, net_snr, *_ = exact.compute_SNR_TD_and_waveform_data()
        llr = exact.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        np.testing.assert_allclose(llr, 0.5 * net_snr**2, rtol=0.05)


# ---------------------------------------------------------------------------
# Exact likelihood — additional coverage
# ---------------------------------------------------------------------------

class TestExactLikelihoodExtra:

    @pytest.fixture(scope="class")
    @classmethod
    def exact_geocent(cls):
        return ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={}, x=X, y=Y, Noise=NOISE, frame="geocent",
        )

    def test_log_likelihood_is_ratio_plus_noise(self, exact_geocent):
        llr = exact_geocent.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT)
        noise_ll = exact_geocent.noise_log_likelihood()
        ll = exact_geocent.log_likelihood(**INJECTION_PARAMS_GEOCENT)
        np.testing.assert_allclose(ll, llr + noise_ll, rtol=1e-12)

    def test_noise_log_likelihood_deterministic(self, exact_geocent):
        v1 = exact_geocent.noise_log_likelihood()
        v2 = exact_geocent.noise_log_likelihood()
        assert v1 == v2  # cached, must be identical

    def test_distance_scaling(self):
        # Doubling luminosity_distance halves strain → SNR drops by 2
        p_near = INJECTION_PARAMS_GEOCENT.copy()
        p_far = INJECTION_PARAMS_GEOCENT.copy()
        p_far["luminosity_distance"] *= 2.0

        e_near = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=p_near, Data_list={},
            x=X, y=Y, Noise=NOISE, frame="geocent",
        )
        e_far = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=p_far, Data_list={},
            x=X, y=Y, Noise=NOISE, frame="geocent",
        )
        _, snr_near, *_ = e_near.compute_SNR_TD_and_waveform_data()
        _, snr_far, *_ = e_far.compute_SNR_TD_and_waveform_data()
        # SNR ∝ 1/d_L, so SNR_far = SNR_near / 2
        np.testing.assert_allclose(snr_far, snr_near / 2.0, rtol=1e-3)

    def test_chi1_nonzero_changes_llr(self):
        p_spin = INJECTION_PARAMS_GEOCENT.copy()
        p_spin["chi_1"] = 0.3

        e_nospin = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={}, x=X, y=Y, Noise=NOISE, frame="geocent",
        )
        e_spin = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=p_spin,
            Data_list={}, x=X, y=Y, Noise=NOISE, frame="geocent",
        )
        # Spinning and non-spinning injections evaluated at each other's params differ
        assert e_nospin.log_likelihood_ratio(**INJECTION_PARAMS_GEOCENT) != e_spin.log_likelihood_ratio(**p_spin)

    def test_data_with_nonzero_noise_still_has_positive_snr(self):
        rng_local = np.random.default_rng(99)
        noise_scale = np.sqrt(_NOISE_VAR)
        noisy_noise = {k: rng_local.standard_normal(N) * noise_scale for k in DETECTORS}
        e = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_GEOCENT.copy(),
            Data_list={}, x=X, y=Y, Noise=noisy_noise, frame="geocent",
        )
        _, net_snr, *_ = e.compute_SNR_TD_and_waveform_data()
        assert net_snr > 0


# ---------------------------------------------------------------------------
# H1-frame exact likelihood — primary frame used in the paper
# ---------------------------------------------------------------------------

class TestExactLikelihoodH1:
    """ExactLikelihoodTimeDomain in H1-detector frame."""

    @pytest.fixture(scope="class")
    @classmethod
    def exact_h1(cls):
        return ExactLikelihoodTimeDomain(
            time=TIME,
            Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="H1",
        )

    def test_constructs(self, exact_h1):
        assert exact_h1 is not None
        assert "H1" in exact_h1.data_times_C_inv
        assert "L1" in exact_h1.data_times_C_inv

    def test_snr_positive(self, exact_h1):
        snrs, net_snr, *_ = exact_h1.compute_SNR_TD_and_waveform_data()
        assert net_snr > 0
        for snr in snrs.values():
            assert snr > 0

    def test_noise_log_likelihood_negative(self, exact_h1):
        assert exact_h1.noise_log_likelihood() < 0

    def test_noise_log_likelihood_deterministic(self, exact_h1):
        v1 = exact_h1.noise_log_likelihood()
        v2 = exact_h1.noise_log_likelihood()
        assert v1 == v2

    def test_log_likelihood_ratio_at_injection_positive(self, exact_h1):
        ratio = exact_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        assert ratio > 0

    def test_log_likelihood_ratio_approx_half_snr_sq(self, exact_h1):
        ratio = exact_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        _, net_snr, *_ = exact_h1.compute_SNR_TD_and_waveform_data()
        assert abs(ratio - 0.5 * net_snr**2) / (0.5 * net_snr**2) < 0.05

    def test_log_likelihood_ratio_far_params_lower(self, exact_h1):
        ratio_inj = exact_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        far = INJECTION_PARAMS_H1.copy()
        far["chirp_mass"] = 10.0
        ratio_far = exact_h1.log_likelihood_ratio(**far)
        assert ratio_inj > ratio_far

    def test_log_likelihood_is_ratio_plus_noise(self, exact_h1):
        llr = exact_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        noise_ll = exact_h1.noise_log_likelihood()
        ll = exact_h1.log_likelihood(**INJECTION_PARAMS_H1)
        np.testing.assert_allclose(ll, llr + noise_ll, rtol=1e-12)

    def test_h1_time_shift_lowers_llr(self, exact_h1):
        ratio_inj = exact_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        shifted = INJECTION_PARAMS_H1.copy()
        shifted["H1_time"] += 0.05
        ratio_shifted = exact_h1.log_likelihood_ratio(**shifted)
        assert ratio_inj > ratio_shifted

    def test_distance_scaling(self):
        p_near = INJECTION_PARAMS_H1.copy()
        p_far = INJECTION_PARAMS_H1.copy()
        p_far["luminosity_distance"] *= 2.0
        e_near = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=p_near, Data_list={},
            x=X, y=Y, Noise=NOISE, frame="H1",
        )
        e_far = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=p_far, Data_list={},
            x=X, y=Y, Noise=NOISE, frame="H1",
        )
        _, snr_near, *_ = e_near.compute_SNR_TD_and_waveform_data()
        _, snr_far, *_ = e_far.compute_SNR_TD_and_waveform_data()
        np.testing.assert_allclose(snr_far, snr_near / 2.0, rtol=1e-3)

    def test_data_with_nonzero_noise_still_has_positive_snr(self):
        rng_local = np.random.default_rng(77)
        noise_scale = np.sqrt(_NOISE_VAR)
        noisy_noise = {k: rng_local.standard_normal(N) * noise_scale for k in DETECTORS}
        e = ExactLikelihoodTimeDomain(
            time=TIME, Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={}, x=X, y=Y, Noise=noisy_noise, frame="H1",
        )
        _, net_snr, *_ = e.compute_SNR_TD_and_waveform_data()
        assert net_snr > 0


# ---------------------------------------------------------------------------
# H1-frame relative binning — primary configuration used in the paper
# ---------------------------------------------------------------------------

class TestRelativeBinningH1:
    """RelativeBinningLikelihood22 in H1-detector frame."""

    @pytest.fixture(scope="class")
    @classmethod
    def relbin_h1(cls):
        return RelativeBinningLikelihood22(
            time=TIME,
            Detectors_list=DETECTORS,
            fiducial_parameters=INJECTION_PARAMS_H1.copy(),
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="H1",
        )

    @pytest.fixture(scope="class")
    @classmethod
    def exact_h1(cls):
        return ExactLikelihoodTimeDomain(
            time=TIME,
            Detectors_list=DETECTORS,
            injection_parameters=INJECTION_PARAMS_H1.copy(),
            Data_list={},
            x=X,
            y=Y,
            Noise=NOISE,
            frame="H1",
        )

    def test_constructs(self, relbin_h1):
        assert relbin_h1 is not None
        assert hasattr(relbin_h1, "Summary_data_dict")

    def test_summary_data_shapes(self, relbin_h1):
        for k in DETECTORS:
            A, B, B_conj = relbin_h1.Summary_data_dict[k]
            n = relbin_h1.number_of_bins[k] + 1  # number of bin edges
            assert A.shape == (n,)
            assert B.shape == (n, n)
            assert B_conj.shape == (n, n)

    def test_summary_data_A0_nonzero(self, relbin_h1):
        for k in DETECTORS:
            A0, *_ = relbin_h1.Summary_data_dict[k]
            assert np.abs(A0).max() > 0

    def test_summary_data_B0_symmetric(self, relbin_h1):
        for k in DETECTORS:
            _, B, _ = relbin_h1.Summary_data_dict[k]
            np.testing.assert_allclose(B, B.T, atol=1e-6)

    def test_log_likelihood_ratio_at_injection_positive(self, relbin_h1):
        ratio = relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        assert ratio > 0

    def test_relbin_close_to_exact_at_injection(self, relbin_h1, exact_h1):
        ratio_rb = relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        ratio_ex = exact_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        np.testing.assert_allclose(ratio_rb, ratio_ex, rtol=0.01)

    def test_log_likelihood_ratio_far_params_lower(self, relbin_h1):
        ratio_inj = relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        far = INJECTION_PARAMS_H1.copy()
        far["chirp_mass"] = INJECTION_PARAMS_H1["chirp_mass"] * 1.05
        ratio_far = relbin_h1.log_likelihood_ratio(**far)
        assert ratio_inj > ratio_far

    def test_h1_time_shift_lowers_llr(self, relbin_h1):
        ratio_inj = relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        shifted = INJECTION_PARAMS_H1.copy()
        shifted["H1_time"] += 0.05
        ratio_shifted = relbin_h1.log_likelihood_ratio(**shifted)
        assert ratio_inj > ratio_shifted

    def test_log_likelihood_is_ratio_plus_noise(self, relbin_h1):
        llr = relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        noise_ll = relbin_h1.noise_log_likelihood()
        ll = relbin_h1.log_likelihood(**INJECTION_PARAMS_H1)
        np.testing.assert_allclose(ll, llr + noise_ll, rtol=1e-12)

    def test_snr_consistent_with_llr(self, relbin_h1, exact_h1):
        # At injection with zero noise: LLR ≈ 0.5 * SNR^2
        _, net_snr, *_ = exact_h1.compute_SNR_TD_and_waveform_data()
        llr = relbin_h1.log_likelihood_ratio(**INJECTION_PARAMS_H1)
        np.testing.assert_allclose(llr, 0.5 * net_snr**2, rtol=0.05)

    def test_bin_edges_monotone(self, relbin_h1):
        for k in DETECTORS:
            edges = relbin_h1.bin_edge_index[k]
            assert np.all(np.diff(edges) > 0)

    def test_bin_edges_cover_full_array(self, relbin_h1):
        for k in DETECTORS:
            assert relbin_h1.bin_edge_index[k][-1] == N - 1

    def test_bin_width_positive(self, relbin_h1):
        for k in DETECTORS:
            assert np.all(relbin_h1.bin_width[k] > 0)


# ---------------------------------------------------------------------------
# Away from the injection, bilby interface, fiducial parameters
# ---------------------------------------------------------------------------

INJECTION_PARAMS = {"geocent": INJECTION_PARAMS_GEOCENT, "H1": INJECTION_PARAMS_H1}


@pytest.fixture(scope="module", params=["geocent", "H1"])
def exact_and_relbin(request):
    """Injection parameters, exact and relative likelihood in one frame."""
    params = INJECTION_PARAMS[request.param]
    arguments = dict(
        time=TIME, Detectors_list=DETECTORS, injection_parameters=params.copy(),
        Data_list={}, x=X, y=Y, Noise=NOISE, frame=request.param,
    )
    exact = ExactLikelihoodTimeDomain(**arguments)
    relbin = RelativeBinningLikelihood22(fiducial_parameters=params.copy(), **arguments)
    return params, exact, relbin


@pytest.mark.parametrize(
    "key, change", [("ra", 0.05), ("dec", 0.02), ("chirp_mass", 0.02), ("time", 2e-4)]
)
def test_relbin_close_to_exact_away_from_injection(exact_and_relbin, key, change):
    # The arrival times in the detectors depend on the sky position, and the bin centres must
    # belong to the same times as the data. At the injection neither has an effect.
    params, exact, relbin = exact_and_relbin
    key = relbin._time_key if key == "time" else key
    changed = {**params, key: params[key] + change}
    assert abs(relbin.log_likelihood_ratio(changed) - exact.log_likelihood_ratio(changed)) < 5


def test_templates_are_truncated_as_in_the_exact_likelihood(exact_and_relbin):
    # The signal starts at 30 Hz within TIME. The fiducial waveform is needed at all times.
    params, exact, relbin = exact_and_relbin
    h = exact.waveform(params, TIME, fmin=30, fref=30)
    assert h[0] == 0 and h[-1] != 0
    assert np.array_equal(relbin.waveform_22_modes(params, TIME, fmin=30, fref=30) == 0, h == 0)
    assert np.all(relbin.waveform_22_modes_fiducial(params, TIME, fmin=30, fref=30) != 0)


def test_parameters_as_dictionary_keywords_or_state(exact_and_relbin):
    params, exact, relbin = exact_and_relbin
    for likelihood in (exact, relbin):
        value = likelihood.log_likelihood_ratio(params)
        assert likelihood.log_likelihood_ratio(**params) == value
        likelihood.parameters.update(params)
        assert likelihood.log_likelihood_ratio() == value
        assert likelihood.log_likelihood(params) == value + likelihood.noise_log_likelihood()


def test_bilby_sampler_runs(exact_and_relbin, tmp_path):
    params, _, relbin = exact_and_relbin
    priors = bilby.core.prior.PriorDict(dict(params))
    priors["chirp_mass"] = bilby.core.prior.Uniform(
        params["chirp_mass"] - 0.01, params["chirp_mass"] + 0.01, "chirp_mass"
    )
    result = bilby.run_sampler(
        relbin, priors, sampler="dynesty", nlive=30, dlogz=1.0, sample="acceptance-walk", naccept=3,
        outdir=str(tmp_path), label="test", resume=False, plot=False, save=False,
    )
    assert abs(result.posterior["chirp_mass"].mean() - params["chirp_mass"]) < 0.003


@pytest.mark.parametrize("frame", ["geocent", "H1"])
def test_fiducial_parameters_are_optimized(frame):
    params = INJECTION_PARAMS[frame]
    priors = bilby.core.prior.PriorDict(dict(params))
    priors["chirp_mass"] = bilby.core.prior.Uniform(
        params["chirp_mass"] - 0.05, params["chirp_mass"] + 0.05, "chirp_mass"
    )
    optimizer = Set_Fiducial_parameters(
        time=TIME, Detectors_list=DETECTORS,
        fiducial_parameters={**params, "chirp_mass": params["chirp_mass"] + 0.03},
        injection_parameters=params.copy(), Data_list={}, x=X, y=Y, Noise=NOISE,
        priors=priors, parameters_to_be_updated=["chirp_mass"], frame=frame,
    )
    optimized = optimizer.optimize_fiducial_parameters(iterations=1)
    assert abs(optimized["chirp_mass"] - params["chirp_mass"]) < 1e-3
    assert optimized["ra"] == params["ra"]


# ---------------------------------------------------------------------------
# Accuracy of the splines, and bins in the two frames
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "changes", [dict(ra=0.05), dict(dec=0.05), dict(time=3e-4), dict(chirp_mass=0.1), dict(mass_ratio=-0.05)]
)
def test_cubic_splines_are_accurate_away_from_injection(exact_and_relbin, changes):
    # ln L is about 4692 at the injection. Linear interpolation is off by up to 20 with these bins.
    params, exact, relbin = exact_and_relbin
    changed = params.copy()
    for key, change in changes.items():
        changed[relbin._time_key if key == "time" else key] += change
    difference = relbin.log_likelihood_ratio(changed) - exact.log_likelihood_ratio(changed)
    print(changes, difference)
    assert abs(difference) < 0.05


def test_bins_do_not_depend_on_frame():
    edges = [
        RelativeBinningLikelihood22(
            time=TIME, Detectors_list=DETECTORS, fiducial_parameters=params, injection_parameters=params,
            Data_list={}, x=X, y=Y, Noise=NOISE, frame=frame,
        ).bin_edge_index
        for frame, params in INJECTION_PARAMS.items()
    ]
    for k in DETECTORS:
        np.testing.assert_array_equal(edges[0][k], edges[1][k])


# ---------------------------------------------------------------------------
# Relative binning with higher modes
# ---------------------------------------------------------------------------

ALL_MODES = [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)]


@pytest.fixture(scope="module", params=["geocent", "H1"])
def higher_modes_setup(request):
    """An injection with strong higher modes, and the common arguments."""
    injection = {**INJECTION_PARAMS[request.param], "mass_ratio": 0.5, "theta_jn": 1.0}
    return injection, dict(
        time=TIME, Detectors_list=DETECTORS, injection_parameters=injection,
        Data_list={}, x=X, y=Y, Noise=NOISE, frame=request.param,
    )


class TestHigherModes:

    def _points(self, injection):
        time_key = "H1_time" if "H1_time" in injection else "geocent_time"
        shifts = (
            {}, dict(ra=0.05), dict(dec=0.05), {time_key: 3e-4}, dict(chirp_mass=0.1),
            dict(mass_ratio=-0.05, chi_1=0.1), dict(theta_jn=-0.2, phase=0.7, psi=0.3),
        )
        return [dict(injection, **{k: injection[k] + v for k, v in s.items()}) for s in shifts]

    def test_close_to_exact(self, higher_modes_setup):
        injection, kwargs = higher_modes_setup
        relbin = RelativeBinningLikelihoodHM(fiducial_parameters=injection, **kwargs)
        exact = ExactLikelihoodTimeDomain(modes_to_activate=ALL_MODES, **kwargs)
        points = self._points(injection)
        # ln L is about 1539 at the injection
        np.testing.assert_allclose(
            [relbin.log_likelihood_ratio(**p) for p in points],
            [exact.log_likelihood_ratio(**p) for p in points],
            rtol=0, atol=0.05,
        )

    def test_parameters_as_dictionary(self, higher_modes_setup):
        # bilby passes the dictionary as the argument `parameters`
        injection, kwargs = higher_modes_setup
        relbin = RelativeBinningLikelihoodHM(fiducial_parameters=injection, **kwargs)
        assert relbin.log_likelihood_ratio(parameters=injection) == relbin.log_likelihood_ratio(**injection)

    def test_22_mode_alone_matches_22_class(self, higher_modes_setup):
        injection, kwargs = higher_modes_setup
        kwargs = dict(kwargs, fiducial_parameters=injection, spacing=[4, 8, 100], spacing_times=[0.02, 0.05])
        # The higher-mode class always uses lalsimulation, which defines the reference phase differently from phenomxpy
        relbin_22 = RelativeBinningLikelihood22(waveform_backend="lalsimulation", **kwargs)
        relbin_hm = RelativeBinningLikelihoodHM(
            epsilon_array_per_detector={k: np.array([0.5, 0.1]) for k in DETECTORS},
            modes_to_activate=[(2, 2)], **kwargs,
        )
        for p in self._points(injection):
            np.testing.assert_allclose(
                relbin_hm.log_likelihood_ratio(**p), relbin_22.log_likelihood_ratio(**p), rtol=0, atol=1e-5
            )

    def test_backward_compat_aliases(self):
        import Relative_HM
        for name, frame, injection in (
            ("RelativeBinningTimeDomainHMH1detectorframe", "H1", INJECTION_PARAMS_H1),
            ("RelativeBinningTimeDomainHMGeocentTimeFrame", "geocent", INJECTION_PARAMS_GEOCENT),
        ):
            obj = getattr(Relative_HM, name)(
                time=TIME, Detectors_list=DETECTORS, fiducial_parameters=injection,
                injection_parameters=injection, Data_list={}, x=X, y=Y, Noise=NOISE,
            )
            assert obj.frame == frame
            assert obj.log_likelihood_ratio(**injection) > 0


class TestTemplateWarning:

    @pytest.mark.parametrize("likelihood_class", [RelativeBinningLikelihood22, RelativeBinningLikelihoodHM])
    def test_one_warning_for_templates_that_start_in_segment(self, likelihood_class, higher_modes_setup):
        injection, kwargs = higher_modes_setup
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            relbin = likelihood_class(fiducial_parameters=injection, **kwargs)
            relbin.log_likelihood_ratio(**dict(injection, chirp_mass=29.0))
            early = [w for w in caught if "inside the time segment" in str(w.message)]
            # A system with this chirp mass reaches fmin inside the 1 s segment
            for _ in range(3):
                relbin.log_likelihood_ratio(**dict(injection, chirp_mass=90.0))
            late = [w for w in caught if "inside the time segment" in str(w.message)]
        assert len(early) == 0
        assert len(late) == 1
        assert "chirp mass 90.00 reaches fmin=10 Hz" in str(late[0].message)
