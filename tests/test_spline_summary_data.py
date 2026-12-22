#!/usr/bin/env python
# coding: utf-8
"""
Tests of Spline_summary_data.py against direct inner products. These need only numpy and scipy.
Run with `python tests/test_spline_summary_data.py` or with pytest.
"""
import os
import sys
import types
import warnings
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.linalg import toeplitz

sys.path.append(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "Relative_binning_class"
    )
)
from Spline_summary_data import (
    compute_spline_summary_data,
    compute_spline_summary_data_modes,
    set_amplitude_floor,
    warn_if_template_starts_in_segment,
)

N = 600
TIME = np.arange(N) / N
# Wide bins, then narrow bins, then wide bins, as in the likelihood classes
EDGES = np.unique(
    np.concatenate(
        (np.arange(0, 400, 40), np.arange(400, 440), np.arange(440, N, 30), [N - 1])
    )
)
H0 = (1 + TIME) * np.exp(-1j * (60 * TIME + 80 * TIME ** 2))
C_INV = np.linalg.inv(toeplitz(0.7 ** np.arange(N) + 0.5 * (np.arange(N) == 0)))
DATA_C_INV = C_INV @ np.random.default_rng(0).normal(size=N)


def summary_data(degree, **kwargs):
    return compute_spline_summary_data(
        H0, DATA_C_INV, lambda m: C_INV @ m, EDGES, degree, **kwargs
    )


def test_inner_products_match_direct_sums():
    rng = np.random.default_rng(1)
    ratio = rng.normal(size=len(EDGES)) + 1j * rng.normal(size=len(EDGES))
    for degree in (1, 2, 3, 4, 5):
        A, B, B_conj = summary_data(degree)
        h = H0 * make_interp_spline(EDGES, ratio, k=degree)(np.arange(N))
        assert np.isclose(A @ ratio, DATA_C_INV @ h, rtol=1e-8)
        assert np.isclose(ratio @ B @ ratio, h @ C_INV @ h, rtol=1e-8)
        assert np.isclose(
            ratio.conj() @ B_conj @ ratio, h.conj() @ C_INV @ h, rtol=1e-8
        )


def test_degree_one_is_linear_interpolation():
    ratio = np.exp(1j * np.linspace(0, 3, len(EDGES)))
    h = H0 * np.interp(np.arange(N), EDGES, ratio)
    A, B, _ = summary_data(1)
    assert np.isclose(A @ ratio, DATA_C_INV @ h, rtol=1e-10)
    assert np.isclose(ratio @ B @ ratio, h @ C_INV @ h, rtol=1e-10)


def test_cubic_is_more_accurate_than_linear_for_smooth_ratio():
    ratio = (1 + 0.2 * TIME) * np.exp(1j * (2 * TIME + 3 * TIME ** 2))
    h = H0 * ratio
    exact = (h.conj() @ C_INV @ h).real
    errors = []
    for degree in (1, 3):
        B_conj = summary_data(degree)[2]
        r = ratio[EDGES]
        errors.append(abs((r.conj() @ B_conj @ r).real / exact - 1))
    assert errors[1] < 0.01 * errors[0]


def test_chunk_size_does_not_matter():
    for one, other in zip(
        summary_data(3, chunk_size=7), summary_data(3, chunk_size=1000)
    ):
        assert np.allclose(one, other, rtol=0, atol=1e-12 * np.max(np.abs(other)))


def test_modes_match_direct_sums():
    rng = np.random.default_rng(2)
    hlm = np.array([H0, 0.3 * H0 ** 2, 0.1 * np.conj(H0) * TIME + 0.05])
    z = rng.normal(size=(3, len(EDGES))) + 1j * rng.normal(size=(3, len(EDGES)))
    w = np.concatenate((z.real.ravel(), z.imag.ravel()))
    for degree in (1, 3):
        D, S = compute_spline_summary_data_modes(
            hlm, DATA_C_INV, lambda m: C_INV @ m, EDGES, degree, chunk_size=50
        )
        z_full = make_interp_spline(EDGES, z, k=degree, axis=1)(np.arange(N))
        signal = np.sum(z_full * hlm, axis=0).real
        assert np.isclose(D @ w, DATA_C_INV @ signal, rtol=1e-8)
        assert np.isclose(w @ S @ w, signal @ C_INV @ signal, rtol=1e-8)
        assert np.array_equal(S, S.T)


def test_amplitude_floor():
    h = np.exp(-np.linspace(0, 1000, N)) * np.exp(1j * TIME)
    floored = set_amplitude_floor(h, floor=1e-8)
    large = np.abs(h) >= 1e-8
    assert np.any(h == 0) and np.all(np.abs(floored) > 0.99e-8)
    assert np.array_equal(floored[large], h[large])


def test_invalid_input_raises():
    too_few = np.array([0, N - 1])
    not_from_start = EDGES[1:]
    for edges, degree in ((EDGES, 0), (EDGES, 6), (too_few, 3), (not_from_start, 3)):
        try:
            compute_spline_summary_data(
                H0, DATA_C_INV, lambda m: C_INV @ m, edges, degree
            )
        except ValueError:
            continue
        raise AssertionError("ValueError not raised")


def test_template_warning():
    def number_of_warnings(*templates):
        likelihood = types.SimpleNamespace(template_start_warned=False, fmin=10)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for template in templates:
                warn_if_template_starts_in_segment(
                    likelihood, template, dict(chirp_mass=60.0), "H1"
                )
        assert likelihood.template_start_warned == (len(caught) > 0)
        return len(caught)

    early = np.ones(5, dtype=complex)
    late = early * (np.arange(5) > 1)
    assert number_of_warnings(early, early) == 0
    assert number_of_warnings(early, late, late, late) == 1
    # With several modes, a mode that vanishes everywhere is not a late start
    vanishing = np.zeros(5, dtype=complex)
    assert number_of_warnings(np.array([vanishing, early])) == 0
    assert number_of_warnings(np.array([vanishing, vanishing])) == 0
    assert number_of_warnings(np.array([vanishing, late])) == 1
    assert number_of_warnings(np.array([late, late])) == 1


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("passed:", name)
