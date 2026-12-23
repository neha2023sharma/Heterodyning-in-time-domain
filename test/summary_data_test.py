import unittest

import numpy as np
from heterodyning_td.likelihood.summary_data import (
    compute_spline_summary_data,
    compute_spline_summary_data_modes,
    set_amplitude_floor,
)
from scipy.interpolate import make_interp_spline
from scipy.linalg import toeplitz

N = 600
TIME = np.arange(N) / N
# Wide bins, then narrow bins, then wide bins, as in the likelihoods
EDGES = np.unique(np.concatenate((np.arange(0, 400, 40), np.arange(400, 440), np.arange(440, N, 30), [N - 1])))
H0 = (1 + TIME) * np.exp(-1j * (60 * TIME + 80 * TIME**2))
C_INV = np.linalg.inv(toeplitz(0.7 ** np.arange(N) + 0.5 * (np.arange(N) == 0)))
WEIGHTED_DATA = C_INV @ np.random.default_rng(0).normal(size=N)


def inverse_product(matrix):
    return C_INV @ matrix


def summary_data(degree, **kwargs):
    return compute_spline_summary_data(H0, WEIGHTED_DATA, inverse_product, EDGES, degree, **kwargs)


class TestSummaryData(unittest.TestCase):
    def test_inner_products_match_direct_sums(self):
        rng = np.random.default_rng(1)
        ratio = rng.normal(size=len(EDGES)) + 1j * rng.normal(size=len(EDGES))
        for degree in (1, 2, 3, 4, 5):
            A, B, B_conj = summary_data(degree)
            h = H0 * make_interp_spline(EDGES, ratio, k=degree)(np.arange(N))
            np.testing.assert_allclose(A @ ratio, WEIGHTED_DATA @ h, rtol=1e-8)
            np.testing.assert_allclose(ratio @ B @ ratio, h @ C_INV @ h, rtol=1e-8)
            np.testing.assert_allclose(ratio.conj() @ B_conj @ ratio, h.conj() @ C_INV @ h, rtol=1e-8)

    def test_degree_one_is_linear_interpolation(self):
        ratio = np.exp(1j * np.linspace(0, 3, len(EDGES)))
        h = H0 * np.interp(np.arange(N), EDGES, ratio)
        A, B, _ = summary_data(1)
        np.testing.assert_allclose(A @ ratio, WEIGHTED_DATA @ h, rtol=1e-10)
        np.testing.assert_allclose(ratio @ B @ ratio, h @ C_INV @ h, rtol=1e-10)

    def test_cubic_is_more_accurate_than_linear_for_smooth_ratio(self):
        ratio = (1 + 0.2 * TIME) * np.exp(1j * (2 * TIME + 3 * TIME**2))
        h = H0 * ratio
        exact = (h.conj() @ C_INV @ h).real
        errors = []
        for degree in (1, 3):
            r = ratio[EDGES]
            errors.append(abs((r.conj() @ summary_data(degree)[2] @ r).real / exact - 1))
        self.assertLess(errors[1], 0.01 * errors[0])

    def test_chunk_size_does_not_matter(self):
        for one, other in zip(summary_data(3, chunk_size=7), summary_data(3, chunk_size=1000)):
            np.testing.assert_allclose(one, other, rtol=0, atol=1e-12 * np.max(np.abs(other)))

    def test_modes_match_direct_sums(self):
        rng = np.random.default_rng(2)
        hlm = np.array([H0, 0.3 * H0**2, 0.1 * np.conj(H0) * TIME + 0.05])
        z = rng.normal(size=(3, len(EDGES))) + 1j * rng.normal(size=(3, len(EDGES)))
        w = np.concatenate((z.real.ravel(), z.imag.ravel()))
        for degree in (1, 3):
            D, S = compute_spline_summary_data_modes(
                hlm, WEIGHTED_DATA, inverse_product, EDGES, degree, chunk_size=50
            )
            signal = np.sum(make_interp_spline(EDGES, z, k=degree, axis=1)(np.arange(N)) * hlm, axis=0).real
            np.testing.assert_allclose(D @ w, WEIGHTED_DATA @ signal, rtol=1e-8)
            np.testing.assert_allclose(w @ S @ w, signal @ C_INV @ signal, rtol=1e-8)
            np.testing.assert_array_equal(S, S.T)

    def test_amplitude_floor(self):
        h = np.exp(-np.linspace(0, 1000, N)) * np.exp(1j * TIME)
        floored = set_amplitude_floor(h, floor=1e-8)
        large = np.abs(h) >= 1e-8
        self.assertTrue(np.any(h == 0) and np.all(np.abs(floored) > 0.99e-8))
        np.testing.assert_array_equal(floored[large], h[large])

    def test_invalid_input_raises(self):
        for edges, degree in ((EDGES, 0), (EDGES, 6), (np.array([0, N - 1]), 3), (EDGES[1:], 3)):
            with self.assertRaises(ValueError):
                compute_spline_summary_data(H0, WEIGHTED_DATA, inverse_product, edges, degree)


if __name__ == "__main__":
    unittest.main()
