#!/usr/bin/env python
# coding: utf-8
"""
Spline summary data for relative binning in time domain.

The ratio r(t) = h(t) / h_0(t) of the target to the fiducial waveform is
interpolated between the bin edges t_j with a spline,

    r(t) = sum_j r(t_j) S_j(t),

where S_j is the spline that is one at t_j and zero at the other bin edges. The
inner products then only need r at the bin edges,

    (d, h)  = d^T C^-1 h   = sum_j A_j r_j,          A_j    = sum_t (C^-1 d)(t) h_0(t) S_j(t)
    (h, h)  = h^T C^-1 h   = sum_ij r_i B_ij r_j,    B_ij   = (S_i h_0)^T C^-1 (S_j h_0)
    (h*, h) = h^dag C^-1 h = sum_ij r_i^* Bc_ij r_j, Bc_ij  = (S_i h_0)^dag C^-1 (S_j h_0)

With higher modes, r_lm(t) = h_lm(t) / h_lm,0(t) is interpolated separately for each
mode, see compute_spline_summary_data_modes.

This is the time-domain version of the spline weights used for frequency-domain
relative binning in cogwheel (Roulet et al. (2022), Phys. Rev. D 106, 123015) and
in https://github.com/bilby-dev/bilby/pull/1191 and
https://github.com/bilby-dev/bilby/pull/1196.
"""
import warnings
import numpy as np
import scipy.sparse
from scipy.interpolate import BSpline, make_interp_spline


def warn_if_waveform_starts_in_segment(waveform, fmin, detector):
    """
    Warn if the waveform, which is zero before it reaches fmin, starts after the
    first point of the time array. The ratio to the fiducial waveform then has a step.
    """
    if waveform[0] == 0:
        warnings.warn(
            f"The waveform reaches fmin={fmin} Hz inside the time segment of {detector} and is zero before that. "
            "Relative binning is inaccurate at this step; use a smaller fmin or a shorter segment."
        )


def warn_if_template_starts_in_segment(likelihood, modes, parameters, detector):
    """
    Warn, once per likelihood object, if a template that is tried during sampling starts after
    the first bin edge, which is the first point of the time array.

    Parameters
    ----------
    likelihood : object
        The likelihood object. Its attribute `template_start_warned` is set after the warning.
    modes : 1D or 2D array
        The mode or modes of the template at the bin edges, with the bin edges along the last axis.
        Modes that vanish at all the bin edges, such as those with odd m for equal masses, are not a late start.
    parameters : dict
        The parameters of the template.
    detector : str
    """
    # The first element alone settles nearly every call, and is much faster to check
    if likelihood.template_start_warned or modes.item(0) != 0 or modes[..., 0].any() or not modes.any():
        return
    likelihood.template_start_warned = True
    warnings.warn(
        f"A template with chirp mass {parameters['chirp_mass']:.2f} reaches fmin={likelihood.fmin} Hz inside "
        f"the time segment of {detector} and is zero before that. ln L is inaccurate for such templates; "
        "use a smaller fmin or a shorter segment. This warning is given once per likelihood object."
    )


def set_amplitude_floor(h22_fiducial, floor=1e-8):
    """
    Return the fiducial mode with its amplitude held at `floor` times the peak
    amplitude wherever it is smaller, with the phase unchanged.

    The amplitude decays exponentially in the ringdown and underflows to zero for
    light binaries, which makes the ratio to it undefined (0 / 0).
    """
    amplitude = np.abs(h22_fiducial)
    minimum = floor * np.max(amplitude)
    small = amplitude < minimum
    h22 = h22_fiducial.copy()
    h22[small] = minimum * np.exp(1j * np.angle(h22_fiducial[small]))
    return h22


def get_spline_basis(bin_edge_index, number_of_times, spline_degree):
    """
    Return the B-spline basis elements B_m on the time array (sparse, one column per
    element) and the coefficients of S_j = sum_m B_m coefficients[m, j].
    """
    if spline_degree not in (1, 2, 3, 4, 5):
        raise ValueError(f"spline_degree must be 1, 2, 3, 4 or 5, not {spline_degree}.")
    number_of_edges = len(bin_edge_index)
    if number_of_edges <= spline_degree:
        raise ValueError(
            f"{number_of_edges} bin edges are too few for splines of degree {spline_degree}."
        )
    if bin_edge_index[0] != 0 or bin_edge_index[-1] != number_of_times - 1:
        raise ValueError("The bins must cover the full time array.")

    # The time array is uniform, so the splines can be set up in the sample index.
    # S_j = sum_m B_m coefficients[m, j], with B_m the B-spline basis elements.
    edges = np.asarray(bin_edge_index, dtype=float)
    cardinal_splines = make_interp_spline(
        edges, np.eye(number_of_edges), k=spline_degree
    )
    basis = BSpline.design_matrix(
        np.arange(number_of_times, dtype=float), cardinal_splines.t, spline_degree
    )
    return basis, cardinal_splines.c


def compute_spline_summary_data(
    h22_fiducial,
    data_times_C_inv,
    C_inv_times,
    bin_edge_index,
    spline_degree=3,
    chunk_size=32,
):
    """
    Compute the summary data of one detector.

    Parameters
    ----------
    h22_fiducial : 1D array
        Fiducial 22 mode on the full time array. It must be nonzero at the bin edges.
    data_times_C_inv : 1D array
        C^-1 d on the full time array.
    C_inv_times : callable
        Function that returns C^-1 M for a matrix M with one column per vector.
    bin_edge_index : 1D array
        Indices of the bin edges. The first and last must be the first and last
        points of the time array.
    spline_degree : int, optional (default=3)
        Degree of the spline, from 1 to 5. Degree 1 is linear interpolation.
    chunk_size : int, optional (default=32)
        Number of columns that C^-1 is applied to at a time, which limits the memory.

    Returns
    -------
    A : 1D array
    B, B_conj : 2D arrays
        Weights defined at the top of this file, for the ratio at the bin edges.
    """
    basis, coefficients = get_spline_basis(
        bin_edge_index, len(h22_fiducial), spline_degree
    )
    number_of_edges = len(bin_edge_index)

    # Each basis element is nonzero in a few bins only, so B_m h_0 is sparse.
    basis_h22 = basis.multiply(h22_fiducial[:, None]).tocsc()
    basis_h22_transpose = basis_h22.T.tocsr()
    basis_h22_dagger = basis_h22_transpose.conj()

    A = coefficients.T @ (basis_h22_transpose @ data_times_C_inv)
    B = np.empty((number_of_edges, number_of_edges), dtype=complex)
    B_conj = np.empty_like(B)
    for start in range(0, number_of_edges, chunk_size):
        columns = slice(start, start + chunk_size)
        C_inv_h22 = C_inv_times(basis_h22[:, columns].toarray())
        B[:, columns] = basis_h22_transpose @ C_inv_h22
        B_conj[:, columns] = basis_h22_dagger @ C_inv_h22
    B = coefficients.T @ B @ coefficients
    B_conj = coefficients.T @ B_conj @ coefficients
    return A, B, B_conj


def compute_spline_summary_data_modes(
    hlm_fiducial,
    data_times_C_inv,
    C_inv_times,
    bin_edge_index,
    spline_degree=3,
    chunk_size=64,
):
    """
    Compute the summary data of one detector for a signal with several modes,

        s(t) = Re sum_lm z_lm(t) h_lm,0(t),

    where z_lm(t) is the ratio of mode lm to the fiducial mode times a constant that
    depends on the inclination, phase and antenna pattern. With
    w = (Re z_lm(t_j), Im z_lm(t_j)) for all modes and bin edges,

        (d, s) = d^T C^-1 s = D @ w
        (s, s) = s^T C^-1 s = w @ S @ w

    S has a block for each pair of modes, and is real and symmetric.

    Parameters
    ----------
    hlm_fiducial : 2D array
        Fiducial modes on the full time array, of shape (number of modes, number of times).
        They must be nonzero at the bin edges.
    data_times_C_inv, C_inv_times, bin_edge_index, spline_degree, chunk_size :
        See compute_spline_summary_data.

    Returns
    -------
    D : 1D array
        Of length 2 * number of modes * number of bin edges.
    S : 2D array
    """
    basis, coefficients = get_spline_basis(
        bin_edge_index, hlm_fiducial.shape[1], spline_degree
    )
    parts = np.concatenate((hlm_fiducial.real, -hlm_fiducial.imag))
    basis_hlm = scipy.sparse.hstack(
        [basis.multiply(part[:, None]) for part in parts], format="csc"
    )
    basis_hlm_transpose = basis_hlm.T.tocsr()
    size = basis_hlm.shape[1]
    S = np.empty((size, size))
    for start in range(0, size, chunk_size):
        columns = slice(start, start + chunk_size)
        S[:, columns] = basis_hlm_transpose @ C_inv_times(basis_hlm[:, columns].toarray())

    # Go from the B-spline basis elements to the cardinal splines in each block
    shape = (len(parts), len(bin_edge_index))
    D = ((basis_hlm_transpose @ data_times_C_inv).reshape(shape) @ coefficients).ravel()
    S = S.reshape(shape + shape).transpose(0, 2, 1, 3)
    S = coefficients.T @ S @ coefficients
    S = S.transpose(0, 2, 1, 3).reshape(size, size)
    return D, (S + S.T) / 2
