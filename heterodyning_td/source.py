"""
Source models for the time-domain waveforms IMRPhenomT and IMRPhenomTHM.
"""
from functools import lru_cache

import numpy as np

from .waveform_backends import SUPPORTED_MODES, get_waveform_backend

SUPPORTED_APPROXIMANTS = ("IMRPhenomT", "IMRPhenomTHM")

_get_cached_backend = lru_cache(maxsize=None)(get_waveform_backend)


def get_mode_array(waveform_approximant="IMRPhenomTHM", mode_array=None):
    """
    Modes of a waveform approximant

    Parameters
    ==========
    waveform_approximant: str, optional
        IMRPhenomT or IMRPhenomTHM
    mode_array: list, optional
        Modes (l, m). The default is all the modes of the approximant.

    Returns
    =======
    list: Modes (l, m) with positive m, each of them once
    """
    if waveform_approximant not in SUPPORTED_APPROXIMANTS:
        raise ValueError(
            f"Unknown waveform_approximant {waveform_approximant!r}. Choose one of {SUPPORTED_APPROXIMANTS}."
        )
    supported = [(2, 2)] if waveform_approximant == "IMRPhenomT" else SUPPORTED_MODES
    if mode_array is None:
        return list(supported)
    modes = list(dict.fromkeys((int(ell), abs(int(m))) for ell, m in mode_array))
    unsupported = [mode for mode in modes if mode not in supported]
    if unsupported or not modes:
        raise ValueError(
            f"mode_array={mode_array} is not valid for {waveform_approximant}. Supported modes: {supported}."
        )
    return modes


def _get_backend_arguments(mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, phase, waveform_kwargs):
    arguments = dict(
        waveform_approximant="IMRPhenomTHM",
        mode_array=None,
        waveform_backend="phenomxpy",
        minimum_frequency=10.0,
        reference_frequency=10.0,
        delta_time=1 / 4096.0,
    )
    unknown = set(waveform_kwargs) - set(arguments)
    if unknown:
        raise ValueError(f"Unknown waveform arguments {sorted(unknown)}. Supported: {sorted(arguments)}.")
    arguments.update(waveform_kwargs)
    approximant = arguments.pop("waveform_approximant")
    modes = get_mode_array(approximant, arguments.pop("mode_array"))
    backend = _get_cached_backend(arguments.pop("waveform_backend"))
    arguments["parameters"] = dict(
        mass_1=mass_1, mass_2=mass_2, chi_1=chi_1, chi_2=chi_2,
        luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
    )
    return backend, approximant, modes, arguments


def phenomt_binary_black_hole(
    time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, phase, **waveform_kwargs
):
    """
    Polarizations of an aligned-spin binary black hole with IMRPhenomT or IMRPhenomTHM

    Parameters
    ==========
    time_array: array_like
        Times in seconds at which the waveform is evaluated, relative to the peak
        of the (2, 2) mode
    mass_1: float
        The mass of the first object in solar masses, in the detector frame
    mass_2: float
        The mass of the second object in solar masses, in the detector frame
    chi_1: float
        Dimensionless spin of the first object along the orbital angular momentum
    chi_2: float
        Dimensionless spin of the second object along the orbital angular momentum
    luminosity_distance: float
        The luminosity distance in megaparsec
    theta_jn: float
        Angle between the total angular momentum and the line of sight
    phase: float
        The phase at the reference frequency
    waveform_kwargs: dict
        Optional arguments:

        - waveform_approximant: IMRPhenomT or IMRPhenomTHM (default)
        - mode_array: modes (l, m) of IMRPhenomTHM, by default all of them. The
          modes (l, -m) are always included.
        - waveform_backend: phenomxpy (default) or lalsimulation, which needs the
          modified lalsuite, see :code:`heterodyning_td.waveform_backends`
        - minimum_frequency: frequency of the (2, 2) mode in Hz at which the
          waveform starts (default 10)
        - reference_frequency: reference frequency in Hz (default 10)
        - delta_time: time step in seconds from which lalsimulation computes the
          end of the waveform (default 1 / 4096). Not used by phenomxpy.

    Returns
    =======
    dict: The plus and cross polarizations. They are zero before the (2, 2) mode
        reaches the minimum frequency and after the end of the ringdown.
    """
    backend, approximant, modes, arguments = _get_backend_arguments(
        mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, phase, waveform_kwargs
    )
    strain = backend.strain(
        times=time_array, modes=None if approximant == "IMRPhenomT" else modes, **arguments
    )
    return dict(plus=np.real(strain), cross=-np.imag(strain))


def phenomt_binary_black_hole_modes(
    time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, phase, truncate=True,
    **waveform_kwargs
):
    """
    Separate modes of an aligned-spin binary black hole with IMRPhenomT or IMRPhenomTHM

    The polarizations are h_plus - i h_cross = sum_lm Y_lm h_lm + Y_l-m h_l-m, with
    h_l-m = (-1)^l conj(h_lm) and the spherical harmonics of spin weight -2 at
    (theta_jn, pi / 2 - phase).

    Parameters
    ==========
    truncate: bool, optional
        If True, the modes are zero before the (2, 2) mode reaches the minimum
        frequency and after the end of the ringdown. The fiducial waveform of
        relative binning is not truncated, since the ratio to it is needed at all times.

    See :code:`phenomt_binary_black_hole` for the other parameters.

    Returns
    =======
    dict: The modes h_lm, labelled by (l, m) with positive m
    """
    backend, approximant, modes, arguments = _get_backend_arguments(
        mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, phase, waveform_kwargs
    )
    if approximant == "IMRPhenomT":
        return {(2, 2): backend.mode_22(times=time_array, truncate=truncate, **arguments)}
    hlm = backend.lm_modes(times=time_array, modes=modes, truncate=truncate, **arguments)
    return dict(zip(modes, hlm))
