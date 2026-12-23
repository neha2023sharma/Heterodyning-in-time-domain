"""
Source models for the time-domain waveforms IMRPhenomT, IMRPhenomTHM, NRHybSur3dq8 and NRHybSur2dq15 (aligned spins),
and IMRPhenomTP and IMRPhenomTPHM (precessing spins).
"""
from functools import lru_cache

import numpy as np

from .surrogates import SURROGATE_MODES
from .utils import get_inclination_and_spin_components
from .waveform_backends import SUPPORTED_MODES, get_waveform_backend

ALIGNED_SPIN_APPROXIMANTS = ("IMRPhenomT", "IMRPhenomTHM", *SURROGATE_MODES)
# Each has the modes of the aligned-spin approximant in the co-precessing frame
PRECESSING_APPROXIMANTS = {"IMRPhenomTP": "IMRPhenomT", "IMRPhenomTPHM": "IMRPhenomTHM"}
SUPPORTED_APPROXIMANTS = (*ALIGNED_SPIN_APPROXIMANTS, *PRECESSING_APPROXIMANTS)
APPROXIMANT_MODES = {
    "IMRPhenomT": [(2, 2)],
    "IMRPhenomTHM": SUPPORTED_MODES,
    "IMRPhenomTP": [(2, 2)],
    "IMRPhenomTPHM": SUPPORTED_MODES,
    **SURROGATE_MODES,
}

_get_cached_backend = lru_cache(maxsize=None)(get_waveform_backend)


def get_mode_array(waveform_approximant="IMRPhenomTHM", mode_array=None):
    """
    Modes of a waveform approximant

    Parameters
    ==========
    waveform_approximant: str, optional
        One of SUPPORTED_APPROXIMANTS. For IMRPhenomTP and IMRPhenomTPHM, these are the modes in the
        co-precessing frame.
    mode_array: list, optional
        Modes (l, m). The default is all the modes of the approximant.

    Returns
    =======
    list: Modes (l, m) with m >= 0, each of them once
    """
    if waveform_approximant not in SUPPORTED_APPROXIMANTS:
        raise ValueError(
            f"Unknown waveform_approximant {waveform_approximant!r}. Choose one of {SUPPORTED_APPROXIMANTS}."
        )
    supported = APPROXIMANT_MODES[waveform_approximant]
    if mode_array is None:
        return list(supported)
    modes = list(dict.fromkeys((int(ell), abs(int(m))) for ell, m in mode_array))
    unsupported = [mode for mode in modes if mode not in supported]
    if unsupported or not modes:
        raise ValueError(
            f"mode_array={mode_array} is not valid for {waveform_approximant}. Supported modes: {supported}."
        )
    return modes


def _get_backend_arguments(parameters, waveform_kwargs, approximants, default_approximant):
    arguments = dict(
        waveform_approximant=default_approximant,
        mode_array=None,
        waveform_backend=None,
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
    if approximant not in approximants:
        raise ValueError(f"This source model is for {' and '.join(approximants)}, not {approximant}.")
    backend = _get_cached_backend(arguments.pop("waveform_backend"), approximant)
    arguments["parameters"] = parameters
    return backend, approximant, modes, arguments


def phenomt_binary_black_hole(
    time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, phase, **waveform_kwargs
):
    """
    Polarizations of an aligned-spin binary black hole

    Parameters
    ==========
    time_array: array_like
        Times in seconds at which the waveform is evaluated, relative to the peak
        of the (2, 2) mode. For the surrogates they are relative to the peak of the amplitude
        of all the modes together.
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

        - waveform_approximant: IMRPhenomT, IMRPhenomTHM (default), NRHybSur3dq8 or
          NRHybSur2dq15
        - mode_array: modes (l, m), by default all the modes of the approximant. The
          modes (l, -m) are always included.
        - waveform_backend: not needed, since the approximant determines the package. Only
          the IMRPhenomT family is in two of them, and "lalsimulation" selects the modified
          lalsuite instead of phenomxpy, see :code:`heterodyning_td.waveform_backends`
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
        dict(
            mass_1=mass_1, mass_2=mass_2, chi_1=chi_1, chi_2=chi_2,
            luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
        ),
        waveform_kwargs, ALIGNED_SPIN_APPROXIMANTS, "IMRPhenomTHM",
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
    Separate modes of an aligned-spin binary black hole

    The polarizations are h_plus - i h_cross = sum_lm Y_lm h_lm + Y_l-m h_l-m, with
    h_l-m = (-1)^l conj(h_lm) and the spherical harmonics of spin weight -2 at
    (theta_jn, pi / 2 - phase). Modes with m = 0 are only added once.

    Parameters
    ==========
    truncate: bool, optional
        If True, the modes are zero before the (2, 2) mode reaches the minimum
        frequency and after the end of the ringdown. The fiducial waveform of
        relative binning is not truncated, since the ratio to it is needed at all times. The
        surrogates are always zero after their last time, 135 total masses after the peak.

    See :code:`phenomt_binary_black_hole` for the other parameters.

    Returns
    =======
    dict: The modes h_lm, labelled by (l, m) with m >= 0
    """
    backend, approximant, modes, arguments = _get_backend_arguments(
        dict(
            mass_1=mass_1, mass_2=mass_2, chi_1=chi_1, chi_2=chi_2,
            luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
        ),
        waveform_kwargs, ALIGNED_SPIN_APPROXIMANTS, "IMRPhenomTHM",
    )
    if approximant == "IMRPhenomT":
        return {(2, 2): backend.mode_22(times=time_array, truncate=truncate, **arguments)}
    hlm = backend.lm_modes(times=time_array, modes=modes, truncate=truncate, **arguments)
    return dict(zip(modes, hlm))


def phenomtp_binary_black_hole(
    time_array, mass_1, mass_2, a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl, luminosity_distance, theta_jn, phase,
    **waveform_kwargs
):
    """
    Polarizations of a precessing binary black hole with IMRPhenomTP or IMRPhenomTPHM

    Parameters
    ==========
    time_array: array_like
        Times in seconds at which the waveform is evaluated, relative to the peak
        of the (2, 2) mode in the co-precessing frame
    mass_1: float
        The mass of the first object in solar masses, in the detector frame
    mass_2: float
        The mass of the second object in solar masses, in the detector frame
    a_1, a_2: float
        Dimensionless spin magnitudes
    tilt_1, tilt_2: float
        Angles between the spins and the orbital angular momentum
    phi_12: float
        Difference between the azimuthal angles of the spins
    phi_jl: float
        Azimuthal angle of the orbital angular momentum on its cone about the
        total angular momentum
    luminosity_distance: float
        The luminosity distance in megaparsec
    theta_jn: float
        Angle between the total angular momentum and the line of sight
    phase: float
        The phase at the reference frequency
    waveform_kwargs: dict
        The optional arguments of :code:`phenomt_binary_black_hole`, with
        waveform_approximant IMRPhenomTP or IMRPhenomTPHM (default). The mode_array
        selects the modes in the co-precessing frame. The spin angles are defined at
        the reference_frequency. With lalsimulation, delta_time is also the time
        step of the precession angles.

    Returns
    =======
    dict: The plus and cross polarizations. They are zero before the (2, 2) mode
        reaches the minimum frequency and after the end of the ringdown.
    """
    modes = phenomtp_binary_black_hole_modes(
        time_array, mass_1, mass_2, a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl, luminosity_distance, theta_jn, phase,
        **waveform_kwargs
    )
    strain = sum(
        Z_lm * h + Z_lminusm * (-1) ** ell * np.conj(h) for (ell, _), (h, Z_lm, Z_lminusm) in modes.items()
    )
    return dict(plus=np.real(strain), cross=-np.imag(strain))


def phenomtp_binary_black_hole_modes(
    time_array, mass_1, mass_2, a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl, luminosity_distance, theta_jn, phase,
    truncate=True, **waveform_kwargs
):
    """
    Co-precessing modes of a precessing binary black hole with IMRPhenomTP or IMRPhenomTPHM

    The polarizations are h_plus - i h_cross = sum_lm Z_lm h_lm + Z_l-m h_l-m, with
    h_l-m = (-1)^l conj(h_lm). The factors Z_lm depend on time. They contain the rotation
    from the co-precessing frame and the spherical harmonics.

    Parameters
    ==========
    truncate: bool, optional
        Must be True, since the precession angles are not defined before the (2, 2)
        mode reaches the minimum frequency.

    See :code:`phenomtp_binary_black_hole` for the other parameters.

    Returns
    =======
    dict: Arrays with the three rows h_lm, Z_lm and Z_l-m, labelled by (l, m) with positive m
    """
    if not truncate:
        raise ValueError("The precessing waveforms are always truncated.")
    parameters = dict(mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, phase=phase)
    backend, _, modes, arguments = _get_backend_arguments(
        parameters, waveform_kwargs, tuple(PRECESSING_APPROXIMANTS), "IMRPhenomTPHM"
    )
    parameters["iota"], parameters["spin_1"], parameters["spin_2"] = get_inclination_and_spin_components(
        theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2, mass_1, mass_2, arguments["reference_frequency"], phase
    )
    terms = backend.precessing_modes(times=time_array, modes=modes, **arguments)
    return {mode: terms[:, i] for i, mode in enumerate(modes)}
