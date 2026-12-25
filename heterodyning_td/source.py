"""
Source models for time-domain waveforms with aligned and precessing spins
"""
from functools import lru_cache

import numpy as np

from .eob import EOB_MODES, PRECESSING_EOB_MODES, TIDAL_EOB_MODES
from .surrogates import PRECESSING_SURROGATE_MODES, SURROGATE_MODES
from .utils import get_inclination_and_spin_components
from .waveform_backends import SUPPORTED_MODES, get_waveform_backend

ALIGNED_SPIN_APPROXIMANTS = ("IMRPhenomT", "IMRPhenomTHM", *SURROGATE_MODES, *EOB_MODES)
PRECESSING_APPROXIMANTS = ("IMRPhenomTP", "IMRPhenomTPHM", *PRECESSING_SURROGATE_MODES, *PRECESSING_EOB_MODES)
# The fiducial modes of these are made from the (2, 2) mode, see heterodyning_td.likelihood.relative.get_scaled_modes
SCALED_MODE_APPROXIMANTS = (
    *SURROGATE_MODES, *PRECESSING_SURROGATE_MODES, *EOB_MODES, *PRECESSING_EOB_MODES, *TIDAL_EOB_MODES
)
# Approximants with the same modes as IMRPhenomTP and IMRPhenomTPHM in the co-precessing frame
CO_PRECESSING_APPROXIMANTS = {"IMRPhenomTP": "IMRPhenomT", "IMRPhenomTPHM": "IMRPhenomTHM"}
# Aligned spins and the tidal parameters lambda_1 and lambda_2
TIDAL_APPROXIMANTS = tuple(TIDAL_EOB_MODES)
SUPPORTED_APPROXIMANTS = (*ALIGNED_SPIN_APPROXIMANTS, *PRECESSING_APPROXIMANTS, *TIDAL_APPROXIMANTS)
APPROXIMANT_MODES = {
    "IMRPhenomT": [(2, 2)],
    "IMRPhenomTHM": SUPPORTED_MODES,
    "IMRPhenomTP": [(2, 2)],
    "IMRPhenomTPHM": SUPPORTED_MODES,
    **SURROGATE_MODES,
    **PRECESSING_SURROGATE_MODES,
    **EOB_MODES,
    **TIDAL_EOB_MODES,
    **PRECESSING_EOB_MODES,
}

_get_cached_backend = lru_cache(maxsize=None)(get_waveform_backend)


def get_mode_array(waveform_approximant="IMRPhenomTHM", mode_array=None):
    """
    Modes of a waveform approximant

    Parameters
    ==========
    waveform_approximant: str, optional
        One of SUPPORTED_APPROXIMANTS. For precessing spins, these are the modes in the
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
        Times in seconds, relative to the peak of the (2, 2) mode, or for the
        surrogates to the peak of the total amplitude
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

        - waveform_approximant: one of ALIGNED_SPIN_APPROXIMANTS (default IMRPhenomTHM)
        - mode_array: modes (l, m), by default all the modes of the approximant. The
          modes (l, -m) are always included.
        - waveform_backend: "phenomxpy" (default) or "lalsimulation", only for
          the IMRPhenomT family
        - minimum_frequency: frequency of the (2, 2) mode in Hz at which the
          waveform starts (default 10)
        - reference_frequency: reference frequency in Hz (default 10)
        - delta_time: time step in seconds used by lalsimulation (default 1 / 4096)

    Returns
    =======
    dict: The plus and cross polarizations. They are zero before the (2, 2) mode
        reaches the minimum frequency and after the end of the waveform.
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
        Whether the modes are zero before the (2, 2) mode reaches the minimum
        frequency and after the end of the ringdown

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
    Polarizations of a precessing binary black hole

    Parameters
    ==========
    time_array: array_like
        Times in seconds, relative to the peak of the (2, 2) mode in the co-precessing
        frame, or for the surrogates to the peak of the total amplitude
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
        waveform_approximant one of PRECESSING_APPROXIMANTS (default
        IMRPhenomTPHM). The mode_array
        selects modes in the co-precessing frame, and the spin angles are defined at
        the reference_frequency.

    Returns
    =======
    dict: The plus and cross polarizations. They are zero before the (2, 2) mode
        reaches the minimum frequency and after the end of the waveform.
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
    Co-precessing modes of a precessing binary black hole

    The polarizations are h_plus - i h_cross = sum_lm Z_lm h_lm + Z_l-m h_l-m, with
    h_l-m = (-1)^l conj(h_lm). The factors Z_lm(t) contain the rotation from the
    co-precessing frame and the spherical harmonics. For surrogates and
    effective-one-body waveforms, h_lm is the (2, 2) mode with m / 2 times its phase, and the
    factors also contain the ratio of the mode to it. Modes with m = 0 are only added once.

    Parameters
    ==========
    truncate: bool, optional
        Must be True for the IMRPhenomT family, since the precession angles are only defined
        after the (2, 2) mode reaches the minimum frequency

    See :code:`phenomtp_binary_black_hole` for the other parameters.

    Returns
    =======
    dict: Arrays with the three rows h_lm, Z_lm and Z_l-m, labelled by (l, m) with m >= 0
    """
    parameters = dict(mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, phase=phase)
    backend, approximant, modes, arguments = _get_backend_arguments(
        parameters, waveform_kwargs, PRECESSING_APPROXIMANTS, "IMRPhenomTPHM"
    )
    if approximant in SCALED_MODE_APPROXIMANTS:
        arguments["truncate"] = truncate
    elif not truncate:
        raise ValueError(f"{approximant} is always truncated.")
    parameters["iota"], parameters["spin_1"], parameters["spin_2"] = get_inclination_and_spin_components(
        theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2, mass_1, mass_2, arguments["reference_frequency"], phase
    )
    terms = backend.precessing_modes(times=time_array, modes=modes, **arguments)
    return {mode: terms[:, i] for i, mode in enumerate(modes)}


def tidal_binary_neutron_star(
    time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, phase, lambda_1, lambda_2,
    **waveform_kwargs
):
    """
    Polarizations of an aligned-spin binary with one or two neutron stars

    There is no signal after the merger, which is at time 0.

    Parameters
    ==========
    lambda_1: float
        Dimensionless tidal deformability of the first object
    lambda_2: float
        Dimensionless tidal deformability of the second object
    waveform_kwargs: dict
        The optional arguments of :code:`phenomt_binary_black_hole`, with
        waveform_approximant TEOBResumSTidal (default)

    See :code:`phenomt_binary_black_hole` for the other parameters.

    Returns
    =======
    dict: The plus and cross polarizations
    """
    backend, _, modes, arguments = _get_backend_arguments(
        dict(
            mass_1=mass_1, mass_2=mass_2, chi_1=chi_1, chi_2=chi_2, lambda_1=lambda_1, lambda_2=lambda_2,
            luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
        ),
        waveform_kwargs, TIDAL_APPROXIMANTS, TIDAL_APPROXIMANTS[0],
    )
    strain = backend.strain(times=time_array, modes=modes, **arguments)
    return dict(plus=np.real(strain), cross=-np.imag(strain))


def tidal_binary_neutron_star_modes(
    time_array, mass_1, mass_2, chi_1, chi_2, luminosity_distance, theta_jn, phase, lambda_1, lambda_2,
    truncate=True, **waveform_kwargs
):
    """
    Separate modes of :code:`tidal_binary_neutron_star`, see :code:`phenomt_binary_black_hole_modes`
    """
    backend, _, modes, arguments = _get_backend_arguments(
        dict(
            mass_1=mass_1, mass_2=mass_2, chi_1=chi_1, chi_2=chi_2, lambda_1=lambda_1, lambda_2=lambda_2,
            luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
        ),
        waveform_kwargs, TIDAL_APPROXIMANTS, TIDAL_APPROXIMANTS[0],
    )
    hlm = backend.lm_modes(times=time_array, modes=modes, truncate=truncate, **arguments)
    return dict(zip(modes, hlm))
