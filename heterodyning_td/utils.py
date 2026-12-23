from functools import lru_cache

import numpy as np

from .waveform_backends import load_phenomxpy

SOLAR_MASS_IN_SECONDS = 4.925490947641267e-06


def _rotate_z(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])


def _rotate_y(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]])


def get_inclination_and_spin_components(
    theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2, mass_1, mass_2, reference_frequency, phase
):
    """
    Convert the spin parameters of bilby to the inclination and the Cartesian spin components

    This is the same conversion as :code:`bilby.gw.conversion.bilby_to_lalsimulation_spins`,
    which needs lalsimulation, but with the masses in solar masses.

    Parameters
    ==========
    theta_jn: float
        Angle between the total angular momentum J and the line of sight
    phi_jl: float
        Azimuthal angle of the orbital angular momentum L on its cone about J
    tilt_1, tilt_2: float
        Angles between the spins and L
    phi_12: float
        Difference between the azimuthal angles of the spins
    a_1, a_2: float
        Dimensionless spin magnitudes
    mass_1, mass_2: float
        The masses in solar masses, in the detector frame
    reference_frequency: float
        Reference frequency in Hz
    phase: float
        The phase at the reference frequency

    Returns
    =======
    iota: float
        Angle between L and the line of sight
    spin_1, spin_2: array_like
        Components of the dimensionless spins, with L along the z axis
    """
    spin_1, spin_2 = (
        np.array([np.sin(tilt) * np.cos(angle), np.sin(tilt) * np.sin(angle), np.cos(tilt)])
        for tilt, angle in ((tilt_1, phase), (tilt_2, phi_12 + phase))
    )
    total_mass = mass_1 + mass_2
    eta = mass_1 * mass_2 / total_mass**2
    v = np.cbrt(np.pi * total_mass * SOLAR_MASS_IN_SECONDS * reference_frequency)
    # Orbital angular momentum with its first post-Newtonian correction
    L = total_mass**2 * eta / v * (1 + v**2 * (3 / 2 + eta / 6))
    J = mass_1**2 * a_1 * spin_1 + mass_2**2 * a_2 * spin_2 + np.array([0, 0, L])
    J = J / np.linalg.norm(J)

    # Rotate to the frame with J along z, and L at the azimuthal angle phi_jl
    to_J = (
        _rotate_z(phi_jl - np.pi)
        @ _rotate_y(-np.arccos(np.clip(J[2], -1, 1)))
        @ _rotate_z(-np.arctan2(J[1], J[0]))
    )
    L_direction = to_J[:, 2]
    line_of_sight = np.array([0, np.sin(theta_jn), np.cos(theta_jn)])
    iota = np.arccos(np.clip(line_of_sight @ L_direction, -1, 1))

    # Rotate back to L along z, with the line of sight in the y-z plane, and by -phase
    to_L = (
        _rotate_y(-np.arccos(np.clip(L_direction[2], -1, 1)))
        @ _rotate_z(-np.arctan2(L_direction[1], L_direction[0]))
    )
    x, y, _ = to_L @ line_of_sight
    rotation = _rotate_z(np.pi / 2 - np.arctan2(y, x) - phase) @ to_L @ to_J
    return iota, a_1 * rotation @ spin_1, a_2 * rotation @ spin_2


@lru_cache(maxsize=None)
def _get_spherical_harmonic_function():
    try:
        return load_phenomxpy().utils.SpinWeightedSphericalHarmonic
    except ImportError:
        import lal

        return lambda theta, phi, ell, m: lal.SpinWeightedSphericalHarmonic(theta, phi, -2, ell, m)


def spin_weighted_spherical_harmonic(theta, phi, ell, m):
    """
    Compute the spherical harmonic of spin weight -2

    This uses phenomxpy, or lal if phenomxpy is not installed. The two are identical.

    Parameters
    ==========
    theta: float
        Polar angle
    phi: float
        Azimuthal angle
    ell, m: int
        Indices of the spherical harmonic

    Returns
    =======
    complex: The spherical harmonic
    """
    return _get_spherical_harmonic_function()(theta, phi, ell, m)
