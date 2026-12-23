from functools import lru_cache

from .waveform_backends import load_phenomxpy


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
