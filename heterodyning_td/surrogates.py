"""
Numerical-relativity surrogates for aligned spins (NRHybSur3dq8, https://arxiv.org/abs/1812.07865, and
NRHybSur2dq15, https://arxiv.org/abs/2203.10109) and precessing spins (NRSur7dq4,
https://arxiv.org/abs/1905.09300, and NRSur7dq4v2, https://arxiv.org/abs/2609.07873)

They need gwsurrogate and its data files. For aligned spins, the fits and bases of gwsurrogate are evaluated
here, such that the waveform at one time does not depend on the other requested times.
"""
import contextlib
import io
import os

import numpy as np
from bilby.core.utils import logger
from bilby.core.utils.constants import gravitational_constant, parsec, solar_mass, speed_of_light

# Largest mass ratio (>= 1) and spin of the training region, and of the region where gwsurrogate allows evaluation
SURROGATES = {
    "NRHybSur3dq8": dict(training=(8.01, 0.801), limits=(10.01, 1.0)),
    "NRHybSur2dq15": dict(training=(15.01, 0.5), limits=(20.1, 0.71)),
    "NRSur7dq4": dict(training=(4.01, 0.801), limits=(6.01, 1.0)),
    "NRSur7dq4v2": dict(training=(4.01, 0.801), limits=(6.01, 1.0)),
}
SURROGATE_MODES = {
    "NRHybSur3dq8": [
        (2, 2), (2, 1), (2, 0), (3, 3), (3, 2), (3, 1), (3, 0), (4, 4), (4, 3), (4, 2), (5, 5)
    ],
    "NRHybSur2dq15": [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)],
}
PRECESSING_SURROGATE_MODES = {
    name: [(ell, m) for ell in range(2, largest_ell + 1) for m in range(ell, -1, -1)]
    for name, largest_ell in (("NRSur7dq4", 4), ("NRSur7dq4v2", 5))
}
SOLAR_MASS_IN_SECONDS = gravitational_constant * solar_mass / speed_of_light ** 3
MEGAPARSEC_IN_SECONDS = 1e6 * parsec / speed_of_light


def _load_surrogate_evaluator(name):
    """Surrogate of gwsurrogate"""
    try:
        import gwsurrogate
    except ImportError as error:
        raise ImportError(f"{name} needs gwsurrogate (pip install gwsurrogate).") from error
    path = os.path.join(gwsurrogate.catalog.download_path(), f"{name}.h5")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"The data of {name} are not in {path}. Download them with "
            f"python -c \"import gwsurrogate; gwsurrogate.catalog.pull('{name}')\""
        )
    with contextlib.redirect_stdout(io.StringIO()):
        return gwsurrogate.LoadSurrogate(path)


def _load_surrogate(name):
    """Surrogate of gwsurrogate in geometric units"""
    return _load_surrogate_evaluator(name)._sur_dimless


class AlignedSpinSurrogate:
    """
    Modes of an aligned-spin surrogate in geometric units, with the times in total masses

    Parameters
    ==========
    name: str
        NRHybSur3dq8 or NRHybSur2dq15
    """

    def __init__(self, name):
        surrogate = _load_surrogate(name)

        from scipy.interpolate import make_interp_spline

        self.name = name
        times = surrogate.domain
        self.start_time, self.end_time = times[0], times[-1]
        self._t3_reference_time = surrogate.TaylorT3_t_ref
        self._t3_align_time = times[surrogate.phaseAlignIdx]
        # For each mode and each of its parts (amp and phase, or re and im): the fits, and splines through the basis
        self._parts = {}
        for ell, m in surrogate.mode_list:
            functions = surrogate.sur_subs[(ell, m)].func_subs
            self._parts[int(ell), int(m)] = {
                key: (
                    [function.node_functions[i] for i in range(function.n_nodes)],
                    make_interp_spline(times, function.ei_basis.T, k=3, bc_type="natural"),
                )
                for key, function in functions.iteritems()
            }
        self._phase_derivatives = [self._parts[2, 2]["phase"][1].derivative(i) for i in (1, 2)]
        # Times at which the frequency is tabulated, to have a first guess of the time of a given frequency
        self._table_times = -np.geomspace(-self.start_time, 1, 600)
        self._table = self._phase_derivatives[0](self._table_times)
        self._fits_key = None

    def _get_fits(self, x, mode, part):
        """Fitted numbers of one part. They are kept for the last parameters, since each detector uses them again."""
        if self._fits_key != x:
            self._fits_key, self._fits = x, {}
        if (mode, part) not in self._fits:
            self._fits[mode, part] = np.array([function(list(x)) for function in self._parts[mode][part][0]]).ravel()
        return self._fits[mode, part]

    def _get_part(self, x, mode, part, times):
        return self._parts[mode][part][1](times) @ self._get_fits(x, mode, part)

    def _get_t3_phase(self, x, times, derivative=0):
        """0PN TaylorT3 phase of the (2, 2) mode, equation 43 of arXiv:1812.07865, or its derivatives"""
        eta = x[0] / (1 + x[0]) ** 2
        factor = -2 * eta ** (-3 / 8) * 5 ** (-5 / 8)
        tau = self._t3_reference_time - times
        if derivative == 0:
            return factor * (tau ** (5 / 8) - (self._t3_reference_time - self._t3_align_time) ** (5 / 8))
        if derivative == 1:
            return -5 / 8 * factor * tau ** (-3 / 8)
        return -15 / 64 * factor * tau ** (-11 / 8)

    def _get_phase(self, x, times):
        return self._get_part(x, (2, 2), "phase", times) + self._get_t3_phase(x, times)

    def get_time_of_frequency(self, x, frequency):
        """
        Time at which the (2, 2) mode has a frequency, given in cycles per total mass
        """
        fits = self._get_fits(x, (2, 2), "phase")
        omega = 2 * np.pi * frequency
        table = self._table @ fits + self._get_t3_phase(x, self._table_times, 1)
        above = np.nonzero(table > omega)[0]
        if len(above) == 0 or above[0] == 0:
            raise ValueError(f"The frequency {frequency} / M is outside the range of {self.name} for {x}.")
        i = above[0]
        lower, upper = self._table_times[i - 1], self._table_times[i]
        time = np.interp(omega, table[i - 1:i + 1], (lower, upper))
        for _ in range(20):
            slope = self._phase_derivatives[1](time) @ fits + self._get_t3_phase(x, time, 2)
            step = (self._phase_derivatives[0](time) @ fits + self._get_t3_phase(x, time, 1) - omega) / slope
            time = np.clip(time - step, lower, upper)
            if abs(step) < 1e-10 * abs(time):
                break
        return float(time)

    def get_modes(self, x, times, modes, reference_frequency):
        """
        Modes r h_lm / M

        Parameters
        ==========
        x: tuple
            Mass ratio (>= 1) and the spins that the surrogate depends on, the heavier object first
        times: array_like
            Times between start_time and end_time
        modes: list
            Modes (l, m) with m >= 0
        reference_frequency: float
            Frequency of the (2, 2) mode, in cycles per total mass, at which its phase is zero

        Returns
        =======
        array_like: Modes, of shape (number of modes, number of times)
        """
        reference_time = self.get_time_of_frequency(x, reference_frequency)
        phase = self._get_phase(x, times) - self._get_phase(x, reference_time)
        hlm = np.zeros((len(modes), len(times)), dtype=complex)
        for i, mode in enumerate(modes):
            if mode == (2, 2):
                hlm[i] = self._get_part(x, mode, "amp", times)
            else:
                # In the frame that rotates with the orbit. Some modes only have a real or an imaginary part there.
                for part, unit in (("re", 1), ("im", 1j)):
                    if part in self._parts[mode]:
                        hlm[i] += unit * self._get_part(x, mode, part, times)
            hlm[i] *= np.exp(-0.5j * mode[1] * phase)
        return hlm


class ModeSumBackend:
    """
    Strain of an aligned-spin waveform from its method :code:`lm_modes`
    """

    def strain(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes):
        """
        See :code:`heterodyning_td.waveform_backends.PhenomxpyBackend.strain`
        """
        from .utils import spin_weighted_spherical_harmonic

        hlm = self.lm_modes(parameters, times, minimum_frequency, reference_frequency, delta_time, modes)
        strain = np.zeros(len(times), dtype=complex)
        angles = parameters["theta_jn"], np.pi / 2 - parameters["phase"]
        for (ell, m), h in zip(modes, hlm):
            strain += spin_weighted_spherical_harmonic(*angles, ell, m) * h
            if m > 0:
                strain += spin_weighted_spherical_harmonic(*angles, ell, -m) * (-1) ** ell * np.conj(h)
        return strain


class _ParameterLimits:
    """
    Check that a surrogate can be evaluated for a mass ratio and spin magnitudes
    """

    def __init__(self, approximant):
        self.approximant = approximant
        self._warned = False

    def _check_limits(self, q, spin_1, spin_2):
        largest = max(abs(spin_1), abs(spin_2))
        settings = SURROGATES[self.approximant]
        if q > settings["limits"][0] or largest > settings["limits"][1]:
            raise ValueError(
                f"{self.approximant} can not be evaluated for the mass ratio {1 / q:.3f} and the spins {spin_1:.3f}, "
                f"{spin_2:.3f}. The limits are {1 / settings['limits'][0]:.3f} and {settings['limits'][1]}."
            )
        if not self._warned and (q > settings["training"][0] or largest > settings["training"][1]):
            self._warned = True
            logger.warning(
                f"{self.approximant} is evaluated outside its training region, mass ratios above "
                f"{1 / settings['training'][0]:.3f} and spins below {settings['training'][1]}. "
                "This warning is given once."
            )


class SurrogateBackend(ModeSumBackend, _ParameterLimits):
    """
    NRHybSur3dq8 and NRHybSur2dq15

    The time 0 is the peak of the total amplitude of all the modes.
    """

    name = "gwsurrogate"

    def __init__(self, approximant):
        super().__init__(approximant)
        self._surrogate = AlignedSpinSurrogate(approximant)

    def _get_intrinsic_parameters(self, parameters):
        m1, m2 = parameters["mass_1"], parameters["mass_2"]
        chi_1, chi_2 = parameters["chi_1"], parameters["chi_2"]
        if m2 > m1:
            m1, m2, chi_1, chi_2 = m2, m1, chi_2, chi_1
        q = m1 / m2
        self._check_limits(q, chi_1, chi_2)
        if self.approximant == "NRHybSur2dq15":
            if chi_2 != 0:
                raise ValueError("NRHybSur2dq15 needs zero spin for the lighter object.")
            return float(q), float(chi_1)
        return float(q), float(chi_1), float(chi_2)

    def lm_modes(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes, truncate=True):
        """
        See :code:`heterodyning_td.waveform_backends.PhenomxpyBackend.lm_modes`
        """
        x = self._get_intrinsic_parameters(parameters)
        surrogate = self._surrogate
        mass = (parameters["mass_1"] + parameters["mass_2"]) * SOLAR_MASS_IN_SECONDS
        times = np.asarray(times) / mass
        start = surrogate.get_time_of_frequency(x, minimum_frequency * mass) if truncate else surrogate.start_time
        inside = (times > start) & (times <= surrogate.end_time)
        hlm = np.zeros((len(modes), len(times)), dtype=complex)
        if np.any(inside):
            hlm[:, inside] = surrogate.get_modes(x, times[inside], modes, reference_frequency * mass)
        return hlm * mass / (parameters["luminosity_distance"] * MEGAPARSEC_IN_SECONDS)


class PrecessingSurrogateBackend(_ParameterLimits):
    """
    NRSur7dq4 and NRSur7dq4v2

    The time 0 is the peak of the total amplitude of all the modes. The surrogates start 4300 total masses
    before it.
    """

    name = "gwsurrogate"

    def __init__(self, approximant):
        super().__init__(approximant)
        self._surrogate = _load_surrogate(approximant)
        self.start_time, self.end_time = self._surrogate.t_0, self._surrogate.t_f

    def _get_dynamics(self, q, spin_1, spin_2, mass, minimum_frequency, reference_frequency):
        """
        Dynamics at the nodes of the surrogate, and the time at which the waveform starts
        """
        dynamics = self._surrogate.dynamics_sur
        # Orbital frequencies in radians per total mass
        omega_low, omega_ref = np.pi * mass * minimum_frequency, np.pi * mass * reference_frequency
        omega_start = dynamics.get_omega(0, q, np.concatenate(([1, 0, 0, 0, 0], spin_1, spin_2)))
        if not omega_start <= omega_ref <= dynamics.omega_ref_max_model:
            raise ValueError(
                f"{self.approximant} needs a reference_frequency between {omega_start / (np.pi * mass):.2f} and "
                f"{dynamics.omega_ref_max_model / (np.pi * mass):.2f} Hz for the total mass "
                f"{mass / SOLAR_MASS_IN_SECONDS:.2f}, not {reference_frequency}."
            )
        *computed, start_time = dynamics(
            q, spin_1, spin_2, omega_ref=omega_ref, omega_low=omega_low if omega_low > omega_start else None
        )
        return computed, self.start_time if start_time is None else start_time

    def precessing_modes(
        self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes, truncate=True
    ):
        """
        Compute the scaled (2, 2) mode for each mode, and the factors that give the strain

        The first row is A exp(-i m phi), with the orbital phase phi and the amplitude A of the modes (2, 2) and
        (2, -2). The factors contain the modes in the co-orbital frame divided by A, and the rotation to the frame of
        the observer.

        Parameters
        ==========
        truncate: bool, optional
            Whether the modes are zero before the (2, 2) mode reaches the minimum frequency

        See :code:`heterodyning_td.waveform_backends.PhenomxpyBackend.precessing_modes` for the other parameters and
        the output.
        """
        from gwsurrogate.new import precessing_surrogate as functions

        from .utils import spin_weighted_spherical_harmonic

        m1, m2, phase = parameters["mass_1"], parameters["mass_2"], parameters["phase"]
        spin_1, spin_2 = (np.array(parameters[key], dtype=float) for key in ("spin_1", "spin_2"))
        if m2 > m1:
            # The x axis points from the lighter to the heavier object, so it changes its direction
            m1, m2, phase = m2, m1, phase + np.pi
            spin_1, spin_2 = spin_2 * [-1, -1, 1], spin_1 * [-1, -1, 1]
        q, norm_1, norm_2 = float(m1 / m2), np.linalg.norm(spin_1), np.linalg.norm(spin_2)
        self._check_limits(q, norm_1, norm_2)
        mass = (m1 + m2) * SOLAR_MASS_IN_SECONDS

        (quaternion, orbital_phase, spin_1, spin_2), start_time = self._get_dynamics(
            q, spin_1, spin_2, mass, minimum_frequency, reference_frequency
        )
        times = np.asarray(times) / mass
        inside = (times <= self.end_time) & (times > start_time if truncate else times >= self.start_time)
        terms = np.zeros((3, len(modes), len(times)), dtype=complex)
        if not np.any(inside):
            return terms

        # Modes in the frame of the orbit at the nodes of the surrogate, as gwsurrogate computes them
        surrogate = self._surrogate
        nodes, dynamics_nodes = surrogate.t_coorb, surrogate.tds
        spins = []
        for spin, norm in ((spin_1, norm_1), (spin_2, norm_2)):
            spin = functions.splinterp_many(nodes, dynamics_nodes, spin.T).T
            functions.normalize_spin(spin, norm)
            spins.append(spin)
        phase_at_nodes = functions._splinterp_Cwrapper(nodes, dynamics_nodes, orbital_phase)
        largest_ell = max(ell for ell, _ in modes)
        orbit_modes = surrogate.coorb_sur(
            q, *functions.coorb_spins_from_copr_spins(*spins, phase_at_nodes), ellMax=largest_ell
        )
        quaternion = functions.splinterp_many(nodes, dynamics_nodes, quaternion)
        quaternion /= np.sqrt(np.sum(quaternion**2, axis=0))
        rotation = functions._wignerD_matrices(functions.quatInv(quaternion), largest_ell)

        # The modes are ordered as (2, -2), ..., (2, 2), (3, -3), ...
        def index(ell, m):
            return ell * (ell + 1) - 4 + m

        amplitude = np.sqrt((np.abs(orbit_modes[index(2, 2)])**2 + np.abs(orbit_modes[index(2, -2)])**2) / 2)
        harmonics = {
            ell: np.array([
                spin_weighted_spherical_harmonic(parameters["iota"], np.pi / 2 - phase, ell, m)
                for m in range(-ell, ell + 1)
            ])
            for ell in {ell for ell, _ in modes}
        }
        # The factors change much more slowly than the signal, so they are interpolated and not the signal
        at_nodes = [amplitude]
        for ell, m in modes:
            for sign in (1, -1):
                factor = np.dot(harmonics[ell], rotation[ell - 2][:, ell + sign * m])
                at_nodes.append(factor * orbit_modes[index(ell, sign * m)] / amplitude)
        # The interpolation of gwsurrogate needs increasing times
        unique_times, inverse = np.unique(times[inside], return_inverse=True)
        amplitude, *factors = functions.splinterp_many(unique_times, nodes, np.array(at_nodes, dtype=complex))
        amplitude = amplitude.real * mass / (parameters["luminosity_distance"] * MEGAPARSEC_IN_SECONDS)
        orbital_phase = functions._splinterp_Cwrapper(unique_times, dynamics_nodes, orbital_phase)
        for i, (ell, m) in enumerate(modes):
            terms[0, i, inside] = (amplitude * np.exp(-1j * m * orbital_phase))[inverse]
            terms[1, i, inside] = factors[2 * i][inverse]
            if m > 0:
                terms[2, i, inside] = (-1) ** ell * factors[2 * i + 1][inverse]
        return terms
