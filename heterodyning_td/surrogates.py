"""
Aligned-spin NR surrogates, NRHybSur3dq8 (https://arxiv.org/abs/1812.07865) and NRHybSur2dq15
(https://arxiv.org/abs/2203.10109).

The fits and bases are those of gwsurrogate (pip install gwsurrogate). They are evaluated here and not with
gwsurrogate itself, for two reasons:

- gwsurrogate sets the phase to zero at the requested time that is closest to the reference frequency, so the phase
  depends on the requested times and jumps when the parameters change. Relative binning needs the same waveform at the
  bin edges and at the times of the data. Here the time of the reference frequency is solved for.
- gwsurrogate evaluates the whole waveform, which starts 5e8 total masses before the peak, for any requested times.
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
}
SURROGATE_MODES = {
    "NRHybSur3dq8": [
        (2, 2), (2, 1), (2, 0), (3, 3), (3, 2), (3, 1), (3, 0), (4, 4), (4, 3), (4, 2), (5, 5)
    ],
    "NRHybSur2dq15": [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)],
}
SOLAR_MASS_IN_SECONDS = gravitational_constant * solar_mass / speed_of_light ** 3
MEGAPARSEC_IN_SECONDS = 1e6 * parsec / speed_of_light


class AlignedSpinSurrogate:
    """
    Modes of an aligned-spin surrogate in geometric units, with the times in total masses

    Parameters
    ==========
    name: str
        NRHybSur3dq8 or NRHybSur2dq15
    """

    def __init__(self, name):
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
            surrogate = gwsurrogate.LoadSurrogate(path)._sur_dimless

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


class SurrogateBackend:
    """
    NRHybSur3dq8 and NRHybSur2dq15 with the interface of :code:`heterodyning_td.waveform_backends.PhenomxpyBackend`

    The time 0 is the peak of the surrogate, which is that of the amplitude of all the modes together. The waveform is
    zero before the (2, 2) mode reaches the minimum frequency and after the end of the surrogate.
    """

    name = "gwsurrogate"

    def __init__(self, approximant):
        self.approximant = approximant
        self._surrogate = AlignedSpinSurrogate(approximant)
        self._warned = False

    def _get_intrinsic_parameters(self, parameters):
        m1, m2 = parameters["mass_1"], parameters["mass_2"]
        chi_1, chi_2 = parameters["chi_1"], parameters["chi_2"]
        if m2 > m1:
            m1, m2, chi_1, chi_2 = m2, m1, chi_2, chi_1
        q = m1 / m2
        largest = max(abs(chi_1), abs(chi_2))
        settings = SURROGATES[self.approximant]
        if q > settings["limits"][0] or largest > settings["limits"][1]:
            raise ValueError(
                f"{self.approximant} can not be evaluated for the mass ratio {1 / q:.3f} and the spins {chi_1:.3f}, "
                f"{chi_2:.3f}. The limits are {1 / settings['limits'][0]:.3f} and {settings['limits'][1]}."
            )
        if not self._warned and (q > settings["training"][0] or largest > settings["training"][1]):
            self._warned = True
            logger.warning(
                f"{self.approximant} is evaluated outside its training region, mass ratios above "
                f"{1 / settings['training'][0]:.3f} and spins below {settings['training'][1]}. "
                "This warning is given once."
            )
        if self.approximant == "NRHybSur2dq15":
            if chi_2 != 0:
                raise ValueError("NRHybSur2dq15 needs zero spin for the lighter object.")
            return float(q), float(chi_1)
        return float(q), float(chi_1), float(chi_2)

    def lm_modes(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes, truncate=True):
        """
        Computes separate modes (h_lm), see :code:`heterodyning_td.waveform_backends.PhenomxpyBackend.lm_modes`.

        With truncate=False only the times after the end of the surrogate are zero.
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

    def strain(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes):
        """
        Computes h_plus - i h_cross, see :code:`heterodyning_td.waveform_backends.PhenomxpyBackend.strain`.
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
