"""
Waveform generators for the likelihood classes. Both evaluate IMRPhenomT, IMRPhenomTHM, IMRPhenomTP and
IMRPhenomTPHM on arbitrary times.

"phenomxpy" (default)
    https://gitlab.com/imrphenom-dev/phenomxpy, installed with `pip install phenomxpy`.
"lalsimulation"
    The ModelTimes functions of the modified lalsuite, which a standard lalsuite does not have.

The (2, 2) modes of the two agree to about 1e-5. However, lalsimulation finds the time of the reference frequency only
to a relative accuracy of 1e-4, so its phase jumps by up to about 0.01 rad for some parameters. Use the same backend
for the data (injection), the fiducial waveform and the templates of one analysis.

For precessing spins use phenomxpy. The precession angles of lalsimulation change by finite amounts when the parameters
change by rounding errors, in the standard functions too. This changes ln L by up to about 10 at an SNR of 30.
"""
import os
import sys

import numpy as np
from bilby.core.utils import logger

from .surrogates import SURROGATE_MODES, SurrogateBackend

MODIFIED_LALSUITE_URL = "https://github.com/neha2023sharma/lalsuite"
SUPPORTED_MODES = [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)]


def load_phenomxpy():
    """
    Import phenomxpy so that it uses one thread, unless the environment variable NUMBA_USE_PARALLEL is set.

    With more threads a call on a few hundred bin edges is slower, by up to a factor of 10 or more, and the processes
    of a sampler can fail if they are forked after threads were used.
    """
    if "phenomxpy" in sys.modules:
        import phenomxpy

        if "NUMBA_USE_PARALLEL" not in os.environ and phenomxpy.config.NUMBA_USE_PARALLEL:
            logger.warning(
                "phenomxpy was imported before the first likelihood was made, so it uses several threads, "
                "which is slower here. Import it later, or set the environment variable NUMBA_USE_PARALLEL=0 "
                "before importing it."
            )
            os.environ["NUMBA_USE_PARALLEL"] = "0"
        return phenomxpy

    os.environ.setdefault("NUMBA_USE_PARALLEL", "0")
    if os.environ["NUMBA_USE_PARALLEL"].strip().lower() in ("1", "true", "yes", "on"):
        import phenomxpy

        return phenomxpy

    # numba loads compiled functions from its cache even if they were compiled for several threads. A separate folder
    # makes sure that they were not.
    import numba

    cache_directory = numba.config.CACHE_DIR
    numba.config.CACHE_DIR = os.path.join(
        cache_directory or os.path.join(os.path.expanduser("~"), ".cache"), "phenomxpy_one_thread"
    )
    try:
        import phenomxpy
    finally:
        numba.config.CACHE_DIR = cache_directory
    return phenomxpy


def _load_lalsimulation():
    import lal
    import lalsimulation

    return lal, lalsimulation


def _check_modes(modes):
    unsupported = [(ell, m) for ell, m in modes if (ell, abs(m)) not in SUPPORTED_MODES]
    if unsupported:
        raise ValueError(
            f"Modes {unsupported} are not in IMRPhenomTHM. Supported modes: {SUPPORTED_MODES}."
        )


class PhenomxpyBackend:
    """
    IMRPhenomT, IMRPhenomTHM, IMRPhenomTP and IMRPhenomTPHM from phenomxpy. It requires
    reference_frequency >= minimum_frequency.
    """

    name = "phenomxpy"
    # Solver of the spin equations. It is about 5 times faster than the default of phenomxpy, and changes the
    # strain by about 1e-6.
    precession_arguments = dict(ode_solver="LSODA", rtol_prec=1e-9, atol_prec=1e-9)

    def __init__(self):
        try:
            load_phenomxpy()
        except ImportError as error:
            raise ImportError(
                "waveform_backend='phenomxpy' needs phenomxpy (pip install phenomxpy). "
                "To use the modified lalsuite instead, set waveform_backend='lalsimulation'."
            ) from error
        self._model_key = None
        self._model = None

    def __getstate__(self):
        # The last model is rebuilt when needed, for example in the processes of a sampler
        return {"_model_key": None, "_model": None}

    def _get_model(self, parameters, minimum_frequency, reference_frequency, modes=None, **kwargs):
        """
        Model for the given parameters. The last one is kept, since each detector evaluates
        the same model at other times.
        """
        m1, m2 = parameters["mass_1"], parameters["mass_2"]
        chi_1, chi_2 = parameters["chi_1"], parameters["chi_2"]
        if m2 > m1:
            # For phenomxpy s1 is the spin of the heavier object. lalsimulation exchanges the objects itself.
            chi_1, chi_2 = chi_2, chi_1
        kwargs.update(
            eta=min(m1 * m2 / (m1 + m2) ** 2, 0.25),
            total_mass=m1 + m2,
            s1=[0, 0, chi_1],
            s2=[0, 0, chi_2],
            distance=parameters["luminosity_distance"],
            f_min=minimum_frequency,
            f_ref=reference_frequency,
        )
        key = (None if modes is None else tuple(modes), kwargs)
        if self._model_key != key:
            phenomxpy = load_phenomxpy()
            if modes is None:
                self._model = phenomxpy.IMRPhenomT(**kwargs)
            else:
                self._model = phenomxpy.IMRPhenomTHM(mode_array=list(modes), **kwargs)
            self._model_key = key
        return self._model

    def _truncate(self, h, model, times):
        """
        Set h to zero before the 22 mode reaches minimum_frequency and after the end of the ringdown,
        as the Truncated functions of lalsimulation do.
        """
        MasstoSecond = load_phenomxpy().utils.MasstoSecond
        start = MasstoSecond(model.pWF.tmin, model.pWF.total_mass)
        end = MasstoSecond(model.pWF.tEnd, model.pWF.total_mass)
        h[..., (times <= start) | (times > end)] = 0
        return h

    @staticmethod
    def _evaluate(compute, times):
        """
        compute(times) for times in any order. phenomxpy needs increasing times for the higher modes,
        and does not check it.
        """
        if np.all(times[1:] >= times[:-1]):
            return compute(times)
        order = np.argsort(times)
        h_sorted = compute(times[order])
        h = np.empty_like(h_sorted)
        h[..., order] = h_sorted
        return h

    def strain(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes=None):
        """
        Computes h_plus - i h_cross. It is zero before the 22 mode reaches minimum_frequency and after
        the end of the ringdown.

        Parameters
        ==========
        parameters : dict
            A dictionary containing the parameters of binary system.
        times : 1D array
            Times in seconds, with the peak of the 22 mode at 0.
        minimum_frequency : float
            Frequency of the 22 mode at which the waveform starts.
        reference_frequency : float
            Reference frequency.
        delta_time : float
            Time step from which lalsimulation computes the end of the waveform. Not used by phenomxpy.
        modes : list of tuples, optional (default=None)
            Modes (l, m) of IMRPhenomTHM. The modes (l, -m) are always included. If None, IMRPhenomT is used.

        Returns
        ==========
        h : 1D array
            Complex strain
        """
        if modes is not None:
            _check_modes(modes)
            modes = [(ell, sign * m) for ell, m in modes for sign in (1, -1)]
        model = self._get_model(
            parameters,
            minimum_frequency,
            reference_frequency,
            modes,
            inclination=parameters["theta_jn"],
            phi_ref=parameters["phase"],
        )

        def compute(times):
            h_plus, h_cross, _ = model.compute_polarizations(times)
            return h_plus - 1j * h_cross

        return self._truncate(self._evaluate(compute, times), model, times)

    def mode_22(self, parameters, times, minimum_frequency, reference_frequency, delta_time, truncate=True):
        """
        Computes the 22 mode of IMRPhenomT (h22). The arguments are those of `strain`, and

        truncate : bool, optional (default=True)
            If True, h22 is zero before it reaches minimum_frequency and after the end of the ringdown.
            The fiducial waveform is not truncated, since the ratio to it is needed at all times.
        """
        model = self._get_model(parameters, minimum_frequency, reference_frequency)
        h22, _ = model.compute_hlm(times)
        return self._truncate(h22, model, times) if truncate else h22

    def lm_modes(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes, truncate=True):
        """
        Computes separate modes of IMRPhenomTHM (h_lm). The arguments are those of `mode_22`, and

        modes : list of tuples
            Modes (l, m). The modes (l, -m) are not added.

        Returns
        ==========
        hlm : 2D array
            Modes in the given order, of shape (number of modes, number of times). For equal masses
            and spins the modes with odd m are zero.
        """
        _check_modes(modes)
        # The 22 mode is computed in any case. phenomxpy leaves out the modes that are zero, and raises
        # an error if none is left.
        model = self._get_model(parameters, minimum_frequency, reference_frequency, [(2, 2), *modes])

        def compute(times):
            computed, _ = model.compute_hlms(times)
            hlm = np.zeros((len(modes), len(times)), dtype=complex)
            for i, (ell, m) in enumerate(modes):
                if f"{ell}{m}" in computed:
                    hlm[i] = computed[f"{ell}{m}"]
            return hlm

        hlm = self._evaluate(compute, times)
        return self._truncate(hlm, model, times) if truncate else hlm

    def precessing_modes(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes):
        """
        Computes the co-precessing modes (h_lm) of IMRPhenomTPHM, and the factors that rotate them to
        the frame of the observer.

        Parameters
        ==========
        parameters : dict
            As for `strain`, with the inclination "iota" and the spin vectors "spin_1" and "spin_2"
            instead of theta_jn, chi_1 and chi_2.
        modes : list of tuples
            Co-precessing modes (l, m) with positive m.

        The other arguments are those of `strain`.

        Returns
        ==========
        hlm, Z_lm, Z_lminusm : 2D arrays
            Of shape (number of modes, number of times), such that
            h_plus - i h_cross = sum_lm Z_lm h_lm + Z_l-m (-1)^l conj(h_lm).
            They are zero where the waveform is truncated.
        """
        _check_modes(modes)
        phenomxpy = load_phenomxpy()
        from phenomxpy.precession.quaternion import compute_ylms

        m1, m2 = parameters["mass_1"], parameters["mass_2"]
        spin_1, spin_2 = parameters["spin_1"], parameters["spin_2"]
        if m2 > m1:
            # As lalsimulation does
            spin_1, spin_2 = spin_2, spin_1
        # The 22 mode is needed in any case, see lm_modes
        included = [(2, 2)] + [mode for mode in modes if mode != (2, 2)]
        model = phenomxpy.IMRPhenomTPHM(
            mode_array=[[ell, sign * m] for ell, m in included for sign in (1, -1)],
            eta=min(m1 * m2 / (m1 + m2) ** 2, 0.25),
            total_mass=m1 + m2,
            s1=[float(component) for component in spin_1],
            s2=[float(component) for component in spin_2],
            distance=parameters["luminosity_distance"],
            f_min=minimum_frequency,
            f_ref=reference_frequency,
            inclination=float(parameters["iota"]),
            phi_ref=parameters["phase"],
            **self.precession_arguments,
        )
        MasstoSecond = phenomxpy.utils.MasstoSecond
        start = MasstoSecond(model.pWF.tmin, model.pWF.total_mass)
        end = MasstoSecond(model.pWF.tEnd, model.pWF.total_mass)
        inside = (times > start) & (times <= end)
        terms = np.zeros((3, len(modes), len(times)), dtype=complex)
        if not np.any(inside):
            return terms
        # The solver of the spin equations needs increasing times
        unique_times, inverse = np.unique(times[inside], return_inverse=True)
        computed, _ = model.phenTHM.compute_hlms(unique_times)
        harmonics, _ = compute_ylms(
            model.compute_quaternions(unique_times),
            [[ell, sign * m] for sign in (1, -1) for ell, m in modes],
            True, "custom_modes", np, 5,
        )
        for i, (ell, m) in enumerate(modes):
            if f"{ell}{m}" in computed:
                terms[0, i, inside] = computed[f"{ell}{m}"][inverse]
            terms[1, i, inside] = harmonics[i][inverse]
            terms[2, i, inside] = harmonics[i + len(modes)][inverse]
        return terms


class LALSimulationBackend:
    """
    IMRPhenomT, IMRPhenomTHM, IMRPhenomTP and IMRPhenomTPHM from the modified lalsuite.
    """

    name = "lalsimulation"
    functions = (
        "SimIMRPhenomTModelTimesTruncated",
        "SimIMRPhenomTHMModelTimesTruncated",
        "SimIMRPhenomTModesModelTimesTruncated",
        "SimIMRPhenomTModesModelTimes",
        "SimIMRPhenomTHMModesModelTimesTruncated",
        "SimIMRPhenomTHMModesModelTimes",
        "SimIMRPhenomTPHMCoprecModesHarmonicsModelTimesTruncated",
    )

    def __init__(self):
        ls = _load_lalsimulation()[1]
        missing = [name for name in self.functions if not hasattr(ls, name)]
        if missing:
            raise ImportError(
                f"{ls.__file__} does not have {', '.join(missing)}. waveform_backend='lalsimulation' "
                f"needs the modified lalsuite, {MODIFIED_LALSUITE_URL}."
            )
        self._lalparams = {}

    def __getstate__(self):
        # LAL dictionaries cannot be pickled. They are created again when needed.
        return {"_lalparams": {}}

    def _get_lalparams(self, modes):
        """
        LAL dictionary that activates the given modes (l, m).
        """
        key = tuple(tuple(mode) for mode in modes)
        if key not in self._lalparams:
            lal, ls = _load_lalsimulation()
            lalparams = lal.CreateDict()
            mode_array = ls.SimInspiralCreateModeArray()
            for ell, m in modes:
                ls.SimInspiralModeArrayActivateMode(mode_array, ell, m)
            ls.SimInspiralWaveformParamsInsertModeArray(lalparams, mode_array)
            self._lalparams[key] = lalparams
        return self._lalparams[key]

    def _get_masses_and_times(self, parameters, times):
        """
        Component masses in kg and the times in units of the total mass.
        """
        lal = _load_lalsimulation()[0]
        m1, m2 = parameters["mass_1"], parameters["mass_2"]
        times_lal_sequence = lal.CreateREAL8Sequence(len(times))
        times_lal_sequence.data = times / ((m1 + m2) * lal.MTSUN_SI)
        return m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, times_lal_sequence

    def strain(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes=None):
        """
        See PhenomxpyBackend.strain.
        """
        lal, ls = _load_lalsimulation()
        m1_SI, m2_SI, times_lal_sequence = self._get_masses_and_times(parameters, times)
        if modes is None:
            generate, lalparams = ls.SimIMRPhenomTModelTimesTruncated, None
        else:
            generate = ls.SimIMRPhenomTHMModelTimesTruncated
            lalparams = self._get_lalparams([(ell, sign * m) for ell, m in modes for sign in (1, -1)])
        h = generate(
            m1_SI,
            m2_SI,
            parameters["chi_1"],
            parameters["chi_2"],
            parameters["luminosity_distance"] * 1e6 * lal.PC_SI,
            parameters["theta_jn"],
            delta_time,
            minimum_frequency,
            reference_frequency,
            parameters["phase"],
            times_lal_sequence,
            lalparams,
        )
        return h[0].data.data - 1j * h[1].data.data

    def mode_22(self, parameters, times, minimum_frequency, reference_frequency, delta_time, truncate=True):
        """
        See PhenomxpyBackend.mode_22.
        """
        lal, ls = _load_lalsimulation()
        m1_SI, m2_SI, times_lal_sequence = self._get_masses_and_times(parameters, times)
        generate = (
            ls.SimIMRPhenomTModesModelTimesTruncated
            if truncate
            else ls.SimIMRPhenomTModesModelTimes
        )
        h = generate(
            m1_SI,
            m2_SI,
            parameters["chi_1"],
            parameters["chi_2"],
            parameters["luminosity_distance"] * 1e6 * lal.PC_SI,
            delta_time,
            minimum_frequency,
            reference_frequency,
            parameters["phase"],
            times_lal_sequence,
            None,
        )
        return h.mode.data.data.copy()

    def lm_modes(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes, truncate=True):
        """
        See PhenomxpyBackend.lm_modes.
        """
        _check_modes(modes)
        lal, ls = _load_lalsimulation()
        m1_SI, m2_SI, times_lal_sequence = self._get_masses_and_times(parameters, times)
        generate = (
            ls.SimIMRPhenomTHMModesModelTimesTruncated
            if truncate
            else ls.SimIMRPhenomTHMModesModelTimes
        )
        h = generate(
            m1_SI,
            m2_SI,
            parameters["chi_1"],
            parameters["chi_2"],
            parameters["luminosity_distance"] * 1e6 * lal.PC_SI,
            delta_time,
            minimum_frequency,
            reference_frequency,
            parameters["phase"],
            times_lal_sequence,
            self._get_lalparams(modes),
        )
        computed = self._get_modes_from_linked_list(h)
        return np.array([computed[ell, m] for ell, m in modes])

    @staticmethod
    def _get_modes_from_linked_list(h):
        """
        Dictionary of the modes (l, m) in a LAL linked list, which has one mode per element.
        """
        modes = {}
        while h is not None:
            modes[h.l, h.m] = h.mode.data.data.copy()
            h = h.next
        return modes

    def precessing_modes(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes):
        """
        See PhenomxpyBackend.precessing_modes. The precession angles are computed with the time step delta_time.
        """
        _check_modes(modes)
        lal, ls = _load_lalsimulation()
        m1_SI, m2_SI, times_lal_sequence = self._get_masses_and_times(parameters, times)
        computed = ls.SimIMRPhenomTPHMCoprecModesHarmonicsModelTimesTruncated(
            m1_SI,
            m2_SI,
            *(float(component) for component in parameters["spin_1"]),
            *(float(component) for component in parameters["spin_2"]),
            parameters["luminosity_distance"] * 1e6 * lal.PC_SI,
            float(parameters["iota"]),
            delta_time,
            minimum_frequency,
            reference_frequency,
            parameters["phase"],
            times_lal_sequence,
            self._get_lalparams([(ell, sign * m) for ell, m in modes for sign in (1, -1)]),
        )
        hlm, factors = (self._get_modes_from_linked_list(h) for h in computed)
        return np.array([
            [hlm[ell, m] for ell, m in modes],
            [factors[ell, m] for ell, m in modes],
            [factors[ell, -m] for ell, m in modes],
        ])


def get_waveform_backend(name=None, approximant="IMRPhenomTHM"):
    """
    Waveform backend of an approximant

    Parameters
    ==========
    name: str, optional
        "phenomxpy" or "lalsimulation" for the IMRPhenomT family, "gwsurrogate" for the surrogates. By default
        the approximant determines it, with phenomxpy for the IMRPhenomT family.
    approximant: str, optional
        The waveform approximant
    """
    if approximant in SURROGATE_MODES:
        backends = {SurrogateBackend.name: lambda: SurrogateBackend(approximant)}
    else:
        backends = {backend.name: backend for backend in (PhenomxpyBackend, LALSimulationBackend)}
    if name is None:
        name = next(iter(backends))
    if name not in backends:
        raise ValueError(f"Unknown waveform_backend {name!r} for {approximant}. Choose one of {list(backends)}.")
    return backends[name]()
