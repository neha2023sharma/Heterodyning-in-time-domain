#!/usr/bin/env python
# coding: utf-8
"""
Waveform generators for the likelihood classes. Both evaluate IMRPhenomT and IMRPhenomTHM on arbitrary times.

"phenomxpy" (default)
    https://gitlab.com/imrphenom-dev/phenomxpy, installed with `pip install phenomxpy`.
"lalsimulation"
    The SimIMRPhenomT_neha functions of the modified lalsuite, which a standard lalsuite does not have.

The two define the reference phase differently, by an amount that depends on the masses and spins. Use the same
backend for the data (injection), the fiducial waveform and the templates of one analysis.
"""
import os
import sys
import warnings
import numpy as np
from bilby.gw.conversion import chirp_mass_and_mass_ratio_to_component_masses

MODIFIED_LALSUITE_URL = "https://github.com/neha2023sharma/lalsuite"
SUPPORTED_MODES = [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)]


def _load_phenomxpy():
    """
    Import phenomxpy so that it uses one thread, unless the environment variable NUMBA_USE_PARALLEL is set.

    With more threads a call on a few hundred bin edges is slower, by up to a factor of 10 or more, and the processes
    of a sampler can fail if they are forked after threads were used.
    """
    if "phenomxpy" in sys.modules:
        import phenomxpy

        if "NUMBA_USE_PARALLEL" not in os.environ and phenomxpy.config.NUMBA_USE_PARALLEL:
            warnings.warn(
                "phenomxpy was imported before the first likelihood was made, so it uses several threads, which is slower "
                "here. Import it later, or set the environment variable NUMBA_USE_PARALLEL=0 before importing it."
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
    unsupported = [(l, m) for l, m in modes if (l, abs(m)) not in SUPPORTED_MODES]
    if unsupported:
        raise ValueError(
            f"Modes {unsupported} are not in IMRPhenomTHM. Supported modes: {SUPPORTED_MODES}."
        )


class PhenomxpyBackend:
    """
    IMRPhenomT and IMRPhenomTHM from phenomxpy. It requires fref >= fmin.
    """

    name = "phenomxpy"

    def __init__(self):
        try:
            _load_phenomxpy()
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

    def _get_model(self, parameters, fmin, fref, modes=None, **kwargs):
        """
        Model for the given parameters. The last one is kept, since each detector evaluates the same model at other times.
        """
        m1, m2 = chirp_mass_and_mass_ratio_to_component_masses(
            parameters["chirp_mass"], parameters["mass_ratio"]
        )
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
            f_min=fmin,
            f_ref=fref,
        )
        key = (None if modes is None else tuple(modes), kwargs)
        if self._model_key != key:
            phenomxpy = _load_phenomxpy()
            if modes is None:
                self._model = phenomxpy.IMRPhenomT(**kwargs)
            else:
                self._model = phenomxpy.IMRPhenomTHM(mode_array=list(modes), **kwargs)
            self._model_key = key
        return self._model

    def _truncate(self, h, model, times):
        """
        Set h to zero before the 22 mode reaches fmin and after the end of the ringdown, as the _truncate functions of lalsimulation do.
        """
        MasstoSecond = _load_phenomxpy().utils.MasstoSecond
        start = MasstoSecond(model.pWF.tmin, model.pWF.total_mass)
        end = MasstoSecond(model.pWF.tEnd, model.pWF.total_mass)
        h[..., (times <= start) | (times > end)] = 0
        return h

    @staticmethod
    def _evaluate(compute, times):
        """
        compute(times) for times in any order. phenomxpy needs increasing times for the higher modes, and does not check it.
        """
        if np.all(times[1:] >= times[:-1]):
            return compute(times)
        order = np.argsort(times)
        h_sorted = compute(times[order])
        h = np.empty_like(h_sorted)
        h[..., order] = h_sorted
        return h

    def strain(self, parameters, times, fmin, fref, dT, modes=None):
        """
        Computes h_plus - i h_cross. It is zero before the 22 mode reaches fmin and after the end of the ringdown.

        Parameters
        ----------
        parameters : dict
            A dictionary containing the parameters of binary system.
        times : 1D array
            Times in seconds, with the peak of the 22 mode at 0.
        fmin : float
            Frequency of the 22 mode at which the waveform starts.
        fref : float
            Reference frequency.
        dT : float
            Time step from which lalsimulation computes the end of the waveform. Not used by phenomxpy.
        modes : list of tuples, optional (default=None)
            Modes (l, m) of IMRPhenomTHM. The modes (l, -m) are always included. If None, IMRPhenomT is used.

        Returns
        -------
        h : 1D array
            Complex strain
        """
        if modes is not None:
            _check_modes(modes)
            modes = [(l, sign * m) for l, m in modes for sign in (1, -1)]
        model = self._get_model(
            parameters,
            fmin,
            fref,
            modes,
            inclination=parameters["theta_jn"],
            phi_ref=parameters["phase"],
        )

        def compute(times):
            h_plus, h_cross, _ = model.compute_polarizations(times)
            return h_plus - 1j * h_cross

        return self._truncate(self._evaluate(compute, times), model, times)

    def mode_22(self, parameters, times, fmin, fref, dT, truncate=True):
        """
        Computes the 22 mode of IMRPhenomT (h22). The arguments are those of `strain`, and

        truncate : bool, optional (default=True)
            If True, h22 is zero before it reaches fmin and after the end of the ringdown. The fiducial waveform
            is not truncated, since the ratio to it is needed at all times.
        """
        model = self._get_model(parameters, fmin, fref)
        h22, _ = model.compute_hlm(times)
        return self._truncate(h22, model, times) if truncate else h22

    def lm_modes(self, parameters, times, fmin, fref, dT, modes, truncate=True):
        """
        Computes separate modes of IMRPhenomTHM (h_lm). The arguments are those of `mode_22`, and

        modes : list of tuples
            Modes (l, m). The modes (l, -m) are not added.

        Returns
        -------
        hlm : 2D array
            Modes in the given order, of shape (number of modes, number of times). For equal masses and spins the modes
            with odd m are zero.
        """
        _check_modes(modes)
        # The 22 mode is computed in any case. phenomxpy leaves out the modes that are zero, and raises an error if none is left.
        model = self._get_model(parameters, fmin, fref, [(2, 2), *modes])

        def compute(times):
            computed, _ = model.compute_hlms(times)
            hlm = np.zeros((len(modes), len(times)), dtype=complex)
            for i, (l, m) in enumerate(modes):
                if f"{l}{m}" in computed:
                    hlm[i] = computed[f"{l}{m}"]
            return hlm

        hlm = self._evaluate(compute, times)
        return self._truncate(hlm, model, times) if truncate else hlm


class LALSimulationBackend:
    """
    IMRPhenomT and IMRPhenomTHM from the modified lalsuite.
    """

    name = "lalsimulation"
    functions = (
        "SimIMRPhenomT_neha_truncate",
        "SimIMRPhenomTHM_neha_truncate",
        "SimIMRPhenomT_neha_just_modes_truncate",
        "SimIMRPhenomT_neha_just_modes",
        "SimIMRPhenomTHM_Modes_neha_truncate",
        "SimIMRPhenomTHM_Modes_neha",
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
            for l, m in modes:
                ls.SimInspiralModeArrayActivateMode(mode_array, l, m)
            ls.SimInspiralWaveformParamsInsertModeArray(lalparams, mode_array)
            self._lalparams[key] = lalparams
        return self._lalparams[key]

    def _get_masses_and_times(self, parameters, times):
        """
        Component masses in kg and the times in units of the total mass.
        """
        lal = _load_lalsimulation()[0]
        m1, m2 = chirp_mass_and_mass_ratio_to_component_masses(
            parameters["chirp_mass"], parameters["mass_ratio"]
        )
        times_lal_sequence = lal.CreateREAL8Sequence(len(times))
        times_lal_sequence.data = times / ((m1 + m2) * lal.MTSUN_SI)
        return m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, times_lal_sequence

    def strain(self, parameters, times, fmin, fref, dT, modes=None):
        """
        See PhenomxpyBackend.strain.
        """
        lal, ls = _load_lalsimulation()
        m1_SI, m2_SI, times_lal_sequence = self._get_masses_and_times(parameters, times)
        if modes is None:
            generate, lalparams = ls.SimIMRPhenomT_neha_truncate, None
        else:
            generate = ls.SimIMRPhenomTHM_neha_truncate
            lalparams = self._get_lalparams([(l, sign * m) for l, m in modes for sign in (1, -1)])
        h = generate(
            m1_SI,
            m2_SI,
            parameters["chi_1"],
            parameters["chi_2"],
            parameters["luminosity_distance"] * 1e6 * lal.PC_SI,
            parameters["theta_jn"],
            dT,
            fmin,
            fref,
            parameters["phase"],
            times_lal_sequence,
            lalparams,
        )
        return h[0].data.data - 1j * h[1].data.data

    def mode_22(self, parameters, times, fmin, fref, dT, truncate=True):
        """
        See PhenomxpyBackend.mode_22.
        """
        lal, ls = _load_lalsimulation()
        m1_SI, m2_SI, times_lal_sequence = self._get_masses_and_times(parameters, times)
        generate = (
            ls.SimIMRPhenomT_neha_just_modes_truncate
            if truncate
            else ls.SimIMRPhenomT_neha_just_modes
        )
        h = generate(
            m1_SI,
            m2_SI,
            parameters["chi_1"],
            parameters["chi_2"],
            parameters["luminosity_distance"] * 1e6 * lal.PC_SI,
            dT,
            fmin,
            fref,
            parameters["phase"],
            times_lal_sequence,
            None,
        )
        return h.mode.data.data

    def lm_modes(self, parameters, times, fmin, fref, dT, modes, truncate=True):
        """
        See PhenomxpyBackend.lm_modes.
        """
        _check_modes(modes)
        lal, ls = _load_lalsimulation()
        m1_SI, m2_SI, times_lal_sequence = self._get_masses_and_times(parameters, times)
        generate = (
            ls.SimIMRPhenomTHM_Modes_neha_truncate
            if truncate
            else ls.SimIMRPhenomTHM_Modes_neha
        )
        h = generate(
            m1_SI,
            m2_SI,
            parameters["chi_1"],
            parameters["chi_2"],
            parameters["luminosity_distance"] * 1e6 * lal.PC_SI,
            dT,
            fmin,
            fref,
            parameters["phase"],
            times_lal_sequence,
            self._get_lalparams(modes),
        )
        # A linked list with one mode per element
        computed = {}
        while h is not None:
            computed[h.l, h.m] = h.mode.data.data.copy()
            h = h.next
        return np.array([computed[l, m] for l, m in modes])


def get_waveform_backend(name):
    """
    Waveform backend for the given name, "phenomxpy" or "lalsimulation".
    """
    backends = {
        backend.name: backend for backend in (PhenomxpyBackend, LALSimulationBackend)
    }
    if name not in backends:
        raise ValueError(
            f"Unknown waveform_backend {name!r}. Choose one of {list(backends)}."
        )
    return backends[name]()
