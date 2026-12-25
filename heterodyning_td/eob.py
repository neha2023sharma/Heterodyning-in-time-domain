"""
Effective-one-body waveforms: TEOBResumS and SEOBNRv5HM (https://arxiv.org/abs/2303.18039) for aligned spins, and
SEOBNRv5PHM (https://arxiv.org/abs/2303.18046) for precessing spins

They need the packages teobresums and pyseobnr, which solve the equations of motion and return the waveform at their
own times. The modes are h_lm = c_lm exp(-i m phi), with the orbital phase phi. The slowly varying c_lm and phi are
interpolated to the requested times. The signs and phases follow IMRPhenomTHM.
"""
import numpy as np

from .surrogates import MEGAPARSEC_IN_SECONDS, SOLAR_MASS_IN_SECONDS, ModeSumBackend

EOB_MODES = {
    "TEOBResumS": [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)],
    "SEOBNRv5HM": [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3)],
}
# Neutron stars, with the tidal parameters lambda_1 and lambda_2
TIDAL_EOB_MODES = {"TEOBResumSTidal": EOB_MODES["TEOBResumS"]}
PRECESSING_EOB_MODES = {"SEOBNRv5PHM": EOB_MODES["SEOBNRv5HM"]}
# Time step of pyseobnr in total masses
PYSEOBNR_TIME_STEP = 0.5


class _Table:
    """
    Orbital phase and slowly varying functions at the times of a package

    Parameters
    ==========
    times: array_like
        Times in total masses, with the peak of the (2, 2) mode at 0
    phase: array_like
        Orbital phase
    uniform: bool
        Whether the times have a constant step
    """

    def __init__(self, times, phase, uniform):
        self.times, self.phase, self.uniform = times, phase, uniform

    def get_phase_at_frequency(self, frequency):
        """
        Orbital phase when the (2, 2) mode has a frequency, given in cycles per total mass
        """
        from scipy.interpolate import make_interp_spline

        times, phase = self.times[self.times <= 0], self.phase[self.times <= 0]
        above = np.nonzero(np.diff(phase) / np.diff(times) > np.pi * frequency)[0]
        if len(above) == 0:
            raise ValueError(f"The frequency {frequency} / M is not reached before the peak.")
        near = slice(max(above[0] - 10, 0), above[0] + 10)
        spline = make_interp_spline(times[near], phase[near], k=3)
        lower, upper = times[max(above[0] - 2, 0)], times[min(above[0] + 2, len(times) - 1)]
        for _ in range(50):
            middle = 0.5 * (lower + upper)
            lower, upper = (middle, upper) if spline(middle, 1) < np.pi * frequency else (lower, middle)
        return float(spline(middle))

    def interpolate(self, functions, times):
        """
        Interpolate functions, given at the times of the table along the last axis
        """
        if not self.uniform:
            from scipy.interpolate import make_interp_spline

            return make_interp_spline(self.times, functions, k=3, axis=-1)(times)
        # Polynomials through the 6 closest times
        position = (np.asarray(times) - self.times[0]) / (self.times[1] - self.times[0])
        first = np.clip(np.floor(position).astype(int) - 2, 0, len(self.times) - 6)
        x = position - first
        result = 0
        for i in range(6):
            weight = 1.0
            for j in range(6):
                if j != i:
                    weight = weight * (x - j) / (i - j)
            result = result + weight * functions[..., first + i]
        return result


def _get_orbital_phase(h22):
    """
    Orbital phase of a (2, 2) mode with the sign of the packages, close to 0 at the first time
    """
    return -0.5 * np.unwrap(np.angle(-h22))


def _check_frequencies(approximant, minimum_frequency, reference_frequency):
    if reference_frequency < minimum_frequency:
        raise ValueError(f"{approximant} needs reference_frequency >= minimum_frequency.")


class _AlignedSpinEOBBackend(ModeSumBackend):
    """
    Base class of the aligned-spin models

    The waveform is zero before the (2, 2) mode reaches the minimum frequency, where the package starts, and after
    its end. The time 0 is the peak of the (2, 2) mode.
    """

    def __init__(self, approximant):
        self.approximant = approximant
        self._load()

    def lm_modes(self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes, truncate=True):
        """
        See :code:`heterodyning_td.waveform_backends.PhenomxpyBackend.lm_modes`

        The argument truncate has no effect.
        """
        _check_frequencies(self.approximant, minimum_frequency, reference_frequency)
        m1, m2 = parameters["mass_1"], parameters["mass_2"]
        chi_1, chi_2 = parameters["chi_1"], parameters["chi_2"]
        lambda_1, lambda_2 = parameters.get("lambda_1", 0.0), parameters.get("lambda_2", 0.0)
        if m2 > m1:
            m1, m2, chi_1, chi_2 = m2, m1, chi_2, chi_1
            lambda_1, lambda_2 = lambda_2, lambda_1
        mass = (m1 + m2) * SOLAR_MASS_IN_SECONDS
        computed_modes = [(2, 2)] + [mode for mode in modes if mode != (2, 2)]
        table_times, table_modes, table_phase, uniform = self._compute(
            float(m1 / m2), float(chi_1), float(chi_2), float(lambda_1), float(lambda_2), mass,
            float(minimum_frequency), computed_modes
        )
        times = np.asarray(times) / mass
        inside = (times > table_times[0]) & (times <= table_times[-1])
        hlm = np.zeros((len(modes), len(times)), dtype=complex)
        if not np.any(inside):
            return hlm
        table = _Table(table_times, table_phase, uniform)
        slow = [-table_modes[mode] * np.exp(1j * mode[1] * table.phase) for mode in modes]
        *slow, phase = table.interpolate(np.array([*slow, table.phase]), times[inside])
        phase = phase.real - table.get_phase_at_frequency(reference_frequency * mass)
        for i, (_, m) in enumerate(modes):
            hlm[i, inside] = slow[i] * np.exp(-1j * m * phase)
        return hlm * mass / (parameters["luminosity_distance"] * MEGAPARSEC_IN_SECONDS)


class TEOBResumSBackend(_AlignedSpinEOBBackend):
    """
    TEOBResumS for aligned spins, with or without tides, from the package teobresums
    """

    name = "teobresums"
    # Numbers of the modes in the package
    _numbers = {
        mode: i for i, mode in enumerate((ell, m) for ell in range(2, 9) for m in range(1, ell + 1))
    }

    def _load(self):
        try:
            import EOBRun_module
        except ImportError as error:
            raise ImportError("TEOBResumS needs teobresums (pip install teobresums).") from error
        return EOBRun_module

    def _compute(self, q, chi_1, chi_2, lambda_1, lambda_2, mass, minimum_frequency, modes):
        from scipy.interpolate import make_interp_spline

        times, _, _, computed, _ = self._load().EOBRunPy(dict(
            M=mass / SOLAR_MASS_IN_SECONDS, q=q, chi1=chi_1, chi2=chi_2, LambdaAl2=lambda_1, LambdaBl2=lambda_2,
            distance=1.0, initial_frequency=minimum_frequency, inclination=0.0, coalescence_angle=0.0,
            use_spins=1, domain=0, use_geometric_units="no", interp_uniform_grid="no", srate_interp=4096.0,
            output_hpc="no", arg_out="yes", use_mode_lm=[self._numbers[mode] for mode in modes],
        ))
        times = times / mass
        # Peak of the (2, 2) mode, where the derivative of the amplitude is zero
        amplitude = computed[str(self._numbers[2, 2])][0]
        i = np.clip(np.argmax(amplitude), 3, len(times) - 4)
        near_peak = slice(i - 3, i + 4)
        slope = make_interp_spline(times[near_peak], amplitude[near_peak], k=4).derivative()
        lower, upper = times[i - 1], times[i + 1]
        for _ in range(50):
            middle = 0.5 * (lower + upper)
            lower, upper = (middle, upper) if slope(middle) > 0 else (lower, middle)
        symmetric_mass_ratio = q / (1 + q) ** 2
        table_modes = {}
        for mode in modes:
            amplitude, phase = computed[str(self._numbers[mode])]
            table_modes[mode] = symmetric_mass_ratio * amplitude * np.exp(-1j * phase)
        # The steps can be longer than the period, so the phase of the package is used and not that of the complex mode
        phase = computed[str(self._numbers[2, 2])][1] + np.pi
        phase = 0.5 * (phase - 2 * np.pi * np.round(phase[0] / (2 * np.pi)))
        return times - middle, table_modes, phase, False


def _load_pyseobnr(approximant):
    try:
        import pyseobnr.generate_waveform
    except ImportError as error:
        raise ImportError(f"{approximant} needs pyseobnr (pip install pyseobnr).") from error
    return pyseobnr.generate_waveform


def _get_pyseobnr_settings(mass, modes):
    """
    Settings of pyseobnr, which are the defaults of its class GenerateWaveform
    """
    return dict(
        postadiabatic=True,
        postadiabatic_type="analytic",
        r_size_input=12,
        tol_PA=1e-11,
        rtol_ode=1e-11,
        atol_ode=1e-12,
        M=mass / SOLAR_MASS_IN_SECONDS,
        dt=PYSEOBNR_TIME_STEP * mass,
        return_modes=list(modes),
        convention_t0_set_to_0_at_coprecessing_amplitude22_peak=True,
    )


class SEOBNRv5HMBackend(_AlignedSpinEOBBackend):
    """
    SEOBNRv5HM from the package pyseobnr
    """

    name = "pyseobnr"

    def _load(self):
        return _load_pyseobnr(self.approximant)

    def _compute(self, q, chi_1, chi_2, lambda_1, lambda_2, mass, minimum_frequency, modes):
        times, computed = self._load().generate_modes_opt(
            q, chi_1, chi_2, np.pi * minimum_frequency * mass, approximant="SEOBNRv5HM",
            settings=_get_pyseobnr_settings(mass, modes),
        )
        table_modes = {(ell, m): computed[f"{ell},{m}"] for ell, m in modes}
        return np.asarray(times), table_modes, _get_orbital_phase(table_modes[2, 2]), True


class SEOBNRv5PHMBackend:
    """
    SEOBNRv5PHM from the package pyseobnr, with the anti-symmetric modes

    The time 0 is the peak of the (2, 2) mode in the co-precessing frame.
    """

    name = "pyseobnr"

    def __init__(self, approximant):
        self.approximant = approximant
        _load_pyseobnr(approximant)

    def precessing_modes(
        self, parameters, times, minimum_frequency, reference_frequency, delta_time, modes, truncate=True
    ):
        """
        See :code:`heterodyning_td.surrogates.PrecessingSurrogateBackend.precessing_modes`
        """
        generate_waveform = _load_pyseobnr(self.approximant)
        from pyseobnr.models.SEOBNRv5HM import custom_swsh

        _check_frequencies(self.approximant, minimum_frequency, reference_frequency)
        m1, m2, phase = parameters["mass_1"], parameters["mass_2"], parameters["phase"]
        spin_1, spin_2 = (np.array(parameters[key], dtype=float) for key in ("spin_1", "spin_2"))
        if m2 > m1:
            # The x axis points from the lighter to the heavier object, so it changes its direction
            m1, m2, phase = m2, m1, phase + np.pi
            spin_1, spin_2 = spin_2 * [-1, -1, 1], spin_1 * [-1, -1, 1]
        mass = (m1 + m2) * SOLAR_MASS_IN_SECONDS
        settings = _get_pyseobnr_settings(mass, [(2, 2)] + [mode for mode in modes if mode != (2, 2)])
        settings.update(
            inclination=float(parameters["iota"]),
            phiref=np.pi / 2 - phase,
            beta_approx=None,
            initial_conditions="adiabatic",
            initial_conditions_postadiabatic_type="analytic",
            omega_prec_deviation=True,
            enable_antisymmetric_modes=True,
            antisymmetric_modes=[mode for mode in settings["return_modes"] if mode in ((2, 2), (3, 3), (4, 4))],
            antisymmetric_fits_version=240417,
            ivs_mrd=None,
            coprecessing_modes_only=True,
            convention_coprecessing_phase22_set_to_0_at_reference_frequency=True,
        )
        table_times, _, model = generate_waveform.generate_prec_hpc_opt(
            float(m1 / m2), spin_1, spin_2, np.pi * minimum_frequency * mass,
            omega_ref=np.pi * reference_frequency * mass, settings=settings, debug=True,
        )
        # The modes end with zeros
        end = np.nonzero(model.imr_full[2, 2])[0][-1] + 1
        table_times = np.asarray(table_times)[:end]
        times = np.asarray(times) / mass
        inside = (times > table_times[0]) & (times <= table_times[-1])
        terms = np.zeros((3, len(modes), len(times)), dtype=complex)
        if not np.any(inside):
            return terms

        # Only the part of the waveform around the requested times
        first = max(np.searchsorted(table_times, np.min(times[inside])) - 10, 0)
        last = min(np.searchsorted(table_times, np.max(times[inside])) + 10, end)
        part = slice(first, last)
        computed = {mode: h[part] for mode, h in model.imr_full.items()}
        table = _Table(table_times[part], _get_orbital_phase(computed[2, 2]), True)
        amplitude = np.abs(computed[2, 2])
        alpha, beta, gamma = model._compute_full_rotation(model.quatP2J[part], model.quatI2J)
        harmonics = custom_swsh(beta, alpha + model.alpha_diff, model.max_ell_returned)
        # The minus sign is also in pyseobnr, for the convention of LAL
        rotation = -np.exp(2j * gamma)
        slow = [amplitude, table.phase]
        for ell, m in modes:
            for signed_m in (m, -m):
                mode = computed[ell, signed_m] * np.exp(1j * signed_m * table.phase) / amplitude
                slow.append(rotation * harmonics[ell, signed_m] * mode)
        amplitude, orbital_phase, *factors = table.interpolate(np.array(slow), times[inside])
        amplitude = amplitude.real * mass / (parameters["luminosity_distance"] * MEGAPARSEC_IN_SECONDS)
        for i, (ell, m) in enumerate(modes):
            terms[0, i, inside] = amplitude * np.exp(-1j * m * orbital_phase.real)
            terms[1, i, inside] = factors[2 * i]
            terms[2, i, inside] = (-1) ** ell * factors[2 * i + 1]
        return terms


EOB_BACKENDS = {
    "TEOBResumS": TEOBResumSBackend,
    "TEOBResumSTidal": TEOBResumSBackend,
    "SEOBNRv5HM": SEOBNRv5HMBackend,
    "SEOBNRv5PHM": SEOBNRv5PHMBackend,
}
