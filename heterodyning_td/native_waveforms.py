"""
Polarizations on the uniform time grid of each waveform package

The standard function of a package is called once, with the time step of the data.
:code:`heterodyning_td.detector.place_time_domain_signal` moves the signal to the times of the data. The time 0 and
the phase at the reference frequency are those of :code:`heterodyning_td.source`.
"""
from functools import lru_cache

import numpy as np

from .eob import TEOBResumSBackend, _load_pyseobnr, _Table
from .source import CO_PRECESSING_APPROXIMANTS, PRECESSING_APPROXIMANTS, TIDAL_APPROXIMANTS, get_mode_array
from .surrogates import (
    MEGAPARSEC_IN_SECONDS,
    PRECESSING_SURROGATE_MODES,
    SOLAR_MASS_IN_SECONDS,
    SURROGATE_MODES,
    _load_surrogate_evaluator,
)
from .utils import get_inclination_and_spin_components, spin_weighted_spherical_harmonic
from .waveform_backends import load_phenomxpy

_get_surrogate = lru_cache(maxsize=None)(_load_surrogate_evaluator)


def get_native_polarizations(
    parameters, delta_time, waveform_approximant="IMRPhenomTHM", mode_array=None, waveform_backend=None,
    minimum_frequency=10.0, reference_frequency=10.0,
):
    """
    Polarizations on the uniform time grid of the waveform package

    Parameters
    ==========
    parameters: dict
        The parameters of the source model of the approximant, see :code:`heterodyning_td.source`
    delta_time: float
        Time step in seconds

    See :code:`heterodyning_td.source.phenomt_binary_black_hole` for the other parameters.

    Returns
    =======
    dict: The plus and cross polarizations, and the epoch, which is the time of the first
        sample relative to the peak, in seconds
    """
    if reference_frequency < minimum_frequency:
        raise ValueError(f"{waveform_approximant} needs reference_frequency >= minimum_frequency.")
    modes = get_mode_array(waveform_approximant, mode_array)
    binary = _get_binary(parameters, waveform_approximant, reference_frequency)
    arguments = (binary, waveform_approximant, modes, delta_time, minimum_frequency, reference_frequency)
    if waveform_approximant in SURROGATE_MODES:
        times, strain = _aligned_spin_surrogate(*arguments)
    elif waveform_approximant in PRECESSING_SURROGATE_MODES:
        times, strain = _precessing_surrogate(*arguments)
    elif waveform_approximant.startswith("TEOBResumS"):
        times, strain = _teobresums(*arguments)
    elif waveform_approximant == "SEOBNRv5HM":
        times, strain = _seobnrv5hm(*arguments)
    elif waveform_approximant == "SEOBNRv5PHM":
        times, strain = _seobnrv5phm(*arguments)
    elif waveform_backend == "lalsimulation":
        times, strain = _lalsimulation(*arguments)
    else:
        times, strain = _phenomxpy(*arguments)
    return dict(plus=np.real(strain), cross=-np.imag(strain), epoch=float(times[0]))


def _get_binary(parameters, approximant, reference_frequency):
    """
    Masses, spin vectors and angles, with the heavier object first
    """
    binary = {key: float(parameters[key]) for key in ("mass_1", "mass_2", "luminosity_distance", "phase")}
    if approximant in PRECESSING_APPROXIMANTS:
        binary["iota"], spin_1, spin_2 = get_inclination_and_spin_components(
            *(parameters[key] for key in (
                "theta_jn", "phi_jl", "tilt_1", "tilt_2", "phi_12", "a_1", "a_2", "mass_1", "mass_2"
            )), reference_frequency, parameters["phase"]
        )
    else:
        binary["iota"] = float(parameters["theta_jn"])
        spin_1, spin_2 = [0.0, 0.0, parameters["chi_1"]], [0.0, 0.0, parameters["chi_2"]]
    binary["spin_1"], binary["spin_2"] = np.array(spin_1, dtype=float), np.array(spin_2, dtype=float)
    if approximant in TIDAL_APPROXIMANTS:
        binary["lambda_1"], binary["lambda_2"] = float(parameters["lambda_1"]), float(parameters["lambda_2"])
    else:
        binary["lambda_1"], binary["lambda_2"] = 0.0, 0.0
    if binary["mass_2"] > binary["mass_1"]:
        for key in ("mass", "spin", "lambda"):
            binary[f"{key}_1"], binary[f"{key}_2"] = binary[f"{key}_2"], binary[f"{key}_1"]
        if approximant in PRECESSING_APPROXIMANTS and approximant not in CO_PRECESSING_APPROXIMANTS:
            # The x axis points from the lighter to the heavier object, so it changes its direction
            binary["phase"] += np.pi
            binary["spin_1"], binary["spin_2"] = binary["spin_1"] * [-1, -1, 1], binary["spin_2"] * [-1, -1, 1]
    return binary


def _with_negative_m(modes):
    return [[ell, sign * m] for ell, m in modes for sign in ((1, -1) if m > 0 else (1,))]


def _sum_modes(hlm, binary):
    """
    Compute h_plus - i h_cross for aligned spins, from the modes with m >= 0
    """
    strain = 0
    angles = binary["iota"], np.pi / 2 - binary["phase"]
    for (ell, m), h in hlm.items():
        strain = strain + spin_weighted_spherical_harmonic(*angles, ell, m) * h
        if m > 0:
            strain = strain + spin_weighted_spherical_harmonic(*angles, ell, -m) * (-1) ** ell * np.conj(h)
    return strain


def _set_reference_phase(times, hlm, h22, reference_frequency, close_to_zero=False):
    """
    Rotate modes, such that the orbital phase is zero at the reference frequency

    Parameters
    ==========
    h22: array_like
        The (2, 2) mode, with the phase exp(-2 i phi) for the orbital phase phi
    close_to_zero: bool
        Whether phi is close to zero at the reference frequency, and not at the first time
    """
    phase = -0.5 * np.unwrap(np.angle(h22))
    phase_at_reference = _Table(times, phase, True).get_phase_at_frequency(reference_frequency)
    if close_to_zero:
        phase_at_reference -= np.pi * np.round(phase_at_reference / np.pi)
    return {(ell, m): h * np.exp(1j * m * phase_at_reference) for (ell, m), h in hlm.items()}


def _phenomxpy(binary, approximant, modes, delta_time, minimum_frequency, reference_frequency):
    phenomxpy = load_phenomxpy()
    arguments = dict(
        eta=min(binary["mass_1"] * binary["mass_2"] / (binary["mass_1"] + binary["mass_2"]) ** 2, 0.25),
        total_mass=binary["mass_1"] + binary["mass_2"],
        s1=binary["spin_1"].tolist(),
        s2=binary["spin_2"].tolist(),
        distance=binary["luminosity_distance"],
        inclination=float(binary["iota"]),
        phi_ref=binary["phase"],
        f_min=minimum_frequency,
        f_ref=reference_frequency,
        delta_t=delta_time,
    )
    if approximant != "IMRPhenomT":
        arguments["mode_array"] = _with_negative_m(modes)
    # IMRPhenomTP is IMRPhenomTPHM with the (2, 2) mode
    name = "IMRPhenomTPHM" if approximant == "IMRPhenomTP" else approximant
    model = getattr(phenomxpy, name)(**arguments)
    plus, cross, times = model.compute_polarizations()
    return np.asarray(times), plus - 1j * cross


def _lalsimulation(binary, approximant, modes, delta_time, minimum_frequency, reference_frequency):
    import lal
    import lalsimulation

    options = lal.CreateDict()
    mode_array = lalsimulation.SimInspiralCreateModeArray()
    for ell, m in _with_negative_m(modes):
        lalsimulation.SimInspiralModeArrayActivateMode(mode_array, ell, m)
    lalsimulation.SimInspiralWaveformParamsInsertModeArray(options, mode_array)
    plus, cross = lalsimulation.SimInspiralChooseTDWaveform(
        binary["mass_1"] * lal.MSUN_SI, binary["mass_2"] * lal.MSUN_SI, *binary["spin_1"], *binary["spin_2"],
        binary["luminosity_distance"] * 1e6 * lal.PC_SI, float(binary["iota"]), binary["phase"], 0.0, 0.0, 0.0,
        delta_time, minimum_frequency, reference_frequency, options,
        lalsimulation.GetApproximantFromString(approximant),
    )
    times = float(plus.epoch) + delta_time * np.arange(plus.data.length)
    return times, plus.data.data - 1j * cross.data.data


def _aligned_spin_surrogate(binary, approximant, modes, delta_time, minimum_frequency, reference_frequency):
    times, computed, _ = _get_surrogate(approximant)(
        binary["mass_1"] / binary["mass_2"], binary["spin_1"], binary["spin_2"],
        M=binary["mass_1"] + binary["mass_2"], dist_mpc=binary["luminosity_distance"], dt=delta_time,
        f_low=minimum_frequency, f_ref=reference_frequency, units="mks",
        mode_list=[(2, 2)] + [mode for mode in modes if mode != (2, 2)],
    )
    hlm = _set_reference_phase(
        times, {mode: computed[mode] for mode in modes}, computed[2, 2], reference_frequency, close_to_zero=True
    )
    return times, _sum_modes(hlm, binary)


def _precessing_surrogate(binary, approximant, modes, delta_time, minimum_frequency, reference_frequency):
    if set(modes) != set(PRECESSING_SURROGATE_MODES[approximant]):
        raise NotImplementedError(f"gwsurrogate always uses all the modes of {approximant}.")
    surrogate = _get_surrogate(approximant)
    mass_ratio, mass = binary["mass_1"] / binary["mass_2"], binary["mass_1"] + binary["mass_2"]
    # gwsurrogate raises an error for a minimum frequency below the start of the surrogate
    start = surrogate._sur_dimless.dynamics_sur.get_omega(
        0, mass_ratio, np.concatenate(([1, 0, 0, 0, 0], binary["spin_1"], binary["spin_2"]))
    ) / (np.pi * mass * SOLAR_MASS_IN_SECONDS)
    times, strain, _ = surrogate(
        mass_ratio, binary["spin_1"], binary["spin_2"], M=mass, dist_mpc=binary["luminosity_distance"], dt=delta_time,
        f_low=minimum_frequency if minimum_frequency > start else 0, f_ref=reference_frequency, units="mks",
        inclination=binary["iota"], phi_ref=binary["phase"],
    )
    return times, strain


def _teobresums(binary, approximant, modes, delta_time, minimum_frequency, reference_frequency):
    from scipy.interpolate import CubicSpline

    mass = (binary["mass_1"] + binary["mass_2"]) * SOLAR_MASS_IN_SECONDS
    # Shorter steps than those of the data, to find the peak. Neutron-star signals are too long for the shortest steps.
    factor = int(np.ceil(delta_time / ((0.5 if approximant in TIDAL_APPROXIMANTS else 0.1) * mass)))
    numbers = TEOBResumSBackend._numbers
    computed_modes = [(2, 2)] + [mode for mode in modes if mode != (2, 2)]
    times, _, _, computed, _ = TEOBResumSBackend._load(None).EOBRunPy(dict(
        M=binary["mass_1"] + binary["mass_2"], q=binary["mass_1"] / binary["mass_2"], chi1=binary["spin_1"][2],
        chi2=binary["spin_2"][2], LambdaAl2=binary["lambda_1"], LambdaBl2=binary["lambda_2"], distance=1.0,
        initial_frequency=minimum_frequency, inclination=0.0, coalescence_angle=0.0, use_spins=1, domain=0,
        use_geometric_units="no", interp_uniform_grid="yes", srate_interp=factor / delta_time, output_hpc="no",
        arg_out="yes", use_mode_lm=[numbers[mode] for mode in computed_modes],
    ))
    amplitude = computed[str(numbers[2, 2])][0]
    peak = int(np.clip(np.argmax(amplitude), 3, len(times) - 4))
    near_peak = slice(peak - 3, peak + 4)
    extrema = CubicSpline(times[near_peak], amplitude[near_peak]).derivative().roots(extrapolate=False)
    times = times - extrema[np.argmin(np.abs(extrema - times[peak]))]
    scale = binary["mass_1"] * binary["mass_2"] / (binary["mass_1"] + binary["mass_2"]) ** 2 * mass / (
        binary["luminosity_distance"] * MEGAPARSEC_IN_SECONDS
    )
    # The sign of the modes of IMRPhenomTHM is different
    hlm = {}
    for mode in computed_modes:
        amplitude, phase = computed[str(numbers[mode])]
        hlm[mode] = -scale * (amplitude * np.exp(-1j * phase))[::factor]
    times, h22 = times[::factor], hlm[2, 2]
    hlm = _set_reference_phase(times, {mode: hlm[mode] for mode in modes}, h22, reference_frequency)
    return times, _sum_modes(hlm, binary)


def _generate_waveform_of_pyseobnr(binary, approximant, modes, delta_time, minimum_frequency, reference_frequency):
    arguments = {
        f"spin{i}{axis}": float(binary[f"spin_{i}"][j]) for i in (1, 2) for j, axis in enumerate("xyz")
    }
    return _load_pyseobnr(approximant).GenerateWaveform(dict(
        arguments, mass1=binary["mass_1"], mass2=binary["mass_2"], deltaT=delta_time, f22_start=minimum_frequency,
        f_ref=reference_frequency, phi_ref=binary["phase"], inclination=float(binary["iota"]),
        distance=binary["luminosity_distance"], approximant=approximant, mode_array=list(modes),
        convention_t0_set_to_0_at_coprecessing_amplitude22_peak=True,
        convention_coprecessing_phase22_set_to_0_at_reference_frequency=approximant == "SEOBNRv5PHM",
    ))


def _seobnrv5hm(binary, approximant, modes, delta_time, minimum_frequency, reference_frequency):
    computed_modes = [(2, 2)] + [mode for mode in modes if mode != (2, 2)]
    # The reference of the package is the start of the waveform, where its phase is then close to zero
    times, computed = _generate_waveform_of_pyseobnr(
        binary, approximant, computed_modes, delta_time, minimum_frequency, minimum_frequency
    ).generate_td_modes()
    hlm = _set_reference_phase(times, {mode: computed[mode] for mode in modes}, computed[2, 2], reference_frequency)
    return times, _sum_modes(hlm, binary)


def _seobnrv5phm(binary, approximant, modes, delta_time, *arguments):
    plus, cross = _generate_waveform_of_pyseobnr(
        binary, approximant, modes, delta_time, *arguments
    ).generate_td_polarizations()
    times = float(plus.epoch) + delta_time * np.arange(plus.data.length)
    return times, plus.data.data - 1j * cross.data.data
