#!/usr/bin/env python
# coding: utf-8
"""
Tests of Waveform_backends.py and of the likelihood classes with each backend.
Run with `python tests/test_waveform_backends.py` or with pytest.
The tests that need the modified lalsuite are skipped if it is not installed.
"""
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
import lal
import numpy as np

sys.path.append(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "Relative_binning_class"
    )
)
import Exact_geocent_time
import Exact_H1_frame
import Relative_22_geocent_time
import Relative_22_H1_frame
import Relative_HM
from Waveform_backends import (
    LALSimulationBackend,
    PhenomxpyBackend,
    get_waveform_backend,
)

DT = 1 / 4096.0
TIMES = np.arange(-1.5, 0.5, DT)
PARAMETERS = dict(
    chirp_mass=28.0,
    mass_ratio=0.8,
    chi_1=0.3,
    chi_2=-0.2,
    luminosity_distance=400.0,
    theta_jn=0.7,
    phase=1.1,
    psi=0.6,
    ra=1.3,
    dec=-0.4,
    H1_time=1126259462.4,
    geocent_time=1126259462.4,
)
ALL_MODES = [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)]


def available_backends():
    try:
        return [PhenomxpyBackend(), LALSimulationBackend()]
    except ImportError as error:
        if "modified lalsuite, http" not in str(error):
            raise
        return [PhenomxpyBackend()]


BACKENDS = available_backends()


class Detector:
    """Detector at the centre of the Earth with a constant antenna pattern, with the methods of pycbc.detector.Detector."""

    def time_delay_from_earth_center(self, right_ascension, declination, t_gps):
        return 0.0

    def time_delay_from_detector(self, other_detector, right_ascension, declination, t_gps):
        return 0.0

    def antenna_pattern(self, right_ascension, declination, polarization, t_gps):
        return 0.4, -0.7


def likelihood_arguments():
    # White noise: x and y are the first and last columns of the inverse covariance matrix
    n = len(TIMES)
    inverse_variance = 1e42
    return dict(
        time=TIMES,
        Detectors_list={"H1": Detector(), "L1": Detector()},
        injection_parameters=PARAMETERS,
        Data_list={},
        x={k: inverse_variance * np.eye(1, n)[0] for k in ("H1", "L1")},
        y={k: inverse_variance * np.eye(1, n, n - 1)[0] for k in ("H1", "L1")},
        Noise={"H1": 0, "L1": 0},
        fmin=10,
        fref=20,
    )


def same_up_to_reference_phase(h, reference, rtol):
    overlap = np.vdot(reference, h)
    return np.allclose(
        h * np.conj(overlap) / abs(overlap),
        reference,
        rtol=0,
        atol=rtol * np.max(np.abs(reference)),
    )


def test_unknown_backend_raises():
    try:
        get_waveform_backend("lal")
    except ValueError as error:
        assert "phenomxpy" in str(error) and "lalsimulation" in str(error)
    else:
        raise AssertionError("ValueError not raised")


def test_phenomxpy_is_the_default():
    # In every class, since the backends must not be mixed
    fiducial = dict(fiducial_parameters=PARAMETERS)
    for likelihood_class, arguments in (
        (Exact_H1_frame.ExactLikelihoodTimeDomainH1detectorframe, {}),
        (Exact_geocent_time.ExactLikelihoodTimeDomainGeocentTimeFrame, {}),
        (Relative_22_H1_frame.RelativeBinningTimeDomainH1detectorframe, fiducial),
        (Relative_22_H1_frame.Set_Fiducial_parameters, dict(fiducial, priors={})),
        (Relative_22_geocent_time.RelativeBinningTimeDomainGeocentTimeFrame, fiducial),
        (Relative_22_geocent_time.Set_Fiducial_parameters, dict(fiducial, priors={})),
        (Relative_HM.RelativeBinningTimeDomainHMH1detectorframe, fiducial),
        (Relative_HM.RelativeBinningTimeDomainHMGeocentTimeFrame, fiducial),
    ):
        likelihood = likelihood_class(**likelihood_arguments(), **arguments)
        assert likelihood.waveform_backend.name == "phenomxpy"


def test_truncation():
    for backend in BACKENDS:
        # The signal starts at 20 Hz within TIMES
        full = backend.mode_22(PARAMETERS, TIMES, 20, 20, DT, truncate=False)
        h22 = backend.mode_22(PARAMETERS, TIMES, 20, 20, DT)
        inside = np.flatnonzero(h22)
        assert np.all(full != 0)
        assert 0 < inside[0] < inside[-1] < len(TIMES) - 1
        assert len(inside) == inside[-1] - inside[0] + 1
        assert np.array_equal(h22[inside], full[inside])
        for modes in (None, [(2, 2)], ALL_MODES):
            h = backend.strain(PARAMETERS, TIMES, 20, 20, DT, modes=modes)
            assert np.array_equal(np.flatnonzero(h), inside)
        full = backend.lm_modes(PARAMETERS, TIMES, 20, 20, DT, ALL_MODES, truncate=False)
        hlm = backend.lm_modes(PARAMETERS, TIMES, 20, 20, DT, ALL_MODES)
        assert np.all(full != 0)
        for h, h_full in zip(hlm, full):
            assert np.array_equal(np.flatnonzero(h), inside)
            assert np.array_equal(h[inside], h_full[inside])


def test_strain_is_the_sum_of_the_22_modes():
    cos = np.cos(PARAMETERS["theta_jn"])
    rotation = np.exp(2j * (np.pi / 2 - PARAMETERS["phase"]))
    norm = np.sqrt(5 / (64 * np.pi))
    for backend in BACKENDS:
        h22 = backend.mode_22(PARAMETERS, TIMES, 10, 20, DT)
        expected = norm * (
            (1 + cos) ** 2 * rotation * h22
            + (1 - cos) ** 2 * np.conj(rotation) * np.conj(h22)
        )
        for modes in (None, [(2, 2)], [(2, -2)]):
            h = backend.strain(PARAMETERS, TIMES, 10, 20, DT, modes=modes)
            assert np.allclose(h, expected, rtol=0, atol=1e-10 * np.max(np.abs(h)))


def spherical_harmonics(l, m):
    return [
        lal.SpinWeightedSphericalHarmonic(
            PARAMETERS["theta_jn"], np.pi / 2 - PARAMETERS["phase"], -2, l, sign * m
        )
        for sign in (1, -1)
    ]


def test_strain_is_the_sum_of_the_separate_modes():
    for backend in BACKENDS:
        for modes in ([(2, 2)], [(3, 3)], [(4, 4), (2, 1)], ALL_MODES, ALL_MODES[::-1]):
            hlm = backend.lm_modes(PARAMETERS, TIMES, 10, 20, DT, modes)
            assert hlm.shape == (len(modes), len(TIMES))
            expected = 0
            for (l, m), h in zip(modes, hlm):
                Y_lm, Y_l_minus_m = spherical_harmonics(l, m)
                expected = expected + Y_lm * h + Y_l_minus_m * (-1) ** l * np.conj(h)
            h = backend.strain(PARAMETERS, TIMES, 10, 20, DT, modes=modes)
            assert np.allclose(h, expected, rtol=0, atol=1e-10 * np.max(np.abs(h)))
        h22 = backend.mode_22(PARAMETERS, TIMES, 10, 20, DT)
        hlm = backend.lm_modes(PARAMETERS, TIMES, 10, 20, DT, [(3, 3), (2, 2)])
        assert np.allclose(hlm[1], h22, rtol=0, atol=1e-10 * np.max(np.abs(h22)))


def test_model_is_kept_only_for_the_same_input():
    backend = PhenomxpyBackend()
    reference = PhenomxpyBackend()
    changes = [{}, {}, {"chirp_mass": 29.0}, {"chi_2": 0.1}, {"theta_jn": 1.2}, {"phase": 0.2}]
    parameters = PARAMETERS.copy()
    for change in changes:
        parameters.update(change)
        for fmin, modes in ((10, None), (15, None), (15, ALL_MODES), (15, [(3, 3)])):
            reference._model_key = None
            assert np.array_equal(
                backend.strain(parameters, TIMES, fmin, 20, DT, modes=modes),
                reference.strain(parameters, TIMES, fmin, 20, DT, modes=modes),
            )
    model = backend._model
    backend.strain(parameters, TIMES + 0.01, 15, 20, DT, modes=[(3, 3)])
    assert backend._model is model
    # The separate modes do not depend on the inclination and phase, and must not be mixed up with the strain
    for change in ({}, {"theta_jn": 0.3}, {"phase": 2.0}, {"chi_1": 0.5}):
        parameters.update(change)
        for modes in (ALL_MODES, [(3, 3)], [(2, 1)]):
            reference._model_key = None
            assert np.array_equal(
                backend.lm_modes(parameters, TIMES, 15, 20, DT, modes),
                reference.lm_modes(parameters, TIMES, 15, 20, DT, modes),
            )
            model = backend._model
            changed = dict(parameters, theta_jn=0.1, phase=0.4)
            backend.lm_modes(changed, TIMES, 15, 20, DT, modes)
            assert backend._model is model
        reference._model_key = None
        assert np.array_equal(
            backend.strain(parameters, TIMES, 15, 20, DT, modes=[(2, 2), (2, 1)]),
            reference.strain(parameters, TIMES, 15, 20, DT, modes=[(2, 2), (2, 1)]),
        )


def test_inputs_are_not_modified():
    times = TIMES.copy()
    times.flags.writeable = False
    for backend in BACKENDS:
        parameters, modes = PARAMETERS.copy(), ALL_MODES.copy()
        for truncate in (True, False):
            backend.mode_22(parameters, times, 20, 20, DT, truncate=truncate)
            backend.lm_modes(parameters, times, 20, 20, DT, modes, truncate=truncate)
        for chosen in (None, modes):
            backend.strain(parameters, times, 20, 20, DT, modes=chosen)
        assert parameters == PARAMETERS and list(parameters) == list(PARAMETERS)
        assert modes == ALL_MODES and np.array_equal(times, TIMES)


def lm_modes_of(backend):
    return lambda *arguments, **keywords: backend.lm_modes(*arguments, ALL_MODES, **keywords)


def strain_with_all_modes_of(backend):
    return lambda *arguments: backend.strain(*arguments, modes=ALL_MODES)


def test_changing_the_output_does_not_change_the_next_call():
    for backend in BACKENDS:
        for generate in (backend.mode_22, backend.strain, lm_modes_of(backend)):
            h = generate(PARAMETERS, TIMES, 10, 20, DT)
            expected = h.copy()
            h[:] = 0
            assert np.array_equal(generate(PARAMETERS, TIMES, 10, 20, DT), expected)


def test_times_can_be_any_array():
    rng = np.random.default_rng(0)
    order = rng.permutation(len(TIMES))
    backend = PhenomxpyBackend()
    # phenomxpy itself returns wrong higher modes if the times do not increase
    for generate in (backend.mode_22, backend.strain, strain_with_all_modes_of(backend), lm_modes_of(backend)):
        h = generate(PARAMETERS, TIMES, 20, 20, DT)
        for index in (order, slice(None, None, 7), slice(None, None, -1), slice(5000, 5001)):
            assert np.array_equal(generate(PARAMETERS, TIMES[index], 20, 20, DT), h[..., index])
        assert np.array_equal(
            generate(PARAMETERS, np.array([-1, 0]), 10, 20, DT),
            generate(PARAMETERS, np.array([-1.0, 0.0]), 10, 20, DT),
        )


def test_likelihoods_do_not_affect_each_other():
    def make(backend, changes):
        arguments = dict(likelihood_arguments(), waveform_backend=backend.name, **changes)
        return Exact_H1_frame.ExactLikelihoodTimeDomainH1detectorframe(**arguments)

    def evaluate(likelihood, chirp_mass):
        return likelihood.log_likelihood_ratio({**PARAMETERS, "chirp_mass": chirp_mass})

    settings = [{}, {"modes_to_activate": ALL_MODES}, {"modes_to_activate": [(3, 3)]}]
    settings = [(backend, change) for backend in BACKENDS for change in settings]
    likelihoods = [make(*setting) for setting in settings]
    masses = (28.0, 28.02, 28.0)
    together = [[evaluate(likelihood, mass) for likelihood in likelihoods] for mass in masses]
    alone = [[evaluate(make(*setting), mass) for setting in settings] for mass in masses]
    assert together == alone
    # Settings changed after the likelihood was made
    for backend in BACKENDS:
        likelihood, other = make(backend, {}), make(backend, {})
        first = evaluate(likelihood, 28.02)
        likelihood.modes_to_activate = other.modes_to_activate = [(2, 2), (3, 3)]
        changed = evaluate(likelihood, 28.02)
        assert changed != first and changed == evaluate(other, 28.02)
        likelihood.fmin = other.fmin = 25
        likelihood.fref = other.fref = 25
        assert evaluate(likelihood, 28.02) != changed
        assert evaluate(likelihood, 28.02) == evaluate(other, 28.02)


def run_in_new_process(before, cache_directory, **environment):
    """
    Run `before`, then compute the 22 mode. Returns it, whether several threads were used, and the warnings.
    """
    script = (
        f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); {before}; "
        "import test_waveform_backends as t; import numba; "
        "h = t.PhenomxpyBackend().mode_22(t.PARAMETERS, t.TIMES, 10, 20, t.DT); "
        "threads = numba.np.ufunc.parallel._threading_layer is not None; "
        "sys.stdout.flush(); sys.stdout.buffer.write(b'START' + bytes([threads]) + h.tobytes())"
    )
    variables = dict(os.environ, NUMBA_CACHE_DIR=cache_directory, NUMBA_NUM_THREADS="2", PYTHONWARNINGS="default")
    variables.update(environment)
    if not environment:
        variables.pop("NUMBA_USE_PARALLEL", None)
    process = subprocess.run([sys.executable, "-c", script], capture_output=True, check=True, env=variables)
    output = process.stdout[process.stdout.index(b"START") + 5 :]
    return np.frombuffer(output[1:], complex, count=len(TIMES)), bool(output[0]), process.stderr.decode()


def test_phenomxpy_uses_one_thread():
    expected = PhenomxpyBackend().mode_22(PARAMETERS, TIMES, 10, 20, DT)
    message = "phenomxpy was imported before"
    with tempfile.TemporaryDirectory() as cache:
        # Compiled for several threads, and stored in the cache
        h, threads, _ = run_in_new_process("pass", cache, NUMBA_USE_PARALLEL="1")
        assert threads and np.allclose(h, expected, rtol=1e-12, atol=0)
        # The default must not load that
        h, threads, warnings = run_in_new_process("pass", cache)
        assert not threads and message not in warnings
        assert np.allclose(h, expected, rtol=1e-12, atol=0)
        # Imported by the user before: several threads and a warning, but the same waveform
        h, threads, warnings = run_in_new_process("import phenomxpy", cache)
        assert threads and message in warnings
        assert np.allclose(h, expected, rtol=1e-12, atol=0)


def test_equal_masses():
    for mass_ratio in (1.0, 1 - 1e-16, 1 - 1e-9):
        parameters = dict(PARAMETERS, mass_ratio=mass_ratio, chi_1=0.1, chi_2=0.1)
        for backend in BACKENDS:
            for modes in (None, ALL_MODES):
                h = backend.strain(parameters, TIMES, 10, 20, DT, modes=modes)
                assert np.all(np.isfinite(h)) and np.any(h != 0)
            # The modes with odd m vanish
            for modes in (ALL_MODES, [(3, 3)], [(2, 1), (4, 4)]):
                hlm = backend.lm_modes(parameters, TIMES, 10, 20, DT, modes)
                largest = np.max(np.abs(hlm), axis=1)
                assert np.all(np.isfinite(hlm))
                for (l, m), amplitude in zip(modes, largest):
                    assert amplitude < 1e-29 if m % 2 else amplitude > 1e-23


def test_mass_ratio_above_one_exchanges_the_objects():
    swapped = dict(PARAMETERS, mass_ratio=1 / PARAMETERS["mass_ratio"])
    swapped.update(chi_1=PARAMETERS["chi_2"], chi_2=PARAMETERS["chi_1"])
    for backend in BACKENDS:
        for modes in (None, ALL_MODES):
            h = backend.strain(swapped, TIMES, 10, 20, DT, modes=modes)
            expected = backend.strain(PARAMETERS, TIMES, 10, 20, DT, modes=modes)
            assert np.allclose(h, expected, rtol=0, atol=1e-6 * np.max(np.abs(h)))
        hlm = backend.lm_modes(swapped, TIMES, 10, 20, DT, ALL_MODES)
        expected = backend.lm_modes(PARAMETERS, TIMES, 10, 20, DT, ALL_MODES)
        assert np.allclose(hlm, expected, rtol=0, atol=1e-6 * np.max(np.abs(hlm)))


def test_phenomxpy_input_errors():
    backend = PhenomxpyBackend()
    for fref, modes in ((5, None), (20, [(2, 2), (3, 2)])):
        try:
            backend.strain(PARAMETERS, TIMES, 10, fref, DT, modes=modes)
        except ValueError:
            continue
        raise AssertionError("ValueError not raised")


def test_unsupported_modes_raise():
    for backend in BACKENDS:
        try:
            backend.lm_modes(PARAMETERS, TIMES, 10, 20, DT, [(2, 2), (3, 2)])
        except ValueError as error:
            assert "(3, 2)" in str(error)
        else:
            raise AssertionError("ValueError not raised")


def test_backends_agree():
    if len(BACKENDS) == 1:
        raise unittest.SkipTest("the modified lalsuite is not installed")
    phenomxpy, lalsimulation = BACKENDS
    for change in (
        {},
        {"mass_ratio": 0.3, "chi_1": 0.8},
        {"mass_ratio": 2.5, "chi_1": 0.8},
        {"chirp_mass": 12.0, "chi_2": 0.6},
    ):
        parameters = dict(PARAMETERS, **change)
        for truncate in (True, False):
            h22 = [b.mode_22(parameters, TIMES, 10, 20, DT, truncate=truncate) for b in BACKENDS]
            assert same_up_to_reference_phase(*h22, rtol=1e-3)
        # A different reference phase of h22 is a shift in phase, which rotates each mode by m * shift
        shift = np.angle(np.vdot(h22[0], h22[1])) / 2
        shifted = dict(parameters, phase=parameters["phase"] - shift)
        for modes in (None, [(2, 2)], [(3, 3)], [(2, 1), (4, 4)], ALL_MODES):
            h = phenomxpy.strain(shifted, TIMES, 10, 20, DT, modes=modes)
            reference = lalsimulation.strain(parameters, TIMES, 10, 20, DT, modes=modes)
            error = np.max(np.abs(h - reference)) / np.max(np.abs(reference))
            assert error < 2e-3, (change, modes, error)
        for truncate in (True, False):
            hlm, reference = (
                b.lm_modes(parameters, TIMES, 10, 20, DT, ALL_MODES, truncate=truncate) for b in BACKENDS
            )
            for (l, m), h, h_reference in zip(ALL_MODES, hlm, reference):
                error = np.max(np.abs(h * np.exp(1j * m * shift) - h_reference))
                assert error < 2e-3 * np.max(np.abs(h_reference)), (change, l, m, error)


def test_likelihood_classes():
    arguments = likelihood_arguments()
    for backend in BACKENDS:
        for exact_class, relative_class in (
            (
                Exact_H1_frame.ExactLikelihoodTimeDomainH1detectorframe,
                Relative_22_H1_frame.RelativeBinningTimeDomainH1detectorframe,
            ),
            (
                Exact_geocent_time.ExactLikelihoodTimeDomainGeocentTimeFrame,
                Relative_22_geocent_time.RelativeBinningTimeDomainGeocentTimeFrame,
            ),
        ):
            exact = exact_class(waveform_backend=backend.name, **arguments)
            relative = relative_class(
                fiducial_parameters=PARAMETERS,
                spacing=np.array([10, 10, 100]),
                epsilon_array_per_detector={k: np.array([2.0, 1.0]) for k in ("H1", "L1")},
                waveform_backend=backend.name,
                **arguments
            )
            # The fiducial parameters, and parameters close to them
            for change, tolerance in (({}, 0.01), ({"chirp_mass": 28.01, "phase": 1.2}, 0.05)):
                # The likelihood can be sent to the processes of a sampler
                values = []
                for likelihood in (exact, relative):
                    likelihood = pickle.loads(pickle.dumps(likelihood))
                    values.append(likelihood.log_likelihood_ratio({**PARAMETERS, **change}))
                assert 100 < values[0] < 1000, values
                assert abs(values[1] - values[0]) < tolerance, (backend.name, change, values)


def test_higher_mode_class():
    arguments = likelihood_arguments()
    injection = dict(PARAMETERS, mass_ratio=0.5, theta_jn=1.1)
    arguments["injection_parameters"] = injection
    for backend in BACKENDS:
        for frame in ("H1", "geocent"):
            exact = Exact_H1_frame.ExactLikelihoodTimeDomain(
                waveform_backend=backend.name, frame=frame, modes_to_activate=ALL_MODES, **arguments
            )
            settings = dict(
                fiducial_parameters=injection,
                spacing=np.array([10, 10, 100]),
                epsilon_array_per_detector={k: np.array([2.0, 1.0]) for k in ("H1", "L1")},
                waveform_backend=backend.name,
                frame=frame,
                **arguments
            )
            relative = Relative_HM.RelativeBinningLikelihoodHM(**settings)
            # A mode counts once, also if it is given twice or together with (l, -m)
            repeated = Relative_HM.RelativeBinningLikelihoodHM(
                modes_to_activate=[[2, 2], [2, 1], [2, 2], [3, 3], [3, -3], [4, 4], [5, 5]], **settings
            )
            # Equal masses and spins, for which the modes with odd m vanish, last
            for change in ({}, {"chirp_mass": 28.01, "phase": 1.2}, {"mass_ratio": 1.0, "chi_1": 0.1, "chi_2": 0.1}):
                parameters = {**injection, **change}
                values = []
                for likelihood in (exact, relative, repeated):
                    likelihood = pickle.loads(pickle.dumps(likelihood))
                    values.append(likelihood.log_likelihood_ratio(parameters))
                    assert values[-1] == likelihood.log_likelihood_ratio(**parameters)
                assert values[2] == values[1]
                if "mass_ratio" not in change:
                    assert values[0] > 50
                    assert abs(values[1] - values[0]) < 0.05, (backend.name, frame, change, values)
                assert np.all(np.isfinite(values))


def test_fiducial_parameters_use_the_backend():
    for backend in BACKENDS:
        for module in (Relative_22_H1_frame, Relative_22_geocent_time):
            fiducial = module.Set_Fiducial_parameters(
                fiducial_parameters=PARAMETERS,
                priors={},
                waveform_backend=backend.name,
                **likelihood_arguments()
            )
            assert fiducial.waveform_backend.name == backend.name


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            try:
                function()
                print("passed:", name)
            except unittest.SkipTest as reason:
                print(f"skipped: {name}, {reason}")
