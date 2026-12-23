import pickle
import unittest

import numpy as np
from bilby.gw.conversion import chirp_mass_and_mass_ratio_to_component_masses
from heterodyning_td.source import get_mode_array, phenomt_binary_black_hole, phenomt_binary_black_hole_modes
from heterodyning_td.utils import spin_weighted_spherical_harmonic
from heterodyning_td.waveform_backends import get_waveform_backend

from .utils import ALL_MODES, PARAMETERS, get_waveform_generator

TIMES = np.arange(-1.5, 0.5, 1 / 4096)
MASS_1, MASS_2 = chirp_mass_and_mass_ratio_to_component_masses(28.0, 0.8)
SOURCE_PARAMETERS = dict(
    mass_1=MASS_1, mass_2=MASS_2, chi_1=0.3, chi_2=-0.2, luminosity_distance=400.0, theta_jn=0.7, phase=1.1
)


class TestSourceModels(unittest.TestCase):
    def assertSameWaveform(self, one, other, tolerance=1e-10):
        np.testing.assert_allclose(one, other, rtol=0, atol=tolerance * np.max(np.abs(other)))

    def test_modes_add_up_to_polarizations(self):
        for approximant, modes in (
            ("IMRPhenomT", [(2, 2)]), ("IMRPhenomTHM", ALL_MODES), ("IMRPhenomTHM", [(3, 3)])
        ):
            arguments = dict(SOURCE_PARAMETERS, waveform_approximant=approximant, mode_array=modes)
            polarizations = phenomt_binary_black_hole(TIMES, **arguments)
            hlm = phenomt_binary_black_hole_modes(TIMES, **arguments)
            self.assertEqual(list(hlm), modes)
            strain = 0
            for (ell, m), h in hlm.items():
                Y_lm, Y_lminusm = (
                    spin_weighted_spherical_harmonic(0.7, np.pi / 2 - 1.1, ell, sign * m) for sign in (1, -1)
                )
                strain = strain + Y_lm * h + Y_lminusm * (-1) ** ell * np.conj(h)
            self.assertSameWaveform(polarizations["plus"] - 1j * polarizations["cross"], strain)

    def test_22_mode_is_the_same_in_both_approximants(self):
        one = phenomt_binary_black_hole_modes(TIMES, **SOURCE_PARAMETERS, waveform_approximant="IMRPhenomT")
        other = phenomt_binary_black_hole_modes(TIMES, **SOURCE_PARAMETERS)
        self.assertSameWaveform(one[2, 2], other[2, 2])

    def test_peak_is_at_time_zero(self):
        h22 = phenomt_binary_black_hole_modes(TIMES, **SOURCE_PARAMETERS)[2, 2]
        self.assertLess(abs(TIMES[np.argmax(np.abs(h22))]), 2 / 4096)

    def test_truncation(self):
        arguments = dict(SOURCE_PARAMETERS, minimum_frequency=30.0, reference_frequency=30.0)
        truncated = phenomt_binary_black_hole_modes(TIMES, truncate=True, **arguments)
        full = phenomt_binary_black_hole_modes(TIMES, truncate=False, **arguments)
        for mode in ALL_MODES:
            nonzero = truncated[mode] != 0
            self.assertEqual(truncated[mode][0], 0)
            self.assertNotEqual(full[mode][0], 0)
            np.testing.assert_array_equal(truncated[mode][nonzero], full[mode][nonzero])

    def test_times_in_any_order(self):
        order = np.random.default_rng(0).permutation(len(TIMES))
        shuffled = phenomt_binary_black_hole(TIMES[order], **SOURCE_PARAMETERS)["plus"]
        self.assertSameWaveform(shuffled, phenomt_binary_black_hole(TIMES, **SOURCE_PARAMETERS)["plus"][order])

    def test_odd_modes_vanish_for_equal_objects(self):
        parameters = dict(SOURCE_PARAMETERS, mass_1=30.0, mass_2=30.0, chi_1=0.1, chi_2=0.1)
        hlm = phenomt_binary_black_hole_modes(TIMES, **parameters)
        for mode in ((2, 1), (3, 3), (5, 5)):
            self.assertLess(np.max(np.abs(hlm[mode])), 1e-10 * np.max(np.abs(hlm[2, 2])))

    def test_exchange_of_objects(self):
        swapped = dict(SOURCE_PARAMETERS, mass_1=MASS_2, mass_2=MASS_1, chi_1=-0.2, chi_2=0.3)
        self.assertSameWaveform(
            phenomt_binary_black_hole_modes(TIMES, **swapped)[2, 2],
            phenomt_binary_black_hole_modes(TIMES, **SOURCE_PARAMETERS)[2, 2],
            tolerance=1e-8,
        )

    def test_waveform_generator_uses_sampled_parameters(self):
        polarizations = get_waveform_generator(ALL_MODES).strain_at_times(TIMES, PARAMETERS)
        expected = phenomt_binary_black_hole(
            TIMES, **SOURCE_PARAMETERS, minimum_frequency=10.0, reference_frequency=20.0
        )
        for mode in ("plus", "cross"):
            self.assertSameWaveform(polarizations[mode], expected[mode])

    def test_backend_can_be_pickled(self):
        backend = get_waveform_backend("phenomxpy")
        self.assertEqual(pickle.loads(pickle.dumps(backend)).name, "phenomxpy")

    def test_invalid_arguments_raise(self):
        for arguments in (
            dict(waveform_approximant="IMRPhenomD"),
            dict(waveform_approximant="IMRPhenomT", mode_array=[(3, 3)]),
            dict(mode_array=[(3, 2)]),
            dict(mode_array=[]),
            dict(waveform_backend="other"),
            dict(fmin=20),
        ):
            with self.assertRaises(ValueError):
                phenomt_binary_black_hole(TIMES, **SOURCE_PARAMETERS, **arguments)

    def test_mode_array(self):
        self.assertEqual(get_mode_array("IMRPhenomT"), [(2, 2)])
        self.assertEqual(get_mode_array("IMRPhenomTHM"), ALL_MODES)
        self.assertEqual(get_mode_array("IMRPhenomTHM", [[2, 2], [2, -2], [3, 3]]), [(2, 2), (3, 3)])


def lalsimulation_backend_is_available():
    try:
        get_waveform_backend("lalsimulation")
    except ImportError:
        return False
    return True


@unittest.skipUnless(lalsimulation_backend_is_available(), "needs the modified lalsuite")
class TestLALSimulationBackend(unittest.TestCase):
    def assertBackendsAgree(self, source_model, **arguments):
        """The end of the waveform can differ by some samples, where the signal is negligible"""
        one, other = (
            source_model(TIMES, **SOURCE_PARAMETERS, **arguments, waveform_backend=backend)
            for backend in ("lalsimulation", "phenomxpy")
        )
        self.assertEqual(list(one), list(other))
        for key in one:
            np.testing.assert_allclose(one[key], other[key], rtol=0, atol=1e-3 * np.max(np.abs(other[key])))

    def test_polarizations_agree_with_phenomxpy(self):
        for approximant in ("IMRPhenomT", "IMRPhenomTHM"):
            self.assertBackendsAgree(phenomt_binary_black_hole, waveform_approximant=approximant)

    def test_modes_agree_with_phenomxpy(self):
        for approximant in ("IMRPhenomT", "IMRPhenomTHM"):
            for truncate in (True, False):
                self.assertBackendsAgree(
                    phenomt_binary_black_hole_modes, waveform_approximant=approximant, truncate=truncate
                )

    def test_times_in_any_order(self):
        # Some of the times are before the start of the waveform
        arguments = dict(
            SOURCE_PARAMETERS, minimum_frequency=30.0, reference_frequency=30.0, waveform_backend="lalsimulation"
        )
        order = np.random.default_rng(0).permutation(len(TIMES))
        ordered = phenomt_binary_black_hole(TIMES, **arguments)["plus"]
        self.assertEqual(ordered[0], 0)
        np.testing.assert_array_equal(phenomt_binary_black_hole(TIMES[order], **arguments)["plus"], ordered[order])

    def test_can_be_pickled(self):
        backend = pickle.loads(pickle.dumps(get_waveform_backend("lalsimulation")))
        self.assertEqual(backend.name, "lalsimulation")


if __name__ == "__main__":
    unittest.main()
