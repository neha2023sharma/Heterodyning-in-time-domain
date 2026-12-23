#!/usr/bin/env python
# coding: utf-8
"""
Relative binning in time domain with higher modes (approximant - IMRPhenomTHM).

The ratio of the target to the fiducial waveform is interpolated separately for each
mode h_lm, following the mode-by-mode relative binning of Leslie, Dai and Pratten
(https://arxiv.org/abs/2109.09872) and https://github.com/bilby-dev/bilby/pull/1191.
The bins are set up as in RelativeBinningLikelihood22, and `frame` has the same meaning.
"""
import numpy as np
import lal
import lalsimulation as ls
from bilby.gw.conversion import chirp_mass_and_mass_ratio_to_component_masses
from exact import ExactLikelihoodTimeDomain
from relative_binning import RelativeBinningLikelihood22
from Spline_summary_data import (
    compute_spline_summary_data_modes,
    set_amplitude_floor,
    warn_if_template_starts_in_segment,
    warn_if_waveform_starts_in_segment,
)


def get_safe_fiducial_parameters(parameters, maximum_mass_ratio=0.99):
    """
    Return fiducial parameters for which no mode vanishes, so that the ratio to each fiducial mode is smooth.

    The modes with odd m are zero for equal masses and equal spins, so the mass ratio is
    limited to `maximum_mass_ratio` at the same chirp mass. The amplitude of the (2, 1) mode
    can also cross zero during the inspiral if the spins are different, so both spins are set
    to the effective spin.
    """
    safe_parameters = parameters.copy()
    mass_ratio = min(parameters["mass_ratio"], maximum_mass_ratio)
    chi_eff = (parameters["chi_1"] + mass_ratio * parameters["chi_2"]) / (1 + mass_ratio)
    safe_parameters.update(mass_ratio=mass_ratio, chi_1=chi_eff, chi_2=chi_eff)
    return safe_parameters


class RelativeBinningLikelihoodHM(RelativeBinningLikelihood22):
    """
    Time-domain relative-binning likelihood with higher modes.

    Parameters
    ----------
    modes_to_activate : list of tuples, optional (default=[(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)])
        List of (l, m) modes with m > 0 to include. The modes (l, -m) are always included as well.

    See RelativeBinningLikelihood22 for the other parameters. There is no `waveform_backend`: the separate modes come
    from the modified lalsimulation, so the injection does too.
    """

    def __init__(
        self,
        time,
        Detectors_list,
        fiducial_parameters,
        injection_parameters,
        Data_list,
        x,
        y,
        Noise,
        fmin=10,
        fref=10,
        epsilon_array_per_detector={
            "H1": np.array([1.0, 0.5]),
            "L1": np.array([1.0, 0.5]),
            "V1": np.array([1.0, 0.5]),
        },
        spacing=np.array([4, 8, 100]),
        spacing_times=np.array([0.02, 0.05]),
        time_split_per_detector={"H1": -0.02, "L1": -0.02, "V1": -0.02},
        priors=None,
        frame="geocent",
        spline_degree=3,
        modes_to_activate=[(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)],
    ):
        self.modes_to_activate = [tuple(mode) for mode in modes_to_activate]
        self.sign_minus_m = np.array([(-1) ** l for l, _ in self.modes_to_activate])
        self.create_lalparams_with_modes()
        super().__init__(
            time,
            Detectors_list,
            fiducial_parameters,
            injection_parameters,
            Data_list,
            x,
            y,
            Noise,
            fmin=fmin,
            fref=fref,
            epsilon_array_per_detector=epsilon_array_per_detector,
            spacing=spacing,
            spacing_times=spacing_times,
            time_split_per_detector=time_split_per_detector,
            priors=priors,
            frame=frame,
            spline_degree=spline_degree,
            waveform_backend="lalsimulation",
        )

    # The polarizations with all the modes are those of the exact likelihood
    waveform = ExactLikelihoodTimeDomain.waveform

    def create_lalparams_with_modes(self):
        """
        Sets the LAL dictionary with the modes (l, m) only.
        """
        ModeArray = ls.SimInspiralCreateModeArray()
        for l, m in self.modes_to_activate:
            ls.SimInspiralModeArrayActivateMode(ModeArray, l, m)
        self.lalParams_positive_m = lal.CreateDict()
        ls.SimInspiralWaveformParamsInsertModeArray(self.lalParams_positive_m, ModeArray)

    # LAL dictionaries cannot be pickled, which sampling with several processes can require
    def __getstate__(self):
        state = self.__dict__.copy()
        del state["lalParams_positive_m"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.create_lalparams_with_modes()

    def waveform_lm_modes(self, parameters, Time_array, dT=1 / 4096.0, truncate=True):
        """
        Computes time-domain modes hlm (approximant - IMRPhenomTHM).

        Parameters
        ----------
        parameters : dict
            A dictionary containing the parameters of binary system.
        Time_array : 1D array
            A numpy array of time points at which the modes are to be computed.
        truncate : bool, optional (default=True)
            If True, the modes are zero before the 22 mode reaches fmin and after the end of the ringdown.

        Returns
        -------
        hlm : 2D array
            Modes in the order of modes_to_activate, of shape (number of modes, number of times)
        """
        m1, m2 = chirp_mass_and_mass_ratio_to_component_masses(
            parameters["chirp_mass"], parameters["mass_ratio"]
        )
        Time_array_lal_sequence = lal.CreateREAL8Sequence(len(Time_array))
        Time_array_lal_sequence.data = Time_array / ((m1 + m2) * lal.MTSUN_SI)
        generate_modes = (
            ls.SimIMRPhenomTHM_Modes_neha_truncate
            if truncate
            else ls.SimIMRPhenomTHM_Modes_neha
        )
        modes = generate_modes(
            m1 * lal.MSUN_SI,
            m2 * lal.MSUN_SI,
            parameters["chi_1"],
            parameters["chi_2"],
            parameters["luminosity_distance"] * 1e6 * lal.PC_SI,
            dT,
            self.fmin,
            self.fref,
            parameters["phase"],
            Time_array_lal_sequence,
            self.lalParams_positive_m,
        )
        hlm = np.empty((len(self.modes_to_activate), len(Time_array)), dtype=complex)
        mode = modes
        while mode is not None:
            hlm[self.modes_to_activate.index((mode.l, mode.m))] = mode.mode.data.data
            mode = mode.next
        return hlm

    def time_shift(self, parameters, detector):
        """
        Time of arrival in a detector minus the time of the injection in H1 or at the geocentre, depending on the frame.
        """
        return (
            self._time_delay(parameters, detector)
            + parameters[self._time_key]
            - self.injection_parameters[self._time_key]
        )

    def Summary_data(self):
        """
        Computes fiducial modes and summary data. This needs to be calculated only once per PE.
        See Spline_summary_data.py for the definitions.
        """
        self.Summary_data_dict = {}
        self.hlm_fiducial = {}
        self.hlm_fiducial_on_edge = {}
        for k, det in self.Detectors_list.items():
            warn_if_waveform_starts_in_segment(self.h_injection[k], self.fmin, k)
            hlm_fiducial = self.waveform_lm_modes(
                get_safe_fiducial_parameters(self.fiducial_parameters),
                self.Time_array_per_detector[k]
                - self.time_shift(self.fiducial_parameters, det),
                truncate=False,
            )
            self.hlm_fiducial[k] = np.array([set_amplitude_floor(h) for h in hlm_fiducial])
            self.hlm_fiducial_on_edge[k] = self.hlm_fiducial[k][:, self.bin_edge_index[k]]
            self.Summary_data_dict[k] = compute_spline_summary_data_modes(
                self.hlm_fiducial[k],
                self.data_times_C_inv[k],
                lambda matrix: self.Inner_product_C_inv_vector(
                    self.x[k], self.y[k], matrix
                ),
                self.bin_edge_index[k],
                self.spline_degree,
            )

    def log_likelihood_ratio(self, parameters=None, **keywords):
        """
        Computes Relative Binning log likelihood using summary data and the ratio of each target mode to the fiducial mode.
        """
        parameters = self._get_parameters(parameters, keywords)
        Y_lm, Y_l_minus_m = (
            np.array(
                [
                    lal.SpinWeightedSphericalHarmonic(
                        parameters["theta_jn"],
                        np.pi / 2 - parameters["phase"],
                        -2,
                        l,
                        sign * m,
                    )
                    for l, m in self.modes_to_activate
                ]
            )
            for sign in (1, -1)
        )
        log_like = 0
        for k, det in self.Detectors_list.items():
            hlm = self.waveform_lm_modes(
                parameters,
                self.time_on_edge[k] - self.time_shift(parameters, det),
            )
            warn_if_template_starts_in_segment(self, hlm, parameters, k)
            F_plus, F_cross = self._antenna_pattern(parameters, det)
            # The signal is F_plus h_plus + F_cross h_cross = Re[(F_plus + i F_cross) (h_plus - i h_cross)], with
            # h_plus - i h_cross = sum_lm Y_lm h_lm + Y_l-m h_l-m and h_l-m = (-1)^l conj(h_lm),
            # which is Re[sum_lm G_lm h_lm]
            F = F_plus + 1j * F_cross
            G_lm = F * Y_lm + self.sign_minus_m * np.conjugate(F * Y_l_minus_m)
            z = (G_lm[:, None] * hlm / self.hlm_fiducial_on_edge[k]).ravel()
            w = np.concatenate((z.real, z.imag))
            D, S = self.Summary_data_dict[k]
            log_like += np.dot(D, w) - 0.5 * np.dot(w, np.dot(S, w))
        return log_like


class RelativeBinningTimeDomainHMGeocentTimeFrame(RelativeBinningLikelihoodHM):
    """RelativeBinningLikelihoodHM(frame='geocent')."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("frame", "geocent")
        super().__init__(*args, **kwargs)


class RelativeBinningTimeDomainHMH1detectorframe(RelativeBinningLikelihoodHM):
    """RelativeBinningLikelihoodHM(frame='H1')."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("frame", "H1")
        super().__init__(*args, **kwargs)
