"""
Relative binning (heterodyning) in the time domain, see https://arxiv.org/abs/2601.11239.
"""
import numpy as np
from bilby.core.utils import logger
from bilby.gw.conversion import (
    chirp_mass_and_mass_ratio_to_component_masses,
    component_masses_to_chirp_mass,
)
from scipy.optimize import differential_evolution

from ..detector import get_antenna_response, get_times_from_peak
from ..eob import EOB_MODES, PRECESSING_EOB_MODES, TIDAL_EOB_MODES
from ..source import (
    CO_PRECESSING_APPROXIMANTS,
    PRECESSING_APPROXIMANTS,
    SCALED_MODE_APPROXIMANTS,
    get_mode_array,
    phenomt_binary_black_hole_modes,
)
from ..surrogates import PRECESSING_SURROGATE_MODES, SURROGATE_MODES
from ..utils import spin_weighted_spherical_harmonic
from .base import TimeDomainGravitationalWaveTransient
from .summary_data import compute_spline_summary_data_modes, set_amplitude_floor

# Default bins of each waveform, see the note on bins in docs/usage.md
_WIDE_BINS = dict(epsilon=(1.0, 0.5), spacing=(4, 8, 100), spacing_times=(0.02, 0.05))
_MEDIUM_BINS = dict(epsilon=(0.6, 0.6), spacing=(1, 5, 100), spacing_times=(0.03, 0.1))
# The modes of NRSur7dq4 and SEOBNRv5PHM oscillate at the orbital frequency, which needs several bins per orbit
_NARROW_INSPIRAL_BINS = dict(epsilon=(0.2, 0.2), spacing=(1, 5, 100), spacing_times=(0.03, 0.1))
DEFAULT_BINS = {
    "IMRPhenomT": _WIDE_BINS,
    "IMRPhenomTHM": _WIDE_BINS,
    "IMRPhenomTP": _MEDIUM_BINS,
    "IMRPhenomTPHM": _MEDIUM_BINS,
    **{approximant: _MEDIUM_BINS for approximant in (*SURROGATE_MODES, *EOB_MODES, *TIDAL_EOB_MODES)},
    **{approximant: _NARROW_INSPIRAL_BINS for approximant in (*PRECESSING_SURROGATE_MODES, *PRECESSING_EOB_MODES)},
}
# The precessing waveforms of lalsimulation are not smooth and need narrower bins
PRECESSING_LALSIMULATION_BINS = dict(epsilon=(0.5, 0.1), spacing=(1, 5, 100), spacing_times=(0.03, 0.1))


class RelativeBinningTimeDomainGravitationalWaveTransient(TimeDomainGravitationalWaveTransient):
    """
    A time-domain gravitational-wave transient likelihood object which uses relative
    binning (heterodyning) to calculate a fast likelihood

    The ratio of each mode to that of a fiducial waveform is evaluated at the edges of
    time bins and interpolated with splines, see https://arxiv.org/abs/2601.11239 and
    https://arxiv.org/abs/2109.09872. For precessing spins the modes are those in the
    co-precessing frame. For surrogates and effective-one-body waveforms, the modes with
    the same m are summed and have one ratio.

    Parameters
    ==========
    interferometers: bilby.gw.detector.InterferometerList
        The interferometers, which contain the data and power spectral densities
    waveform_generator: heterodyning_td.waveform_generator.TimeDomainWaveformGenerator
        The waveform generator
    fiducial_parameters: dict, optional
        Parameters of the fiducial waveform. If not given, they are drawn from the
        prior.
    parameter_bounds: dict, optional
        Bounds (lists) of the parameters to be updated. The default is those of the
        priors.
    maximization_kwargs: dict, optional
        Additional arguments of :code:`scipy.optimize.differential_evolution`
    update_fiducial_parameters: bool, optional
        Whether to update the fiducial parameters by maximizing the exact likelihood
    parameters_to_be_updated: list, optional
        Parameters over which the likelihood is maximized
    chi: float, optional
        Tunable parameter which scales the differential phase change used to set up
        the bins
    epsilon: (array_like, dict), optional
        Differential phase change in each bin of the inspiral, before and after
        :code:`time_split`. The defaults of epsilon, spacing and spacing_times depend
        on the waveform, see :code:`DEFAULT_BINS` and docs/usage.md.
    time_split: (float, dict), optional
        Time relative to the peak, in seconds, at which epsilon changes
    spacing: array_like, optional
        Number of samples in each bin after the peak: before, between and after
        the two :code:`spacing_times`
    spacing_times: array_like, optional
        Times relative to the peak, in seconds, at which the spacing changes
    spline_degree: int, optional
        Degree of the splines, from 1 (linear) to 5

    See :code:`TimeDomainGravitationalWaveTransient` for the other parameters. The
    arguments epsilon and time_split can also be dictionaries labelled by the names of
    the interferometers.
    """

    def __init__(
        self,
        interferometers,
        waveform_generator,
        fiducial_parameters=None,
        parameter_bounds=None,
        maximization_kwargs=None,
        update_fiducial_parameters=False,
        parameters_to_be_updated=("chirp_mass", "mass_ratio"),
        noise_covariances=None,
        distance_marginalization=False,
        priors=None,
        distance_marginalization_lookup_table=None,
        reference_frame="sky",
        time_reference="geocenter",
        chi=1,
        epsilon=None,
        time_split=-0.02,
        spacing=None,
        spacing_times=None,
        spline_degree=3,
    ):
        super().__init__(
            interferometers=interferometers,
            waveform_generator=waveform_generator,
            noise_covariances=noise_covariances,
            distance_marginalization=distance_marginalization,
            priors=priors,
            distance_marginalization_lookup_table=distance_marginalization_lookup_table,
            reference_frame=reference_frame,
            time_reference=time_reference,
        )
        waveform_arguments = self.waveform_generator.waveform_arguments
        self._approximant = waveform_arguments.get("waveform_approximant", "IMRPhenomTHM")
        self.precessing = self._approximant in PRECESSING_APPROXIMANTS
        self.modes = get_mode_array(self._approximant, waveform_arguments.get("mode_array"))
        # The modes with m = 0 are only added once
        self._sign_minus_m = np.array([[(-1) ** ell if m > 0 else 0] for ell, m in self.modes])
        # Scaled fiducial modes only depend on m, and each is used for the sum of the modes with that m
        self._uses_scaled_modes = self._approximant in SCALED_MODE_APPROXIMANTS
        orders = [m for _, m in self.modes]
        self._fiducial_orders = list(dict.fromkeys(orders))
        self._sum_over_ell = np.array([[float(m == order) for m in orders] for order in self._fiducial_orders])
        self.gamma = np.array([5 / 8, 3 / 8, 1 / 4, -3 / 8])
        self.chi = chi
        default_bins = DEFAULT_BINS[self._approximant]
        if self.precessing and waveform_arguments.get("waveform_backend") == "lalsimulation":
            default_bins = PRECESSING_LALSIMULATION_BINS
        self.epsilon = default_bins["epsilon"] if epsilon is None else epsilon
        self.time_split = time_split
        self.spacing = default_bins["spacing"] if spacing is None else spacing
        self.spacing_times = default_bins["spacing_times"] if spacing_times is None else spacing_times
        self.spline_degree = spline_degree
        self._warned_about_template_start = False
        self._warn_if_bins_are_too_wide()

        if fiducial_parameters is None:
            if priors is None:
                raise ValueError("Either fiducial_parameters or priors must be given.")
            logger.info("Drawing fiducial parameters from prior.")
            fiducial_parameters = priors.sample()
        self.fiducial_parameters = fiducial_parameters.copy()
        if self.distance_marginalization:
            self.fiducial_parameters["luminosity_distance"] = self._ref_dist
        self.parameters_to_be_updated = list(parameters_to_be_updated)
        if update_fiducial_parameters:
            if parameter_bounds is not None:
                bounds = [parameter_bounds[key] for key in self.parameters_to_be_updated]
            elif priors is not None:
                logger.info("No parameter bounds were given. Using priors instead.")
                bounds = [[priors[key].minimum, priors[key].maximum] for key in self.parameters_to_be_updated]
            else:
                raise ValueError("Updating the fiducial parameters needs parameter_bounds or priors.")
            self.fiducial_parameters = self.find_maximum_likelihood_parameters(
                bounds, maximization_kwargs=maximization_kwargs
            )
        self.set_up_fiducial_waveforms()

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(interferometers={self.interferometers},\n"
            f"\twaveform_generator={self.waveform_generator},\n"
            f"\tfiducial_parameters={self.fiducial_parameters})"
        )

    def _warn_if_bins_are_too_wide(self):
        """
        The precessing waveforms of lalsimulation are not smooth and need narrower bins, see docs/usage.md
        """
        backend = self.waveform_generator.waveform_arguments.get("waveform_backend")
        if not (self.precessing and backend == "lalsimulation"):
            return
        epsilons = self.epsilon.values() if isinstance(self.epsilon, dict) else [self.epsilon]
        if self.spacing[0] > 1 or max(np.max(epsilon) for epsilon in epsilons) > 0.5:
            logger.warning(
                f"{self._approximant} with lalsimulation needs more bins than the current setting. The error of the "
                "log likelihood can be above 0.1 near the maximum. Use the default bins or "
                "narrower ones, or the phenomxpy backend."
            )

    def set_up_fiducial_waveforms(self):
        """
        Compute the bins, fiducial waveforms and summary data for the fiducial parameters
        """
        parameters = self._get_parameters_with_sky_frame(self.fiducial_parameters)
        self.bin_edge_indices = dict()
        self.fiducial_waveform_points = dict()
        self.summary_data = dict()
        for interferometer in self.interferometers:
            name = interferometer.name
            self.bin_edge_indices[name] = self.setup_bins(interferometer, parameters)
            self._warn_if_signal_starts_in_segment(interferometer, parameters)
            fiducial_waveform = self.compute_fiducial_waveform(interferometer, parameters)
            self.fiducial_waveform_points[name] = fiducial_waveform[..., self.bin_edge_indices[name]]
            self.summary_data[name] = self.compute_summary_data(interferometer, fiducial_waveform)
        logger.info(f"Fiducial log likelihood ratio: {self.log_likelihood_ratio(self.fiducial_parameters):.2f}")

    def _get_parameters_with_sky_frame(self, parameters):
        parameters = parameters.copy()
        parameters.update(self.get_sky_frame_parameters(parameters))
        return parameters

    # Fiducial parameters

    def exact_log_likelihood_ratio(self, parameters):
        """
        Compute the log likelihood ratio without relative binning

        Parameters
        ==========
        parameters: dict
            Parameters of the signal

        Returns
        =======
        float: The log likelihood ratio
        """
        parameters = self._get_parameters_with_sky_frame(parameters)
        total_snrs = self._CalculatedSNRs()
        for interferometer in self.interferometers:
            d_inner_h, h_inner_h = TimeDomainGravitationalWaveTransient.calculate_inner_products(
                self, interferometer, parameters
            )
            total_snrs += self._CalculatedSNRs(d_inner_h=d_inner_h, optimal_snr_squared=h_inner_h)
        return float(self.compute_log_likelihood_from_snrs(total_snrs, parameters=parameters))

    def find_maximum_likelihood_parameters(self, parameter_bounds, iterations=5, maximization_kwargs=None):
        """
        Maximize the exact likelihood over :code:`parameters_to_be_updated`

        Parameters
        ==========
        parameter_bounds: list
            Minimum and maximum of each parameter
        iterations: int, optional
            Maximum number of times that the likelihood is maximized
        maximization_kwargs: dict, optional
            Additional arguments of :code:`scipy.optimize.differential_evolution`

        Returns
        =======
        dict: The updated fiducial parameters
        """
        if maximization_kwargs is None:
            maximization_kwargs = dict()
        parameters = self.fiducial_parameters.copy()
        old_ln_likelihood = self.exact_log_likelihood_ratio(parameters)
        logger.info(f"Fiducial ln likelihood ratio: {old_ln_likelihood:.2f}")
        for iteration in range(iterations):
            logger.info(f"Optimizing fiducial parameters. Iteration : {iteration + 1}")
            result = differential_evolution(
                self.lnlike_scipy_maximize,
                bounds=parameter_bounds,
                x0=[parameters[key] for key in self.parameters_to_be_updated],
                **maximization_kwargs,
            )
            parameters.update(zip(self.parameters_to_be_updated, map(float, result.x)))
            new_ln_likelihood = self.exact_log_likelihood_ratio(parameters)
            logger.info(f"Fiducial ln likelihood ratio: {new_ln_likelihood:.2f}")
            if np.abs(new_ln_likelihood - old_ln_likelihood) < 0.1:
                break
            old_ln_likelihood = new_ln_likelihood
        return parameters

    def lnlike_scipy_maximize(self, parameter_list):
        """
        Negative exact log likelihood ratio for a list of the parameters to be updated
        """
        parameters = {**self.fiducial_parameters, **dict(zip(self.parameters_to_be_updated, parameter_list))}
        return -self.exact_log_likelihood_ratio(parameters)

    # Bins

    def setup_bins(self, interferometer, parameters):
        """
        Set up the time bins of an interferometer, which cover the full data segment

        Parameters
        ==========
        interferometer: bilby.gw.detector.Interferometer
            The interferometer
        parameters: dict
            Fiducial parameters, including ra, dec and geocent_time

        Returns
        =======
        array_like: Indices of the bin edges in the time array
        """
        times = get_times_from_peak(interferometer, parameters)
        peak_index = int(round(-times[0] * interferometer.sampling_frequency))
        if not 2 <= peak_index < len(times):
            raise ValueError(f"The fiducial signal does not peak inside the data segment of {interferometer.name}.")
        times = (np.arange(len(times)) - peak_index) / interferometer.sampling_frequency
        name = interferometer.name
        epsilon = self.epsilon[name] if isinstance(self.epsilon, dict) else self.epsilon
        time_split = self.time_split[name] if isinstance(self.time_split, dict) else self.time_split

        inspiral_edges = self._setup_inspiral_bins(times[:peak_index], time_split, epsilon)
        number_of_samples = len(times)
        # Index of the first sample after each of the spacing times
        first, second = (
            np.where(times > time)[0][0] if times[-1] > time else number_of_samples
            for time in self.spacing_times
        )
        bin_edge_indices = np.concatenate(
            (
                inspiral_edges,
                np.arange(peak_index - 1, first, self.spacing[0])[1:],
                np.arange(first, second, self.spacing[1])[1:],
                np.arange(second, number_of_samples, self.spacing[2])[1:],
            ),
            dtype=int,
        )
        if bin_edge_indices[-1] != number_of_samples - 1:
            bin_edge_indices = np.append(bin_edge_indices, number_of_samples - 1)
        logger.debug(f"Set up {len(bin_edge_indices) - 1} bins for {name}")
        return bin_edge_indices

    def _setup_inspiral_bins(self, times, time_split, epsilon):
        """
        Bin edges for the inspiral, following https://arxiv.org/abs/1806.08792 with
        the criterion for the time domain derived in https://arxiv.org/abs/2601.11239
        """
        absolute_times = np.abs(times)
        d_alpha = np.array([
            2 * np.pi * self.chi / (np.min(absolute_times) if gamma < 0 else np.max(absolute_times)) ** gamma
            for gamma in self.gamma
        ])
        d_phi = np.sum(np.sign(self.gamma) * d_alpha * absolute_times[:, None] ** self.gamma, axis=1)

        before_split = times <= time_split
        bin_edge_indices = []
        for region, offset, region_epsilon in zip(
            (d_phi[before_split], d_phi[~before_split]), (0, np.sum(before_split)), epsilon
        ):
            if len(region) == 0:
                raise ValueError(f"There are no samples on one side of time_split={time_split} s before the peak.")
            d_phi_from_start = region - region[0]
            number_of_bins = max(int(abs(d_phi_from_start[-1] / region_epsilon)), 1)
            for i in range(number_of_bins + 1):
                indices = np.where(d_phi_from_start >= (i / number_of_bins) * d_phi_from_start[-1])[0]
                bin_edge_indices.append((indices[-1] if len(indices) > 0 else 0) + offset)
        return np.unique(bin_edge_indices)

    # Waveforms and summary data

    def compute_fiducial_waveform(self, interferometer, parameters):
        """
        Compute the fiducial modes, which are not truncated, at the times of the data

        For precessing spins they are computed from the spin components along the orbital
        angular momentum.

        Parameters
        ==========
        interferometer: bilby.gw.detector.Interferometer
            The interferometer
        parameters: dict
            Fiducial parameters, including ra, dec and geocent_time

        Returns
        =======
        array_like: The fiducial modes, of shape (number of modes, number of times). With
            :code:`get_scaled_modes` there is one for each m.
        """
        times = get_times_from_peak(interferometer, parameters)
        source_parameters = self.waveform_generator.get_source_parameters(parameters)
        if self._uses_scaled_modes:
            waveform_arguments = dict(self.waveform_generator.waveform_arguments, mode_array=[(2, 2)])
            h22 = self.waveform_generator.mode_source_model(
                times, **source_parameters, truncate=False, **waveform_arguments
            )[2, 2]
            return get_scaled_modes(h22[0] if self.precessing else h22, self._fiducial_orders)
        if self.precessing:
            waveform_arguments = dict(
                self.waveform_generator.waveform_arguments,
                waveform_approximant=CO_PRECESSING_APPROXIMANTS[self._approximant],
            )
            modes = phenomt_binary_black_hole_modes(
                times,
                **get_safe_fiducial_parameters(get_aligned_spin_parameters(source_parameters)),
                truncate=False,
                **waveform_arguments,
            )
        else:
            if self.modes != [(2, 2)]:
                source_parameters = get_safe_fiducial_parameters(source_parameters)
            modes = self.waveform_generator.modes_at_times(times, source_parameters, truncate=False)
        return np.array([set_amplitude_floor(modes[mode]) for mode in self.modes])

    def compute_summary_data(self, interferometer, fiducial_waveform):
        """
        Compute the summary data of an interferometer

        Parameters
        ==========
        interferometer: bilby.gw.detector.Interferometer
            The interferometer
        fiducial_waveform: array_like
            The output of :code:`compute_fiducial_waveform`

        Returns
        =======
        tuple: The summary data, see :code:`heterodyning_td.likelihood.summary_data`
        """
        name = interferometer.name
        return compute_spline_summary_data_modes(
            fiducial_waveform,
            self.weighted_data[name],
            self.noise_covariances[name].inverse_product,
            self.bin_edge_indices[name],
            self.spline_degree,
        )

    def compute_modes_at_bin_edges(self, interferometer, parameters):
        """
        Compute the modes of the signal at the bin edges

        Parameters
        ==========
        interferometer: bilby.gw.detector.Interferometer
            The interferometer
        parameters: dict
            Parameters of the signal, including ra, dec and geocent_time

        Returns
        =======
        array_like: The modes, of shape (number of modes, number of bin edges). For precessing
            spins it is (number of modes, 3, number of bin edges), with the rows described in
            :code:`heterodyning_td.source.phenomtp_binary_black_hole_modes`.
        """
        modes = self._evaluate_waveform(
            self.waveform_generator.modes_at_times, interferometer, parameters, self.bin_edge_indices
        )
        modes = np.array([modes[mode] for mode in self.modes])
        self._warn_if_template_starts_in_segment(
            modes if modes.ndim == 2 else modes[:, 0], interferometer, parameters
        )
        return modes

    def _warn_if_signal_starts_in_segment(self, interferometer, parameters):
        times = get_times_from_peak(interferometer, parameters)[:1]
        modes = self.waveform_generator.modes_at_times(times, parameters)
        if not any(np.any(mode) for mode in modes.values()):
            logger.warning(
                f"The fiducial waveform reaches its minimum frequency inside the data segment of "
                f"{interferometer.name} and is zero before that. Relative binning is inaccurate at this step; "
                "use a smaller minimum_frequency in the waveform arguments or a shorter segment."
            )

    def _warn_if_template_starts_in_segment(self, modes, interferometer, parameters):
        # Modes that vanish at all the bin edges, such as those with odd m for equal masses, are not a late start
        if self._warned_about_template_start or modes[0, 0] != 0 or modes[:, 0].any() or not modes.any():
            return
        self._warned_about_template_start = True
        logger.warning(
            f"A template reaches its minimum frequency inside the data segment of {interferometer.name} and is "
            f"zero before that. ln L is inaccurate for such templates; use a smaller minimum_frequency in the "
            f"waveform arguments or a shorter segment. This warning is given once. Parameters: {parameters}"
        )

    # Likelihood

    def calculate_inner_products(self, interferometer, parameters):
        """
        Compute the inner products of an interferometer from the summary data

        See :code:`TimeDomainGravitationalWaveTransient.calculate_inner_products`.
        """
        D, S = self.summary_data[interferometer.name]
        hlm = self.compute_modes_at_bin_edges(interferometer, parameters)
        f_plus, f_cross = get_antenna_response(interferometer, parameters)
        if self.precessing:
            # Factors at the bin edges that take the place of the spherical harmonics
            hlm, Y_lm, Y_lminusm = hlm.transpose(1, 0, 2)
        else:
            Y_lm, Y_lminusm = (
                np.array([
                    [spin_weighted_spherical_harmonic(
                        parameters["theta_jn"], np.pi / 2 - parameters["phase"], ell, sign * m
                    )]
                    for ell, m in self.modes
                ])
                for sign in (1, -1)
            )
        # The signal is f_plus h_plus + f_cross h_cross = Re[(f_plus + i f_cross) (h_plus - i h_cross)], with
        # h_plus - i h_cross = sum_lm Y_lm h_lm + Y_l-m h_l-m and h_l-m = (-1)^l conj(h_lm),
        # which is Re[sum_lm G_lm h_lm]
        F = f_plus + 1j * f_cross
        G_lm = F * Y_lm + self._sign_minus_m * np.conjugate(F * Y_lminusm)
        modes = G_lm * hlm
        if self._uses_scaled_modes:
            modes = np.dot(self._sum_over_ell, modes)
        z = (modes / self.fiducial_waveform_points[interferometer.name]).ravel()
        w = np.concatenate((z.real, z.imag))
        return np.dot(D, w), np.dot(w, np.dot(S, w))


def get_aligned_spin_parameters(parameters):
    """
    Keep only the spin components along the orbital angular momentum

    Parameters
    ==========
    parameters: dict
        Parameters of :code:`heterodyning_td.source.phenomtp_binary_black_hole`

    Returns
    =======
    dict: Parameters of :code:`heterodyning_td.source.phenomt_binary_black_hole`
    """
    aligned = {
        key: parameters[key] for key in ("mass_1", "mass_2", "luminosity_distance", "theta_jn", "phase")
    }
    aligned.update({f"chi_{i}": parameters[f"a_{i}"] * np.cos(parameters[f"tilt_{i}"]) for i in (1, 2)})
    return aligned


def get_scaled_modes(h22, orders):
    """
    Fiducial modes with the amplitude of the (2, 2) mode and m / 2 times its phase

    These are used for waveforms with modes that cross zero or do not oscillate.

    Parameters
    ==========
    h22: array_like
        The (2, 2) mode at the times of the data
    orders: list
        Values of m

    Returns
    =======
    array_like: The fiducial modes, of shape (number of orders, number of times)
    """
    amplitude = np.abs(h22)
    phase = np.unwrap(np.angle(h22))
    # A template can start earlier or end later than the fiducial waveform, so the amplitude is held at its first and
    # last values
    first, last = np.nonzero(amplitude)[0][[0, -1]]
    for outside, edge in ((slice(None, first), first), (slice(last, None), last)):
        amplitude[outside] = amplitude[edge]
        phase[outside] = phase[edge]
    return np.array([amplitude * np.exp(0.5j * m * phase) for m in orders])


def get_safe_fiducial_parameters(parameters, maximum_mass_ratio=0.99):
    """
    Change fiducial parameters such that no fiducial mode vanishes

    The mass ratio is limited, since the modes with odd m are zero for equal masses and
    spins. Both spins are set to the effective spin, since the (2, 1) mode can cross
    zero for different spins.

    Parameters
    ==========
    parameters: dict
        Parameters of the source model, including mass_1, mass_2, chi_1 and chi_2
    maximum_mass_ratio: float, optional
        Largest mass ratio

    Returns
    =======
    dict: The changed parameters
    """
    safe_parameters = parameters.copy()
    mass_ratio = parameters["mass_2"] / parameters["mass_1"]
    if mass_ratio > maximum_mass_ratio:
        mass_ratio = maximum_mass_ratio
        chirp_mass = component_masses_to_chirp_mass(parameters["mass_1"], parameters["mass_2"])
        mass_1, mass_2 = chirp_mass_and_mass_ratio_to_component_masses(chirp_mass, mass_ratio)
        safe_parameters.update(mass_1=mass_1, mass_2=mass_2)
    chi_eff = (parameters["chi_1"] + mass_ratio * parameters["chi_2"]) / (1 + mass_ratio)
    safe_parameters.update(chi_1=chi_eff, chi_2=chi_eff)
    return safe_parameters
