#!/usr/bin/env python
# coding: utf-8
"""
Shared code of the regression tests, which compare the classes of this checkout with the exact likelihood and with those of earlier
commits: MAIN is before the classes were refactored, UPSTREAM after that, and FIXED is UPSTREAM with the bug fixes of
https://github.com/neha2023sharma/Heterodyning-in-time-domain/pull/3 but without the splines. These are scripts, not pytest tests.

The modified lalsimulation (https://github.com/neha2023sharma/lalsuite, commit a13e410022) is needed. If the installed
lalsimulation does not have its functions, set RB_HARNESS to a folder with harness_hm.py, which patches them in.
The classes of this checkout use the same waveforms as those of the earlier commits, waveform_backend="lalsimulation", unless another
backend is given in RB_BACKEND. With RB_BACKEND=phenomxpy only the comparisons within this checkout are meaningful, since the backends
define the reference phase differently.

x and y are computed for the design PSDs of bilby, and cached in RB_CACHE (default: a folder in the temporary directory).
"""
import contextlib
import inspect
import io
import os
import pickle
import subprocess
import sys
import tempfile
import types
import warnings

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import lal
import lalsimulation as ls

REAL_LAL = hasattr(ls, "SimIMRPhenomTHM_Modes_neha")
if not REAL_LAL:
    if "RB_HARNESS" not in os.environ:
        sys.exit("The modified lalsimulation is not installed; set RB_HARNESS (see tests/regression/common.py).")
    sys.path.insert(0, os.environ["RB_HARNESS"])
    import harness_hm  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = "3fbdd21"
UPSTREAM = "a56f245"
FIXED = "Truncate the templates of the relative likelihood at fmin again"  # subject of the last commit with fixes
CACHE = os.environ.get("RB_CACHE", os.path.join(tempfile.gettempdir(), "relative_binning_tests"))
BACKEND = os.environ.get("RB_BACKEND", "lalsimulation")
FS = 4096
T0 = 1126259462.4
ALL_MODES = [(2, 2), (2, 1), (3, 3), (4, 4), (5, 5)]


class Detector:
    """The parts of pycbc.detector.Detector that the classes use, for environments without pycbc."""

    def __init__(self, name):
        self.name = name
        detector = lal.cached_detector_by_prefix[name]
        self.location, self.response = np.array(detector.location), np.array(detector.response)

    def antenna_pattern(self, right_ascension, declination, polarization, t_gps):
        gmst = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(t_gps))
        return lal.ComputeDetAMResponse(self.response, right_ascension, declination, polarization, gmst)

    def time_delay_from_detector(self, other_detector, right_ascension, declination, t_gps):
        return lal.ArrivalTimeDiff(self.location, other_detector.location, right_ascension, declination, lal.LIGOTimeGPS(t_gps))

    def time_delay_from_earth_center(self, right_ascension, declination, t_gps):
        return lal.TimeDelayFromEarthCenter(self.location, right_ascension, declination, lal.LIGOTimeGPS(t_gps))


def stub_pycbc():
    package, module = types.ModuleType("pycbc"), types.ModuleType("pycbc.detector")
    module.Detector, package.detector = Detector, module
    sys.modules["pycbc"], sys.modules["pycbc.detector"] = package, module


try:
    import pycbc.detector  # noqa: F401
except ImportError:
    stub_pycbc()


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def commit_hash(which):
    commit = dict(main=MAIN, upstream=UPSTREAM, fixed=FIXED).get(which, which)
    if " " in commit:
        commit = subprocess.check_output(["git", "-C", ROOT, "log", "-1", "--format=%H", "--fixed-strings", f"--grep={commit}"], text=True).strip()
    return commit


_folders = {}


def load(which, frame="H1"):
    """
    Import the classes of this checkout (which="branch"), of MAIN ("main"), of UPSTREAM ("upstream"), of FIXED ("fixed"), or of another
    commit, given by its hash or subject.
    Returns a namespace with R (relative), E (exact), S (Set_Fiducial_parameters), H (higher modes) and the module.
    """
    folder = os.path.join(ROOT, "Relative_binning_class")
    if which != "branch":
        if which not in _folders:
            _folders[which] = tempfile.mkdtemp()
            commit = commit_hash(which)
            for f in subprocess.check_output(["git", "-C", ROOT, "ls-tree", "--name-only", f"{commit}:Relative_binning_class"], text=True).split():
                if not f.endswith(".py"):
                    continue
                code = subprocess.check_output(["git", "-C", ROOT, "show", f"{commit}:Relative_binning_class/{f}"])
                with open(os.path.join(_folders[which], f), "wb") as out:
                    out.write(code)
        folder = _folders[which]
    for m in list(sys.modules):
        if m in ("base", "exact", "relative_binning", "Waveform_backends") or m.startswith(("Relative_22", "Relative_HM", "Exact_", "Spline_summary")):
            del sys.modules[m]
    sys.path.insert(0, folder)
    H = None
    with quiet():
        if frame == "H1":
            import Relative_22_H1_frame as M
            from Exact_H1_frame import ExactLikelihoodTimeDomainH1detectorframe as E
            R = M.RelativeBinningTimeDomainH1detectorframe
        else:
            import Relative_22_geocent_time as M
            from Exact_geocent_time import ExactLikelihoodTimeDomainGeocentTimeFrame as E
            R = M.RelativeBinningTimeDomainGeocentTimeFrame
        if os.path.exists(os.path.join(folder, "Relative_HM.py")):
            import Relative_HM
            H = getattr(Relative_HM, "RelativeBinningTimeDomainHM" + ("H1detectorframe" if frame == "H1" else "GeocentTimeFrame"))
    sys.path.remove(folder)
    assert os.path.realpath(os.path.dirname(M.__file__)) == os.path.realpath(folder)
    return types.SimpleNamespace(R=R, E=E, S=M.Set_Fiducial_parameters, H=H, module=M)


def _cached(name, function):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        value = function()
        with open(f"{path}.{os.getpid()}", "wb") as f:
            pickle.dump(value, f)
        os.replace(f"{path}.{os.getpid()}", path)
    with open(path, "rb") as f:
        return pickle.load(f)


def _psd(k, fmin=20, duration=1024):
    """PSD as in Compute_x_and_y.py: the values below fmin are set to the maximum."""
    import bilby
    ifo = bilby.gw.detector.get_empty_interferometer(k)
    ifo.minimum_frequency = 0
    ifo.set_strain_data_from_zero_noise(sampling_frequency=FS, duration=duration)
    psd, f = ifo.power_spectral_density_array.copy(), ifo.frequency_array
    psd[f < fmin] = 0
    psd[~np.isfinite(psd)] = 0
    psd[f < fmin] = psd.max()
    return psd


def xy(seconds, k):
    """x and y of detector k for a segment of this many seconds."""
    def compute():
        from scipy.linalg import solve_toeplitz
        acf = (0.5 * np.fft.irfft(_psd(k)) * FS)[: int(seconds * FS)]
        e = np.zeros(len(acf))
        e[0] = 1
        x = solve_toeplitz((acf, acf), e)
        return x, x[::-1]
    return _cached(f"xy_{seconds}_{k}.pkl", compute)


def noise(seconds, k, seed):
    """Stationary Gaussian noise with exactly the covariance matrix behind x and y, from a periodic 1024 s series."""
    def compute():
        psd = _psd(k)
        g = np.random.default_rng({"H1": 101, "L1": 102, "V1": 103}[k])
        n = 2 * (len(psd) - 1)
        white = np.fft.rfft(g.normal(size=n))
        return np.fft.irfft(white * np.sqrt(0.5 * FS * psd), n)
    series = _cached(f"noise_{k}.pkl", compute)
    size = int(seconds * FS)
    start = np.random.default_rng(seed).integers(0, len(series) - size)
    return series[start:start + size]


def time_array(seconds, end=0.5):
    return np.arange(int(seconds * FS)) / FS - seconds + end


def arguments(cls):
    """Arguments of the class. The classes for one frame pass theirs on to a parent class."""
    for c in cls.__mro__:
        parameters = inspect.signature(c.__init__).parameters
        if "time" in parameters:
            return parameters


def build(cls, seconds, injection, fiducial=None, detectors=("H1", "L1", "V1"), noise_seed=None, end=0.5, epsilon=None, split=None, **kwargs):
    """Set up a likelihood. epsilon and split are given to all detectors. Returns it; printed output is dropped."""
    xs, ys = zip(*(xy(seconds, k) for k in detectors))
    strain = {k: 0 if noise_seed is None else noise(seconds, k, noise_seed) for k in detectors}
    first = [time_array(seconds, end), {k: Detector(k) for k in detectors}]
    if "fiducial_parameters" in arguments(cls):
        first.append(fiducial)
    if epsilon is not None:
        kwargs["epsilon_array_per_detector"] = {k: np.array(epsilon) for k in detectors}
    if split is not None:
        kwargs["time_split_per_detector"] = dict.fromkeys(detectors, split)
    kwargs = {"fmin": 10, "fref": 20, **kwargs}
    if "waveform_backend" in arguments(cls):
        kwargs.setdefault("waveform_backend", BACKEND)
    with quiet():
        return cls(*first, injection, {}, dict(zip(detectors, xs)), dict(zip(detectors, ys)), strain, **kwargs)


def lnl(likelihood, points):
    """ln L at each point. The parameters are keyword arguments, except for MAIN, where they are an attribute."""
    keywords = len(inspect.signature(likelihood.log_likelihood_ratio).parameters) > 0
    out = np.empty(len(points))
    for i, p in enumerate(points):
        if keywords:
            out[i] = likelihood.log_likelihood_ratio(**p)
        else:
            likelihood.parameters.update(p)
            out[i] = likelihood.log_likelihood_ratio()
    return out


def half_dd(likelihood):
    """(d|d)/2, which ln L cannot exceed."""
    return 0.5 * sum(likelihood.data_times_C_inv_times_data.values())


def random_injection(g, frame="H1", chirp_mass=(18, 80), **fixed):
    p = dict(
        chirp_mass=float(g.uniform(*chirp_mass)), mass_ratio=float(g.uniform(1 / 6, 1)), chi_1=float(g.uniform(-0.95, 0.95)),
        chi_2=float(g.uniform(-0.95, 0.95)), luminosity_distance=500.0, theta_jn=float(np.arccos(g.uniform(-1, 1))),
        phase=float(g.uniform(0, 2 * np.pi)), psi=float(g.uniform(0, np.pi)), ra=float(g.uniform(0, 2 * np.pi)), dec=float(np.arcsin(g.uniform(-1, 1))),
    )
    p["H1_time" if frame == "H1" else "geocent_time"] = T0
    p.update(fixed)
    return p


def set_snr(E, seconds, injection, snr, **kwargs):
    """Scale the distance so that the network SNR of the signal without noise is snr."""
    kwargs.pop("noise_seed", None)
    e = build(E, seconds, injection, **kwargs)
    return dict(injection, luminosity_distance=injection["luminosity_distance"] * e.compute_SNR_TD_and_waveform_data()[1] / snr)


def widths(p):
    mc = p["chirp_mass"]
    w = dict(chirp_mass=mc * 2e-4 * (mc / 2) ** 1.6, mass_ratio=0.1, chi_1=0.1, chi_2=0.1, theta_jn=0.3, phase=1.0, psi=1.0, ra=0.05, dec=0.05)
    w["H1_time" if "H1_time" in p else "geocent_time"] = 5e-4
    return w


def limit(p):
    p["mass_ratio"] = float(np.clip(p["mass_ratio"], 0.12, 1))
    p["theta_jn"] = float(np.clip(p["theta_jn"], 0.001, np.pi - 0.001))
    for c in ("chi_1", "chi_2"):
        p[c] = float(np.clip(p[c], -0.99, 0.99))
    return p


def draw(p, n, g, smallest=0.01, largest=1.0):
    """n points around p, each with a Gaussian scatter of scale log-uniform in (smallest, largest)."""
    points = []
    for scale in 10 ** g.uniform(np.log10(smallest), np.log10(largest), n):
        q = {k: v + scale * g.normal() * widths(p).get(k, 0) for k, v in p.items()}
        q["luminosity_distance"] = p["luminosity_distance"] * np.exp(0.2 * scale * g.normal())
        points.append(limit(q))
    return points


def draw_prior(p, n, g):
    """n points from the priors of Examples/PE_relative_binning_22_mode_H1_time.py."""
    points = []
    for _ in range(n):
        q = dict(p, chirp_mass=p["chirp_mass"] + g.uniform(-2, 2), mass_ratio=g.uniform(1 / 6, 1), chi_1=g.uniform(-0.99, 0.99), chi_2=g.uniform(-0.99, 0.99),
                 luminosity_distance=10 + 4990 * g.uniform() ** (1 / 3), theta_jn=np.arccos(g.uniform(-1, 1)), phase=g.uniform(0, 2 * np.pi), psi=g.uniform(0, np.pi),
                 ra=g.uniform(0, 2 * np.pi), dec=np.arcsin(g.uniform(-1, 1)))
        for t in ("H1_time", "geocent_time"):
            if t in p:
                q[t] = p[t] + g.uniform(-0.01, 0.01)
        points.append({k: float(v) for k, v in q.items()})
    return points


def offset_fiducial(p, g):
    """Fiducial parameters scattered around p by about one width."""
    return draw(p, 1, g, 0.999, 1.0)[0]
