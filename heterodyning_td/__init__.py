"""
Time-domain gravitational-wave likelihoods with relative binning (heterodyning), built on bilby.
"""
from . import covariance, detector, likelihood, source, waveform_generator
from .covariance import ToeplitzNoiseCovariance
from .detector import inject_time_domain_signal
from .likelihood import (
    RelativeBinningHigherModesTimeDomainGravitationalWaveTransient,
    RelativeBinningTimeDomainGravitationalWaveTransient,
    TimeDomainGravitationalWaveTransient,
)
from .waveform_generator import TimeDomainWaveformGenerator

__version__ = "0.2.0"
