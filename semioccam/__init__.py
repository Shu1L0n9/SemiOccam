"""SemiOccam: Poisson soft labels + entropy-weighted shrinkage Gaussians."""

from .model import SemiOccam
from .defaults import DEFAULTS

__all__ = ["SemiOccam", "DEFAULTS"]
__version__ = "1.0.0"
