"""Recovery in sample-index units when an ordered uniform scan has no clock.

This is NOT reconstruction from an unordered photograph or arbitrary sample
times. Existing spectral priors apply in virtual units: |N*dt| <= 0.175
cycles/sample, three canon-ordered prisms, and phases in the existing box.
Absolute Hz are unidentifiable until a sampling interval is supplied.
"""
from dataclasses import dataclass
import numpy as np
from .model import DT
from .solve import solve18, MSE_OK


@dataclass
class ClockFreeRecovery:
    cycles_per_sample: np.ndarray
    other_parameters: np.ndarray
    mse: float
    route: str
    diagnostics: dict

    @property
    def speed_ratios(self):
        scale = np.max(np.abs(self.cycles_per_sample))
        return self.cycles_per_sample/scale if scale else np.zeros(3)

    def to_physical(self, sample_interval):
        """Return the usual 18-vector; sample_interval is seconds/sample."""
        if not np.isscalar(sample_interval) or not np.isfinite(sample_interval) \
                or sample_interval <= 0:
            raise ValueError("sample_interval must be finite and positive")
        return np.r_[self.cycles_per_sample/sample_interval,
                     self.other_parameters]


def solve18_clockfree(pattern, *, completion="hybrid"):
    """Fit ordered uniformly spaced points without assuming their time unit.

    Returns a ClockFreeRecovery only if the canonical masked MSE passes the
    existing threshold, otherwise None. This numerical acceptance is not an
    interval certificate or a claim of global uniqueness. Ratios and all
    non-speed coordinates use the original model conventions; ay is referenced
    to the first sample. No sorting or reordering of points is performed.
    """
    pattern = np.asarray(pattern, dtype=float)
    if pattern.ndim != 2 or pattern.shape[1] != 2 or len(pattern) < 32 \
            or not np.isfinite(pattern).all():
        raise ValueError("Expected at least 32 finite ordered (x,y) samples")
    x, mse, how, info = solve18(pattern, completion=completion)
    if x is None or not np.isfinite(mse) or mse >= MSE_OK:
        return None
    return ClockFreeRecovery(x[:3]*DT, x[3:].copy(), mse, how, info)
