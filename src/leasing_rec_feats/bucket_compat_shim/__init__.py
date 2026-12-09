"""Cross-version quantile bucket compatibility shim and causal edge fitting subpackage."""

from .contracts import AlignedBucketFeature, BucketCompatPlan, CausalQuantileFit
from .service import BucketCompatShimService

__all__ = [
    "AlignedBucketFeature",
    "BucketCompatPlan",
    "BucketCompatShimService",
    "CausalQuantileFit",
]
