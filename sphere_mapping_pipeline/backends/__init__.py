"""Optional conformal-seeking disk parameterization backends."""

from .bff_disk import (
    BFFDiskCandidate,
    BFFDiskEvidence,
    BFFDiskFailureEvidence,
    BFFDiskResult,
    BFFDiskStage,
    BFFDiskState,
    build_bff_disk_candidate,
)
from .double_cover_disk import (
    DoubleCoverDiskCandidate,
    DoubleCoverDiskFailure,
    DoubleCoverDiskStage,
    DoubleCoverDiskState,
    SchottkyDouble,
    SphericalBackendProvenance,
    build_double_cover_disk_candidate,
    build_schottky_double,
)
from .libigl_slim import (
    LibiglSlimCandidate,
    LibiglSlimResult,
    LibiglSlimState,
    build_libigl_slim_candidate,
)

__all__ = [
    "BFFDiskCandidate",
    "BFFDiskEvidence",
    "BFFDiskFailureEvidence",
    "BFFDiskResult",
    "BFFDiskStage",
    "BFFDiskState",
    "build_bff_disk_candidate",
    "DoubleCoverDiskCandidate",
    "DoubleCoverDiskFailure",
    "DoubleCoverDiskStage",
    "DoubleCoverDiskState",
    "SchottkyDouble",
    "SphericalBackendProvenance",
    "build_double_cover_disk_candidate",
    "build_schottky_double",
    "LibiglSlimCandidate",
    "LibiglSlimResult",
    "LibiglSlimState",
    "build_libigl_slim_candidate",
]
