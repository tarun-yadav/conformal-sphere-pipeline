"""Clean-room Boundary First Flattening for native-indexed disks.

This module implements the disk specialization of Sawhney--Crane BFF from the
published equations, rather than wrapping either reference implementation.  In
the arXiv source for ``Boundary First Flattening`` (arXiv:1704.06873), the core
construction follows equations labeled ``eq:CherrierFormula``,
``eq:DiscreteGaussCurvatureChange``, ``eq:DiscreteCurvatureChange``,
``eq:DiscretePoissonNeumann``, and ``eq:OptimalLengths``.  The disk control flow
follows Geometry Collective's C++ ``flattenToDisk`` implementation: start from
zero boundary scale factors, form each target metric from the immutable
intrinsic boundary lengths through the Cherrier relation, and flatten only
after the scale-factor updates.  Boundary values are then extended
harmonically, as prescribed for disk uniformization in the paper.

The implementation was checked against these exact primary-source files:

* ``boundary-first-flattening/src/project/Bff.cpp`` at commit
  ``6924b2fd22fc26cb25d532a8130a0b44454dbeb0``: lines 42--96
  (Poincare--Steklov solves and scaled/dual lengths), 219--289
  (best-fit curve and extension), 401--422 (disk iteration), and 727--831
  (intrinsic lengths, mollification, curvatures, and cotangent Laplacian).
* ``geometry-processing-js/projects/parameterization/``
  ``boundary-first-flattening.js`` at commit
  ``c7ea47ae808979a5361e3fcd61bf921a194bf897``: lines 147--164
  (Poincare--Steklov maps), 175--209 (curve closure), 217--261
  (harmonic/Hilbert extension), and 275--296 (flattening sign convention).
  Its older UV-feedback disk loop at lines 339--363 is not used.

The pinned C++ implementation also protects its intrinsic metric by adding the
same offset to every edge whenever a triangle-inequality margin is smaller than
``1e-6`` times the mean edge length.  That operation changes the source metric.
This clean-room implementation therefore evaluates the identical guard but
keeps raw, globally normalized Euclidean edge lengths.  A mesh that would need
the pinned offset is returned as a typed numerical failure with the required
offset recorded; no altered metric is passed on as though it were the input.

The returned map is only a numerical candidate.  Neither finite residuals nor
the orientation diagnostics below certify injectivity; callers must submit the
stored native-indexed UV array to the independent disk map certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import math
from numbers import Integral, Real
import struct
import warnings

import numpy as np

try:
    from scipy import sparse
    from scipy.sparse import linalg as sparse_linalg
except ImportError as _scipy_error:  # pragma: no cover - SciPy is a project dependency
    sparse = None
    sparse_linalg = None
    _SCIPY_AVAILABLE = False
    _SCIPY_IMPORT_ERROR = str(_scipy_error)
else:
    _SCIPY_AVAILABLE = True
    _SCIPY_IMPORT_ERROR = ""

from ..atlas.disk_candidates import (
    PositiveWeightDiskCandidate,
    build_positive_weight_disk_candidate,
    disk_uv_digest,
)
from ..atlas.disk_topology import (
    DiskTopologyCertificate,
    require_matching_disk_topology,
)

_TWO_PI = 2.0 * math.pi
_FLOAT_EPS = np.finfo(np.float64).eps
_ALGORITHM = "sawhney_crane_boundary_first_flattening_disk"
_ALGORITHM_VERSION = "clean-room-bff-disk-v2-direct-fixed-point"
_INTRINSIC_METRIC_POLICY = "raw-normalized-with-pinned-bff-mollification-guard-v1"
_PINNED_MOLLIFICATION_FACTOR = 1e-6


class BFFDiskState(str, Enum):
    """Terminal state of one BFF disk attempt."""

    CANDIDATE = "candidate"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


class BFFDiskStage(str, Enum):
    """Finite stage responsible for an unavailable BFF proposal."""

    BACKEND = "backend"
    INTRINSIC_GEOMETRY = "intrinsic_geometry"
    POINCARE_STEKLOV = "poincare_steklov"
    BOUNDARY_CONSTRUCTION = "boundary_construction"
    HARMONIC_EXTENSION = "harmonic_extension"
    FINITE_CONTRACT = "finite_contract"


class BFFIntrinsicMetricDisposition(str, Enum):
    """Outcome of the intrinsic-length guard preceding the BFF recurrence."""

    NOT_EVALUATED = "not_evaluated"
    RAW_NORMALIZED_LENGTHS_ACCEPTED = "raw_normalized_lengths_accepted"
    PINNED_MOLLIFICATION_REQUIRED = "pinned_mollification_required"
    RAW_INTRINSIC_METRIC_UNRESOLVED = "raw_intrinsic_metric_unresolved"


def _finite_float(value: object, *, name: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _readonly_float64(values: np.ndarray) -> np.ndarray:
    copied = np.array(values, dtype=np.float64, order="C", copy=True)
    copied.setflags(write=False)
    return copied


def _readonly_int64(values: np.ndarray) -> np.ndarray:
    copied = np.array(values, dtype=np.int64, order="C", copy=True)
    copied.setflags(write=False)
    return copied


def _validate_digest(value: object, *, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _native_faces_digest(values: np.ndarray) -> str:
    canonical = np.ascontiguousarray(values, dtype=np.dtype("<i8"))
    digest = hashlib.sha256()
    digest.update(b"disk-topology/native-faces/i64le/v1\0")
    digest.update(struct.pack("<Q", canonical.ndim))
    digest.update(struct.pack(f"<{canonical.ndim}Q", *canonical.shape))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class BFFIntrinsicMetricEvidence:
    """Immutable record of the raw-length/sliver decision.

    The pinned reference offset is

    ``epsilon = max(0, delta - min_triangle_inequality_margin)``

    with ``delta = 1e-6 * mean_edge_length``.  Accepted candidates always use
    the unmodified normalized lengths and hence have ``epsilon == 0``.
    """

    policy: str
    disposition: BFFIntrinsicMetricDisposition
    mean_normalized_edge_length: float | None
    minimum_raw_triangle_inequality_margin: float | None
    pinned_mollification_delta: float | None
    pinned_mollification_epsilon: float | None

    def __post_init__(self) -> None:
        if self.policy != _INTRINSIC_METRIC_POLICY:
            raise ValueError("unexpected BFF intrinsic-metric policy")
        if not isinstance(self.disposition, BFFIntrinsicMetricDisposition):
            raise TypeError("disposition must be a BFFIntrinsicMetricDisposition")
        values = (
            self.mean_normalized_edge_length,
            self.minimum_raw_triangle_inequality_margin,
            self.pinned_mollification_delta,
            self.pinned_mollification_epsilon,
        )
        unresolved = self.disposition in {
            BFFIntrinsicMetricDisposition.NOT_EVALUATED,
            BFFIntrinsicMetricDisposition.RAW_INTRINSIC_METRIC_UNRESOLVED,
        }
        if unresolved:
            if any(value is not None for value in values):
                raise ValueError("unresolved intrinsic evidence cannot carry metrics")
            return
        if any(value is None for value in values):
            raise ValueError("evaluated intrinsic evidence requires all metrics")
        mean_edge = _finite_float(
            self.mean_normalized_edge_length,
            name="mean_normalized_edge_length",
        )
        margin = _finite_float(
            self.minimum_raw_triangle_inequality_margin,
            name="minimum_raw_triangle_inequality_margin",
        )
        delta = _finite_float(
            self.pinned_mollification_delta,
            name="pinned_mollification_delta",
        )
        epsilon = _finite_float(
            self.pinned_mollification_epsilon,
            name="pinned_mollification_epsilon",
            minimum=0.0,
        )
        if mean_edge <= 0.0 or delta <= 0.0:
            raise ValueError("evaluated intrinsic metric scales must be positive")
        tolerance = 256.0 * _FLOAT_EPS * max(1.0, mean_edge)
        if not math.isclose(
            delta,
            _PINNED_MOLLIFICATION_FACTOR * mean_edge,
            rel_tol=256.0 * _FLOAT_EPS,
            abs_tol=tolerance,
        ):
            raise ValueError("pinned mollification delta is inconsistent")
        expected_epsilon = max(0.0, delta - margin)
        if not math.isclose(
            epsilon,
            expected_epsilon,
            rel_tol=256.0 * _FLOAT_EPS,
            abs_tol=tolerance,
        ):
            raise ValueError("pinned mollification epsilon is inconsistent")
        if (
            self.disposition
            is BFFIntrinsicMetricDisposition.RAW_NORMALIZED_LENGTHS_ACCEPTED
            and epsilon > tolerance
        ):
            raise ValueError("accepted raw lengths cannot require mollification")
        if (
            self.disposition
            is BFFIntrinsicMetricDisposition.PINNED_MOLLIFICATION_REQUIRED
            and epsilon <= 0.0
        ):
            raise ValueError("mollification disposition requires a positive offset")


@dataclass(frozen=True, slots=True)
class BFFDiskEvidence:
    """Immutable finite diagnostics for one non-certifying BFF proposal.

    ``candidate_conformal_objective`` is the physical-area-weighted mean of
    ``(sigma_1/sigma_2 + sigma_2/sigma_1)/2`` over native faces.  It is a
    similarity-invariant quality diagnostic, not an injectivity certificate.
    This algorithm runs its complete fixed iteration budget; ``converged`` is
    replayed by comparing the final scale-factor change to the recorded
    tolerance. Objective improvement consistency uses a 256-epsilon finite
    scale tolerance.
    """

    algorithm: str
    algorithm_version: str
    iteration_count: int
    maximum_iterations: int
    convergence_tolerance: float
    final_scale_factor_change: float
    converged: bool
    finite_contract_passed: bool
    positive_seed_rescue_count: int
    gauss_bonnet_residual: float
    maximum_target_curvature_sum_residual: float
    maximum_boundary_closure_residual: float
    maximum_linear_solve_residual: float
    minimum_target_boundary_length: float
    minimum_adjusted_boundary_length: float
    minimum_adjusted_length_ratio: float
    boundary_radius_coefficient_of_variation: float
    baseline_conformal_objective: float
    candidate_conformal_objective: float
    conformal_objective_improvement: float
    positive_face_count: int
    zero_face_count: int
    negative_face_count: int
    minimum_signed_double_area: float
    intrinsic_metric: BFFIntrinsicMetricEvidence
    topology_sha256: str
    source_vertices_sha256: str
    source_faces_sha256: str
    fallback_uv_sha256: str
    candidate_uv_sha256: str

    def __post_init__(self) -> None:
        if self.algorithm != _ALGORITHM:
            raise ValueError("unexpected BFF algorithm label")
        if self.algorithm_version != _ALGORITHM_VERSION:
            raise ValueError("unexpected BFF algorithm version")
        for name in (
            "iteration_count",
            "maximum_iterations",
            "positive_seed_rescue_count",
            "positive_face_count",
            "zero_face_count",
            "negative_face_count",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.iteration_count < 1:
            raise ValueError("a successful BFF proposal requires an iteration")
        if self.maximum_iterations < 1:
            raise ValueError("maximum_iterations must be positive")
        if self.iteration_count != self.maximum_iterations:
            raise ValueError(
                "BFF iteration count must equal the configured fixed iteration budget"
            )
        if type(self.converged) is not bool:
            raise TypeError("converged must be boolean")
        convergence_tolerance = _finite_float(
            self.convergence_tolerance,
            name="convergence_tolerance",
        )
        if convergence_tolerance <= 0.0:
            raise ValueError("convergence_tolerance must be strictly positive")
        final_scale_factor_change = _finite_float(
            self.final_scale_factor_change,
            name="final_scale_factor_change",
            minimum=0.0,
        )
        if self.converged is not (final_scale_factor_change <= convergence_tolerance):
            raise ValueError("converged disagrees with the recorded stopping rule")
        object.__setattr__(
            self,
            "convergence_tolerance",
            convergence_tolerance,
        )
        object.__setattr__(
            self,
            "final_scale_factor_change",
            final_scale_factor_change,
        )
        if self.finite_contract_passed is not True:
            raise ValueError("successful evidence must pass the finite contract")
        if not isinstance(self.intrinsic_metric, BFFIntrinsicMetricEvidence):
            raise TypeError("intrinsic_metric must be BFFIntrinsicMetricEvidence")
        if (
            self.intrinsic_metric.disposition
            is not BFFIntrinsicMetricDisposition.RAW_NORMALIZED_LENGTHS_ACCEPTED
        ):
            raise ValueError("a successful candidate requires accepted raw lengths")
        nonnegative = (
            "gauss_bonnet_residual",
            "maximum_target_curvature_sum_residual",
            "maximum_boundary_closure_residual",
            "maximum_linear_solve_residual",
            "boundary_radius_coefficient_of_variation",
            "baseline_conformal_objective",
            "candidate_conformal_objective",
        )
        for name in nonnegative:
            object.__setattr__(
                self,
                name,
                _finite_float(getattr(self, name), name=name, minimum=0.0),
            )
        positive = (
            "minimum_target_boundary_length",
            "minimum_adjusted_boundary_length",
            "minimum_adjusted_length_ratio",
        )
        for name in positive:
            value = _finite_float(getattr(self, name), name=name)
            if value <= 0.0:
                raise ValueError(f"{name} must be strictly positive")
            object.__setattr__(self, name, value)
        for name in (
            "conformal_objective_improvement",
            "minimum_signed_double_area",
        ):
            object.__setattr__(
                self,
                name,
                _finite_float(getattr(self, name), name=name),
            )
        expected_improvement = (
            self.baseline_conformal_objective - self.candidate_conformal_objective
        )
        improvement_scale = max(
            1.0,
            abs(self.baseline_conformal_objective),
            abs(self.candidate_conformal_objective),
            abs(self.conformal_objective_improvement),
            abs(expected_improvement),
        )
        if not math.isclose(
            self.conformal_objective_improvement,
            expected_improvement,
            rel_tol=256.0 * _FLOAT_EPS,
            abs_tol=256.0 * _FLOAT_EPS * improvement_scale,
        ):
            raise ValueError("conformal objective improvement is inconsistent")
        if (
            self.positive_face_count + self.zero_face_count + self.negative_face_count
            < 1
        ):
            raise ValueError("orientation diagnostics must account for native faces")
        for name in (
            "topology_sha256",
            "source_vertices_sha256",
            "source_faces_sha256",
            "fallback_uv_sha256",
            "candidate_uv_sha256",
        ):
            _validate_digest(getattr(self, name), name=name)

    @property
    def conformality_improved_over_baseline(self) -> bool:
        """Whether the preregistered diagnostic decreased strictly."""

        return self.conformal_objective_improvement > 0.0


@dataclass(frozen=True, slots=True)
class BFFDiskFailureEvidence:
    """Immutable typed evidence for an unavailable BFF proposal."""

    state: BFFDiskState
    stage: BFFDiskStage
    reason: str
    intrinsic_metric: BFFIntrinsicMetricEvidence
    topology_sha256: str
    fallback_uv_sha256: str

    def __post_init__(self) -> None:
        if self.state not in {
            BFFDiskState.BACKEND_UNAVAILABLE,
            BFFDiskState.NUMERICALLY_UNRESOLVED,
        }:
            raise ValueError("failure evidence requires a failure state")
        if not isinstance(self.stage, BFFDiskStage):
            raise TypeError("stage must be a BFFDiskStage")
        if type(self.reason) is not str or not self.reason:
            raise ValueError("failure reason must be nonempty text")
        if not isinstance(self.intrinsic_metric, BFFIntrinsicMetricEvidence):
            raise TypeError("intrinsic_metric must be BFFIntrinsicMetricEvidence")
        _validate_digest(self.topology_sha256, name="topology_sha256")
        _validate_digest(self.fallback_uv_sha256, name="fallback_uv_sha256")


@dataclass(frozen=True, slots=True)
class BFFDiskCandidate:
    """Native-indexed BFF proposal requiring an independent map certificate."""

    uv: np.ndarray
    native_vertices: np.ndarray
    native_faces: np.ndarray
    native_vertex_indices: tuple[int, ...]
    native_face_indices: tuple[int, ...]
    boundary_loop: tuple[int, ...]
    boundary_phases: tuple[float, ...]
    evidence: BFFDiskEvidence
    topology: DiskTopologyCertificate
    topology_sha256: str
    uv_sha256: str
    backend: str = "bff_disk_clean_room"
    is_self_certifying: bool = False
    requires_independent_certificate: bool = True

    def __post_init__(self) -> None:
        uv = _readonly_float64(self.uv)
        vertices = _readonly_float64(self.native_vertices)
        faces = _readonly_int64(self.native_faces)
        if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
            raise ValueError("uv must be a finite native-vertex-by-two array")
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("native_vertices must be a finite vertex-by-three array")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("native_faces must have shape (F, 3)")
        if len(uv) != len(vertices):
            raise ValueError("UV and native vertex counts must agree")
        if type(self.topology) is not DiskTopologyCertificate:
            raise TypeError("topology must be a DiskTopologyCertificate")
        if not isinstance(self.evidence, BFFDiskEvidence):
            raise TypeError("evidence must be BFFDiskEvidence")
        _validate_digest(self.topology_sha256, name="topology_sha256")
        _validate_digest(self.uv_sha256, name="uv_sha256")
        if _native_faces_digest(faces) != self.evidence.source_faces_sha256:
            raise ValueError("native_faces do not match evidence source_faces_sha256")
        if self.evidence.source_vertices_sha256 != self.topology.vertices_sha256:
            raise ValueError(
                "evidence source_vertices_sha256 does not match the topology"
            )
        if self.evidence.source_faces_sha256 != self.topology.faces_sha256:
            raise ValueError("evidence source_faces_sha256 does not match the topology")
        if self.topology_sha256 != self.topology.certificate_sha256:
            raise ValueError("candidate topology digest does not match its certificate")
        if self.evidence.topology_sha256 != self.topology.certificate_sha256:
            raise ValueError(
                "candidate evidence does not match its topology certificate"
            )
        if self.boundary_loop != self.topology.boundary_loop:
            raise ValueError("candidate boundary loop does not match the topology")
        require_matching_disk_topology(self.topology, vertices, faces)
        if self.native_vertex_indices != tuple(range(len(uv))):
            raise ValueError("native vertex indexing must be retained verbatim")
        if self.native_face_indices != tuple(range(len(faces))):
            raise ValueError("native face indexing must be retained verbatim")
        if len(self.boundary_loop) != len(self.boundary_phases):
            raise ValueError("boundary phases must follow the topology boundary loop")
        phases = np.asarray(self.boundary_phases, dtype=np.float64)
        if (
            phases.ndim != 1
            or len(phases) < 3
            or not np.isfinite(phases).all()
            or phases[0] != 0.0
            or np.any(np.diff(phases) <= 0.0)
            or phases[-1] >= _TWO_PI
        ):
            raise ValueError(
                "boundary phases must be a strict positive degree-one lift"
            )
        if tuple(float(value) for value in phases) != _boundary_phases(
            uv,
            self.boundary_loop,
        ):
            raise ValueError("boundary phases do not match the stored UV and loop")
        if self.backend != "bff_disk_clean_room":
            raise ValueError("unexpected backend label")
        if self.is_self_certifying is not False:
            raise ValueError("a BFF proposal cannot self-certify")
        if self.requires_independent_certificate is not True:
            raise ValueError("a BFF proposal requires independent certification")
        if disk_uv_digest(uv) != self.uv_sha256:
            raise ValueError("uv_sha256 does not bind the stored proposal")
        if self.evidence.candidate_uv_sha256 != self.uv_sha256:
            raise ValueError("candidate and evidence UV digests disagree")
        if self.evidence.topology_sha256 != self.topology_sha256:
            raise ValueError("candidate and evidence topology digests disagree")
        object.__setattr__(self, "uv", uv)
        object.__setattr__(self, "native_vertices", vertices)
        object.__setattr__(self, "native_faces", faces)


@dataclass(frozen=True, slots=True)
class BFFDiskResult:
    """One BFF attempt with its retained uncertified fallback candidate."""

    state: BFFDiskState
    candidate: BFFDiskCandidate | None
    fallback: PositiveWeightDiskCandidate
    failure: BFFDiskFailureEvidence | None

    def __post_init__(self) -> None:
        if not isinstance(self.state, BFFDiskState):
            raise TypeError("state must be a BFFDiskState")
        if not isinstance(self.fallback, PositiveWeightDiskCandidate):
            raise TypeError(
                "fallback must be an uncertified positive-weight disk candidate"
            )
        if self.state is BFFDiskState.CANDIDATE:
            if (
                not isinstance(self.candidate, BFFDiskCandidate)
                or self.failure is not None
            ):
                raise ValueError("candidate state requires only a BFF proposal")
            if self.candidate.evidence.fallback_uv_sha256 != self.fallback.uv_sha256:
                raise ValueError(
                    "candidate evidence does not bind the uncertified fallback "
                    "candidate"
                )
            if self.candidate.topology_sha256 != self.fallback.topology_sha256:
                raise ValueError(
                    "candidate and uncertified fallback disagree on topology"
                )
            if self.candidate.boundary_loop != self.fallback.boundary_loop:
                raise ValueError(
                    "candidate and uncertified fallback disagree on boundary loop"
                )
        elif self.candidate is not None:
            raise ValueError("failure states cannot expose a BFF proposal")
        elif not isinstance(self.failure, BFFDiskFailureEvidence):
            raise ValueError("failure states require typed failure evidence")
        elif self.failure.state is not self.state:
            raise ValueError("result and failure states disagree")
        if self.failure is not None and (
            self.failure.fallback_uv_sha256 != self.fallback.uv_sha256
        ):
            raise ValueError(
                "failure evidence does not bind the uncertified fallback candidate"
            )
        if self.failure is not None and (
            self.failure.topology_sha256 != self.fallback.topology_sha256
        ):
            raise ValueError("failure and uncertified fallback disagree on topology")

    @property
    def used_fallback(self) -> bool:
        """Whether the exposed UVs are the uncertified fallback candidate."""

        return self.candidate is None

    @property
    def uv(self) -> np.ndarray:
        """Return proposal UVs, or uncertified fallback candidate UVs on failure."""

        return self.fallback.uv if self.candidate is None else self.candidate.uv

    @property
    def boundary_phases(self) -> tuple[float, ...]:
        """Return a finite positive boundary phase for the exposed UV array."""

        if self.candidate is None:
            return self.fallback.boundary_phases
        return self.candidate.boundary_phases

    @property
    def evidence(self) -> BFFDiskEvidence | None:
        """Return successful numerical evidence, if a BFF proposal exists."""

        return None if self.candidate is None else self.candidate.evidence


class _BFFNumericalFailure(ArithmeticError):
    def __init__(
        self,
        stage: BFFDiskStage,
        reason: str,
        *,
        intrinsic_metric: BFFIntrinsicMetricEvidence | None = None,
    ) -> None:
        self.stage = stage
        self.reason = reason
        self.intrinsic_metric = intrinsic_metric
        super().__init__(f"{stage.value}: {reason}")


class BFFDirichletExtensionError(ArithmeticError):
    """A fixed BFF cotangent Dirichlet extension could not be completed."""

    def __init__(self, stage: BFFDiskStage, reason: str) -> None:
        self.stage = stage
        self.reason = reason
        super().__init__(f"{stage.value}: {reason}")


@dataclass(slots=True)
class _IntrinsicData:
    laplacian: object
    gaussian_curvature: np.ndarray
    boundary_curvature: np.ndarray
    boundary_lengths: np.ndarray
    face_edge_one: np.ndarray
    face_edge_two: np.ndarray
    face_areas: np.ndarray
    gauss_bonnet_residual: float
    intrinsic_metric: BFFIntrinsicMetricEvidence


def _fail(
    stage: BFFDiskStage,
    reason: str,
    *,
    intrinsic_metric: BFFIntrinsicMetricEvidence | None = None,
) -> _BFFNumericalFailure:
    return _BFFNumericalFailure(
        stage,
        reason,
        intrinsic_metric=intrinsic_metric,
    )


def _unevaluated_intrinsic_metric(
    disposition: BFFIntrinsicMetricDisposition,
) -> BFFIntrinsicMetricEvidence:
    return BFFIntrinsicMetricEvidence(
        policy=_INTRINSIC_METRIC_POLICY,
        disposition=disposition,
        mean_normalized_edge_length=None,
        minimum_raw_triangle_inequality_margin=None,
        pinned_mollification_delta=None,
        pinned_mollification_epsilon=None,
    )


def _corner_angle_and_cotangent(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[float, float]:
    cross_norm = float(np.linalg.norm(np.cross(first, second)))
    dot = float(np.dot(first, second))
    if not math.isfinite(cross_norm) or cross_norm <= 0.0 or not math.isfinite(dot):
        raise _fail(
            BFFDiskStage.INTRINSIC_GEOMETRY,
            "a native face angle is not resolvable in float64",
        )
    angle = math.atan2(cross_norm, dot)
    cotangent = dot / cross_norm
    if not math.isfinite(angle) or angle <= 0.0 or not math.isfinite(cotangent):
        raise _fail(
            BFFDiskStage.INTRINSIC_GEOMETRY,
            "a native corner angle or cotangent is nonfinite",
        )
    return angle, cotangent


def _intrinsic_data(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
) -> _IntrinsicData:
    triangles = np.asarray(vertices, dtype=np.float64)[
        np.asarray(faces, dtype=np.int64)
    ]
    with np.errstate(over="ignore", invalid="ignore"):
        edge_one = triangles[:, 1] - triangles[:, 0]
        edge_two = triangles[:, 2] - triangles[:, 0]
        edge_three = triangles[:, 2] - triangles[:, 1]
    deltas = np.concatenate((edge_one, edge_two, edge_three), axis=0)
    coordinate_scale = float(np.max(np.abs(deltas), initial=0.0))
    if not math.isfinite(coordinate_scale) or coordinate_scale <= 0.0:
        raise _fail(
            BFFDiskStage.INTRINSIC_GEOMETRY,
            "intrinsic edge scale is not positive and finite",
        )
    edge_one = edge_one / coordinate_scale
    edge_two = edge_two / coordinate_scale
    edge_three = edge_three / coordinate_scale
    if not (
        np.isfinite(edge_one).all()
        and np.isfinite(edge_two).all()
        and np.isfinite(edge_three).all()
    ):
        raise _fail(
            BFFDiskStage.INTRINSIC_GEOMETRY,
            "normalized intrinsic edges are nonfinite",
        )

    native_faces = np.asarray(faces, dtype=np.int64)
    edge_lengths: dict[tuple[int, int], float] = {}
    for face_index, face in enumerate(native_faces):
        first = edge_one[face_index]
        second = edge_two[face_index]
        third = edge_three[face_index]
        local_edges = (
            ((int(face[0]), int(face[1])), first),
            ((int(face[0]), int(face[2])), second),
            ((int(face[1]), int(face[2])), third),
        )
        for edge, vector in local_edges:
            key = tuple(sorted(edge))
            length = float(np.linalg.norm(vector))
            if not math.isfinite(length) or length <= 0.0:
                raise _fail(
                    BFFDiskStage.INTRINSIC_GEOMETRY,
                    "a normalized native edge length is not positive and finite",
                )
            previous = edge_lengths.get(key)
            if previous is not None and not math.isclose(
                previous,
                length,
                rel_tol=64.0 * _FLOAT_EPS,
                abs_tol=0.0,
            ):
                raise _fail(
                    BFFDiskStage.INTRINSIC_GEOMETRY,
                    "an intrinsic edge has inconsistent incident lengths",
                )
            edge_lengths[key] = length

    mean_edge_length = math.fsum(edge_lengths.values()) / len(edge_lengths)
    raw_triangle_margins: list[float] = []
    for face in native_faces:
        first, second, third = (int(value) for value in face)
        length_01 = edge_lengths[tuple(sorted((first, second)))]
        length_12 = edge_lengths[tuple(sorted((second, third)))]
        length_20 = edge_lengths[tuple(sorted((third, first)))]
        raw_triangle_margins.extend(
            (
                length_12 + length_20 - length_01,
                length_20 + length_01 - length_12,
                length_01 + length_12 - length_20,
            )
        )
    minimum_raw_margin = min(raw_triangle_margins)
    mollification_delta = _PINNED_MOLLIFICATION_FACTOR * mean_edge_length
    mollification_epsilon = max(0.0, mollification_delta - minimum_raw_margin)
    disposition = (
        BFFIntrinsicMetricDisposition.RAW_NORMALIZED_LENGTHS_ACCEPTED
        if mollification_epsilon == 0.0
        else BFFIntrinsicMetricDisposition.PINNED_MOLLIFICATION_REQUIRED
    )
    intrinsic_metric = BFFIntrinsicMetricEvidence(
        policy=_INTRINSIC_METRIC_POLICY,
        disposition=disposition,
        mean_normalized_edge_length=mean_edge_length,
        minimum_raw_triangle_inequality_margin=minimum_raw_margin,
        pinned_mollification_delta=mollification_delta,
        pinned_mollification_epsilon=mollification_epsilon,
    )
    if disposition is BFFIntrinsicMetricDisposition.PINNED_MOLLIFICATION_REQUIRED:
        raise _fail(
            BFFDiskStage.INTRINSIC_GEOMETRY,
            (
                "the pinned BFF implementation would require uniform edge-length "
                f"mollification epsilon={mollification_epsilon:.17g}; the strict "
                "raw-metric policy declines to alter the source metric"
            ),
            intrinsic_metric=intrinsic_metric,
        )

    angle_terms: list[list[float]] = [[] for _ in range(len(vertices))]
    edge_weights: dict[tuple[int, int], list[float]] = {}
    face_areas = np.empty(len(faces), dtype=np.float64)
    for face_index, face in enumerate(native_faces):
        first = edge_one[face_index]
        second = edge_two[face_index]
        third = edge_three[face_index]
        try:
            angle_zero, cot_zero = _corner_angle_and_cotangent(first, second)
            angle_one, cot_one = _corner_angle_and_cotangent(-first, third)
            angle_two, cot_two = _corner_angle_and_cotangent(-second, -third)
        except _BFFNumericalFailure as error:
            raise _fail(
                error.stage,
                error.reason,
                intrinsic_metric=intrinsic_metric,
            ) from error
        angles = (angle_zero, angle_one, angle_two)
        cotangents = (cot_zero, cot_one, cot_two)
        for local, vertex in enumerate(face):
            angle_terms[int(vertex)].append(angles[local])
        opposite_edges = (
            (int(face[1]), int(face[2])),
            (int(face[2]), int(face[0])),
            (int(face[0]), int(face[1])),
        )
        for local, edge in enumerate(opposite_edges):
            key = tuple(sorted(edge))
            edge_weights.setdefault(key, []).append(0.5 * cotangents[local])
        face_areas[face_index] = 0.5 * float(np.linalg.norm(np.cross(first, second)))

    if not np.isfinite(face_areas).all() or np.any(face_areas <= 0.0):
        raise _fail(
            BFFDiskStage.INTRINSIC_GEOMETRY,
            "native face areas are not positive and finite",
            intrinsic_metric=intrinsic_metric,
        )

    boundary_set = set(topology.boundary_loop)
    gaussian = np.zeros(len(vertices), dtype=np.float64)
    boundary_curvature = np.empty(len(topology.boundary_loop), dtype=np.float64)
    boundary_position = {
        vertex: index for index, vertex in enumerate(topology.boundary_loop)
    }
    for vertex, terms in enumerate(angle_terms):
        angle_sum = math.fsum(terms)
        if vertex in boundary_set:
            boundary_curvature[boundary_position[vertex]] = math.pi - angle_sum
        else:
            gaussian[vertex] = _TWO_PI - angle_sum

    boundary_lengths = np.asarray(
        [
            edge_lengths[
                tuple(
                    sorted(
                        (
                            topology.boundary_loop[index],
                            topology.boundary_loop[
                                (index + 1) % len(topology.boundary_loop)
                            ],
                        )
                    )
                )
            ]
            for index in range(len(topology.boundary_loop))
        ],
        dtype=np.float64,
    )
    curvature_total = math.fsum(
        [
            *(float(gaussian[index]) for index in range(len(gaussian))),
            *(float(value) for value in boundary_curvature),
        ]
    )
    gauss_bonnet_residual = abs(curvature_total - _TWO_PI)
    if gauss_bonnet_residual > 4096.0 * _FLOAT_EPS * max(1, len(faces)):
        raise _fail(
            BFFDiskStage.INTRINSIC_GEOMETRY,
            "discrete Gauss--Bonnet residual exceeds the finite contract",
        )

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    diagonal = np.zeros(len(vertices), dtype=np.float64)
    for (first, second), contributions in sorted(edge_weights.items()):
        weight = math.fsum(contributions)
        if not math.isfinite(weight):
            raise _fail(
                BFFDiskStage.INTRINSIC_GEOMETRY,
                "a cotangent edge weight is nonfinite",
            )
        diagonal[first] += weight
        diagonal[second] += weight
        rows.extend((first, second))
        columns.extend((second, first))
        values.extend((-weight, -weight))
    rows.extend(range(len(vertices)))
    columns.extend(range(len(vertices)))
    values.extend(float(value) for value in diagonal)
    if sparse is None:  # pragma: no cover - guarded before construction
        raise _fail(BFFDiskStage.BACKEND, "SciPy sparse matrices are unavailable")
    laplacian = sparse.csr_matrix(
        (values, (rows, columns)),
        shape=(len(vertices), len(vertices)),
        dtype=np.float64,
    )
    return _IntrinsicData(
        laplacian=laplacian,
        gaussian_curvature=gaussian,
        boundary_curvature=boundary_curvature,
        boundary_lengths=_readonly_float64(boundary_lengths),
        face_edge_one=edge_one,
        face_edge_two=edge_two,
        face_areas=face_areas,
        gauss_bonnet_residual=gauss_bonnet_residual,
        intrinsic_metric=intrinsic_metric,
    )


def _solve_sparse_system(system: object, rhs: np.ndarray) -> np.ndarray:
    """Solve one sparse system; isolated so failures can be injected in tests."""

    if sparse_linalg is None:  # pragma: no cover - guarded by backend state
        raise RuntimeError("SciPy sparse linear algebra is unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("error", sparse_linalg.MatrixRankWarning)
        if callable(system):
            return np.asarray(system(rhs), dtype=np.float64)
        return np.asarray(sparse_linalg.spsolve(system, rhs), dtype=np.float64)


def _factor_sparse_system(matrix: object) -> object:
    """Factor one fixed sparse system; isolated for failure and reuse tests."""

    if sparse_linalg is None:  # pragma: no cover - guarded by backend state
        raise RuntimeError("SciPy sparse linear algebra is unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("error", sparse_linalg.MatrixRankWarning)
        return sparse_linalg.factorized(matrix.tocsc())


def _checked_sparse_factorization(
    matrix: object,
    *,
    stage: BFFDiskStage,
) -> object:
    try:
        return _factor_sparse_system(matrix)
    except (
        ArithmeticError,
        RuntimeError,
        ValueError,
        Warning,
        np.linalg.LinAlgError,
    ) as error:
        raise _fail(stage, f"sparse factorization failed: {error}") from error


def _checked_sparse_solve(
    matrix: object,
    rhs: np.ndarray,
    *,
    stage: BFFDiskStage,
    factorization: object | None = None,
) -> tuple[np.ndarray, float]:
    try:
        solution = np.asarray(
            _solve_sparse_system(
                matrix if factorization is None else factorization,
                rhs,
            ),
            dtype=np.float64,
        )
    except (
        ArithmeticError,
        RuntimeError,
        ValueError,
        Warning,
        np.linalg.LinAlgError,
    ) as error:
        raise _fail(stage, f"sparse solve failed: {error}") from error
    if solution.shape != rhs.shape:
        raise _fail(
            stage,
            (f"sparse solve returned shape {solution.shape}, expected {rhs.shape}"),
        )
    if not np.isfinite(solution).all():
        raise _fail(stage, "sparse solve returned nonfinite values")
    residual_values = np.asarray(matrix @ solution - rhs, dtype=np.float64)
    if not np.isfinite(residual_values).all():
        raise _fail(stage, "sparse solve residual is nonfinite")
    residual = float(np.max(np.abs(residual_values), initial=0.0))
    scale = max(1.0, float(np.max(np.abs(rhs), initial=0.0)))
    relative = residual / scale
    tolerance = max(1e-11, 4096.0 * _FLOAT_EPS * int(matrix.shape[0]))
    if relative > tolerance:
        raise _fail(stage, "sparse solve residual exceeds the finite contract")
    return solution, relative


def _dual_lengths(edge_lengths: np.ndarray) -> np.ndarray:
    dual = 0.5 * (edge_lengths + np.roll(edge_lengths, 1))
    if not np.isfinite(dual).all() or np.any(dual <= 0.0):
        raise _fail(
            BFFDiskStage.BOUNDARY_CONSTRUCTION,
            "dual boundary lengths are not positive and finite",
        )
    return dual


def _target_boundary_lengths(
    boundary_scale_factors: np.ndarray,
    source_lengths: np.ndarray,
) -> np.ndarray:
    log_lengths = 0.5 * (
        boundary_scale_factors + np.roll(boundary_scale_factors, -1)
    ) + np.log(source_lengths)
    if not np.isfinite(log_lengths).all():
        raise _fail(
            BFFDiskStage.BOUNDARY_CONSTRUCTION,
            "target boundary log-lengths are nonfinite",
        )
    log_lengths -= float(np.max(log_lengths))
    if float(np.min(log_lengths)) < math.log(np.finfo(np.float64).tiny):
        raise _fail(
            BFFDiskStage.BOUNDARY_CONSTRUCTION,
            "target boundary length dynamic range exceeds the finite contract",
        )
    lengths = np.exp(log_lengths)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0.0):
        raise _fail(
            BFFDiskStage.BOUNDARY_CONSTRUCTION,
            "target boundary lengths are not positive and finite",
        )
    return lengths


def _neumann_to_dirichlet(
    data: _IntrinsicData,
    loop: tuple[int, ...],
    target_curvature: np.ndarray,
    kkt: object,
    kkt_factorization: object,
) -> tuple[np.ndarray, float]:
    vertex_count = data.laplacian.shape[0]
    rhs = -np.asarray(data.gaussian_curvature, dtype=np.float64).copy()
    boundary_indices = np.asarray(loop, dtype=np.int64)
    rhs[boundary_indices] = -(data.boundary_curvature - target_curvature)
    compatibility = abs(math.fsum(float(value) for value in rhs))
    compatibility_scale = max(
        1.0,
        math.fsum(abs(float(value)) for value in rhs),
    )
    if compatibility / compatibility_scale > 4096.0 * _FLOAT_EPS * vertex_count:
        raise _fail(
            BFFDiskStage.POINCARE_STEKLOV,
            "Neumann data violate the Cherrier compatibility condition",
        )
    augmented_rhs = np.concatenate((rhs, [0.0]))
    augmented, residual = _checked_sparse_solve(
        kkt,
        augmented_rhs,
        stage=BFFDiskStage.POINCARE_STEKLOV,
        factorization=kkt_factorization,
    )
    solution = augmented[:vertex_count]
    boundary_values = solution[boundary_indices].copy()
    boundary_values -= math.fsum(float(value) for value in boundary_values) / len(
        boundary_values
    )
    if not np.isfinite(boundary_values).all():
        raise _fail(
            BFFDiskStage.POINCARE_STEKLOV,
            "boundary scale factors are nonfinite",
        )
    return boundary_values, residual


def _best_fit_boundary_curve(
    source_lengths: np.ndarray,
    target_lengths: np.ndarray,
    target_curvature: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    boundary_count = len(source_lengths)
    tangent_angles = np.zeros(boundary_count, dtype=np.float64)
    for index in range(1, boundary_count):
        tangent_angles[index] = tangent_angles[index - 1] + target_curvature[index]
    tangents = np.column_stack((np.cos(tangent_angles), np.sin(tangent_angles)))
    weighted_tangents = source_lengths[:, None] * tangents
    gram = tangents.T @ weighted_tangents
    try:
        multiplier = np.linalg.solve(gram, tangents.T @ target_lengths)
    except np.linalg.LinAlgError as error:
        raise _fail(
            BFFDiskStage.BOUNDARY_CONSTRUCTION,
            "best-fit boundary closure matrix is singular",
        ) from error
    adjusted = target_lengths - source_lengths * (tangents @ multiplier)
    if not np.isfinite(adjusted).all() or np.any(adjusted <= 0.0):
        raise _fail(
            BFFDiskStage.BOUNDARY_CONSTRUCTION,
            "best-fit boundary closure produced a nonpositive length",
        )
    ratios = adjusted / target_lengths
    closure = adjusted @ tangents
    closure_residual = float(np.linalg.norm(closure)) / max(
        1.0,
        math.fsum(float(value) for value in adjusted),
    )
    if not math.isfinite(closure_residual) or closure_residual > 1e-11:
        raise _fail(
            BFFDiskStage.BOUNDARY_CONSTRUCTION,
            "best-fit boundary loop does not close within the finite contract",
        )
    curve = np.zeros((boundary_count, 2), dtype=np.float64)
    if boundary_count > 1:
        curve[1:] = np.cumsum(adjusted[:-1, None] * tangents[:-1], axis=0)
    if not np.isfinite(curve).all():
        raise _fail(
            BFFDiskStage.BOUNDARY_CONSTRUCTION,
            "integrated boundary curve is nonfinite",
        )
    return (
        curve,
        closure_residual,
        float(np.min(adjusted)),
        float(np.min(ratios)),
    )


def _harmonic_extension(
    data: _IntrinsicData,
    loop: tuple[int, ...],
    boundary_curve: np.ndarray,
) -> tuple[np.ndarray, float]:
    boundary_indices = np.asarray(loop, dtype=np.int64)
    boundary_set = set(loop)
    interior_indices = np.asarray(
        [
            index
            for index in range(data.laplacian.shape[0])
            if index not in boundary_set
        ],
        dtype=np.int64,
    )
    uv = np.zeros((data.laplacian.shape[0], 2), dtype=np.float64)
    uv[boundary_indices] = boundary_curve
    if len(interior_indices) == 0:
        return uv, 0.0
    interior_matrix = data.laplacian[interior_indices][:, interior_indices]
    coupling = data.laplacian[interior_indices][:, boundary_indices]
    rhs = -(coupling @ boundary_curve)
    interior, residual = _checked_sparse_solve(
        interior_matrix,
        np.asarray(rhs, dtype=np.float64),
        stage=BFFDiskStage.HARMONIC_EXTENSION,
    )
    uv[interior_indices] = interior
    return uv, residual


def extend_bff_dirichlet_boundary(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    boundary_curve: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Extend fixed boundary values with the clean-room BFF cotangent operator.

    This is a single construction, not a selector: numerical failure is
    reported and no fallback coordinates are returned.
    """

    require_matching_disk_topology(topology, vertices, faces)
    boundary = np.asarray(boundary_curve, dtype=np.float64)
    expected_shape = (len(topology.boundary_loop), 2)
    if boundary.shape != expected_shape or not np.isfinite(boundary).all():
        raise ValueError(f"boundary_curve must be finite with shape {expected_shape}")
    if not _SCIPY_AVAILABLE:
        reason = "SciPy sparse backend is unavailable"
        if _SCIPY_IMPORT_ERROR:
            reason = f"{reason}: {_SCIPY_IMPORT_ERROR}"
        raise BFFDirichletExtensionError(BFFDiskStage.BACKEND, reason)
    try:
        data = _intrinsic_data(
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int64),
            topology,
        )
        uv, residual = _harmonic_extension(
            data,
            topology.boundary_loop,
            np.array(boundary, dtype=np.float64, order="C", copy=True),
        )
    except _BFFNumericalFailure as error:
        raise BFFDirichletExtensionError(error.stage, error.reason) from error
    boundary_indices = np.asarray(topology.boundary_loop, dtype=np.int64)
    if not np.array_equal(uv[boundary_indices], boundary):
        raise BFFDirichletExtensionError(
            BFFDiskStage.FINITE_CONTRACT,
            "Dirichlet extension changed the fixed boundary values",
        )
    return _readonly_float64(uv), float(residual)


def _canonicalize_similarity(uv: np.ndarray, loop: tuple[int, ...]) -> np.ndarray:
    result = np.asarray(uv, dtype=np.float64).copy()
    boundary_indices = np.asarray(loop, dtype=np.int64)
    center = np.mean(result[boundary_indices], axis=0, dtype=np.float64)
    result -= center
    boundary = result[boundary_indices]
    signed_area = 0.5 * math.fsum(
        float(
            boundary[index, 0] * boundary[(index + 1) % len(boundary), 1]
            - boundary[index, 1] * boundary[(index + 1) % len(boundary), 0]
        )
        for index in range(len(boundary))
    )
    if not math.isfinite(signed_area) or signed_area == 0.0:
        raise _fail(
            BFFDiskStage.FINITE_CONTRACT,
            "boundary orientation is unresolved",
        )
    if signed_area < 0.0:
        result[:, 1] *= -1.0
        boundary = result[boundary_indices]
    anchor = boundary[0]
    anchor_norm = float(np.linalg.norm(anchor))
    if not math.isfinite(anchor_norm) or anchor_norm <= 0.0:
        raise _fail(
            BFFDiskStage.FINITE_CONTRACT,
            "boundary phase anchor is unresolved",
        )
    cosine = anchor[0] / anchor_norm
    sine = anchor[1] / anchor_norm
    rotation = np.asarray(((cosine, -sine), (sine, cosine)), dtype=np.float64)
    result = result @ rotation
    boundary = result[boundary_indices]
    radius = math.sqrt(
        math.fsum(float(np.dot(value, value)) for value in boundary) / len(boundary)
    )
    if not math.isfinite(radius) or radius <= 0.0:
        raise _fail(
            BFFDiskStage.FINITE_CONTRACT,
            "boundary similarity scale is unresolved",
        )
    result /= radius
    if not np.isfinite(result).all():
        raise _fail(BFFDiskStage.FINITE_CONTRACT, "canonical UV array is nonfinite")
    return result


def _boundary_phases(uv: np.ndarray, loop: tuple[int, ...]) -> tuple[float, ...]:
    boundary = np.asarray(uv, dtype=np.float64)[np.asarray(loop, dtype=np.int64)]
    center = np.mean(boundary, axis=0, dtype=np.float64)
    angles = np.unwrap(
        np.arctan2(boundary[:, 1] - center[1], boundary[:, 0] - center[0])
    )
    angles -= angles[0]
    angles[0] = 0.0
    increments = np.diff(angles)
    closing = _TWO_PI - float(angles[-1])
    if (
        not np.isfinite(angles).all()
        or np.any(increments <= 0.0)
        or not math.isfinite(closing)
        or closing <= 0.0
    ):
        raise _fail(
            BFFDiskStage.FINITE_CONTRACT,
            "BFF boundary does not provide a strict positive degree-one phase",
        )
    return tuple(float(value) for value in angles)


def _orientation_diagnostics(
    uv: np.ndarray,
    faces: np.ndarray,
) -> tuple[int, int, int, float]:
    triangles = np.asarray(uv, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    determinants = (triangles[:, 1, 0] - triangles[:, 0, 0]) * (
        triangles[:, 2, 1] - triangles[:, 0, 1]
    ) - (triangles[:, 1, 1] - triangles[:, 0, 1]) * (
        triangles[:, 2, 0] - triangles[:, 0, 0]
    )
    if not np.isfinite(determinants).all():
        raise _fail(BFFDiskStage.FINITE_CONTRACT, "face orientation is nonfinite")
    return (
        int(np.count_nonzero(determinants > 0.0)),
        int(np.count_nonzero(determinants == 0.0)),
        int(np.count_nonzero(determinants < 0.0)),
        float(np.min(determinants)),
    )


def _conformal_objective(
    data: _IntrinsicData,
    faces: np.ndarray,
    uv: np.ndarray,
) -> float:
    triangles = np.asarray(uv, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    objective_terms = np.empty(len(faces), dtype=np.float64)
    for index in range(len(faces)):
        first = data.face_edge_one[index]
        second = data.face_edge_two[index]
        first_length = float(np.linalg.norm(first))
        projection = float(np.dot(first, second)) / first_length
        height = 2.0 * data.face_areas[index] / first_length
        physical_frame = np.asarray(
            ((first_length, projection), (0.0, height)),
            dtype=np.float64,
        )
        uv_frame = np.column_stack(
            (
                triangles[index, 1] - triangles[index, 0],
                triangles[index, 2] - triangles[index, 0],
            )
        )
        try:
            jacobian = np.linalg.solve(physical_frame.T, uv_frame.T).T
            singular_values = np.linalg.svd(jacobian, compute_uv=False)
        except np.linalg.LinAlgError as error:
            raise _fail(
                BFFDiskStage.FINITE_CONTRACT,
                "conformal objective frame solve is unresolved",
            ) from error
        if not np.isfinite(singular_values).all() or singular_values[-1] <= 0.0:
            raise _fail(
                BFFDiskStage.FINITE_CONTRACT,
                "conformal objective has a nonpositive singular value",
            )
        ratio = float(singular_values[0] / singular_values[-1])
        objective_terms[index] = 0.5 * (ratio + 1.0 / ratio)
    objective = float(
        np.dot(data.face_areas, objective_terms) / np.sum(data.face_areas)
    )
    if not math.isfinite(objective) or objective < 1.0 - 128.0 * _FLOAT_EPS:
        raise _fail(BFFDiskStage.FINITE_CONTRACT, "conformal objective is invalid")
    return max(1.0, objective)


def _radius_coefficient_of_variation(
    uv: np.ndarray,
    loop: tuple[int, ...],
) -> float:
    boundary = np.asarray(uv, dtype=np.float64)[np.asarray(loop, dtype=np.int64)]
    center = np.mean(boundary, axis=0, dtype=np.float64)
    radii = np.linalg.norm(boundary - center, axis=1)
    mean = float(np.mean(radii))
    if not np.isfinite(radii).all() or not math.isfinite(mean) or mean <= 0.0:
        raise _fail(BFFDiskStage.FINITE_CONTRACT, "boundary radii are unresolved")
    return float(np.std(radii) / mean)


def _successful_candidate(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    fallback: PositiveWeightDiskCandidate,
    data: _IntrinsicData,
    *,
    maximum_iterations: int,
    convergence_tolerance: float,
) -> BFFDiskCandidate:
    loop = topology.boundary_loop
    boundary_u = np.zeros(len(loop), dtype=np.float64)
    positive_seed_rescue_count = 0

    if sparse is None:  # pragma: no cover - guarded before construction
        raise _fail(BFFDiskStage.BACKEND, "SciPy sparse matrices are unavailable")
    vertex_count = data.laplacian.shape[0]
    ones = sparse.csr_matrix(np.ones((vertex_count, 1), dtype=np.float64))
    kkt = sparse.bmat(
        [[data.laplacian, ones], [ones.transpose(), None]],
        format="csr",
        dtype=np.float64,
    )
    kkt_factorization = _checked_sparse_factorization(
        kkt,
        stage=BFFDiskStage.POINCARE_STEKLOV,
    )

    maximum_curvature_residual = 0.0
    maximum_closure_residual = 0.0
    maximum_solve_residual = 0.0
    minimum_target_length = math.inf
    minimum_adjusted_length = math.inf
    minimum_adjusted_ratio = math.inf
    converged = False
    completed_iterations = 0
    final_scale_factor_change = math.inf
    for iteration in range(maximum_iterations):
        target_lengths = _target_boundary_lengths(
            boundary_u,
            data.boundary_lengths,
        )
        dual = _dual_lengths(target_lengths)
        target_curvature = _TWO_PI * dual / math.fsum(float(value) for value in dual)
        if not np.isfinite(target_curvature).all() or np.any(target_curvature <= 0.0):
            raise _fail(
                BFFDiskStage.BOUNDARY_CONSTRUCTION,
                "disk-iteration curvature update is nonpositive or nonfinite",
            )
        curvature_residual = abs(
            math.fsum(float(value) for value in target_curvature) - _TWO_PI
        )
        maximum_curvature_residual = max(maximum_curvature_residual, curvature_residual)
        updated_boundary_u, neumann_residual = _neumann_to_dirichlet(
            data,
            loop,
            target_curvature,
            kkt,
            kkt_factorization,
        )
        scale_factor_change = float(
            np.max(np.abs(updated_boundary_u - boundary_u), initial=0.0)
        )
        final_scale_factor_change = scale_factor_change
        boundary_u = updated_boundary_u
        maximum_solve_residual = max(maximum_solve_residual, neumann_residual)
        minimum_target_length = min(
            minimum_target_length,
            float(np.min(target_lengths)),
        )
        completed_iterations = iteration + 1
        converged = scale_factor_change <= convergence_tolerance

    target_lengths = _target_boundary_lengths(boundary_u, data.boundary_lengths)
    curve, closure_residual, adjusted_minimum, adjusted_ratio = (
        _best_fit_boundary_curve(
            data.boundary_lengths,
            target_lengths,
            target_curvature,
        )
    )
    extended, harmonic_residual = _harmonic_extension(data, loop, curve)
    current_uv = _canonicalize_similarity(extended, loop)
    maximum_closure_residual = max(maximum_closure_residual, closure_residual)
    maximum_solve_residual = max(maximum_solve_residual, harmonic_residual)
    minimum_target_length = min(
        minimum_target_length,
        float(np.min(target_lengths)),
    )
    minimum_adjusted_length = min(minimum_adjusted_length, adjusted_minimum)
    minimum_adjusted_ratio = min(minimum_adjusted_ratio, adjusted_ratio)

    phases = _boundary_phases(current_uv, loop)
    positive, zero, negative, minimum_area = _orientation_diagnostics(current_uv, faces)
    baseline_objective = _conformal_objective(data, faces, fallback.uv)
    candidate_objective = _conformal_objective(data, faces, current_uv)
    uv_sha256 = disk_uv_digest(current_uv)
    evidence = BFFDiskEvidence(
        algorithm=_ALGORITHM,
        algorithm_version=_ALGORITHM_VERSION,
        iteration_count=completed_iterations,
        maximum_iterations=maximum_iterations,
        convergence_tolerance=convergence_tolerance,
        final_scale_factor_change=final_scale_factor_change,
        converged=converged,
        finite_contract_passed=True,
        positive_seed_rescue_count=positive_seed_rescue_count,
        gauss_bonnet_residual=data.gauss_bonnet_residual,
        maximum_target_curvature_sum_residual=maximum_curvature_residual,
        maximum_boundary_closure_residual=maximum_closure_residual,
        maximum_linear_solve_residual=maximum_solve_residual,
        minimum_target_boundary_length=minimum_target_length,
        minimum_adjusted_boundary_length=minimum_adjusted_length,
        minimum_adjusted_length_ratio=minimum_adjusted_ratio,
        boundary_radius_coefficient_of_variation=(
            _radius_coefficient_of_variation(current_uv, loop)
        ),
        baseline_conformal_objective=baseline_objective,
        candidate_conformal_objective=candidate_objective,
        conformal_objective_improvement=baseline_objective - candidate_objective,
        positive_face_count=positive,
        zero_face_count=zero,
        negative_face_count=negative,
        minimum_signed_double_area=minimum_area,
        intrinsic_metric=data.intrinsic_metric,
        topology_sha256=topology.certificate_sha256,
        source_vertices_sha256=topology.vertices_sha256,
        source_faces_sha256=topology.faces_sha256,
        fallback_uv_sha256=fallback.uv_sha256,
        candidate_uv_sha256=uv_sha256,
    )
    return BFFDiskCandidate(
        uv=current_uv,
        native_vertices=vertices,
        native_faces=faces,
        native_vertex_indices=tuple(range(len(vertices))),
        native_face_indices=tuple(range(len(faces))),
        boundary_loop=loop,
        boundary_phases=phases,
        evidence=evidence,
        topology=topology,
        topology_sha256=topology.certificate_sha256,
        uv_sha256=uv_sha256,
    )


def _failure_result(
    state: BFFDiskState,
    stage: BFFDiskStage,
    reason: str,
    topology: DiskTopologyCertificate,
    fallback: PositiveWeightDiskCandidate,
    intrinsic_metric: BFFIntrinsicMetricEvidence,
) -> BFFDiskResult:
    failure = BFFDiskFailureEvidence(
        state=state,
        stage=stage,
        reason=reason,
        intrinsic_metric=intrinsic_metric,
        topology_sha256=topology.certificate_sha256,
        fallback_uv_sha256=fallback.uv_sha256,
    )
    return BFFDiskResult(
        state=state,
        candidate=None,
        fallback=fallback,
        failure=failure,
    )


def build_bff_disk_candidate(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    *,
    maximum_iterations: int = 10,
    convergence_tolerance: float = 1e-10,
) -> BFFDiskResult:
    """Attempt BFF and retain an uncertified fallback candidate.

    Input binding and topology errors propagate to the caller.  Once a matching
    disk and its uncertified fallback candidate exist, backend absence and finite
    numerical failures become typed terminal results whose ``uv`` and
    ``boundary_phases`` properties expose that retained candidate.  A successful
    BFF result also remains only a candidate and must be checked by
    ``atlas.disk_certificate.certify_disk_map``.
    """

    require_matching_disk_topology(topology, vertices, faces)
    if isinstance(maximum_iterations, bool) or not isinstance(
        maximum_iterations,
        Integral,
    ):
        raise TypeError("maximum_iterations must be an integer")
    maximum_iterations = int(maximum_iterations)
    if maximum_iterations < 1:
        raise ValueError("maximum_iterations must be positive")
    convergence_tolerance = _finite_float(
        convergence_tolerance,
        name="convergence_tolerance",
    )
    if convergence_tolerance <= 0.0:
        raise ValueError("convergence_tolerance must be strictly positive")

    native_vertices = np.asarray(vertices, dtype=np.float64)
    native_faces = np.asarray(faces, dtype=np.int64)
    fallback = build_positive_weight_disk_candidate(
        native_vertices,
        native_faces,
        topology,
    )
    if not _SCIPY_AVAILABLE:
        reason = "SciPy sparse backend is unavailable"
        if _SCIPY_IMPORT_ERROR:
            reason = f"{reason}: {_SCIPY_IMPORT_ERROR}"
        return _failure_result(
            BFFDiskState.BACKEND_UNAVAILABLE,
            BFFDiskStage.BACKEND,
            reason,
            topology,
            fallback,
            _unevaluated_intrinsic_metric(BFFIntrinsicMetricDisposition.NOT_EVALUATED),
        )
    try:
        data = _intrinsic_data(native_vertices, native_faces, topology)
    except _BFFNumericalFailure as error:
        intrinsic_metric = error.intrinsic_metric
        if intrinsic_metric is None:
            intrinsic_metric = _unevaluated_intrinsic_metric(
                BFFIntrinsicMetricDisposition.RAW_INTRINSIC_METRIC_UNRESOLVED
            )
        return _failure_result(
            BFFDiskState.NUMERICALLY_UNRESOLVED,
            error.stage,
            error.reason,
            topology,
            fallback,
            intrinsic_metric,
        )
    try:
        candidate = _successful_candidate(
            native_vertices,
            native_faces,
            topology,
            fallback,
            data,
            maximum_iterations=maximum_iterations,
            convergence_tolerance=convergence_tolerance,
        )
    except _BFFNumericalFailure as error:
        return _failure_result(
            BFFDiskState.NUMERICALLY_UNRESOLVED,
            error.stage,
            error.reason,
            topology,
            fallback,
            data.intrinsic_metric,
        )
    return BFFDiskResult(
        state=BFFDiskState.CANDIDATE,
        candidate=candidate,
        fallback=fallback,
        failure=None,
    )


__all__ = [
    "BFFDirichletExtensionError",
    "BFFDiskCandidate",
    "BFFDiskEvidence",
    "BFFDiskFailureEvidence",
    "BFFIntrinsicMetricDisposition",
    "BFFIntrinsicMetricEvidence",
    "BFFDiskResult",
    "BFFDiskStage",
    "BFFDiskState",
    "build_bff_disk_candidate",
    "extend_bff_dirichlet_boundary",
]
