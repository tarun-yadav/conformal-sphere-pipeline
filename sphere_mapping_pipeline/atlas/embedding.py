"""Exact physical PL-embedding certificate for annular triangle meshes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import InitVar, dataclass, field
from enum import Enum
from fractions import Fraction
from functools import lru_cache
import hashlib
import heapq
import json
import math
from numbers import Integral, Real
import struct
from typing import ClassVar, TypeAlias

import numpy as np

from .topology import (
    AnnularTopology,
    _FactoryIssuedRecord,
    _is_factory_issued_record,
    _require_factory_issued_record,
    validate_annular_topology,
)


_EMBEDDING_FACTORY_TOKEN = object()
_FLOAT_EPS = np.finfo(np.float64).eps
_FLOAT_TINY = np.finfo(np.float64).tiny
_CCW_ERRBOUND_A = (3.0 + 16.0 * _FLOAT_EPS) * _FLOAT_EPS
_O3D_ERRBOUND_A = (7.0 + 56.0 * _FLOAT_EPS) * _FLOAT_EPS
_BVH_LEAF_SIZE = 8

_ExactPoint2: TypeAlias = tuple[Fraction, Fraction]
_ExactPoint3: TypeAlias = tuple[Fraction, Fraction, Fraction]


class PhysicalEmbeddingStage(str, Enum):
    """Proof stage that rejected a physical realization."""

    INPUT = "input"
    FACE_DEGENERACY = "face_degeneracy"
    BOUNDARY = "boundary"
    FACE_INTERSECTION = "face_intersection"
    TOPOLOGY_BINDING = "topology_binding"
    VERTEX_DISJOINT_FACE_CLEARANCE = "vertex_disjoint_face_clearance"
    CERTIFICATE_BINDING = "certificate_binding"


class PhysicalEmbeddingReason(str, Enum):
    """Typed reason for an unavailable physical embedding certificate."""

    INVALID_VERTICES = "invalid_vertices"
    INVALID_FACES = "invalid_faces"
    INVALID_VERTEX_DISJOINT_FACE_CLEARANCE = "invalid_vertex_disjoint_face_clearance"
    INVALID_EXACT_MINIMUM_REQUEST = "invalid_exact_minimum_request"
    DEGENERATE_FACE = "degenerate_face"
    BOUNDARY_SELF_INTERSECTION = "boundary_self_intersection"
    BOUNDARY_LOOP_INTERSECTION = "boundary_loop_intersection"
    COINCIDENT_FACES = "coincident_faces"
    NONINCIDENT_FACE_INTERSECTION = "nonincident_face_intersection"
    INTERSECTION_BEYOND_SHARED_SIMPLEX = "intersection_beyond_shared_simplex"
    TOPOLOGY_MISMATCH = "topology_mismatch"
    VERTEX_DISJOINT_FACE_CLEARANCE_VIOLATION = (
        "vertex_disjoint_face_clearance_violation"
    )
    CERTIFICATE_MISMATCH = "certificate_mismatch"


class VertexDisjointFaceClearanceState(str, Enum):
    """State of the optional vertex-disjoint face-clearance policy."""

    NOT_REQUESTED = "not_requested"
    CERTIFIED = "certified"


class ExactVertexDisjointFaceMinimumState(str, Enum):
    """Evidence state for the optional exact global minimum computation."""

    NOT_COMPUTED = "not_computed"
    CERTIFIED = "certified"
    UNDEFINED_NO_VERTEX_DISJOINT_PAIRS = "undefined_no_vertex_disjoint_pairs"


def _bytes_backed_int(values: np.ndarray | list[int]) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=np.int64)
    return np.frombuffer(
        contiguous.tobytes(order="C"),
        dtype=contiguous.dtype,
    ).reshape(contiguous.shape)


def _validate_count(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    validated = int(value)
    if validated < 0:
        raise ValueError(f"{name} must be nonnegative")
    return validated


def _validate_digest(value: str, *, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 hexadecimal digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{name} must be a SHA-256 hexadecimal digest") from error
    return value.lower()


def _validated_vertex_disjoint_face_clearance_value(value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("minimum_vertex_disjoint_face_clearance must be a real number")
    try:
        validated = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            "minimum_vertex_disjoint_face_clearance must be representable as float64"
        ) from error
    if not math.isfinite(validated) or validated < 0.0:
        raise ValueError(
            "minimum_vertex_disjoint_face_clearance must be finite and nonnegative"
        )
    if validated == 0.0 and value != 0:
        raise ValueError("minimum_vertex_disjoint_face_clearance underflows binary64")
    return validated


def _validated_requested_vertex_disjoint_face_clearance(value: Real) -> float:
    try:
        return _validated_vertex_disjoint_face_clearance_value(value)
    except (TypeError, ValueError):
        _raise_embedding_error(
            PhysicalEmbeddingStage.INPUT,
            PhysicalEmbeddingReason.INVALID_VERTEX_DISJOINT_FACE_CLEARANCE,
            "minimum_vertex_disjoint_face_clearance must be a finite, "
            "representable, nonnegative binary64 value",
        )


@dataclass(frozen=True, slots=True)
class PhysicalEmbeddingFailureEvidence(_FactoryIssuedRecord):
    """Immutable indices, proof counts, and vertex-disjoint-face evidence."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _EMBEDDING_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    stage: PhysicalEmbeddingStage
    reason: PhysicalEmbeddingReason
    message: str
    offending_face_pair: np.ndarray = field(compare=False, repr=False)
    offending_segment_pair: np.ndarray = field(compare=False, repr=False)
    triangle_candidate_pair_count: int
    boundary_segment_candidate_pair_count: int
    vertex_disjoint_face_clearance_candidate_pair_count: int
    exact_predicate_fallback_count: int
    requested_vertex_disjoint_face_clearance: float
    offending_vertex_disjoint_face_separation_squared_exact: Fraction | None
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _EMBEDDING_FACTORY_TOKEN:
            raise TypeError(
                "PhysicalEmbeddingFailureEvidence must be created by the "
                "physical embedding factory"
            )
        if not isinstance(self.stage, PhysicalEmbeddingStage):
            raise TypeError("stage must be a PhysicalEmbeddingStage")
        if not isinstance(self.reason, PhysicalEmbeddingReason):
            raise TypeError("reason must be a PhysicalEmbeddingReason")
        if not isinstance(self.message, str) or not self.message:
            raise ValueError("message must be nonempty text")

        face_pair = _bytes_backed_int(self.offending_face_pair)
        segment_pair = _bytes_backed_int(self.offending_segment_pair)
        if face_pair.ndim != 1 or len(face_pair) not in (0, 1, 2):
            raise ValueError("offending_face_pair must have zero, one, or two indices")
        if segment_pair.shape not in ((0, 2), (2, 2)):
            raise ValueError("offending_segment_pair must have shape (0, 2) or (2, 2)")
        if np.any(face_pair < 0) or np.any(segment_pair < 0):
            raise ValueError("offending indices must be nonnegative")

        for name in (
            "triangle_candidate_pair_count",
            "boundary_segment_candidate_pair_count",
            "vertex_disjoint_face_clearance_candidate_pair_count",
            "exact_predicate_fallback_count",
        ):
            object.__setattr__(
                self,
                name,
                _validate_count(getattr(self, name), name=name),
            )
        requested = _validated_vertex_disjoint_face_clearance_value(
            self.requested_vertex_disjoint_face_clearance
        )
        offending_separation = (
            self.offending_vertex_disjoint_face_separation_squared_exact
        )
        if offending_separation is not None:
            if not isinstance(offending_separation, Fraction):
                raise TypeError(
                    "offending_vertex_disjoint_face_separation_squared_exact "
                    "must be a Fraction or None"
                )
            if offending_separation < 0:
                raise ValueError(
                    "offending_vertex_disjoint_face_separation_squared_exact "
                    "must be nonnegative"
                )

        object.__setattr__(self, "offending_face_pair", face_pair)
        object.__setattr__(self, "offending_segment_pair", segment_pair)
        object.__setattr__(
            self,
            "requested_vertex_disjoint_face_clearance",
            requested,
        )
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> PhysicalEmbeddingFailureEvidence:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> PhysicalEmbeddingFailureEvidence:
        memo[id(self)] = self
        return self


class PhysicalEmbeddingError(RuntimeError):
    """Typed failure of embedding or vertex-disjoint face-clearance proof."""

    def __init__(
        self,
        stage: PhysicalEmbeddingStage,
        reason: PhysicalEmbeddingReason,
        message: str,
        *,
        offending_face_pair: np.ndarray | list[int] | None = None,
        offending_segment_pair: np.ndarray | list[list[int]] | None = None,
        triangle_candidate_pair_count: int = 0,
        boundary_segment_candidate_pair_count: int = 0,
        vertex_disjoint_face_clearance_candidate_pair_count: int = 0,
        exact_predicate_fallback_count: int = 0,
        requested_vertex_disjoint_face_clearance: Real = 0.0,
        offending_vertex_disjoint_face_separation_squared_exact: Fraction | None = None,
    ) -> None:
        evidence = PhysicalEmbeddingFailureEvidence(
            stage=stage,
            reason=reason,
            message=str(message),
            offending_face_pair=(
                np.empty(0, dtype=np.int64)
                if offending_face_pair is None
                else np.asarray(offending_face_pair, dtype=np.int64)
            ),
            offending_segment_pair=(
                np.empty((0, 2), dtype=np.int64)
                if offending_segment_pair is None
                else np.asarray(offending_segment_pair, dtype=np.int64)
            ),
            triangle_candidate_pair_count=triangle_candidate_pair_count,
            boundary_segment_candidate_pair_count=(
                boundary_segment_candidate_pair_count
            ),
            vertex_disjoint_face_clearance_candidate_pair_count=(
                vertex_disjoint_face_clearance_candidate_pair_count
            ),
            exact_predicate_fallback_count=exact_predicate_fallback_count,
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
            offending_vertex_disjoint_face_separation_squared_exact=(
                offending_vertex_disjoint_face_separation_squared_exact
            ),
            _factory_token=_EMBEDDING_FACTORY_TOKEN,
        )
        self.evidence = evidence
        self.stage = evidence.stage
        self.reason = evidence.reason
        super().__init__(
            f"{evidence.stage.value}/{evidence.reason.value}: {evidence.message}"
        )


@dataclass(frozen=True, slots=True)
class PhysicalEmbeddingCertificate(_FactoryIssuedRecord):
    """Factory proof of PL embedding with optional separation evidence."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _EMBEDDING_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    topology: AnnularTopology
    vertex_count: int
    face_count: int
    vertices_digest: str
    faces_digest: str
    topology_digest: str
    triangle_candidate_pair_count: int
    boundary_segment_candidate_pair_count: int
    vertex_disjoint_face_clearance_candidate_pair_count: int
    exact_vertex_disjoint_face_minimum_candidate_pair_count: int
    exact_predicate_fallback_count: int
    requested_vertex_disjoint_face_clearance: float
    vertex_disjoint_face_clearance_state: VertexDisjointFaceClearanceState
    certified_vertex_disjoint_face_separation_lower_bound: float
    exact_vertex_disjoint_face_minimum_state: ExactVertexDisjointFaceMinimumState
    minimum_vertex_disjoint_face_separation_squared_exact: Fraction | None
    closest_vertex_disjoint_face_pair: np.ndarray = field(compare=False, repr=False)
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _EMBEDDING_FACTORY_TOKEN:
            raise TypeError(
                "PhysicalEmbeddingCertificate must be created by "
                "validate_physical_embedding"
            )
        _require_factory_issued_record(self.topology, AnnularTopology)
        vertex_count = _validate_count(self.vertex_count, name="vertex_count")
        face_count = _validate_count(self.face_count, name="face_count")
        if vertex_count == 0 or face_count == 0:
            raise ValueError("certificate vertex and face counts must be positive")
        if vertex_count != self.topology.vertex_count:
            raise ValueError("vertex_count must equal the topology vertex count")
        if face_count != self.topology.face_count:
            raise ValueError("face_count must equal the topology face count")

        for name in (
            "triangle_candidate_pair_count",
            "boundary_segment_candidate_pair_count",
            "vertex_disjoint_face_clearance_candidate_pair_count",
            "exact_vertex_disjoint_face_minimum_candidate_pair_count",
            "exact_predicate_fallback_count",
        ):
            object.__setattr__(
                self,
                name,
                _validate_count(getattr(self, name), name=name),
            )
        requested = _validated_vertex_disjoint_face_clearance_value(
            self.requested_vertex_disjoint_face_clearance
        )
        state = self.vertex_disjoint_face_clearance_state
        if not isinstance(state, VertexDisjointFaceClearanceState):
            raise TypeError(
                "vertex_disjoint_face_clearance_state must be a "
                "VertexDisjointFaceClearanceState"
            )
        if (
            requested == 0.0
            and state is not VertexDisjointFaceClearanceState.NOT_REQUESTED
        ):
            raise ValueError(
                "zero vertex-disjoint face clearance must have NOT_REQUESTED state"
            )
        if requested > 0.0 and state is not VertexDisjointFaceClearanceState.CERTIFIED:
            raise ValueError(
                "positive vertex-disjoint face clearance must have CERTIFIED state"
            )
        lower_bound = _validated_vertex_disjoint_face_clearance_value(
            self.certified_vertex_disjoint_face_separation_lower_bound
        )
        if lower_bound != requested:
            raise ValueError(
                "certified_vertex_disjoint_face_separation_lower_bound must equal "
                "the requested policy"
            )
        minimum_state = self.exact_vertex_disjoint_face_minimum_state
        if not isinstance(minimum_state, ExactVertexDisjointFaceMinimumState):
            raise TypeError(
                "exact_vertex_disjoint_face_minimum_state must be an "
                "ExactVertexDisjointFaceMinimumState"
            )
        minimum = self.minimum_vertex_disjoint_face_separation_squared_exact
        if minimum is not None:
            if not isinstance(minimum, Fraction):
                raise TypeError(
                    "minimum_vertex_disjoint_face_separation_squared_exact "
                    "must be a Fraction or None"
                )
            if minimum < 0:
                raise ValueError(
                    "minimum_vertex_disjoint_face_separation_squared_exact "
                    "must be nonnegative"
                )

        closest = _bytes_backed_int(self.closest_vertex_disjoint_face_pair)
        if closest.ndim != 1 or len(closest) not in (0, 2):
            raise ValueError(
                "closest_vertex_disjoint_face_pair must have zero or two indices"
            )
        if np.any(closest < 0) or np.any(closest >= face_count):
            raise ValueError(
                "closest_vertex_disjoint_face_pair contains an invalid face index"
            )
        minimum_candidate_count = (
            self.exact_vertex_disjoint_face_minimum_candidate_pair_count
        )
        if minimum_state is ExactVertexDisjointFaceMinimumState.NOT_COMPUTED and (
            minimum_candidate_count != 0 or minimum is not None or len(closest) != 0
        ):
            raise ValueError(
                "NOT_COMPUTED exact-minimum evidence must have zero candidates and "
                "no minimum or closest pair"
            )
        if (
            minimum_state
            is ExactVertexDisjointFaceMinimumState.UNDEFINED_NO_VERTEX_DISJOINT_PAIRS
            and (minimum is not None or len(closest) != 0)
        ):
            raise ValueError(
                "undefined exact-minimum evidence must not contain a minimum or pair"
            )
        if minimum_state is ExactVertexDisjointFaceMinimumState.CERTIFIED and (
            minimum_candidate_count == 0 or minimum is None or len(closest) != 2
        ):
            raise ValueError(
                "CERTIFIED exact-minimum evidence requires candidates, minimum, and "
                "closest pair"
            )
        if (minimum is None) != (len(closest) == 0):
            raise ValueError(
                "closest_vertex_disjoint_face_pair must accompany the exact "
                "vertex-disjoint face minimum separation"
            )

        object.__setattr__(self, "vertex_count", vertex_count)
        object.__setattr__(self, "face_count", face_count)
        object.__setattr__(
            self,
            "vertices_digest",
            _validate_digest(self.vertices_digest, name="vertices_digest"),
        )
        object.__setattr__(
            self,
            "faces_digest",
            _validate_digest(self.faces_digest, name="faces_digest"),
        )
        object.__setattr__(
            self,
            "topology_digest",
            _validate_digest(self.topology_digest, name="topology_digest"),
        )
        object.__setattr__(
            self,
            "requested_vertex_disjoint_face_clearance",
            requested,
        )
        object.__setattr__(
            self,
            "certified_vertex_disjoint_face_separation_lower_bound",
            lower_bound,
        )
        object.__setattr__(self, "closest_vertex_disjoint_face_pair", closest)
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> PhysicalEmbeddingCertificate:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> PhysicalEmbeddingCertificate:
        memo[id(self)] = self
        return self


@dataclass(slots=True)
class _PredicateCounter:
    exact_fallback_count: int = 0


@dataclass(frozen=True, slots=True)
class _IntersectionGeometry:
    dimension: int
    points: tuple[_ExactPoint3, ...]


@dataclass(slots=True)
class _BVHNode:
    lower: np.ndarray
    upper: np.ndarray
    indices: np.ndarray | None
    left: _BVHNode | None
    right: _BVHNode | None
    count: int
    serial: int
    minimum_index: int

    @property
    def is_leaf(self) -> bool:
        return self.indices is not None


class AABBCandidateFrontierLimitError(RuntimeError):
    """A deterministic AABB traversal exhausted its live-frontier budget."""

    def __init__(self, maximum_frontier_entries: int) -> None:
        self.maximum_frontier_entries = maximum_frontier_entries
        super().__init__(
            f"AABB candidate frontier exceeded {maximum_frontier_entries} live entries"
        )


def _raise_embedding_error(
    stage: PhysicalEmbeddingStage,
    reason: PhysicalEmbeddingReason,
    message: str,
    *,
    counter: _PredicateCounter | None = None,
    triangle_candidates: int = 0,
    boundary_candidates: int = 0,
    vertex_disjoint_face_clearance_candidates: int = 0,
    requested_vertex_disjoint_face_clearance: float = 0.0,
    offending_face_pair: np.ndarray | list[int] | None = None,
    offending_segment_pair: np.ndarray | list[list[int]] | None = None,
    offending_vertex_disjoint_face_separation_squared_exact: Fraction | None = None,
) -> None:
    raise PhysicalEmbeddingError(
        stage,
        reason,
        message,
        offending_face_pair=offending_face_pair,
        offending_segment_pair=offending_segment_pair,
        triangle_candidate_pair_count=triangle_candidates,
        boundary_segment_candidate_pair_count=boundary_candidates,
        vertex_disjoint_face_clearance_candidate_pair_count=(
            vertex_disjoint_face_clearance_candidates
        ),
        exact_predicate_fallback_count=(
            0 if counter is None else counter.exact_fallback_count
        ),
        requested_vertex_disjoint_face_clearance=(
            requested_vertex_disjoint_face_clearance
        ),
        offending_vertex_disjoint_face_separation_squared_exact=(
            offending_vertex_disjoint_face_separation_squared_exact
        ),
    )


def _validated_arrays(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    raw_vertices = np.asarray(vertices)
    if raw_vertices.ndim != 2 or raw_vertices.shape[1] != 3:
        _raise_embedding_error(
            PhysicalEmbeddingStage.INPUT,
            PhysicalEmbeddingReason.INVALID_VERTICES,
            "vertices must have shape (V, 3)",
        )
    if not np.issubdtype(raw_vertices.dtype, np.number) or np.issubdtype(
        raw_vertices.dtype,
        np.complexfloating,
    ):
        _raise_embedding_error(
            PhysicalEmbeddingStage.INPUT,
            PhysicalEmbeddingReason.INVALID_VERTICES,
            "vertices must contain real numeric coordinates",
        )
    validated_vertices = np.asarray(raw_vertices, dtype=np.float64)
    if len(validated_vertices) == 0 or not np.isfinite(validated_vertices).all():
        _raise_embedding_error(
            PhysicalEmbeddingStage.INPUT,
            PhysicalEmbeddingReason.INVALID_VERTICES,
            "vertices must be nonempty and finite",
        )

    raw_faces = np.asarray(faces)
    if raw_faces.ndim != 2 or raw_faces.shape[1] != 3:
        _raise_embedding_error(
            PhysicalEmbeddingStage.INPUT,
            PhysicalEmbeddingReason.INVALID_FACES,
            "faces must have shape (F, 3)",
        )
    if not np.issubdtype(raw_faces.dtype, np.integer):
        _raise_embedding_error(
            PhysicalEmbeddingStage.INPUT,
            PhysicalEmbeddingReason.INVALID_FACES,
            "faces must contain integer vertex indices",
        )
    validated_faces = np.asarray(raw_faces, dtype=np.int64)
    if (
        len(validated_faces) == 0
        or validated_faces.min() < 0
        or validated_faces.max() >= len(validated_vertices)
    ):
        _raise_embedding_error(
            PhysicalEmbeddingStage.INPUT,
            PhysicalEmbeddingReason.INVALID_FACES,
            "faces must be nonempty and reference existing vertices",
        )
    return validated_vertices, validated_faces


@lru_cache(maxsize=131_072)
def _fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def _exact_point2(point: np.ndarray) -> _ExactPoint2:
    return (_fraction(point[0]), _fraction(point[1]))


def _exact_point3(point: np.ndarray) -> _ExactPoint3:
    return (_fraction(point[0]), _fraction(point[1]), _fraction(point[2]))


def _sub3(a: _ExactPoint3, b: _ExactPoint3) -> _ExactPoint3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add3(a: _ExactPoint3, b: _ExactPoint3) -> _ExactPoint3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale3(value: Fraction, vector: _ExactPoint3) -> _ExactPoint3:
    return (value * vector[0], value * vector[1], value * vector[2])


def _dot3(a: _ExactPoint3, b: _ExactPoint3) -> Fraction:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: _ExactPoint3, b: _ExactPoint3) -> _ExactPoint3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _orient2d_exact(
    a: _ExactPoint2,
    b: _ExactPoint2,
    c: _ExactPoint2,
) -> Fraction:
    return (a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0])


def _orient3d_exact(
    a: _ExactPoint3,
    b: _ExactPoint3,
    c: _ExactPoint3,
    d: _ExactPoint3,
) -> Fraction:
    ad = _sub3(a, d)
    bd = _sub3(b, d)
    cd = _sub3(c, d)
    return _dot3(ad, _cross3(bd, cd))


def _sign(value: Fraction | float) -> int:
    return 1 if value > 0 else -1 if value < 0 else 0


def _normal_or_zero(value: float) -> bool:
    return math.isfinite(value) and (value == 0.0 or abs(value) >= _FLOAT_TINY)


def _safe_product(first: float, second: float, product: float) -> bool:
    return _normal_or_zero(product) and not (
        first != 0.0 and second != 0.0 and product == 0.0
    )


def _orient2d_sign(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    counter: _PredicateCounter,
) -> int:
    acx = float(a[0]) - float(c[0])
    bcx = float(b[0]) - float(c[0])
    acy = float(a[1]) - float(c[1])
    bcy = float(b[1]) - float(c[1])
    left = acx * bcy
    right = acy * bcx
    determinant = left - right
    permanent = abs(left) + abs(right)
    error_bound = _CCW_ERRBOUND_A * permanent
    filter_is_sound = (
        all(_normal_or_zero(value) for value in (acx, bcx, acy, bcy))
        and _safe_product(acx, bcy, left)
        and _safe_product(acy, bcx, right)
        and all(
            _normal_or_zero(value) for value in (determinant, permanent, error_bound)
        )
        and _safe_product(_CCW_ERRBOUND_A, permanent, error_bound)
        and error_bound > 0.0
    )
    if filter_is_sound and abs(determinant) > error_bound:
        return 1 if determinant > 0.0 else -1
    counter.exact_fallback_count += 1
    return _sign(_orient2d_exact(_exact_point2(a), _exact_point2(b), _exact_point2(c)))


def _orient3d_sign(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    counter: _PredicateCounter,
) -> int:
    adx, ady, adz = (float(a[axis]) - float(d[axis]) for axis in range(3))
    bdx, bdy, bdz = (float(b[axis]) - float(d[axis]) for axis in range(3))
    cdx, cdy, cdz = (float(c[axis]) - float(d[axis]) for axis in range(3))
    bdxcdy = bdx * cdy
    cdxbdy = cdx * bdy
    cdxady = cdx * ady
    adxcdy = adx * cdy
    adxbdy = adx * bdy
    bdxady = bdx * ady
    cross0 = bdxcdy - cdxbdy
    cross1 = cdxady - adxcdy
    cross2 = adxbdy - bdxady
    determinant_term0 = adz * cross0
    determinant_term1 = bdz * cross1
    determinant_term2 = cdz * cross2
    determinant_partial = determinant_term0 + determinant_term1
    determinant = determinant_partial + determinant_term2
    permanent_sum0 = abs(bdxcdy) + abs(cdxbdy)
    permanent_sum1 = abs(cdxady) + abs(adxcdy)
    permanent_sum2 = abs(adxbdy) + abs(bdxady)
    permanent_term0 = permanent_sum0 * abs(adz)
    permanent_term1 = permanent_sum1 * abs(bdz)
    permanent_term2 = permanent_sum2 * abs(cdz)
    permanent_partial = permanent_term0 + permanent_term1
    permanent = permanent_partial + permanent_term2
    error_bound = _O3D_ERRBOUND_A * permanent
    differences = (adx, ady, adz, bdx, bdy, bdz, cdx, cdy, cdz)
    pair_products = (
        (bdx, cdy, bdxcdy),
        (cdx, bdy, cdxbdy),
        (cdx, ady, cdxady),
        (adx, cdy, adxcdy),
        (adx, bdy, adxbdy),
        (bdx, ady, bdxady),
    )
    determinant_products = (
        (adz, cross0, determinant_term0),
        (bdz, cross1, determinant_term1),
        (cdz, cross2, determinant_term2),
    )
    permanent_products = (
        (permanent_sum0, abs(adz), permanent_term0),
        (permanent_sum1, abs(bdz), permanent_term1),
        (permanent_sum2, abs(cdz), permanent_term2),
    )
    intermediates = (
        *differences,
        bdxcdy,
        cdxbdy,
        cdxady,
        adxcdy,
        adxbdy,
        bdxady,
        cross0,
        cross1,
        cross2,
        determinant_term0,
        determinant_term1,
        determinant_term2,
        determinant_partial,
        determinant,
        permanent_sum0,
        permanent_sum1,
        permanent_sum2,
        permanent_term0,
        permanent_term1,
        permanent_term2,
        permanent_partial,
        permanent,
        error_bound,
    )
    filter_is_sound = (
        all(_normal_or_zero(value) for value in intermediates)
        and all(_safe_product(*values) for values in pair_products)
        and all(_safe_product(*values) for values in determinant_products)
        and all(_safe_product(*values) for values in permanent_products)
        and _safe_product(_O3D_ERRBOUND_A, permanent, error_bound)
        and error_bound > 0.0
    )
    if filter_is_sound and abs(determinant) > error_bound:
        return 1 if determinant > 0.0 else -1
    counter.exact_fallback_count += 1
    return _sign(
        _orient3d_exact(
            _exact_point3(a),
            _exact_point3(b),
            _exact_point3(c),
            _exact_point3(d),
        )
    )


def _full_interval() -> tuple[float, float]:
    return (-math.inf, math.inf)


def _difference_interval(first: float, second: float) -> tuple[float, float]:
    rounded = first - second
    if math.isnan(rounded):
        return _full_interval()
    return (
        math.nextafter(rounded, -math.inf),
        math.nextafter(rounded, math.inf),
    )


def _product_interval(
    first: tuple[float, float],
    second: tuple[float, float],
) -> tuple[float, float]:
    products = [
        first_value * second_value for first_value in first for second_value in second
    ]
    if any(math.isnan(value) for value in products):
        return _full_interval()
    return (
        math.nextafter(min(products), -math.inf),
        math.nextafter(max(products), math.inf),
    )


def _subtract_intervals(
    first: tuple[float, float],
    second: tuple[float, float],
) -> tuple[float, float]:
    lower = first[0] - second[1]
    upper = first[1] - second[0]
    if math.isnan(lower) or math.isnan(upper):
        return _full_interval()
    return (
        math.nextafter(lower, -math.inf),
        math.nextafter(upper, math.inf),
    )


def _segment_direction_cross_axis(
    first: np.ndarray,
    second: np.ndarray,
    counter: _PredicateCounter,
    exact_cross: _ExactPoint3,
) -> int | None:
    component_axes = ((1, 2), (2, 0), (0, 1))
    for component, (first_axis, second_axis) in enumerate(component_axes):
        first_a = _difference_interval(
            float(first[1, first_axis]),
            float(first[0, first_axis]),
        )
        first_b = _difference_interval(
            float(first[1, second_axis]),
            float(first[0, second_axis]),
        )
        second_a = _difference_interval(
            float(second[1, first_axis]),
            float(second[0, first_axis]),
        )
        second_b = _difference_interval(
            float(second[1, second_axis]),
            float(second[0, second_axis]),
        )
        determinant = _subtract_intervals(
            _product_interval(first_a, second_b),
            _product_interval(first_b, second_a),
        )
        if determinant[0] > 0.0 or determinant[1] < 0.0:
            return component

    counter.exact_fallback_count += 1
    return next(
        (axis for axis, value in enumerate(exact_cross) if value != 0),
        None,
    )


def _projected_triangle_sign(
    triangle: np.ndarray,
    counter: _PredicateCounter,
) -> int:
    projection = _nondegenerate_projection(triangle, counter)
    return 0 if projection is None else projection[1]


def _nondegenerate_projection(
    triangle: np.ndarray,
    counter: _PredicateCounter,
) -> tuple[tuple[int, int], int] | None:
    first, second, third = triangle
    first_direction = tuple(
        float(second[axis]) - float(first[axis]) for axis in range(3)
    )
    second_direction = tuple(
        float(third[axis]) - float(first[axis]) for axis in range(3)
    )
    normal = (
        first_direction[1] * second_direction[2]
        - first_direction[2] * second_direction[1],
        first_direction[2] * second_direction[0]
        - first_direction[0] * second_direction[2],
        first_direction[0] * second_direction[1]
        - first_direction[1] * second_direction[0],
    )
    order = sorted(
        range(3),
        key=lambda axis: (
            math.inf if not math.isfinite(normal[axis]) else abs(normal[axis])
        ),
        reverse=True,
    )
    for dropped in order:
        kept = tuple(axis for axis in range(3) if axis != dropped)
        sign = _orient2d_sign(
            first[list(kept)],
            second[list(kept)],
            third[list(kept)],
            counter,
        )
        if sign != 0:
            return kept, sign
    return None


def _coplanar_triangles_strictly_separated(
    first: np.ndarray,
    second: np.ndarray,
    counter: _PredicateCounter,
) -> bool:
    projection = _nondegenerate_projection(first, counter)
    if projection is None:
        return False
    kept, _ = projection
    projected_first = first[:, kept]
    projected_second = second[:, kept]

    for source, other in (
        (projected_first, projected_second),
        (projected_second, projected_first),
    ):
        for edge_index in range(3):
            edge_start = source[edge_index]
            edge_end = source[(edge_index + 1) % 3]
            interior = _orient2d_sign(
                edge_start,
                edge_end,
                source[(edge_index + 2) % 3],
                counter,
            )
            other_signs = [
                _orient2d_sign(
                    edge_start,
                    edge_end,
                    point,
                    counter,
                )
                for point in other
            ]
            if all(sign == -interior for sign in other_signs):
                return True
    return False


def _outward_boxes(points: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        lower = np.nextafter(np.min(points, axis=1), -np.inf)
        upper = np.nextafter(np.max(points, axis=1), np.inf)
    return np.stack((lower, upper), axis=2)


def _expanded_outward_boxes(boxes: np.ndarray, clearance: float) -> np.ndarray:
    half = clearance / 2.0
    with np.errstate(over="ignore", invalid="ignore"):
        lower = np.nextafter(boxes[:, :, 0] - half, -np.inf)
        upper = np.nextafter(boxes[:, :, 1] + half, np.inf)
    return np.stack((lower, upper), axis=2)


def _boxes_overlap_bounds(
    lower_a: np.ndarray,
    upper_a: np.ndarray,
    lower_b: np.ndarray,
    upper_b: np.ndarray,
) -> bool:
    return bool(np.all(lower_a <= upper_b) and np.all(lower_b <= upper_a))


def _boxes_overlap(boxes: np.ndarray, first: int, second: int) -> bool:
    return _boxes_overlap_bounds(
        boxes[first, :, 0],
        boxes[first, :, 1],
        boxes[second, :, 0],
        boxes[second, :, 1],
    )


def _build_bvh(
    boxes: np.ndarray,
    indices: np.ndarray,
    serial: list[int],
) -> _BVHNode:
    node_serial = serial[0]
    serial[0] += 1
    lower = np.min(boxes[indices, :, 0], axis=0)
    upper = np.max(boxes[indices, :, 1], axis=0)
    if len(indices) <= _BVH_LEAF_SIZE:
        return _BVHNode(
            lower=lower,
            upper=upper,
            indices=np.sort(indices),
            left=None,
            right=None,
            count=len(indices),
            serial=node_serial,
            minimum_index=int(np.min(indices)),
        )

    with np.errstate(over="ignore", invalid="ignore"):
        extents = upper - lower
    axis = int(np.argmax(extents))
    with np.errstate(over="ignore", invalid="ignore"):
        centers = 0.5 * boxes[indices, axis, 0] + 0.5 * boxes[indices, axis, 1]
    centers = np.nan_to_num(
        centers,
        copy=False,
        nan=0.0,
        posinf=math.inf,
        neginf=-math.inf,
    )
    order = np.lexsort((indices, centers))
    ordered = indices[order]
    middle = len(ordered) // 2
    left = _build_bvh(boxes, ordered[:middle], serial)
    right = _build_bvh(boxes, ordered[middle:], serial)
    return _BVHNode(
        lower=lower,
        upper=upper,
        indices=None,
        left=left,
        right=right,
        count=len(indices),
        serial=node_serial,
        minimum_index=min(left.minimum_index, right.minimum_index),
    )


def _iter_aabb_candidates(
    boxes: np.ndarray,
    *,
    maximum_frontier_entries: int | None = None,
    depth_first: bool = False,
) -> Iterator[tuple[int, int]]:
    """Yield each overlapping pair once, ordered by index unless depth_first."""

    if maximum_frontier_entries is not None and (
        type(maximum_frontier_entries) is not int or maximum_frontier_entries <= 0
    ):
        raise ValueError("maximum_frontier_entries must be a positive integer or None")
    if len(boxes) < 2:
        return
    root = _build_bvh(
        boxes,
        np.arange(len(boxes), dtype=np.int64),
        [0],
    )

    def ordered_nodes(
        first: _BVHNode,
        second: _BVHNode,
    ) -> tuple[_BVHNode, _BVHNode]:
        if first.serial <= second.serial:
            return first, second
        return second, first

    def matching_pairs(
        first_leaf: _BVHNode,
        second_leaf: _BVHNode,
    ) -> Iterator[tuple[int, int]]:
        assert first_leaf.indices is not None and second_leaf.indices is not None
        if first_leaf is second_leaf:
            for offset, first_raw in enumerate(first_leaf.indices[:-1]):
                first = int(first_raw)
                for second_raw in first_leaf.indices[offset + 1 :]:
                    second = int(second_raw)
                    if _boxes_overlap(boxes, first, second):
                        yield first, second
            return

        indexed_first = ((int(index), 0) for index in first_leaf.indices)
        indexed_second = ((int(index), 1) for index in second_leaf.indices)
        for first, source in heapq.merge(indexed_first, indexed_second):
            opposite = second_leaf.indices if source == 0 else first_leaf.indices
            for second_raw in opposite:
                second = int(second_raw)
                if second > first and _boxes_overlap(boxes, first, second):
                    yield first, second

    def child_pairs(first: _BVHNode, second: _BVHNode):
        # Disjoint partition of the remaining unordered pairs. A self-pair
        # has exactly one cross term. Distinct subtrees split on one side.
        if first is second:
            assert first.left is not None and first.right is not None
            return (
                (first.left, first.left),
                (first.left, first.right),
                (first.right, first.right),
            )
        elif second.is_leaf or (not first.is_leaf and first.count >= second.count):
            assert first.left is not None and first.right is not None
            return (
                (first.left, second),
                (first.right, second),
            )
        else:
            assert second.left is not None and second.right is not None
            return (
                (first, second.left),
                (first, second.right),
            )

    if depth_first:
        # A shuffled face list can force the ordered stream to keep many
        # branches open. Certification only needs the set of pairs, so
        # complete each subtree before moving on to its siblings.
        stack = [(root, root)]
        while stack:
            first, second = stack.pop()
            if first.is_leaf and second.is_leaf:
                yield from matching_pairs(first, second)
                continue
            for left, right in child_pairs(first, second):
                if not _boxes_overlap_bounds(
                    left.lower, left.upper, right.lower, right.upper
                ):
                    continue
                if (
                    maximum_frontier_entries is not None
                    and len(stack) >= maximum_frontier_entries
                ):
                    raise AABBCandidateFrontierLimitError(maximum_frontier_entries)
                stack.append(ordered_nodes(left, right))
        return

    second_minimum_cache: dict[int, int | None] = {}

    def second_minimum_index(node: _BVHNode) -> int | None:
        cached = second_minimum_cache.get(node.serial)
        if cached is not None or node.serial in second_minimum_cache:
            return cached
        if node.is_leaf:
            assert node.indices is not None
            result = int(node.indices[1]) if len(node.indices) > 1 else None
        else:
            assert node.left is not None and node.right is not None
            if node.left.minimum_index < node.right.minimum_index:
                lower_child, upper_child = node.left, node.right
            else:
                lower_child, upper_child = node.right, node.left
            lower_second = second_minimum_index(lower_child)
            result = (
                upper_child.minimum_index
                if lower_second is None
                else min(lower_second, upper_child.minimum_index)
            )
        second_minimum_cache[node.serial] = result
        return result

    def node_pair_lower_bound(
        first: _BVHNode,
        second: _BVHNode,
    ) -> tuple[int, int] | None:
        if first is second:
            second_index = second_minimum_index(first)
            if second_index is None:
                return None
            return first.minimum_index, second_index
        return tuple(sorted((first.minimum_index, second.minimum_index)))

    node_entry = 1
    candidate_entry = 0
    queue = []
    sequence = 0

    # A node entry is keyed by the least index pair in its unresolved region;
    # a leaf-stream entry is keyed by its next exact candidate.  The heap can
    # therefore refine only the lexicographic frontier instead of activating
    # every overlapping leaf pair before the first yield.

    def push(entry: tuple[object, ...]) -> None:
        if (
            maximum_frontier_entries is not None
            and len(queue) >= maximum_frontier_entries
        ):
            raise AABBCandidateFrontierLimitError(maximum_frontier_entries)
        heapq.heappush(queue, entry)

    def push_node_pair(first: _BVHNode, second: _BVHNode) -> None:
        nonlocal sequence
        first, second = ordered_nodes(first, second)
        lower_bound = node_pair_lower_bound(first, second)
        if lower_bound is None or not _boxes_overlap_bounds(
            first.lower,
            first.upper,
            second.lower,
            second.upper,
        ):
            return
        push(
            (
                lower_bound[0],
                lower_bound[1],
                node_entry,
                first.serial,
                second.serial,
                sequence,
                (first, second),
            ),
        )
        sequence += 1

    def push_next_candidate(
        stream: Iterator[tuple[int, int]],
        first_serial: int,
        second_serial: int,
    ) -> None:
        nonlocal sequence
        try:
            first_index, second_index = next(stream)
        except StopIteration:
            return
        push(
            (
                first_index,
                second_index,
                candidate_entry,
                first_serial,
                second_serial,
                sequence,
                stream,
            ),
        )
        sequence += 1

    push_node_pair(root, root)
    while queue:
        (
            first_index,
            second_index,
            entry_kind,
            first_serial,
            second_serial,
            _,
            payload,
        ) = heapq.heappop(queue)
        if entry_kind == candidate_entry:
            yield first_index, second_index
            push_next_candidate(payload, first_serial, second_serial)
            continue

        first, second = payload
        if first.is_leaf and second.is_leaf:
            push_next_candidate(
                matching_pairs(first, second),
                first.serial,
                second.serial,
            )
            continue
        for child_first, child_second in child_pairs(first, second):
            push_node_pair(child_first, child_second)


def _clean_polygon(points: list[_ExactPoint2]) -> list[_ExactPoint2]:
    cleaned: list[_ExactPoint2] = []
    for point in points:
        if not cleaned or point != cleaned[-1]:
            cleaned.append(point)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _line_clip_intersection(
    start: _ExactPoint2,
    end: _ExactPoint2,
    edge_start: _ExactPoint2,
    edge_end: _ExactPoint2,
) -> _ExactPoint2:
    start_value = _orient2d_exact(edge_start, edge_end, start)
    end_value = _orient2d_exact(edge_start, edge_end, end)
    denominator = start_value - end_value
    if denominator == 0:
        return start
    parameter = start_value / denominator
    return (
        start[0] + parameter * (end[0] - start[0]),
        start[1] + parameter * (end[1] - start[1]),
    )


def _clip_coplanar_triangles(
    subject: list[_ExactPoint2],
    clip: list[_ExactPoint2],
) -> list[_ExactPoint2]:
    orientation = _sign(_orient2d_exact(clip[0], clip[1], clip[2]))
    polygon = subject
    for edge_index in range(3):
        if not polygon:
            break
        edge_start = clip[edge_index]
        edge_end = clip[(edge_index + 1) % 3]
        output: list[_ExactPoint2] = []
        previous = polygon[-1]
        previous_inside = (
            orientation * _sign(_orient2d_exact(edge_start, edge_end, previous)) >= 0
        )
        for current in polygon:
            current_inside = (
                orientation * _sign(_orient2d_exact(edge_start, edge_end, current)) >= 0
            )
            if current_inside != previous_inside:
                output.append(
                    _line_clip_intersection(
                        previous,
                        current,
                        edge_start,
                        edge_end,
                    )
                )
            if current_inside:
                output.append(current)
            previous = current
            previous_inside = current_inside
        polygon = _clean_polygon(output)
    return _clean_polygon(polygon)


def _lift_projected_point(
    point: _ExactPoint2,
    plane_origin: _ExactPoint3,
    plane_normal: _ExactPoint3,
    dropped: int,
    kept: tuple[int, int],
) -> _ExactPoint3:
    coordinates = list(plane_origin)
    coordinates[kept[0]] = point[0]
    coordinates[kept[1]] = point[1]
    coordinates[dropped] = (
        plane_origin[dropped]
        - (
            plane_normal[kept[0]] * (point[0] - plane_origin[kept[0]])
            + plane_normal[kept[1]] * (point[1] - plane_origin[kept[1]])
        )
        / plane_normal[dropped]
    )
    return (coordinates[0], coordinates[1], coordinates[2])


def _geometry_from_coplanar_polygon(
    polygon: list[_ExactPoint2],
    plane_origin: _ExactPoint3,
    plane_normal: _ExactPoint3,
    dropped: int,
    kept: tuple[int, int],
) -> _IntersectionGeometry:
    unique = sorted(set(polygon))
    if not unique:
        return _IntersectionGeometry(-1, ())
    if len(unique) == 1:
        return _IntersectionGeometry(
            0,
            (
                _lift_projected_point(
                    unique[0],
                    plane_origin,
                    plane_normal,
                    dropped,
                    kept,
                ),
            ),
        )

    first = unique[0]
    second = next(point for point in unique[1:] if point != first)
    collinear = all(_orient2d_exact(first, second, point) == 0 for point in unique[2:])
    if collinear:
        start = min(unique)
        end = max(unique)
        return _IntersectionGeometry(
            1,
            tuple(
                sorted(
                    (
                        _lift_projected_point(
                            start,
                            plane_origin,
                            plane_normal,
                            dropped,
                            kept,
                        ),
                        _lift_projected_point(
                            end,
                            plane_origin,
                            plane_normal,
                            dropped,
                            kept,
                        ),
                    )
                )
            ),
        )
    return _IntersectionGeometry(
        2,
        tuple(
            _lift_projected_point(
                point,
                plane_origin,
                plane_normal,
                dropped,
                kept,
            )
            for point in unique
        ),
    )


def _coplanar_triangle_intersection(
    first: np.ndarray,
    second: np.ndarray,
) -> _IntersectionGeometry:
    first_exact = [_exact_point3(point) for point in first]
    second_exact = [_exact_point3(point) for point in second]
    normal = _cross3(
        _sub3(first_exact[1], first_exact[0]),
        _sub3(first_exact[2], first_exact[0]),
    )
    dropped = next(axis for axis, component in enumerate(normal) if component != 0)
    kept = tuple(axis for axis in range(3) if axis != dropped)

    def project(point: _ExactPoint3) -> _ExactPoint2:
        return (point[kept[0]], point[kept[1]])

    first_projected = [project(point) for point in first_exact]
    second_projected = [project(point) for point in second_exact]
    polygon = _clip_coplanar_triangles(first_projected, second_projected)
    return _geometry_from_coplanar_polygon(
        polygon,
        first_exact[0],
        normal,
        dropped,
        kept,
    )


def _triangle_plane_section(
    triangle: np.ndarray,
    plane: np.ndarray,
) -> tuple[_ExactPoint3, ...]:
    exact_triangle = [_exact_point3(point) for point in triangle]
    exact_plane = [_exact_point3(point) for point in plane]
    values = [
        _orient3d_exact(
            exact_plane[0],
            exact_plane[1],
            exact_plane[2],
            point,
        )
        for point in exact_triangle
    ]
    points: list[_ExactPoint3] = [
        point for point, value in zip(exact_triangle, values, strict=True) if value == 0
    ]
    for index in range(3):
        following = (index + 1) % 3
        first_value = values[index]
        second_value = values[following]
        if first_value * second_value < 0:
            parameter = first_value / (first_value - second_value)
            points.append(
                _add3(
                    exact_triangle[index],
                    _scale3(
                        parameter,
                        _sub3(
                            exact_triangle[following],
                            exact_triangle[index],
                        ),
                    ),
                )
            )
    return tuple(sorted(set(points)))


def _point_on_exact_segment(
    point: _ExactPoint3,
    start: _ExactPoint3,
    end: _ExactPoint3,
) -> bool:
    direction = _sub3(end, start)
    offset = _sub3(point, start)
    if _cross3(direction, offset) != (0, 0, 0):
        return False
    return _dot3(offset, _sub3(point, end)) <= 0


def _section_intersection(
    first: tuple[_ExactPoint3, ...],
    second: tuple[_ExactPoint3, ...],
) -> _IntersectionGeometry:
    if not first or not second:
        return _IntersectionGeometry(-1, ())
    if len(first) == 1 and len(second) == 1:
        return (
            _IntersectionGeometry(0, (first[0],))
            if first[0] == second[0]
            else _IntersectionGeometry(-1, ())
        )
    if len(first) == 1:
        return (
            _IntersectionGeometry(0, (first[0],))
            if _point_on_exact_segment(first[0], second[0], second[-1])
            else _IntersectionGeometry(-1, ())
        )
    if len(second) == 1:
        return (
            _IntersectionGeometry(0, (second[0],))
            if _point_on_exact_segment(second[0], first[0], first[-1])
            else _IntersectionGeometry(-1, ())
        )

    direction = _sub3(first[-1], first[0])
    axis = next(index for index, value in enumerate(direction) if value != 0)
    first_ordered = sorted(first, key=lambda point: point[axis])
    second_ordered = sorted(second, key=lambda point: point[axis])
    low = max(first_ordered[0][axis], second_ordered[0][axis])
    high = min(first_ordered[-1][axis], second_ordered[-1][axis])
    if low > high:
        return _IntersectionGeometry(-1, ())

    endpoint_by_coordinate = {
        point[axis]: point for point in (*first_ordered, *second_ordered)
    }
    low_point = endpoint_by_coordinate[low]
    high_point = endpoint_by_coordinate[high]
    if low == high:
        return _IntersectionGeometry(0, (low_point,))
    return _IntersectionGeometry(1, tuple(sorted((low_point, high_point))))


def _triangle_intersection(
    vertices: np.ndarray,
    first_face: np.ndarray,
    second_face: np.ndarray,
    counter: _PredicateCounter,
) -> _IntersectionGeometry:
    first = vertices[first_face]
    second = vertices[second_face]
    shared = set(int(value) for value in first_face).intersection(
        int(value) for value in second_face
    )
    if len(shared) == 3:
        return _IntersectionGeometry(2, tuple(_exact_point3(point) for point in first))
    if len(shared) == 2:
        shared_ordered = sorted(shared)
        opposite_first = next(
            int(value) for value in first_face if int(value) not in shared
        )
        opposite_second = next(
            int(value) for value in second_face if int(value) not in shared
        )
        coplanarity = _orient3d_sign(
            vertices[shared_ordered[0]],
            vertices[shared_ordered[1]],
            vertices[opposite_first],
            vertices[opposite_second],
            counter,
        )
        if coplanarity != 0:
            return _IntersectionGeometry(
                1,
                tuple(
                    sorted(_exact_point3(vertices[index]) for index in shared_ordered)
                ),
            )

    first_signs = [
        (
            0
            if int(index) in shared
            else _orient3d_sign(
                second[0], second[1], second[2], vertices[int(index)], counter
            )
        )
        for index in first_face
    ]
    second_signs = [
        (
            0
            if int(index) in shared
            else _orient3d_sign(
                first[0], first[1], first[2], vertices[int(index)], counter
            )
        )
        for index in second_face
    ]

    if all(value == 0 for value in first_signs):
        if len(shared) == 2:
            projection = _nondegenerate_projection(first, counter)
            assert projection is not None
            kept, _ = projection
            shared_ordered = sorted(shared)
            opposite_first = next(
                int(value) for value in first_face if int(value) not in shared
            )
            opposite_second = next(
                int(value) for value in second_face if int(value) not in shared
            )
            edge_start = vertices[shared_ordered[0]][list(kept)]
            edge_end = vertices[shared_ordered[1]][list(kept)]
            first_side = _orient2d_sign(
                edge_start,
                edge_end,
                vertices[opposite_first][list(kept)],
                counter,
            )
            second_side = _orient2d_sign(
                edge_start,
                edge_end,
                vertices[opposite_second][list(kept)],
                counter,
            )
            if first_side == -second_side:
                return _IntersectionGeometry(
                    1,
                    tuple(
                        sorted(
                            _exact_point3(vertices[index]) for index in shared_ordered
                        )
                    ),
                )
        elif not shared and _coplanar_triangles_strictly_separated(
            first,
            second,
            counter,
        ):
            return _IntersectionGeometry(-1, ())
        return _coplanar_triangle_intersection(first, second)
    if not shared and (
        all(value > 0 for value in first_signs)
        or all(value < 0 for value in first_signs)
        or all(value > 0 for value in second_signs)
        or all(value < 0 for value in second_signs)
    ):
        return _IntersectionGeometry(-1, ())
    if len(shared) == 1:
        nonzero_first = [value for value in first_signs if value != 0]
        nonzero_second = [value for value in second_signs if value != 0]
        if (len(nonzero_first) == 2 and nonzero_first[0] == nonzero_first[1]) or (
            len(nonzero_second) == 2 and nonzero_second[0] == nonzero_second[1]
        ):
            shared_point = _exact_point3(vertices[next(iter(shared))])
            return _IntersectionGeometry(0, (shared_point,))

    first_section = _triangle_plane_section(first, second)
    second_section = _triangle_plane_section(second, first)
    return _section_intersection(first_section, second_section)


def _expected_intersection(
    vertices: np.ndarray,
    first_face: np.ndarray,
    second_face: np.ndarray,
) -> _IntersectionGeometry:
    shared = sorted(
        set(int(value) for value in first_face).intersection(
            int(value) for value in second_face
        )
    )
    if not shared:
        return _IntersectionGeometry(-1, ())
    points = tuple(sorted(_exact_point3(vertices[index]) for index in shared))
    return _IntersectionGeometry(len(shared) - 1, points)


def _geometrically_coincident_triangles(
    vertices: np.ndarray,
    first_face: np.ndarray,
    second_face: np.ndarray,
) -> bool:
    first = sorted(_exact_point3(vertices[int(index)]) for index in first_face)
    second = sorted(_exact_point3(vertices[int(index)]) for index in second_face)
    return first == second


def _exact_segment_intersection_3d(
    first: np.ndarray,
    second: np.ndarray,
    counter: _PredicateCounter,
) -> _IntersectionGeometry:
    coplanarity = _orient3d_sign(first[0], first[1], second[0], second[1], counter)
    if coplanarity != 0:
        return _IntersectionGeometry(-1, ())

    exact_first = tuple(_exact_point3(point) for point in first)
    exact_second = tuple(_exact_point3(point) for point in second)
    first_direction = _sub3(exact_first[1], exact_first[0])
    second_direction = _sub3(exact_second[1], exact_second[0])
    exact_cross = _cross3(first_direction, second_direction)
    nonparallel_axis = _segment_direction_cross_axis(
        first,
        second,
        counter,
        exact_cross,
    )
    if nonparallel_axis is None:
        if _cross3(_sub3(exact_second[0], exact_first[0]), first_direction) != (
            0,
            0,
            0,
        ):
            return _IntersectionGeometry(-1, ())
        return _section_intersection(exact_first, exact_second)

    kept = [index for index in range(3) if index != nonparallel_axis]
    p = (exact_first[0][kept[0]], exact_first[0][kept[1]])
    q = (exact_second[0][kept[0]], exact_second[0][kept[1]])
    r = (
        exact_first[1][kept[0]] - exact_first[0][kept[0]],
        exact_first[1][kept[1]] - exact_first[0][kept[1]],
    )
    s = (
        exact_second[1][kept[0]] - exact_second[0][kept[0]],
        exact_second[1][kept[1]] - exact_second[0][kept[1]],
    )
    denominator = r[0] * s[1] - r[1] * s[0]
    q_minus_p = (q[0] - p[0], q[1] - p[1])
    first_parameter = (q_minus_p[0] * s[1] - q_minus_p[1] * s[0]) / denominator
    second_parameter = (q_minus_p[0] * r[1] - q_minus_p[1] * r[0]) / denominator
    if not (0 <= first_parameter <= 1 and 0 <= second_parameter <= 1):
        return _IntersectionGeometry(-1, ())
    point = _add3(
        exact_first[0],
        _scale3(first_parameter, _sub3(exact_first[1], exact_first[0])),
    )
    return _IntersectionGeometry(0, (point,))


def _boundary_segments(
    vertices: np.ndarray,
    topology: AnnularTopology,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    endpoints: list[tuple[int, int]] = []
    loop_ids: list[int] = []
    for loop_id, loop in enumerate((topology.start_loop, topology.end_loop)):
        for index, start in enumerate(loop):
            endpoints.append((int(start), int(loop[(index + 1) % len(loop)])))
            loop_ids.append(loop_id)
    endpoint_array = np.asarray(endpoints, dtype=np.int64)
    return (
        endpoint_array,
        np.asarray(loop_ids, dtype=np.int64),
        vertices[endpoint_array],
    )


def _validate_boundaries(
    vertices: np.ndarray,
    counter: _PredicateCounter,
    triangle_candidate_count: int,
    boundary_candidates: Iterator[tuple[int, int]],
    endpoints: np.ndarray,
    loop_ids: np.ndarray,
    requested_vertex_disjoint_face_clearance: float,
) -> int:
    boundary_candidate_count = 0
    for first_index, second_index in boundary_candidates:
        boundary_candidate_count += 1
        first_endpoints = endpoints[first_index]
        second_endpoints = endpoints[second_index]
        intersection = _exact_segment_intersection_3d(
            vertices[first_endpoints],
            vertices[second_endpoints],
            counter,
        )
        same_loop = loop_ids[first_index] == loop_ids[second_index]
        shared = sorted(
            set(int(value) for value in first_endpoints).intersection(
                int(value) for value in second_endpoints
            )
        )
        expected = (
            _IntersectionGeometry(
                0,
                (_exact_point3(vertices[shared[0]]),),
            )
            if same_loop and len(shared) == 1
            else _IntersectionGeometry(-1, ())
        )
        if intersection == expected:
            continue
        reason = (
            PhysicalEmbeddingReason.BOUNDARY_SELF_INTERSECTION
            if same_loop
            else PhysicalEmbeddingReason.BOUNDARY_LOOP_INTERSECTION
        )
        _raise_embedding_error(
            PhysicalEmbeddingStage.BOUNDARY,
            reason,
            "closed boundary segments intersect beyond their shared endpoint",
            counter=counter,
            triangle_candidates=triangle_candidate_count,
            boundary_candidates=boundary_candidate_count,
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
            offending_segment_pair=np.asarray(
                [first_endpoints, second_endpoints], dtype=np.int64
            ),
        )
    return boundary_candidate_count


def _point_segment_distance_squared(
    point: _ExactPoint3,
    start: _ExactPoint3,
    end: _ExactPoint3,
) -> Fraction:
    direction = _sub3(end, start)
    length_squared = _dot3(direction, direction)
    parameter = _dot3(_sub3(point, start), direction) / length_squared
    parameter = min(Fraction(1), max(Fraction(0), parameter))
    closest = _add3(start, _scale3(parameter, direction))
    difference = _sub3(point, closest)
    return _dot3(difference, difference)


def _point_triangle_interior_distance_squared(
    point: _ExactPoint3,
    triangle: tuple[_ExactPoint3, _ExactPoint3, _ExactPoint3],
) -> Fraction | None:
    first, second, third = triangle
    edge0 = _sub3(second, first)
    edge1 = _sub3(third, first)
    offset = _sub3(point, first)
    d00 = _dot3(edge0, edge0)
    d01 = _dot3(edge0, edge1)
    d11 = _dot3(edge1, edge1)
    d20 = _dot3(offset, edge0)
    d21 = _dot3(offset, edge1)
    denominator = d00 * d11 - d01 * d01
    coordinate0 = (d11 * d20 - d01 * d21) / denominator
    coordinate1 = (d00 * d21 - d01 * d20) / denominator
    if coordinate0 >= 0 and coordinate1 >= 0 and coordinate0 + coordinate1 <= 1:
        normal = _cross3(edge0, edge1)
        numerator = _dot3(offset, normal)
        return numerator * numerator / _dot3(normal, normal)
    return None


def _segment_interior_distance_squared(
    first_start: _ExactPoint3,
    first_end: _ExactPoint3,
    second_start: _ExactPoint3,
    second_end: _ExactPoint3,
) -> Fraction | None:
    first_direction = _sub3(first_end, first_start)
    second_direction = _sub3(second_end, second_start)
    offset = _sub3(first_start, second_start)
    first_norm = _dot3(first_direction, first_direction)
    second_norm = _dot3(second_direction, second_direction)
    cross_dot = _dot3(first_direction, second_direction)
    first_offset = _dot3(first_direction, offset)
    second_offset = _dot3(second_direction, offset)
    denominator = first_norm * second_norm - cross_dot * cross_dot
    if denominator != 0:
        first_parameter = (
            cross_dot * second_offset - first_offset * second_norm
        ) / denominator
        second_parameter = (
            first_norm * second_offset - cross_dot * first_offset
        ) / denominator
        if 0 <= first_parameter <= 1 and 0 <= second_parameter <= 1:
            first_point = _add3(
                first_start,
                _scale3(first_parameter, first_direction),
            )
            second_point = _add3(
                second_start,
                _scale3(second_parameter, second_direction),
            )
            difference = _sub3(first_point, second_point)
            return _dot3(difference, difference)
    return None


def _exact_triangle_distance_squared(
    first: tuple[_ExactPoint3, _ExactPoint3, _ExactPoint3],
    second: tuple[_ExactPoint3, _ExactPoint3, _ExactPoint3],
) -> Fraction:
    edges = ((0, 1), (1, 2), (2, 0))
    candidates: list[Fraction] = []
    for point in first:
        candidate = _point_triangle_interior_distance_squared(point, second)
        if candidate is not None:
            candidates.append(candidate)
        candidates.extend(
            _point_segment_distance_squared(point, second[start], second[end])
            for start, end in edges
        )
    for point in second:
        candidate = _point_triangle_interior_distance_squared(point, first)
        if candidate is not None:
            candidates.append(candidate)
        candidates.extend(
            _point_segment_distance_squared(point, first[start], first[end])
            for start, end in edges
        )
    for first_start, first_end in edges:
        for second_start, second_end in edges:
            candidate = _segment_interior_distance_squared(
                first[first_start],
                first[first_end],
                second[second_start],
                second[second_end],
            )
            if candidate is not None:
                candidates.append(candidate)
    return min(candidates)


def _triangle_distance_squared(
    vertices: np.ndarray,
    first_face: np.ndarray,
    second_face: np.ndarray,
) -> Fraction:
    first = tuple(_exact_point3(vertices[int(index)]) for index in first_face)
    second = tuple(_exact_point3(vertices[int(index)]) for index in second_face)
    return _exact_triangle_distance_squared(first, second)


def _aabb_distance_squared_exact(
    first_lower: np.ndarray,
    first_upper: np.ndarray,
    second_lower: np.ndarray,
    second_upper: np.ndarray,
) -> Fraction:
    """Return the exact squared distance between two exact dyadic AABBs."""

    distance = Fraction(0)
    for axis in range(3):
        if first_upper[axis] < second_lower[axis]:
            gap = _fraction(second_lower[axis]) - _fraction(first_upper[axis])
        elif second_upper[axis] < first_lower[axis]:
            gap = _fraction(first_lower[axis]) - _fraction(second_upper[axis])
        else:
            continue
        distance += gap * gap
    return distance


def _minimum_vertex_disjoint_face_separation(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[Fraction | None, tuple[int, int] | None, int]:
    """Find the exact global minimum over all vertex-disjoint closed faces.

    Node priorities are only traversal hints. Pruning compares the current exact
    minimum against the exact distance between dyadic node AABBs, which is a
    lower bound for every contained triangle pair.
    """

    if len(faces) < 2:
        return None, None, 0
    points = vertices[faces]
    boxes = np.stack((np.min(points, axis=1), np.max(points, axis=1)), axis=2)
    root = _build_bvh(
        boxes,
        np.arange(len(boxes), dtype=np.int64),
        [0],
    )
    face_vertices = [frozenset(int(value) for value in face) for face in faces]
    exact_vertices = tuple(_exact_point3(point) for point in vertices)
    exact_faces = [
        tuple(exact_vertices[int(index)] for index in face) for face in faces
    ]
    queue: list[tuple[float, int, int, int, Fraction, _BVHNode, _BVHNode]] = []
    sequence = 0
    minimum: Fraction | None = None
    closest_pair: tuple[int, int] | None = None
    distance_candidate_count = 0

    def push(first: _BVHNode, second: _BVHNode) -> None:
        nonlocal sequence
        if first.serial > second.serial:
            first, second = second, first
        lower_bound = _aabb_distance_squared_exact(
            first.lower,
            first.upper,
            second.lower,
            second.upper,
        )
        if minimum is not None and lower_bound > minimum:
            return
        try:
            priority = float(lower_bound)
        except OverflowError:
            priority = math.inf
        heapq.heappush(
            queue,
            (
                priority,
                first.serial,
                second.serial,
                sequence,
                lower_bound,
                first,
                second,
            ),
        )
        sequence += 1

    def consider(first_index: int, second_index: int) -> None:
        nonlocal minimum, closest_pair, distance_candidate_count
        if first_index == second_index:
            return
        pair = tuple(sorted((first_index, second_index)))
        if face_vertices[pair[0]].intersection(face_vertices[pair[1]]):
            return
        pair_lower_bound = _aabb_distance_squared_exact(
            boxes[pair[0], :, 0],
            boxes[pair[0], :, 1],
            boxes[pair[1], :, 0],
            boxes[pair[1], :, 1],
        )
        if minimum is not None and pair_lower_bound > minimum:
            return
        distance_candidate_count += 1
        separation = _exact_triangle_distance_squared(
            exact_faces[pair[0]],
            exact_faces[pair[1]],
        )
        if (
            minimum is None
            or separation < minimum
            or (separation == minimum and pair < closest_pair)
        ):
            minimum = separation
            closest_pair = pair

    push(root, root)
    while queue:
        _, _, _, _, lower_bound, first, second = heapq.heappop(queue)
        if minimum is not None and lower_bound > minimum:
            continue
        if first.is_leaf and second.is_leaf:
            assert first.indices is not None and second.indices is not None
            if first is second:
                for offset, first_raw in enumerate(first.indices[:-1]):
                    for second_raw in first.indices[offset + 1 :]:
                        consider(int(first_raw), int(second_raw))
            else:
                for first_raw in first.indices:
                    for second_raw in second.indices:
                        consider(int(first_raw), int(second_raw))
            continue
        if first is second:
            assert first.left is not None and first.right is not None
            push(first.left, first.left)
            push(first.left, first.right)
            push(first.right, first.right)
            continue

        split_first = not first.is_leaf and (
            second.is_leaf
            or first.count > second.count
            or (first.count == second.count and first.serial < second.serial)
        )
        if split_first:
            assert first.left is not None and first.right is not None
            push(first.left, second)
            push(first.right, second)
        else:
            assert second.left is not None and second.right is not None
            push(first, second.left)
            push(first, second.right)

    return minimum, closest_pair, distance_candidate_count


def _canonical_array_digest(values: np.ndarray, dtype: str, tag: bytes) -> str:
    canonical = np.ascontiguousarray(values, dtype=np.dtype(dtype))
    if np.issubdtype(canonical.dtype, np.floating):
        canonical = canonical.copy()
        canonical[canonical == 0.0] = 0.0
    digest = hashlib.sha256()
    digest.update(tag)
    digest.update(struct.pack("<Q", canonical.ndim))
    digest.update(struct.pack(f"<{canonical.ndim}Q", *canonical.shape))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _metadata_payload(metadata: object) -> dict[str, object]:
    return {
        "biological_designation": metadata.biological_designation,
        "selection_provenance_method": metadata.selection_provenance_method,
        "location_definition": metadata.location_definition,
        "uncertainty_magnitude": metadata.uncertainty_magnitude.hex(),
        "uncertainty_units": metadata.uncertainty_units,
        "declared_homology_basis": metadata.declared_homology_basis,
        "geometry_origin": metadata.geometry_origin.value,
    }


def _topology_digest(topology: AnnularTopology) -> str:
    synthetic = topology.synthetic_preprocessing
    payload = {
        "vertex_count": topology.vertex_count,
        "edge_count": topology.edge_count,
        "face_count": topology.face_count,
        "euler_characteristic": topology.euler_characteristic,
        "boundary_edge_count": topology.boundary_edge_count,
        "boundary_loop_count": topology.boundary_loop_count,
        "start_loop": topology.start_loop,
        "end_loop": topology.end_loop,
        "start_cut_metadata": _metadata_payload(topology.start_cut_metadata),
        "end_cut_metadata": _metadata_payload(topology.end_cut_metadata),
        "annular_wall_geometry_origin": (topology.annular_wall_geometry_origin.value),
        "synthetic_preprocessing": (
            None
            if synthetic is None
            else {
                "face_provenance": synthetic.face_provenance,
                "declared_metric_effect": synthetic.declared_metric_effect,
                "operator_policy": synthetic.operator_policy,
                "sensitivity_analysis_reference": (
                    synthetic.sensitivity_analysis_reference
                ),
            }
        ),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _revalidate_topology_binding(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    *,
    counter: _PredicateCounter,
    triangle_candidates: int,
    boundary_candidates: int,
    requested_vertex_disjoint_face_clearance: float,
) -> None:
    if not isinstance(topology, AnnularTopology):
        _raise_embedding_error(
            PhysicalEmbeddingStage.TOPOLOGY_BINDING,
            PhysicalEmbeddingReason.TOPOLOGY_MISMATCH,
            "topology must be a factory-issued AnnularTopology",
            counter=counter,
            triangle_candidates=triangle_candidates,
            boundary_candidates=boundary_candidates,
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
        )
    if (
        topology.vertex_count != len(vertices)
        or topology.face_count != len(faces)
        or any(
            vertex < 0 or vertex >= len(vertices)
            for loop in (topology.start_loop, topology.end_loop)
            for vertex in loop
        )
    ):
        _raise_embedding_error(
            PhysicalEmbeddingStage.TOPOLOGY_BINDING,
            PhysicalEmbeddingReason.TOPOLOGY_MISMATCH,
            "topology counts or boundary loops do not match the supplied mesh",
            counter=counter,
            triangle_candidates=triangle_candidates,
            boundary_candidates=boundary_candidates,
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
        )
    try:
        revalidated = validate_annular_topology(
            vertices,
            faces,
            start_boundary=np.asarray(topology.start_loop, dtype=np.int64),
            end_boundary=np.asarray(topology.end_loop, dtype=np.int64),
            start_cut_metadata=topology.start_cut_metadata,
            end_cut_metadata=topology.end_cut_metadata,
            annular_wall_geometry_origin=topology.annular_wall_geometry_origin,
            synthetic_preprocessing=topology.synthetic_preprocessing,
        )
    except (TypeError, ValueError) as error:
        _raise_embedding_error(
            PhysicalEmbeddingStage.TOPOLOGY_BINDING,
            PhysicalEmbeddingReason.TOPOLOGY_MISMATCH,
            f"topology revalidation failed: {error}",
            counter=counter,
            triangle_candidates=triangle_candidates,
            boundary_candidates=boundary_candidates,
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
        )
    if revalidated != topology or _topology_digest(revalidated) != _topology_digest(
        topology
    ):
        _raise_embedding_error(
            PhysicalEmbeddingStage.TOPOLOGY_BINDING,
            PhysicalEmbeddingReason.TOPOLOGY_MISMATCH,
            "topology evidence does not match the supplied mesh",
            counter=counter,
            triangle_candidates=triangle_candidates,
            boundary_candidates=boundary_candidates,
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
        )


def validate_physical_embedding(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    topology: AnnularTopology,
    minimum_vertex_disjoint_face_clearance: Real = 0.0,
    compute_exact_vertex_disjoint_face_minimum: bool = False,
) -> PhysicalEmbeddingCertificate:
    """Prove PL embedding and optionally issue two separation evidences.

    Floating coordinates are interpreted as their exact dyadic values.
    Embedding intersections are always proved. A positive clearance requests a
    threshold proof over vertex-disjoint closed faces, where equality passes.
    The exact global minimum and deterministic closest pair are computed only
    when ``compute_exact_vertex_disjoint_face_minimum`` is true. Incident faces
    remain part of the embedding proof but are outside both separation policies
    because their closed-set distance is zero at the shared simplex.
    """

    try:
        return _validate_physical_embedding(
            vertices,
            faces,
            topology=topology,
            minimum_vertex_disjoint_face_clearance=(
                minimum_vertex_disjoint_face_clearance
            ),
            compute_exact_vertex_disjoint_face_minimum=(
                compute_exact_vertex_disjoint_face_minimum
            ),
        )
    finally:
        _fraction.cache_clear()


def _validate_physical_embedding(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    topology: AnnularTopology,
    minimum_vertex_disjoint_face_clearance: Real,
    compute_exact_vertex_disjoint_face_minimum: bool,
) -> PhysicalEmbeddingCertificate:
    requested_vertex_disjoint_face_clearance = (
        _validated_requested_vertex_disjoint_face_clearance(
            minimum_vertex_disjoint_face_clearance
        )
    )
    if not isinstance(compute_exact_vertex_disjoint_face_minimum, bool):
        _raise_embedding_error(
            PhysicalEmbeddingStage.INPUT,
            PhysicalEmbeddingReason.INVALID_EXACT_MINIMUM_REQUEST,
            "compute_exact_vertex_disjoint_face_minimum must be boolean",
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
        )
    validated_vertices, validated_faces = _validated_arrays(vertices, faces)
    counter = _PredicateCounter()
    if not isinstance(topology, AnnularTopology):
        _raise_embedding_error(
            PhysicalEmbeddingStage.TOPOLOGY_BINDING,
            PhysicalEmbeddingReason.TOPOLOGY_MISMATCH,
            "topology must be a factory-issued AnnularTopology",
            counter=counter,
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
        )

    for face_index, face in enumerate(validated_faces):
        if (
            len(set(int(value) for value in face)) != 3
            or _projected_triangle_sign(validated_vertices[face], counter) == 0
        ):
            _raise_embedding_error(
                PhysicalEmbeddingStage.FACE_DEGENERACY,
                PhysicalEmbeddingReason.DEGENERATE_FACE,
                "every physical face must be an exact nondegenerate triangle",
                counter=counter,
                requested_vertex_disjoint_face_clearance=(
                    requested_vertex_disjoint_face_clearance
                ),
                offending_face_pair=[face_index],
            )

    simplex_owner: dict[tuple[int, int, int], int] = {}
    for face_index, face in enumerate(validated_faces):
        simplex = tuple(sorted(int(value) for value in face))
        previous = simplex_owner.get(simplex)
        if previous is not None:
            _raise_embedding_error(
                PhysicalEmbeddingStage.FACE_INTERSECTION,
                PhysicalEmbeddingReason.COINCIDENT_FACES,
                "distinct face records represent the same closed triangle",
                counter=counter,
                requested_vertex_disjoint_face_clearance=(
                    requested_vertex_disjoint_face_clearance
                ),
                offending_face_pair=[previous, face_index],
            )
        simplex_owner[simplex] = face_index

    triangle_points = validated_vertices[validated_faces]
    triangle_boxes = _outward_boxes(triangle_points)
    _revalidate_topology_binding(
        validated_vertices,
        validated_faces,
        topology,
        counter=counter,
        triangle_candidates=0,
        boundary_candidates=0,
        requested_vertex_disjoint_face_clearance=(
            requested_vertex_disjoint_face_clearance
        ),
    )

    endpoints, loop_ids, segment_points = _boundary_segments(
        validated_vertices,
        topology,
    )
    segment_boxes = _outward_boxes(segment_points)
    boundary_candidate_count = _validate_boundaries(
        validated_vertices,
        counter,
        0,
        _iter_aabb_candidates(segment_boxes),
        endpoints,
        loop_ids,
        requested_vertex_disjoint_face_clearance,
    )

    triangle_candidate_count = 0
    for first_index, second_index in _iter_aabb_candidates(triangle_boxes):
        triangle_candidate_count += 1
        first_face = validated_faces[first_index]
        second_face = validated_faces[second_index]
        actual = _triangle_intersection(
            validated_vertices,
            first_face,
            second_face,
            counter,
        )
        expected = _expected_intersection(
            validated_vertices,
            first_face,
            second_face,
        )
        if actual == expected:
            continue
        shared_count = len(
            set(int(value) for value in first_face).intersection(
                int(value) for value in second_face
            )
        )
        if shared_count == 3 or _geometrically_coincident_triangles(
            validated_vertices,
            first_face,
            second_face,
        ):
            reason = PhysicalEmbeddingReason.COINCIDENT_FACES
        elif shared_count == 0:
            reason = PhysicalEmbeddingReason.NONINCIDENT_FACE_INTERSECTION
        else:
            reason = PhysicalEmbeddingReason.INTERSECTION_BEYOND_SHARED_SIMPLEX
        _raise_embedding_error(
            PhysicalEmbeddingStage.FACE_INTERSECTION,
            reason,
            "closed triangle intersection differs from the shared mesh simplex",
            counter=counter,
            triangle_candidates=triangle_candidate_count,
            boundary_candidates=boundary_candidate_count,
            requested_vertex_disjoint_face_clearance=(
                requested_vertex_disjoint_face_clearance
            ),
            offending_face_pair=[first_index, second_index],
        )

    clearance_candidate_count = 0
    if requested_vertex_disjoint_face_clearance > 0.0:
        threshold_squared = _fraction(requested_vertex_disjoint_face_clearance) ** 2
        exact_boxes = np.stack(
            (
                np.min(triangle_points, axis=1),
                np.max(triangle_points, axis=1),
            ),
            axis=2,
        )
        expanded_boxes = _expanded_outward_boxes(
            triangle_boxes,
            requested_vertex_disjoint_face_clearance,
        )
        for first_index, second_index in _iter_aabb_candidates(expanded_boxes):
            first_face = validated_faces[first_index]
            second_face = validated_faces[second_index]
            if set(int(value) for value in first_face).intersection(
                int(value) for value in second_face
            ):
                continue
            clearance_candidate_count += 1
            box_lower_bound = _aabb_distance_squared_exact(
                exact_boxes[first_index, :, 0],
                exact_boxes[first_index, :, 1],
                exact_boxes[second_index, :, 0],
                exact_boxes[second_index, :, 1],
            )
            if box_lower_bound >= threshold_squared:
                continue
            separation_squared = _triangle_distance_squared(
                validated_vertices,
                first_face,
                second_face,
            )
            if separation_squared >= threshold_squared:
                continue
            _raise_embedding_error(
                PhysicalEmbeddingStage.VERTEX_DISJOINT_FACE_CLEARANCE,
                PhysicalEmbeddingReason.VERTEX_DISJOINT_FACE_CLEARANCE_VIOLATION,
                "vertex-disjoint faces are closer than the requested lower bound",
                counter=counter,
                triangle_candidates=triangle_candidate_count,
                boundary_candidates=boundary_candidate_count,
                vertex_disjoint_face_clearance_candidates=(clearance_candidate_count),
                requested_vertex_disjoint_face_clearance=(
                    requested_vertex_disjoint_face_clearance
                ),
                offending_face_pair=[first_index, second_index],
                offending_vertex_disjoint_face_separation_squared_exact=(
                    separation_squared
                ),
            )

    minimum_squared_exact: Fraction | None = None
    closest_pair_tuple: tuple[int, int] | None = None
    exact_minimum_candidate_count = 0
    exact_minimum_state = ExactVertexDisjointFaceMinimumState.NOT_COMPUTED
    if compute_exact_vertex_disjoint_face_minimum:
        minimum_squared_exact, closest_pair_tuple, exact_minimum_candidate_count = (
            _minimum_vertex_disjoint_face_separation(
                validated_vertices,
                validated_faces,
            )
        )
        exact_minimum_state = (
            ExactVertexDisjointFaceMinimumState.UNDEFINED_NO_VERTEX_DISJOINT_PAIRS
            if minimum_squared_exact is None
            else ExactVertexDisjointFaceMinimumState.CERTIFIED
        )
    closest_pair = (
        np.empty(0, dtype=np.int64)
        if closest_pair_tuple is None
        else np.asarray(closest_pair_tuple, dtype=np.int64)
    )

    return PhysicalEmbeddingCertificate(
        topology=topology,
        vertex_count=len(validated_vertices),
        face_count=len(validated_faces),
        vertices_digest=_canonical_array_digest(
            validated_vertices,
            "<f8",
            b"physical-embedding-vertices-v1",
        ),
        faces_digest=_canonical_array_digest(
            validated_faces,
            "<i8",
            b"physical-embedding-faces-v1",
        ),
        topology_digest=_topology_digest(topology),
        triangle_candidate_pair_count=triangle_candidate_count,
        boundary_segment_candidate_pair_count=boundary_candidate_count,
        vertex_disjoint_face_clearance_candidate_pair_count=(clearance_candidate_count),
        exact_vertex_disjoint_face_minimum_candidate_pair_count=(
            exact_minimum_candidate_count
        ),
        exact_predicate_fallback_count=counter.exact_fallback_count,
        requested_vertex_disjoint_face_clearance=(
            requested_vertex_disjoint_face_clearance
        ),
        vertex_disjoint_face_clearance_state=(
            VertexDisjointFaceClearanceState.NOT_REQUESTED
            if requested_vertex_disjoint_face_clearance == 0.0
            else VertexDisjointFaceClearanceState.CERTIFIED
        ),
        certified_vertex_disjoint_face_separation_lower_bound=(
            requested_vertex_disjoint_face_clearance
        ),
        exact_vertex_disjoint_face_minimum_state=exact_minimum_state,
        minimum_vertex_disjoint_face_separation_squared_exact=(minimum_squared_exact),
        closest_vertex_disjoint_face_pair=closest_pair,
        _factory_token=_EMBEDDING_FACTORY_TOKEN,
    )


def _require_matching_certificate(
    certificate: PhysicalEmbeddingCertificate,
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
) -> None:
    """Reject stale or independently substituted physical evidence."""

    if not _is_factory_issued_record(
        certificate,
        PhysicalEmbeddingCertificate,
    ) or not _is_factory_issued_record(topology, AnnularTopology):
        _raise_embedding_error(
            PhysicalEmbeddingStage.CERTIFICATE_BINDING,
            PhysicalEmbeddingReason.CERTIFICATE_MISMATCH,
            "a factory-issued PhysicalEmbeddingCertificate is required",
        )
    if not _is_factory_issued_record(
        certificate.topology,
        AnnularTopology,
    ):
        _raise_embedding_error(
            PhysicalEmbeddingStage.CERTIFICATE_BINDING,
            PhysicalEmbeddingReason.CERTIFICATE_MISMATCH,
            "certificate topology must be factory-issued",
        )
    validated_vertices, validated_faces = _validated_arrays(vertices, faces)
    mismatch = (
        _topology_digest(certificate.topology) != _topology_digest(topology)
        or certificate.vertex_count != len(validated_vertices)
        or certificate.face_count != len(validated_faces)
        or certificate.vertices_digest
        != _canonical_array_digest(
            validated_vertices,
            "<f8",
            b"physical-embedding-vertices-v1",
        )
        or certificate.faces_digest
        != _canonical_array_digest(
            validated_faces,
            "<i8",
            b"physical-embedding-faces-v1",
        )
        or certificate.topology_digest != _topology_digest(topology)
    )
    if mismatch:
        _raise_embedding_error(
            PhysicalEmbeddingStage.CERTIFICATE_BINDING,
            PhysicalEmbeddingReason.CERTIFICATE_MISMATCH,
            "physical embedding certificate does not match vertices, faces, and topology",
            requested_vertex_disjoint_face_clearance=(
                certificate.requested_vertex_disjoint_face_clearance
            ),
        )


# Public predicate-kernel aliases shared by topology-specific certificates.
# The implementations remain centralized here so disk and annular validation
# use exactly the same robust predicates and accounting.
IntersectionGeometry = _IntersectionGeometry
PredicateCounter = _PredicateCounter
exact_point3 = _exact_point3
exact_segment_intersection_3d = _exact_segment_intersection_3d
expected_intersection = _expected_intersection
iter_aabb_candidates = _iter_aabb_candidates
orient2d_sign = _orient2d_sign
outward_boxes = _outward_boxes
triangle_intersection = _triangle_intersection
