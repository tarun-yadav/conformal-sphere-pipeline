"""Independent certificate for native-indexed piecewise-linear disk maps.

The embedding proof is simplicial.  Each nondegenerate vertex star is the cone
over its oriented link.  Exact cone tests prove that the link is embedded once;
exact triangle intersections then exclude every contact between vertex-disjoint
faces.  For the planar map, positive faces and the simple strictly convex
boundary additionally give degree-one coverage of the target polygon.
"""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import json
import math
from dataclasses import InitVar, dataclass
from enum import Enum
import numpy as np

from .disk_candidates import disk_uv_digest
from .disk_topology import DiskTopologyCertificate, require_matching_disk_topology
from .predicate_kernel import (
    AABBCandidateFrontierLimitError as _AABBCandidateFrontierLimitError,
    IntersectionGeometry as _IntersectionGeometry,
    PredicateCounter as _PredicateCounter,
    exact_point3 as _exact_point3,
    exact_segment_intersection_3d as _exact_segment_intersection_3d,
    iter_aabb_candidates as _iter_aabb_candidates,
    orient2d_sign as _orient2d_sign,
    orient3d_sign as _orient3d_sign,
    outward_boxes as _outward_boxes,
    triangle_intersection as _triangle_intersection,
)

_FACTORY_TOKEN = object()
_BOUNDARY_CONTRACT = "strict_convex_polygon_plus_phase_homeomorphism"
_DEGREE_THEOREM = (
    "positive_oriented_pl_faces_plus_simple_strictly_convex_boundary_"
    "homeomorphism_imply_degree_one_disk_coverage"
)
_LOCAL_EMBEDDING_THEOREM = (
    "nondegenerate_faces_plus_simple_oriented_simplicial_cone_links_"
    "plus_exact_vertex_disjoint_face_exclusion_imply_pl_embedding"
)
_TRIANGLE_CANDIDATE_SEMANTICS = "exact_vertex_disjoint_aabb_candidates"
_PAIR_BUDGET_SEMANTICS = (
    "local_link_pairs_plus_all_aabb_triangle_candidates_"
    "plus_boundary_segment_candidates"
)
# At 65,536 live entries, a conservative 16 KiB allowance per fixed-size
# frontier entry stays below 1 GiB.  Entries retain references to the shared
# BVH rather than copying leaf data.
_AABB_FRONTIER_ENTRY_LIMIT = 65_536
_WITNESS_TOLERANCE = 1024.0 * np.finfo(np.float64).eps
_BARYCENTRIC_TEST_POINTS = np.array(
    (
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (2.0 / 11.0, 3.0 / 11.0, 6.0 / 11.0),
        (7.0 / 13.0, 2.0 / 13.0, 4.0 / 13.0),
    ),
    dtype=np.float64,
)


class DiskMapFailureKind(str, Enum):
    """Scientific disposition of a failed map-certification attempt."""

    INPUT_BINDING = "input_binding"
    GEOMETRIC_INVALID = "geometric_invalid"
    CERTIFICATION_RESOURCE_LIMIT = "certification_resource_limit"
    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


class DiskMapCertificationError(RuntimeError):
    """A map failed an independent geometric or resource certificate."""

    def __init__(self, kind: DiskMapFailureKind, message: str) -> None:
        self.kind = kind
        super().__init__(message)


def _validate_digest(value: str, *, name: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class DiskMapCertificate:
    """Factory-issued evidence that one stored PL disk map is degree one."""

    topology_sha256: str
    uv_sha256: str
    backend: str
    vertex_count: int
    face_count: int
    exact_positive_face_count: int
    exact_zero_face_count: int
    exact_negative_face_count: int
    minimum_signed_double_area: float
    boundary_is_simple: bool
    boundary_is_strictly_convex: bool
    boundary_contract: str
    boundary_winding_number: int
    boundary_degree: int
    degree_theorem: str
    local_embedding_theorem: str
    triangle_candidate_semantics: str
    pair_budget_semantics: str
    boundary_winding_residual: float
    barycentric_inverse_cycle_max: float
    nonlocal_overlap_free: bool
    degree_one_coverage: bool
    source_embedding_valid: bool
    planar_local_star_count: int
    source_local_star_count: int
    source_exact_nondegenerate_face_count: int
    planar_local_link_pair_count: int
    source_local_link_pair_count: int
    planar_triangle_broad_phase_candidate_count: int
    source_triangle_broad_phase_candidate_count: int
    planar_triangle_candidate_count: int
    planar_boundary_candidate_count: int
    source_triangle_candidate_count: int
    source_boundary_candidate_count: int
    pair_budget_limit: int
    pair_budget_consumed: int
    exact_fallback_count: int
    physical_area: float
    planar_area: float
    symmetric_dirichlet_mean: float
    symmetric_dirichlet_max: float
    conformal_anisotropy_mean: float
    conformal_anisotropy_max: float
    crowding_min: float
    crowding_median: float
    crowding_max: float
    topologically_valid: bool
    quality_state: str
    certificate_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError("DiskMapCertificate must be created by certify_disk_map")
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Raise when stored immutable evidence no longer matches its digest."""

        _validate_digest(self.topology_sha256, name="topology_sha256")
        _validate_digest(self.uv_sha256, name="uv_sha256")
        _validate_digest(self.certificate_sha256, name="certificate_sha256")
        if self.topologically_valid is not True:
            raise ValueError("a map certificate must record topological validity")
        if self.quality_state != "measured_not_thresholded":
            raise ValueError("quality evidence must remain separate from validity")
        if self.exact_positive_face_count != self.face_count:
            raise ValueError("every certified face must have positive orientation")
        if self.exact_zero_face_count or self.exact_negative_face_count:
            raise ValueError("certified maps cannot contain nonpositive faces")
        if self.boundary_contract != _BOUNDARY_CONTRACT:
            raise ValueError("boundary contract does not match the certified contract")
        if self.boundary_winding_number != 1 or self.boundary_degree != 1:
            raise ValueError("certified disk maps must have boundary degree one")
        if self.degree_theorem != _DEGREE_THEOREM:
            raise ValueError(
                "degree theorem label does not match the certified theorem"
            )
        if self.local_embedding_theorem != _LOCAL_EMBEDDING_THEOREM:
            raise ValueError(
                "local embedding theorem label does not match the certified theorem"
            )
        if self.triangle_candidate_semantics != _TRIANGLE_CANDIDATE_SEMANTICS:
            raise ValueError("triangle candidate semantics do not match the proof")
        if self.pair_budget_semantics != _PAIR_BUDGET_SEMANTICS:
            raise ValueError("pair-budget semantics do not match the proof")
        count_names = (
            "planar_local_star_count",
            "source_local_star_count",
            "source_exact_nondegenerate_face_count",
            "planar_local_link_pair_count",
            "source_local_link_pair_count",
            "planar_triangle_broad_phase_candidate_count",
            "source_triangle_broad_phase_candidate_count",
            "planar_triangle_candidate_count",
            "planar_boundary_candidate_count",
            "source_triangle_candidate_count",
            "source_boundary_candidate_count",
            "pair_budget_limit",
            "pair_budget_consumed",
            "exact_fallback_count",
        )
        for name in count_names:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (
            self.planar_local_star_count != self.vertex_count
            or self.source_local_star_count != self.vertex_count
        ):
            raise ValueError("every source and planar vertex star must be certified")
        if self.source_exact_nondegenerate_face_count != self.face_count:
            raise ValueError("every source face must be exactly nondegenerate")
        if (
            self.planar_triangle_candidate_count
            > self.planar_triangle_broad_phase_candidate_count
            or self.source_triangle_candidate_count
            > self.source_triangle_broad_phase_candidate_count
        ):
            raise ValueError(
                "exact triangle candidates cannot exceed broad-phase candidates"
            )
        expected_pair_count = sum(
            (
                self.planar_local_link_pair_count,
                self.source_local_link_pair_count,
                self.planar_triangle_broad_phase_candidate_count,
                self.planar_boundary_candidate_count,
                self.source_triangle_broad_phase_candidate_count,
                self.source_boundary_candidate_count,
            )
        )
        if self.pair_budget_consumed != expected_pair_count:
            raise ValueError("pair-budget evidence does not match stage counts")
        if self.pair_budget_consumed > self.pair_budget_limit:
            raise ValueError("pair-budget evidence exceeds its certified limit")
        for name in ("boundary_winding_residual", "barycentric_inverse_cycle_max"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0 or value > _WITNESS_TOLERANCE:
                raise ValueError(f"{name} exceeds the finite witness tolerance")
        for name in (
            "symmetric_dirichlet_mean",
            "symmetric_dirichlet_max",
            "conformal_anisotropy_mean",
            "conformal_anisotropy_max",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 1.0:
                raise ValueError(f"{name} must be finite and at least one")
        if self.symmetric_dirichlet_max < self.symmetric_dirichlet_mean:
            raise ValueError("maximum symmetric Dirichlet energy is inconsistent")
        if self.conformal_anisotropy_max < self.conformal_anisotropy_mean:
            raise ValueError("maximum conformal anisotropy is inconsistent")
        if not all(
            (
                self.boundary_is_simple,
                self.boundary_is_strictly_convex,
                self.nonlocal_overlap_free,
                self.degree_one_coverage,
                self.source_embedding_valid,
            )
        ):
            raise ValueError("certificate prerequisites must all be true")
        expected = _certificate_digest(self, include_certificate=False)
        if expected != self.certificate_sha256:
            raise ValueError("certificate digest does not match its fields")


def _certificate_payload(
    certificate: DiskMapCertificate,
    *,
    include_certificate: bool,
) -> dict[str, object]:
    names = tuple(DiskMapCertificate.__dataclass_fields__)
    excluded = {"_factory_token"}
    if not include_certificate:
        excluded.add("certificate_sha256")
    return {name: getattr(certificate, name) for name in names if name not in excluded}


def _certificate_digest(
    certificate: DiskMapCertificate,
    *,
    include_certificate: bool,
) -> str:
    payload = json.dumps(
        _certificate_payload(certificate, include_certificate=include_certificate),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(b"disk-map-certificate/v4\0" + payload).hexdigest()


def _certificate_digest_from_fields(fields: dict[str, object]) -> str:
    payload = json.dumps(
        fields,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(b"disk-map-certificate/v4\0" + payload).hexdigest()


def _validated_uv(values: np.ndarray, vertex_count: int) -> np.ndarray:
    raw = np.asarray(values)
    if raw.shape != (vertex_count, 2):
        raise DiskMapCertificationError(
            DiskMapFailureKind.INPUT_BINDING,
            f"uv must have shape ({vertex_count}, 2)",
        )
    if np.iscomplexobj(raw) or raw.dtype.kind not in {"f", "i", "u"}:
        raise DiskMapCertificationError(
            DiskMapFailureKind.INPUT_BINDING,
            "uv must contain real numeric coordinates",
        )
    with np.errstate(all="ignore"):
        uv = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(uv).all():
        raise DiskMapCertificationError(
            DiskMapFailureKind.INPUT_BINDING,
            "uv must contain only finite coordinates",
        )
    if raw.dtype.kind == "f":
        with np.errstate(all="ignore"):
            round_trip = uv.astype(raw.dtype)
        if not np.array_equal(round_trip, raw):
            raise DiskMapCertificationError(
                DiskMapFailureKind.INPUT_BINDING,
                "uv must be losslessly representable as float64",
            )
    else:
        exact_integer_limit = 1 << 53
        if raw.dtype.kind == "u":
            requires_check = raw > exact_integer_limit
        else:
            requires_check = (raw < -exact_integer_limit) | (raw > exact_integer_limit)
        for value in raw[requires_check]:
            integer = int(value)
            if int(float(integer)) != integer:
                raise DiskMapCertificationError(
                    DiskMapFailureKind.INPUT_BINDING,
                    "uv must be losslessly representable as float64",
                )
    return np.array(uv, dtype=np.float64, order="C", copy=True)


def _validate_limit(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise DiskMapCertificationError(
            DiskMapFailureKind.INPUT_BINDING,
            "maximum_candidate_pairs must be a positive integer",
        )
    return value


@dataclass(slots=True)
class _PairBudget:
    maximum: int
    consumed: int = 0


def _consume_pair_budget(budget: _PairBudget, *, stage: str) -> None:
    budget.consumed += 1
    if budget.consumed > budget.maximum:
        raise DiskMapCertificationError(
            DiskMapFailureKind.CERTIFICATION_RESOURCE_LIMIT,
            f"{stage} candidate-pair budget exceeded",
        )


def _iter_bounded_aabb_candidates(
    boxes: np.ndarray,
    *,
    stage: str,
    depth_first: bool = False,
) -> Iterator[tuple[int, int]]:
    try:
        yield from _iter_aabb_candidates(
            boxes,
            maximum_frontier_entries=_AABB_FRONTIER_ENTRY_LIMIT,
            depth_first=depth_first,
        )
    except _AABBCandidateFrontierLimitError as error:
        raise DiskMapCertificationError(
            DiskMapFailureKind.CERTIFICATION_RESOURCE_LIMIT,
            f"{stage} broad-phase frontier budget exceeded",
        ) from error


def _segment_expected(
    points: np.ndarray,
    first: tuple[int, int],
    second: tuple[int, int],
) -> _IntersectionGeometry:
    shared = sorted(set(first).intersection(second))
    if not shared:
        return _IntersectionGeometry(-1, ())
    exact = tuple(_exact_point3(points[index]) for index in shared)
    return _IntersectionGeometry(0, exact)


def _validate_boundary(
    points: np.ndarray,
    loop: tuple[int, ...],
    counter: _PredicateCounter,
    budget: _PairBudget,
    *,
    stage: str,
) -> int:
    edges = tuple(
        (loop[index], loop[(index + 1) % len(loop)]) for index in range(len(loop))
    )
    segment_points = np.asarray([[points[a], points[b]] for a, b in edges])
    count = 0
    for first_index, second_index in _iter_bounded_aabb_candidates(
        _outward_boxes(segment_points),
        stage=stage,
    ):
        _consume_pair_budget(budget, stage=stage)
        count += 1
        first_edge = edges[first_index]
        second_edge = edges[second_index]
        actual = _exact_segment_intersection_3d(
            segment_points[first_index],
            segment_points[second_index],
            counter,
        )
        expected = _segment_expected(points, first_edge, second_edge)
        if actual != expected:
            raise DiskMapCertificationError(
                DiskMapFailureKind.GEOMETRIC_INVALID,
                f"{stage} boundary has backtracking, overlap, or an unauthorized contact",
            )
    return count


def _faces_share_vertex(first: np.ndarray, second: np.ndarray) -> bool:
    return bool(
        first[0] == second[0]
        or first[0] == second[1]
        or first[0] == second[2]
        or first[1] == second[0]
        or first[1] == second[1]
        or first[1] == second[2]
        or first[2] == second[0]
        or first[2] == second[1]
        or first[2] == second[2]
    )


def _validate_vertex_disjoint_triangle_intersections(
    points: np.ndarray,
    faces: np.ndarray,
    counter: _PredicateCounter,
    budget: _PairBudget,
    *,
    stage: str,
    depth_first: bool = False,
) -> tuple[int, int]:
    """Exclude every global face contact not covered by a local vertex link."""

    broad_phase_count = 0
    exact_count = 0
    triangles = points[faces]
    for first_index, second_index in _iter_bounded_aabb_candidates(
        _outward_boxes(triangles),
        stage=f"{stage} AABB",
        depth_first=depth_first,
    ):
        _consume_pair_budget(budget, stage=f"{stage} AABB")
        broad_phase_count += 1
        first_face = faces[first_index]
        second_face = faces[second_index]
        if _faces_share_vertex(first_face, second_face):
            continue
        exact_count += 1
        actual = _triangle_intersection(
            points,
            first_face,
            second_face,
            counter,
        )
        if actual != _IntersectionGeometry(-1, ()):
            raise DiskMapCertificationError(
                DiskMapFailureKind.GEOMETRIC_INVALID,
                f"{stage} vertex-disjoint faces intersect or make contact",
            )
    return broad_phase_count, exact_count


_PROJECTION_AXES = ((0, 1), (0, 2), (1, 2))


def _projected_orientation(
    points: np.ndarray,
    first: int,
    second: int,
    third: int,
    counter: _PredicateCounter,
) -> tuple[tuple[int, int] | None, int]:
    for axes in _PROJECTION_AXES:
        selected = list(axes)
        sign = _orient2d_sign(
            points[first, selected],
            points[second, selected],
            points[third, selected],
            counter,
        )
        if sign != 0:
            return axes, sign
    return None, 0


def _validate_source_face_nondegeneracy(
    points: np.ndarray,
    faces: np.ndarray,
    counter: _PredicateCounter,
) -> int:
    count = 0
    for face_index, face in enumerate(faces):
        axes, _ = _projected_orientation(
            points,
            int(face[0]),
            int(face[1]),
            int(face[2]),
            counter,
        )
        if axes is None:
            raise DiskMapCertificationError(
                DiskMapFailureKind.GEOMETRIC_INVALID,
                f"source face {face_index} is exactly degenerate",
            )
        count += 1
    return count


def _build_oriented_vertex_links(
    faces: np.ndarray,
    vertex_count: int,
) -> list[list[tuple[int, int, int]]]:
    links: list[list[tuple[int, int, int]]] = [[] for _ in range(vertex_count)]
    for face_index, face in enumerate(faces):
        first, second, third = (int(value) for value in face)
        links[first].append((second, third, face_index))
        links[second].append((third, first, face_index))
        links[third].append((first, second, face_index))
    return links


def _validate_oriented_link_combinatorics(
    link_edges: list[tuple[int, int, int]],
    *,
    boundary_vertex: bool,
    stage: str,
    vertex: int,
) -> None:
    if not link_edges:
        raise DiskMapCertificationError(
            DiskMapFailureKind.GEOMETRIC_INVALID,
            f"{stage} local vertex star at vertex {vertex} is empty",
        )
    outgoing: dict[int, tuple[int, int]] = {}
    indegree: dict[int, int] = {}
    outdegree: dict[int, int] = {}
    nodes: set[int] = set()
    for start, end, face_index in link_edges:
        nodes.update((start, end))
        if start in outgoing:
            raise DiskMapCertificationError(
                DiskMapFailureKind.GEOMETRIC_INVALID,
                f"{stage} local vertex star at vertex {vertex} has a branched link",
            )
        outgoing[start] = (end, face_index)
        outdegree[start] = outdegree.get(start, 0) + 1
        outdegree.setdefault(end, 0)
        indegree[end] = indegree.get(end, 0) + 1
        indegree.setdefault(start, 0)

    if boundary_vertex:
        starts = [
            node for node in nodes if indegree[node] == 0 and outdegree[node] == 1
        ]
        ends = [node for node in nodes if indegree[node] == 1 and outdegree[node] == 0]
        regular = [
            node for node in nodes if indegree[node] == 1 and outdegree[node] == 1
        ]
        valid_degrees = (
            len(starts) == 1 and len(ends) == 1 and len(regular) + 2 == len(nodes)
        )
        start = starts[0] if starts else -1
        terminal = ends[0] if ends else -1
    else:
        valid_degrees = all(
            indegree[node] == 1 and outdegree[node] == 1 for node in nodes
        )
        start = min(nodes)
        terminal = start
    if not valid_degrees:
        raise DiskMapCertificationError(
            DiskMapFailureKind.GEOMETRIC_INVALID,
            f"{stage} local vertex star at vertex {vertex} is not one oriented link",
        )

    visited_faces: set[int] = set()
    current = start
    for _ in range(len(link_edges)):
        continuation = outgoing.get(current)
        if continuation is None:
            break
        current, face_index = continuation
        if face_index in visited_faces:
            break
        visited_faces.add(face_index)
    if len(visited_faces) != len(link_edges) or current != terminal:
        raise DiskMapCertificationError(
            DiskMapFailureKind.GEOMETRIC_INVALID,
            f"{stage} local vertex star at vertex {vertex} has a disconnected link",
        )


def _point_in_projected_cone(
    points: np.ndarray,
    center: int,
    point: int,
    first_ray: int,
    second_ray: int,
    axes: tuple[int, int],
    denominator_sign: int,
    counter: _PredicateCounter,
) -> bool:
    selected = list(axes)
    center_point = points[center, selected]
    first_numerator = _orient2d_sign(
        center_point,
        points[point, selected],
        points[second_ray, selected],
        counter,
    )
    second_numerator = _orient2d_sign(
        center_point,
        points[first_ray, selected],
        points[point, selected],
        counter,
    )
    return (first_numerator == 0 or first_numerator == denominator_sign) and (
        second_numerator == 0 or second_numerator == denominator_sign
    )


def _coplanar_cones_intersect_nontrivially(
    points: np.ndarray,
    center: int,
    first_edge: tuple[int, int],
    second_edge: tuple[int, int],
    counter: _PredicateCounter,
) -> bool:
    first, second = first_edge
    third, fourth = second_edge
    axes, denominator_sign = _projected_orientation(
        points,
        center,
        first,
        second,
        counter,
    )
    if axes is None:
        raise DiskMapCertificationError(
            DiskMapFailureKind.GEOMETRIC_INVALID,
            "local vertex star contains a degenerate face cone",
        )
    assert denominator_sign != 0
    if _point_in_projected_cone(
        points,
        center,
        third,
        first,
        second,
        axes,
        denominator_sign,
        counter,
    ) or _point_in_projected_cone(
        points,
        center,
        fourth,
        first,
        second,
        axes,
        denominator_sign,
        counter,
    ):
        return True

    second_denominator = _orient2d_sign(
        points[center, list(axes)],
        points[third, list(axes)],
        points[fourth, list(axes)],
        counter,
    )
    if second_denominator == 0:
        raise DiskMapCertificationError(
            DiskMapFailureKind.GEOMETRIC_INVALID,
            "local vertex star contains a degenerate face cone",
        )
    return _point_in_projected_cone(
        points,
        center,
        first,
        third,
        fourth,
        axes,
        second_denominator,
        counter,
    ) or _point_in_projected_cone(
        points,
        center,
        second,
        third,
        fourth,
        axes,
        second_denominator,
        counter,
    )


def _cones_intersect_nontrivially(
    points: np.ndarray,
    center: int,
    first_edge: tuple[int, int],
    second_edge: tuple[int, int],
    counter: _PredicateCounter,
    *,
    planar: bool,
) -> bool:
    first, second = first_edge
    third, fourth = second_edge
    if planar:
        return _coplanar_cones_intersect_nontrivially(
            points,
            center,
            first_edge,
            second_edge,
            counter,
        )
    cofactors = (
        _orient3d_sign(
            points[second], points[third], points[fourth], points[center], counter
        ),
        -_orient3d_sign(
            points[first], points[third], points[fourth], points[center], counter
        ),
        -_orient3d_sign(
            points[first], points[second], points[fourth], points[center], counter
        ),
        _orient3d_sign(
            points[first], points[second], points[third], points[center], counter
        ),
    )
    if any(cofactors):
        return all(value >= 0 for value in cofactors) or all(
            value <= 0 for value in cofactors
        )
    return _coplanar_cones_intersect_nontrivially(
        points,
        center,
        first_edge,
        second_edge,
        counter,
    )


def _adjacent_face_cones_meet_only_on_shared_edge(
    points: np.ndarray,
    center: int,
    shared: int,
    first_opposite: int,
    second_opposite: int,
    counter: _PredicateCounter,
    *,
    planar: bool,
) -> bool:
    if not planar:
        coplanarity = _orient3d_sign(
            points[shared],
            points[first_opposite],
            points[second_opposite],
            points[center],
            counter,
        )
        if coplanarity != 0:
            return True
    axes, first_side = _projected_orientation(
        points,
        center,
        shared,
        first_opposite,
        counter,
    )
    if axes is None:
        return False
    selected = list(axes)
    second_side = _orient2d_sign(
        points[center, selected],
        points[shared, selected],
        points[second_opposite, selected],
        counter,
    )
    return second_side == -first_side


def _validate_local_vertex_stars(
    points: np.ndarray,
    links: list[list[tuple[int, int, int]]],
    boundary_vertices: frozenset[int],
    counter: _PredicateCounter,
    budget: _PairBudget,
    *,
    stage: str,
    planar: bool,
) -> tuple[int, int]:
    """Prove each star is an embedded cone over one oriented link.

    Adjacent link edges correspond to faces sharing a mesh edge and may meet
    only on that edge.  Every other link-edge pair must define disjoint closed
    simplicial cones away from the central vertex.  Radial contraction then
    supplies a one-to-one local model of the PL surface at that vertex.
    """

    pair_count = 0
    for vertex, link_edges in enumerate(links):
        _validate_oriented_link_combinatorics(
            link_edges,
            boundary_vertex=vertex in boundary_vertices,
            stage=stage,
            vertex=vertex,
        )
        for first_index in range(len(link_edges) - 1):
            first_start, first_end, first_face = link_edges[first_index]
            first_neighbors = {first_start, first_end}
            for second_index in range(first_index + 1, len(link_edges)):
                _consume_pair_budget(budget, stage=f"{stage} local-link")
                pair_count += 1
                second_start, second_end, second_face = link_edges[second_index]
                second_neighbors = {second_start, second_end}
                shared = first_neighbors.intersection(second_neighbors)
                if len(shared) == 1:
                    shared_neighbor = next(iter(shared))
                    first_opposite = next(
                        neighbor
                        for neighbor in first_neighbors
                        if neighbor != shared_neighbor
                    )
                    second_opposite = next(
                        neighbor
                        for neighbor in second_neighbors
                        if neighbor != shared_neighbor
                    )
                    valid = _adjacent_face_cones_meet_only_on_shared_edge(
                        points,
                        vertex,
                        shared_neighbor,
                        first_opposite,
                        second_opposite,
                        counter,
                        planar=planar,
                    )
                elif not shared:
                    valid = not _cones_intersect_nontrivially(
                        points,
                        vertex,
                        (first_start, first_end),
                        (second_start, second_end),
                        counter,
                        planar=planar,
                    )
                else:
                    valid = False
                if not valid:
                    raise DiskMapCertificationError(
                        DiskMapFailureKind.GEOMETRIC_INVALID,
                        f"{stage} local vertex star at vertex {vertex} is pinched, "
                        f"folded, or overlapping between faces {first_face} and "
                        f"{second_face}",
                    )
    return len(links), pair_count


def _face_orientation_evidence(
    uv: np.ndarray,
    faces: np.ndarray,
    counter: _PredicateCounter,
) -> tuple[int, int, int, float]:
    positive = zero = negative = 0
    minimum = math.inf
    for index, face in enumerate(faces):
        triangle = uv[face]
        sign = _orient2d_sign(triangle[0], triangle[1], triangle[2], counter)
        with np.errstate(over="ignore", invalid="ignore"):
            double_area = float(
                (triangle[1, 0] - triangle[0, 0]) * (triangle[2, 1] - triangle[0, 1])
                - (triangle[1, 1] - triangle[0, 1]) * (triangle[2, 0] - triangle[0, 0])
            )
        if sign > 0:
            positive += 1
            minimum = min(minimum, double_area)
        elif sign == 0:
            zero += 1
        else:
            negative += 1
        if sign <= 0:
            label = "degenerate" if sign == 0 else "negative orientation"
            raise DiskMapCertificationError(
                DiskMapFailureKind.GEOMETRIC_INVALID,
                f"planar face {index} has {label}",
            )
    return positive, zero, negative, minimum


def _strict_convexity(
    uv: np.ndarray,
    loop: tuple[int, ...],
    counter: _PredicateCounter,
) -> bool:
    for index in range(len(loop)):
        if (
            _orient2d_sign(
                uv[loop[index - 1]],
                uv[loop[index]],
                uv[loop[(index + 1) % len(loop)]],
                counter,
            )
            <= 0
        ):
            return False
    return True


def _boundary_degree_witness(
    uv: np.ndarray,
    loop: tuple[int, ...],
) -> tuple[int, float]:
    polygon = uv[np.asarray(loop, dtype=np.int64)]
    center = np.mean(polygon, axis=0)
    vectors = polygon - center
    increments = []
    for index in range(len(vectors)):
        first = vectors[index]
        second = vectors[(index + 1) % len(vectors)]
        cross = float(first[0] * second[1] - first[1] * second[0])
        dot = float(np.dot(first, second))
        increment = math.atan2(cross, dot)
        if not math.isfinite(increment) or increment <= 0.0:
            raise DiskMapCertificationError(
                DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
                "boundary winding witness is numerically unresolved",
            )
        increments.append(increment)
    total = math.fsum(increments)
    winding = int(round(total / (2.0 * math.pi)))
    residual = abs(total - winding * 2.0 * math.pi)
    if winding != 1 or residual > _WITNESS_TOLERANCE:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "boundary winding witness does not resolve one positive cycle",
        )
    return winding, residual


def _degree_one_coverage_witness(
    *,
    positive_face_count: int,
    face_count: int,
    boundary_is_simple: bool,
    boundary_is_strictly_convex: bool,
    boundary_winding_number: int,
    nonlocal_overlap_free: bool,
) -> int:
    prerequisites = (
        positive_face_count == face_count,
        boundary_is_simple,
        boundary_is_strictly_convex,
        boundary_winding_number == 1,
        nonlocal_overlap_free,
    )
    if not all(prerequisites):
        raise DiskMapCertificationError(
            DiskMapFailureKind.GEOMETRIC_INVALID,
            "positive faces and an orientation-preserving strictly convex boundary "
            "are required for degree-one disk coverage",
        )
    return 1


def _normalized_source_vertices_for_inverse_witness(
    vertices: np.ndarray,
) -> np.ndarray:
    coordinate_scale = float(np.max(np.abs(vertices)))
    if not math.isfinite(coordinate_scale) or coordinate_scale <= 0.0:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "physical scale for the inverse-cycle witness is unresolved",
        )
    normalized = vertices / coordinate_scale
    extent = float(np.linalg.norm(np.ptp(normalized, axis=0)))
    if not math.isfinite(extent) or extent <= np.finfo(np.float64).eps:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "physical extent for the inverse-cycle witness is unresolved",
        )
    unit_vertices = normalized / extent
    if not np.isfinite(unit_vertices).all():
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "normalized source coordinates for the inverse-cycle witness are nonfinite",
        )
    return unit_vertices


def _barycentric_inverse_cycle_witness(
    vertices: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
) -> float:
    unit_vertices = _normalized_source_vertices_for_inverse_witness(vertices)
    planar_triangles = np.ascontiguousarray(uv[faces], dtype=np.float64)
    physical_triangles = np.ascontiguousarray(unit_vertices[faces], dtype=np.float64)
    frames = np.empty((len(faces), 2, 2), dtype=np.float64)
    frames[:, :, 0] = planar_triangles[:, 1] - planar_triangles[:, 0]
    frames[:, :, 1] = planar_triangles[:, 2] - planar_triangles[:, 0]
    expected_tails = _BARYCENTRIC_TEST_POINTS[:, 1:]
    rhs = np.ascontiguousarray(
        np.einsum("fij,pj->fip", frames, expected_tails, optimize=True),
        dtype=np.float64,
    )
    try:
        tails = np.swapaxes(np.linalg.solve(frames, rhs), 1, 2)
    except np.linalg.LinAlgError as error:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "planar barycentric inverse witness is numerically singular",
        ) from error
    physical_frames = np.empty((len(faces), 3, 2), dtype=np.float64)
    physical_frames[:, :, 0] = physical_triangles[:, 1] - physical_triangles[:, 0]
    physical_frames[:, :, 1] = physical_triangles[:, 2] - physical_triangles[:, 0]
    source_offsets = np.einsum(
        "fij,pj->fpi",
        physical_frames,
        expected_tails,
        optimize=True,
    )
    reconstructed_offsets = np.einsum(
        "fij,fpj->fpi",
        physical_frames,
        tails,
        optimize=True,
    )
    residuals = np.linalg.norm(reconstructed_offsets - source_offsets, axis=2)
    if not np.isfinite(residuals).all():
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "planar barycentric inverse witness is nonfinite",
        )
    maximum = float(np.max(residuals, initial=0.0))
    if maximum > _WITNESS_TOLERANCE:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "planar barycentric inverse cycle exceeds finite normalized tolerance",
        )
    return maximum


def _quality_evidence(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    coordinate_scale = float(np.max(np.abs(vertices)))
    if not math.isfinite(coordinate_scale) or coordinate_scale <= 0.0:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "physical coordinate scale is not positive and finite",
        )
    normalized_vertices = np.ascontiguousarray(vertices / coordinate_scale)
    physical_triangles = np.ascontiguousarray(normalized_vertices[faces])
    edge_one = physical_triangles[:, 1] - physical_triangles[:, 0]
    edge_two = physical_triangles[:, 2] - physical_triangles[:, 0]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        first_lengths = np.linalg.norm(edge_one, axis=1)
        physical_values = 0.5 * np.linalg.norm(np.cross(edge_one, edge_two), axis=1)
    if (
        not np.isfinite(first_lengths).all()
        or np.any(first_lengths <= 0.0)
        or not np.isfinite(physical_values).all()
        or np.any(physical_values <= 0.0)
    ):
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "a physical face cannot be resolved at float64 quality precision",
        )
    projections = np.einsum("fi,fi->f", edge_one, edge_two) / first_lengths
    height_squared = np.maximum(
        0.0,
        np.einsum("fi,fi->f", edge_two, edge_two) - projections * projections,
    )
    heights = np.sqrt(height_squared)
    if not np.isfinite(heights).all() or np.any(heights <= 0.0):
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "a physical face frame is numerically singular",
        )
    physical_frames = np.empty((len(faces), 2, 2), dtype=np.float64)
    physical_frames[:, 0, 0] = first_lengths
    physical_frames[:, 0, 1] = projections
    physical_frames[:, 1, 0] = 0.0
    physical_frames[:, 1, 1] = heights
    planar_triangles = np.ascontiguousarray(uv[faces], dtype=np.float64)
    uv_frames = np.empty((len(faces), 2, 2), dtype=np.float64)
    uv_frames[:, :, 0] = planar_triangles[:, 1] - planar_triangles[:, 0]
    uv_frames[:, :, 1] = planar_triangles[:, 2] - planar_triangles[:, 0]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        planar_values = 0.5 * np.linalg.det(uv_frames)
    if not np.isfinite(planar_values).all() or np.any(planar_values <= 0.0):
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "a planar face area is not positive and finite",
        )
    normalized_physical_total = float(
        math.fsum(float(value) for value in physical_values)
    )
    planar_total = float(math.fsum(float(value) for value in planar_values))
    if normalized_physical_total <= 0.0 or planar_total <= 0.0:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "area totals are not positive and finite",
        )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        physical_total = float(
            normalized_physical_total * coordinate_scale * coordinate_scale
        )
    if not math.isfinite(physical_total) or physical_total <= 0.0:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "physical area is outside the representable float64 range",
        )
    scale = math.sqrt(normalized_physical_total / planar_total)
    try:
        jacobians = scale * np.swapaxes(
            np.linalg.solve(
                np.swapaxes(physical_frames, 1, 2),
                np.swapaxes(uv_frames, 1, 2),
            ),
            1,
            2,
        )
        singular_values = np.linalg.svd(jacobians, compute_uv=False)
    except np.linalg.LinAlgError as error:
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "distortion frame solve is numerically unresolved",
        ) from error
    if not np.isfinite(singular_values).all() or np.any(singular_values <= 0.0):
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "distortion singular values are nonpositive or nonfinite",
        )
    energy_values = 0.25 * np.sum(
        singular_values**2 + singular_values ** (-2),
        axis=1,
    )
    energy_values = np.maximum(1.0, energy_values)
    singular_value_ratios = singular_values[:, 0] / singular_values[:, 1]
    conformal_anisotropy = 0.5 * (singular_value_ratios + singular_value_ratios ** (-1))
    conformal_anisotropy = np.maximum(1.0, conformal_anisotropy)
    crowding = (physical_values / normalized_physical_total) / (
        planar_values / planar_total
    )
    if not np.isfinite(crowding).all() or np.any(crowding <= 0.0):
        raise DiskMapCertificationError(
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED,
            "crowding evidence is nonpositive or nonfinite",
        )
    maximum_energy = float(np.max(energy_values))
    maximum_conformal_anisotropy = float(np.max(conformal_anisotropy))
    weighted_mean = min(
        maximum_energy,
        max(
            1.0,
            float(np.sum(physical_values * energy_values) / normalized_physical_total),
        ),
    )
    weighted_conformal_anisotropy = min(
        maximum_conformal_anisotropy,
        max(
            1.0,
            float(
                np.sum(physical_values * conformal_anisotropy)
                / normalized_physical_total
            ),
        ),
    )
    return (
        physical_total,
        planar_total,
        weighted_mean,
        maximum_energy,
        weighted_conformal_anisotropy,
        maximum_conformal_anisotropy,
        float(np.min(crowding)),
        float(np.median(crowding)),
        float(np.max(crowding)),
    )


def _lift_uv(uv: np.ndarray) -> np.ndarray:
    return np.column_stack((uv, np.zeros(len(uv), dtype=np.float64)))


def certify_disk_map(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    uv: np.ndarray,
    *,
    backend: str,
    maximum_candidate_pairs: int = 10_000_000,
    depth_first: bool = False,
) -> DiskMapCertificate:
    """Independently certify a stored PL disk map and its physical source.

    Depth-first face traversal changes the order of candidate visits only.
    Both traversals use the same predicates and resource limits.
    """

    try:
        require_matching_disk_topology(topology, vertices, faces)
    except (TypeError, ValueError) as error:
        raise DiskMapCertificationError(
            DiskMapFailureKind.INPUT_BINDING,
            f"disk topology source binding is invalid: {error}",
        ) from error
    if type(backend) is not str or not backend.strip():
        raise DiskMapCertificationError(
            DiskMapFailureKind.INPUT_BINDING,
            "backend must be a nonempty string",
        )
    budget = _PairBudget(_validate_limit(maximum_candidate_pairs))
    native_vertices = np.asarray(vertices, dtype=np.float64)
    native_faces = np.asarray(faces, dtype=np.int64)
    planar = _validated_uv(uv, topology.vertex_count)
    lifted = _lift_uv(planar)
    counter = _PredicateCounter()
    links = _build_oriented_vertex_links(native_faces, topology.vertex_count)
    boundary_vertices = frozenset(topology.boundary_loop)

    positive, zero, negative, minimum = _face_orientation_evidence(
        planar,
        native_faces,
        counter,
    )
    convex = _strict_convexity(planar, topology.boundary_loop, counter)
    if not convex:
        raise DiskMapCertificationError(
            DiskMapFailureKind.GEOMETRIC_INVALID,
            "planar boundary is not strictly convex or has boundary backtracking",
        )
    planar_local_star_count, planar_local_link_pair_count = (
        _validate_local_vertex_stars(
            lifted,
            links,
            boundary_vertices,
            counter,
            budget,
            stage="planar",
            planar=True,
        )
    )
    planar_boundary_count = _validate_boundary(
        lifted,
        topology.boundary_loop,
        counter,
        budget,
        stage="planar",
    )
    planar_broad_phase_count, planar_triangle_count = (
        _validate_vertex_disjoint_triangle_intersections(
            lifted,
            native_faces,
            counter,
            budget,
            depth_first=depth_first,
            stage="planar",
        )
    )
    source_nondegenerate_face_count = _validate_source_face_nondegeneracy(
        native_vertices,
        native_faces,
        counter,
    )
    source_local_star_count, source_local_link_pair_count = (
        _validate_local_vertex_stars(
            native_vertices,
            links,
            boundary_vertices,
            counter,
            budget,
            stage="source",
            planar=False,
        )
    )
    source_broad_phase_count, source_triangle_count = (
        _validate_vertex_disjoint_triangle_intersections(
            native_vertices,
            native_faces,
            counter,
            budget,
            depth_first=depth_first,
            stage="source",
        )
    )
    source_boundary_count = _validate_boundary(
        native_vertices,
        topology.boundary_loop,
        counter,
        budget,
        stage="source",
    )
    boundary_winding, boundary_winding_residual = _boundary_degree_witness(
        planar,
        topology.boundary_loop,
    )
    boundary_degree = _degree_one_coverage_witness(
        positive_face_count=positive,
        face_count=topology.face_count,
        boundary_is_simple=True,
        boundary_is_strictly_convex=convex,
        boundary_winding_number=boundary_winding,
        nonlocal_overlap_free=True,
    )
    inverse_cycle = _barycentric_inverse_cycle_witness(
        native_vertices,
        planar,
        native_faces,
    )
    quality = _quality_evidence(native_vertices, native_faces, planar)
    uv_sha256 = disk_uv_digest(planar)
    fields = dict(
        topology_sha256=topology.certificate_sha256,
        uv_sha256=uv_sha256,
        backend=backend.strip(),
        vertex_count=topology.vertex_count,
        face_count=topology.face_count,
        exact_positive_face_count=positive,
        exact_zero_face_count=zero,
        exact_negative_face_count=negative,
        minimum_signed_double_area=minimum,
        boundary_is_simple=True,
        boundary_is_strictly_convex=True,
        boundary_contract=_BOUNDARY_CONTRACT,
        boundary_winding_number=boundary_winding,
        boundary_degree=boundary_degree,
        degree_theorem=_DEGREE_THEOREM,
        local_embedding_theorem=_LOCAL_EMBEDDING_THEOREM,
        triangle_candidate_semantics=_TRIANGLE_CANDIDATE_SEMANTICS,
        pair_budget_semantics=_PAIR_BUDGET_SEMANTICS,
        boundary_winding_residual=boundary_winding_residual,
        barycentric_inverse_cycle_max=inverse_cycle,
        nonlocal_overlap_free=True,
        degree_one_coverage=True,
        source_embedding_valid=True,
        planar_local_star_count=planar_local_star_count,
        source_local_star_count=source_local_star_count,
        source_exact_nondegenerate_face_count=source_nondegenerate_face_count,
        planar_local_link_pair_count=planar_local_link_pair_count,
        source_local_link_pair_count=source_local_link_pair_count,
        planar_triangle_broad_phase_candidate_count=planar_broad_phase_count,
        source_triangle_broad_phase_candidate_count=source_broad_phase_count,
        planar_triangle_candidate_count=planar_triangle_count,
        planar_boundary_candidate_count=planar_boundary_count,
        source_triangle_candidate_count=source_triangle_count,
        source_boundary_candidate_count=source_boundary_count,
        pair_budget_limit=budget.maximum,
        pair_budget_consumed=budget.consumed,
        exact_fallback_count=counter.exact_fallback_count,
        physical_area=quality[0],
        planar_area=quality[1],
        symmetric_dirichlet_mean=quality[2],
        symmetric_dirichlet_max=quality[3],
        conformal_anisotropy_mean=quality[4],
        conformal_anisotropy_max=quality[5],
        crowding_min=quality[6],
        crowding_median=quality[7],
        crowding_max=quality[8],
        topologically_valid=True,
        quality_state="measured_not_thresholded",
    )
    digest = _certificate_digest_from_fields(fields)
    return DiskMapCertificate(
        **fields,
        certificate_sha256=digest,
        _factory_token=_FACTORY_TOKEN,
    )


__all__ = [
    "DiskMapCertificate",
    "DiskMapCertificationError",
    "DiskMapFailureKind",
    "certify_disk_map",
]
