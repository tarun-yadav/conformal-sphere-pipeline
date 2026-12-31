"""Metric and native reconstruction records for a certified disk carrier."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import InitVar, dataclass, field
from numbers import Integral

import numpy as np

from ._validation import _require_bytes_backed
from .disk_carrier import CertifiedDiskHemisphereCarrier


_FACTORY_TOKEN = object()
_BARYCENTRIC_TOLERANCE = 512.0 * np.finfo(np.float64).eps
_FAN_RAY_TOLERANCE_MULTIPLIER = 4096.0
_CLIP_TOLERANCE_MULTIPLIER = 1024.0
_REFLECTION = np.diag([1.0, 1.0, -1.0])


def _readonly(values: np.ndarray, *, dtype: np.dtype = np.dtype("<f8")) -> np.ndarray:
    copied = np.array(values, dtype=dtype, order="C", copy=True)
    copied.setflags(write=False)
    return copied


def _bytes_backed(
    values: np.ndarray,
    *,
    dtype: np.dtype = np.dtype("<f8"),
) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    shape = array.shape
    canonical = np.ascontiguousarray(array, dtype=dtype.newbyteorder("<"))
    return np.frombuffer(canonical.tobytes(order="C"), dtype=canonical.dtype).reshape(
        shape
    )


def _validated_barycentric(values: np.ndarray) -> np.ndarray:
    weights = np.asarray(values, dtype=np.float64)
    if weights.shape != (3,) or not np.isfinite(weights).all():
        raise ValueError("barycentric coordinates must be a finite three-vector")
    if (
        np.any(weights < -_BARYCENTRIC_TOLERANCE)
        or abs(float(np.sum(weights)) - 1.0) > _BARYCENTRIC_TOLERANCE
    ):
        raise ValueError("barycentric coordinates must lie in the closed simplex")
    result = np.array(weights, dtype=np.float64, copy=True)
    result[np.abs(result) <= _BARYCENTRIC_TOLERANCE] = 0.0
    result /= np.sum(result)
    return result


def _stratum(weights: np.ndarray) -> str:
    zero_count = int(np.count_nonzero(weights <= _BARYCENTRIC_TOLERANCE))
    if zero_count >= 2:
        return "vertex"
    if zero_count == 1:
        return "edge"
    return "face_interior"


def _array_digest(values: np.ndarray, *, tag: bytes) -> str:
    canonical = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(tag)
    digest.update(canonical.dtype.str.encode("ascii"))
    digest.update(json.dumps(canonical.shape, separators=(",", ":")).encode("ascii"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _unique_undirected_edges(
    faces: np.ndarray,
    *,
    vertex_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return lexicographically ordered edges and incidence counts in linear time."""

    triangles = np.asarray(faces, dtype=np.int64)
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if vertex_count <= 0:
        raise ValueError("vertex_count must be positive")
    if len(triangles) == 0:
        return (
            np.empty((0, 2), dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    if np.min(triangles) < 0 or np.max(triangles) >= vertex_count:
        raise ValueError("faces contain vertex indices outside the declared range")
    int64_max = np.iinfo(np.int64).max
    if vertex_count > int64_max // vertex_count:
        raise OverflowError("vertex_count is too large for scalar edge encoding")

    edge_rows = np.vstack(
        (
            triangles[:, [0, 1]],
            triangles[:, [1, 2]],
            triangles[:, [2, 0]],
        )
    )
    lower = np.minimum(edge_rows[:, 0], edge_rows[:, 1])
    upper = np.maximum(edge_rows[:, 0], edge_rows[:, 1])
    keys = lower * np.int64(vertex_count) + upper
    unique_keys, counts = np.unique(keys, return_counts=True)
    edges = np.column_stack(
        (unique_keys // vertex_count, unique_keys % vertex_count)
    ).astype(np.int64, copy=False)
    return edges, counts.astype(np.int64, copy=False)


def _composite_digest(
    *,
    version_tag: bytes,
    arrays: dict[str, np.ndarray],
    metadata: dict[str, object],
) -> str:
    array_digests = {
        name: _array_digest(values, tag=f"{name}/v1\0".encode("ascii"))
        for name, values in sorted(arrays.items())
    }
    encoded = json.dumps(
        {"arrays": array_digests, "metadata": metadata},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(version_tag + encoded).hexdigest()


def _record_digest(
    *,
    carrier_sha256: str,
    planar_pullback_metric: np.ndarray,
    planar_to_physical_jacobian: np.ndarray,
    physical_tangent_basis: np.ndarray,
    planar_face_areas: np.ndarray,
    physical_face_areas: np.ndarray,
    planar_inverse_edges: np.ndarray,
    physical_area_total: float,
    metric_sha256: str,
    inverse_sha256: str,
) -> str:
    return _composite_digest(
        version_tag=b"disk-transport-record/v2\0",
        arrays={
            "physical_face_areas": physical_face_areas,
            "physical_tangent_basis": physical_tangent_basis,
            "planar_face_areas": planar_face_areas,
            "planar_inverse_edges": planar_inverse_edges,
            "planar_pullback_metric": planar_pullback_metric,
            "planar_to_physical_jacobian": planar_to_physical_jacobian,
        },
        metadata={
            "carrier_sha256": carrier_sha256,
            "inverse_sha256": inverse_sha256,
            "metric_sha256": metric_sha256,
            "physical_area_total_hex": float(physical_area_total).hex(),
        },
    )


def _metric_sample_digest(
    *,
    carrier_binding_digest: str,
    native_face_index: int,
    native_barycentric: np.ndarray,
    physical_point: np.ndarray,
    spherical_point: np.ndarray,
    physical_tangent_basis: np.ndarray,
    spherical_tangent_basis: np.ndarray,
    physical_to_sphere_jacobian: np.ndarray,
    sphere_to_physical_jacobian: np.ndarray,
    physical_metric: np.ndarray,
    physical_area_density: float,
    native_face_area: float,
    jacobian_rank: int,
    fan_sector_index: int,
    exceptional: bool,
    one_sided_convention: str,
) -> str:
    return _composite_digest(
        version_tag=b"disk-spherical-metric-sample/v1\0",
        arrays={
            "native_barycentric": native_barycentric,
            "physical_point": physical_point,
            "spherical_point": spherical_point,
            "physical_tangent_basis": physical_tangent_basis,
            "spherical_tangent_basis": spherical_tangent_basis,
            "physical_to_sphere_jacobian": physical_to_sphere_jacobian,
            "sphere_to_physical_jacobian": sphere_to_physical_jacobian,
            "physical_metric": physical_metric,
        },
        metadata={
            "carrier_binding_digest": carrier_binding_digest,
            "native_face_index": native_face_index,
            "physical_area_density_hex": float(physical_area_density).hex(),
            "native_face_area_hex": float(native_face_area).hex(),
            "jacobian_rank": jacobian_rank,
            "fan_sector_index": fan_sector_index,
            "exceptional": exceptional,
            "one_sided_convention": one_sided_convention,
        },
    )


def _domain_digest(
    *,
    transport_sha256: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    native_edges: np.ndarray,
    north_to_south: np.ndarray,
    vertex_involution: np.ndarray,
    face_involution: np.ndarray,
    physical_vertex_mask: np.ndarray,
    physical_face_mask: np.ndarray,
    native_vertex_count: int,
    native_edge_count: int,
    native_face_count: int,
    north_vertex_count: int,
    north_face_count: int,
    euler_characteristic: int,
    second_sheet_role: str,
    vertices_sha256: str,
    faces_sha256: str,
) -> str:
    return _composite_digest(
        version_tag=b"disk-double-domain/v2\0",
        arrays={
            "face_involution": face_involution,
            "faces": faces,
            "native_edges": native_edges,
            "north_to_south": north_to_south,
            "physical_face_mask": physical_face_mask,
            "physical_vertex_mask": physical_vertex_mask,
            "vertex_involution": vertex_involution,
            "vertices": vertices,
        },
        metadata={
            "euler_characteristic": euler_characteristic,
            "faces_sha256": faces_sha256,
            "native_edge_count": native_edge_count,
            "native_face_count": native_face_count,
            "native_vertex_count": native_vertex_count,
            "north_face_count": north_face_count,
            "north_vertex_count": north_vertex_count,
            "second_sheet_role": second_sheet_role,
            "transport_sha256": transport_sha256,
            "vertices_sha256": vertices_sha256,
        },
    )


def _canonical_sphere_basis(point: np.ndarray) -> np.ndarray:
    reference = (
        np.asarray([1.0, 0.0, 0.0])
        if abs(float(point[2])) > 0.9
        else np.asarray([0.0, 0.0, 1.0])
    )
    first = reference - float(np.dot(reference, point)) * point
    first /= np.linalg.norm(first)
    second = np.cross(point, first)
    second /= np.linalg.norm(second)
    return np.column_stack((first, second))


def _fan_exceptional(fan, planar_point: np.ndarray) -> bool:
    if bool(fan.exceptional_mask(planar_point)):
        return True
    scale = max(
        1.0,
        float(np.max(np.abs(fan.center), initial=0.0)),
        float(np.max(np.abs(fan.polygon_vertices), initial=0.0)),
        float(np.max(np.abs(planar_point), initial=0.0)),
    )
    distance_tolerance = (
        _FAN_RAY_TOLERANCE_MULTIPLIER * np.finfo(np.float64).eps * scale
    )
    delta = planar_point - fan.center
    if np.linalg.norm(delta) <= distance_tolerance:
        return True
    for endpoint in fan.virtual_boundary_vertices:
        ray = endpoint - fan.center
        ray_length = float(np.linalg.norm(ray))
        if not math.isfinite(ray_length) or ray_length <= 0.0:
            raise ArithmeticError("fan contains a degenerate exceptional ray")
        axial_distance = float(np.dot(delta, ray)) / ray_length
        perpendicular_distance = (
            abs(float(ray[0] * delta[1] - ray[1] * delta[0])) / ray_length
        )
        if (
            -distance_tolerance <= axial_distance <= ray_length + distance_tolerance
            and perpendicular_distance <= distance_tolerance
        ):
            return True
    return False


def _cross_2d(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])


def _triangle_double_area_tolerance(triangle: np.ndarray) -> float:
    coordinates = np.asarray(triangle, dtype=np.float64)
    coordinate_scale = float(np.max(np.abs(coordinates), initial=0.0))
    edges = coordinates[1:] - coordinates[0]
    edge_scale = float(np.max(np.abs(edges), initial=0.0))
    epsilon = np.finfo(np.float64).eps
    return (
        _CLIP_TOLERANCE_MULTIPLIER
        * epsilon
        * (
            edge_scale * edge_scale
            + coordinate_scale * edge_scale
            + epsilon * coordinate_scale * coordinate_scale
        )
    )


def _deduplicate_polygon_vertices(
    vertices: list[np.ndarray],
    *,
    tolerance: float,
) -> list[np.ndarray]:
    deduplicated: list[np.ndarray] = []
    for vertex in vertices:
        if not deduplicated or np.linalg.norm(vertex - deduplicated[-1]) > tolerance:
            deduplicated.append(vertex)
    if (
        len(deduplicated) > 1
        and np.linalg.norm(deduplicated[0] - deduplicated[-1]) <= tolerance
    ):
        deduplicated.pop()
    return deduplicated


def _clip_convex_polygon(
    subject: np.ndarray,
    clip_triangle: np.ndarray,
) -> np.ndarray:
    scale = max(
        1.0,
        float(np.max(np.abs(subject), initial=0.0)),
        float(np.max(np.abs(clip_triangle), initial=0.0)),
    )
    length_tolerance = _CLIP_TOLERANCE_MULTIPLIER * np.finfo(np.float64).eps * scale
    orientation_tolerance = length_tolerance * scale
    polygon = [np.array(vertex, dtype=np.float64, copy=True) for vertex in subject]
    for edge_index in range(3):
        if not polygon:
            break
        edge_start = clip_triangle[edge_index]
        edge_end = clip_triangle[(edge_index + 1) % 3]
        edge = edge_end - edge_start
        clipped: list[np.ndarray] = []
        previous = polygon[-1]
        previous_distance = _cross_2d(edge, previous - edge_start)
        previous_inside = previous_distance >= -orientation_tolerance
        for current in polygon:
            current_distance = _cross_2d(edge, current - edge_start)
            current_inside = current_distance >= -orientation_tolerance
            if current_inside != previous_inside:
                denominator = previous_distance - current_distance
                if denominator == 0.0 or not math.isfinite(denominator):
                    raise ArithmeticError(
                        "sector clipping produced an invalid crossing"
                    )
                parameter = min(1.0, max(0.0, previous_distance / denominator))
                clipped.append(previous + parameter * (current - previous))
            if current_inside:
                clipped.append(np.array(current, copy=True))
            previous = current
            previous_distance = current_distance
            previous_inside = current_inside
        polygon = _deduplicate_polygon_vertices(
            clipped,
            tolerance=length_tolerance,
        )
    if len(polygon) < 3:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(polygon, dtype=np.float64)


def _sector_resolved_face_triangles(
    fan,
    planar_triangle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    triangles: list[np.ndarray] = []
    sectors: list[int] = []
    piece_area_tolerances: list[float] = []
    for sector, sector_triangle in enumerate(fan.planar_sector_vertices):
        polygon = _clip_convex_polygon(planar_triangle, sector_triangle)
        for vertex_index in range(1, len(polygon) - 1):
            triangle = np.asarray(
                (polygon[0], polygon[vertex_index], polygon[vertex_index + 1]),
                dtype=np.float64,
            )
            double_area = _cross_2d(
                triangle[1] - triangle[0],
                triangle[2] - triangle[0],
            )
            area_tolerance = _triangle_double_area_tolerance(triangle)
            if double_area < -area_tolerance:
                triangle = triangle[[0, 2, 1]]
                double_area = -double_area
            if double_area > area_tolerance:
                triangles.append(triangle)
                sectors.append(sector)
                piece_area_tolerances.append(area_tolerance)
    if not triangles:
        raise ArithmeticError("native face has no positive fan-sector intersection")
    result = np.asarray(triangles, dtype=np.float64)
    sector_indices = np.asarray(sectors, dtype=np.int64)
    native_double_area = _cross_2d(
        planar_triangle[1] - planar_triangle[0],
        planar_triangle[2] - planar_triangle[0],
    )
    piece_double_area = np.asarray(
        [
            _cross_2d(triangle[1] - triangle[0], triangle[2] - triangle[0])
            for triangle in result
        ],
        dtype=np.float64,
    )
    partition_error = abs(float(math.fsum(piece_double_area)) - native_double_area)
    partition_tolerance = max(
        _triangle_double_area_tolerance(planar_triangle),
        math.fsum(piece_area_tolerances),
        1.0e-11 * abs(native_double_area),
    )
    if partition_error > partition_tolerance:
        raise ArithmeticError(
            "fan-sector intersections do not partition the native face"
        )
    return result, sector_indices


def _sector_forward_unchecked(
    fan,
    planar_points: np.ndarray,
    sector_indices: np.ndarray,
) -> np.ndarray:
    output = np.empty((len(planar_points), 3), dtype=np.float64)
    for sector_value in np.unique(sector_indices):
        sector = int(sector_value)
        selected = np.flatnonzero(sector_indices == sector)
        edge_weights = (
            planar_points[selected] - fan.center
        ) @ fan._planar_inverse_edges[sector].T
        barycentric = np.column_stack(
            (1.0 - np.sum(edge_weights, axis=1), edge_weights)
        )
        unnormalized = barycentric @ fan.spherical_sector_matrices[sector].T
        norms = np.linalg.norm(unnormalized, axis=1)
        if np.any(norms <= 0.0) or not np.isfinite(norms).all():
            raise ArithmeticError("sector quadrature map is non-finite")
        output[selected] = unnormalized / norms[:, None]
    return output


@dataclass(frozen=True, slots=True)
class DiskMappedPoint:
    """One native barycentric point and its carrier coordinates."""

    native_face_index: int
    native_barycentric: np.ndarray = field(repr=False, compare=False)
    physical_point: np.ndarray = field(repr=False, compare=False)
    planar_point: np.ndarray = field(repr=False, compare=False)
    spherical_point: np.ndarray = field(repr=False, compare=False)
    fan_sector_index: int
    exceptional: bool
    stratum: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "native_barycentric", _readonly(self.native_barycentric)
        )
        object.__setattr__(self, "physical_point", _readonly(self.physical_point))
        object.__setattr__(self, "planar_point", _readonly(self.planar_point))
        object.__setattr__(self, "spherical_point", _readonly(self.spherical_point))


@dataclass(frozen=True, slots=True)
class DiskSphericalMetricSample:
    """Physical metric expressed in a deterministic spherical tangent basis."""

    carrier_binding_digest: str
    native_face_index: int
    native_barycentric: np.ndarray = field(repr=False, compare=False)
    physical_point: np.ndarray = field(repr=False, compare=False)
    spherical_point: np.ndarray = field(repr=False, compare=False)
    physical_tangent_basis: np.ndarray = field(repr=False, compare=False)
    spherical_tangent_basis: np.ndarray = field(repr=False, compare=False)
    physical_to_sphere_jacobian: np.ndarray = field(repr=False, compare=False)
    sphere_to_physical_jacobian: np.ndarray = field(repr=False, compare=False)
    physical_metric: np.ndarray = field(repr=False, compare=False)
    physical_area_density: float
    native_face_area: float
    jacobian_rank: int
    fan_sector_index: int
    exceptional: bool
    one_sided_convention: str
    sample_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError("DiskSphericalMetricSample must be factory-issued")
        for name in (
            "native_barycentric",
            "physical_point",
            "spherical_point",
            "physical_tangent_basis",
            "spherical_tangent_basis",
            "physical_to_sphere_jacobian",
            "sphere_to_physical_jacobian",
            "physical_metric",
        ):
            object.__setattr__(self, name, _bytes_backed(getattr(self, name)))
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Replay the local differential binding after storage or handoff."""

        expected_shapes = {
            "native_barycentric": (3,),
            "physical_point": (3,),
            "spherical_point": (3,),
            "physical_tangent_basis": (3, 2),
            "spherical_tangent_basis": (3, 2),
            "physical_to_sphere_jacobian": (2, 2),
            "sphere_to_physical_jacobian": (2, 2),
            "physical_metric": (2, 2),
        }
        if any(
            getattr(self, name).shape != shape
            or not np.isfinite(getattr(self, name)).all()
            for name, shape in expected_shapes.items()
        ):
            raise ValueError("spherical metric sample arrays are malformed")
        if (
            type(self.carrier_binding_digest) is not str
            or len(self.carrier_binding_digest) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.carrier_binding_digest
            )
        ):
            raise ValueError("carrier binding must be a lowercase SHA-256 digest")
        if (
            not math.isfinite(self.physical_area_density)
            or self.physical_area_density <= 0
            or not math.isfinite(self.native_face_area)
            or self.native_face_area <= 0
        ):
            raise ValueError(
                "physical spherical area density must be positive and finite"
            )
        if self.jacobian_rank != 2:
            raise ValueError("regular spherical metric sample must have rank two")
        if self.one_sided_convention != "counterclockwise_fan_sector_trace":
            raise ValueError("unknown fan seam convention")
        determinant = float(np.linalg.det(self.physical_to_sphere_jacobian))
        if not math.isfinite(determinant) or determinant <= 0.0:
            raise ValueError("spherical differential must preserve orientation")
        tolerance = 2.0e-11
        if not np.allclose(
            self.sphere_to_physical_jacobian @ self.physical_to_sphere_jacobian,
            np.eye(2),
            rtol=0.0,
            atol=tolerance,
        ) or not math.isclose(
            self.physical_area_density,
            1.0 / determinant,
            rel_tol=tolerance,
            abs_tol=tolerance,
        ):
            raise ValueError("spherical differential inverse or area scale is stale")
        expected_digest = _metric_sample_digest(
            carrier_binding_digest=self.carrier_binding_digest,
            native_face_index=self.native_face_index,
            native_barycentric=self.native_barycentric,
            physical_point=self.physical_point,
            spherical_point=self.spherical_point,
            physical_tangent_basis=self.physical_tangent_basis,
            spherical_tangent_basis=self.spherical_tangent_basis,
            physical_to_sphere_jacobian=self.physical_to_sphere_jacobian,
            sphere_to_physical_jacobian=self.sphere_to_physical_jacobian,
            physical_metric=self.physical_metric,
            physical_area_density=self.physical_area_density,
            native_face_area=self.native_face_area,
            jacobian_rank=self.jacobian_rank,
            fan_sector_index=self.fan_sector_index,
            exceptional=self.exceptional,
            one_sided_convention=self.one_sided_convention,
        )
        if self.sample_sha256 != expected_digest:
            raise ValueError("disk metric sample binding digest is stale")
        for name in expected_shapes:
            _require_bytes_backed(getattr(self, name), name=name)

    @property
    def round_area_scale(self) -> float:
        """Return ``dA_round / dA_physical`` at this material point."""

        return 1.0 / self.physical_area_density

    @property
    def has_anatomical_address(self) -> bool:
        """A certified carrier coordinate is not an anatomical correspondence."""

        return False


def _issue_disk_spherical_metric_sample(
    *,
    carrier_binding_digest: str,
    native_face_index: int,
    native_barycentric: np.ndarray,
    physical_point: np.ndarray,
    spherical_point: np.ndarray,
    physical_tangent_basis: np.ndarray,
    spherical_tangent_basis: np.ndarray,
    physical_to_sphere_jacobian: np.ndarray,
    sphere_to_physical_jacobian: np.ndarray,
    physical_metric: np.ndarray,
    physical_area_density: float,
    native_face_area: float,
    jacobian_rank: int,
    fan_sector_index: int,
    exceptional: bool,
    one_sided_convention: str,
) -> DiskSphericalMetricSample:
    sample_sha256 = _metric_sample_digest(
        carrier_binding_digest=carrier_binding_digest,
        native_face_index=native_face_index,
        native_barycentric=native_barycentric,
        physical_point=physical_point,
        spherical_point=spherical_point,
        physical_tangent_basis=physical_tangent_basis,
        spherical_tangent_basis=spherical_tangent_basis,
        physical_to_sphere_jacobian=physical_to_sphere_jacobian,
        sphere_to_physical_jacobian=sphere_to_physical_jacobian,
        physical_metric=physical_metric,
        physical_area_density=physical_area_density,
        native_face_area=native_face_area,
        jacobian_rank=jacobian_rank,
        fan_sector_index=fan_sector_index,
        exceptional=exceptional,
        one_sided_convention=one_sided_convention,
    )
    return DiskSphericalMetricSample(
        carrier_binding_digest=carrier_binding_digest,
        native_face_index=native_face_index,
        native_barycentric=native_barycentric,
        physical_point=physical_point,
        spherical_point=spherical_point,
        physical_tangent_basis=physical_tangent_basis,
        spherical_tangent_basis=spherical_tangent_basis,
        physical_to_sphere_jacobian=physical_to_sphere_jacobian,
        sphere_to_physical_jacobian=sphere_to_physical_jacobian,
        physical_metric=physical_metric,
        physical_area_density=physical_area_density,
        native_face_area=native_face_area,
        jacobian_rank=jacobian_rank,
        fan_sector_index=fan_sector_index,
        exceptional=exceptional,
        one_sided_convention=one_sided_convention,
        sample_sha256=sample_sha256,
        _factory_token=_FACTORY_TOKEN,
    )


@dataclass(frozen=True, slots=True)
class DoubledDiskDomain:
    """Closed reflected sphere used only as a computational learning domain."""

    transport: DiskTransportRecord
    vertices: np.ndarray = field(repr=False, compare=False)
    faces: np.ndarray = field(repr=False, compare=False)
    native_edges: np.ndarray = field(repr=False, compare=False)
    north_to_south: np.ndarray = field(repr=False, compare=False)
    vertex_involution: np.ndarray = field(repr=False, compare=False)
    face_involution: np.ndarray = field(repr=False, compare=False)
    physical_vertex_mask: np.ndarray = field(repr=False, compare=False)
    physical_face_mask: np.ndarray = field(repr=False, compare=False)
    native_vertex_count: int
    native_edge_count: int
    native_face_count: int
    north_vertex_count: int
    north_face_count: int
    euler_characteristic: int
    second_sheet_role: str
    vertices_sha256: str
    faces_sha256: str
    domain_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError("DoubledDiskDomain must be created by its factory")
        typed_arrays = {
            "vertices": (self.vertices, np.dtype("<f8")),
            "faces": (self.faces, np.dtype("<i8")),
            "native_edges": (self.native_edges, np.dtype("<i8")),
            "north_to_south": (self.north_to_south, np.dtype("<i8")),
            "vertex_involution": (self.vertex_involution, np.dtype("<i8")),
            "face_involution": (self.face_involution, np.dtype("<i8")),
            "physical_vertex_mask": (self.physical_vertex_mask, np.dtype(bool)),
            "physical_face_mask": (self.physical_face_mask, np.dtype(bool)),
        }
        for name, (values, dtype) in typed_arrays.items():
            copied = np.array(values, dtype=dtype, order="C", copy=True)
            copied.setflags(write=False)
            object.__setattr__(self, name, copied)
        self.validate_integrity()

    @property
    def north_edge_vertex_indices(self) -> np.ndarray:
        """Return read-only doubled-domain IDs for physical-sheet edge-midpoint vertices."""
        result = np.arange(
            self.native_vertex_count,
            self.native_vertex_count + self.native_edge_count,
            dtype=np.int64,
        )
        result.setflags(write=False)
        return result

    @property
    def north_face_vertex_indices(self) -> np.ndarray:
        """Return read-only doubled-domain IDs for physical-sheet face-centre vertices."""
        result = np.arange(
            self.native_vertex_count + self.native_edge_count,
            self.north_vertex_count,
            dtype=np.int64,
        )
        result.setflags(write=False)
        return result

    def validate_integrity(self) -> None:
        """Check transport binding, subdivision counts, reflection maps and physical masks.

        The reflected closed complex must have Euler characteristic two; its
        southern sheet remains explicitly virtual. Recomputed geometry and domain
        digests must agree. Any inconsistency raises ValueError; no reconstruction
        or repair is attempted.
        """
        self.transport.validate_integrity()
        expected_domain = _domain_digest(
            transport_sha256=self.transport.record_sha256,
            vertices=self.vertices,
            faces=self.faces,
            native_edges=self.native_edges,
            north_to_south=self.north_to_south,
            vertex_involution=self.vertex_involution,
            face_involution=self.face_involution,
            physical_vertex_mask=self.physical_vertex_mask,
            physical_face_mask=self.physical_face_mask,
            native_vertex_count=self.native_vertex_count,
            native_edge_count=self.native_edge_count,
            native_face_count=self.native_face_count,
            north_vertex_count=self.north_vertex_count,
            north_face_count=self.north_face_count,
            euler_characteristic=self.euler_characteristic,
            second_sheet_role=self.second_sheet_role,
            vertices_sha256=self.vertices_sha256,
            faces_sha256=self.faces_sha256,
        )
        if self.domain_sha256 != expected_domain:
            raise ValueError("doubled domain digest is stale")
        if self.vertices_sha256 != _array_digest(
            self.vertices,
            tag=b"disk-double/vertices/f64le/v2\0",
        ):
            raise ValueError("doubled vertex digest is stale")
        if self.faces_sha256 != _array_digest(
            self.faces,
            tag=b"disk-double/faces/i64le/v2\0",
        ):
            raise ValueError("doubled face digest is stale")
        if (
            self.native_vertex_count != self.transport.carrier.vertex_count
            or self.native_edge_count != self.transport.carrier.topology.edge_count
            or self.native_face_count != self.transport.carrier.face_count
            or self.north_vertex_count
            != self.native_vertex_count
            + self.native_edge_count
            + self.native_face_count
            or self.north_face_count != 6 * self.native_face_count
        ):
            raise ValueError("doubled subdivision counts are inconsistent")
        expected_shapes = {
            "vertices": (len(self.vertex_involution), 3),
            "faces": (len(self.face_involution), 3),
            "native_edges": (self.native_edge_count, 2),
            "north_to_south": (self.north_vertex_count,),
            "physical_vertex_mask": (len(self.vertex_involution),),
            "physical_face_mask": (len(self.face_involution),),
        }
        for name, shape in expected_shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has inconsistent shape")
        if self.euler_characteristic != 2:
            raise ValueError(
                "reflected disk domain must have sphere Euler characteristic"
            )
        if self.second_sheet_role != "virtual_computational_extension":
            raise ValueError("southern sheet must remain explicitly virtual")
        if not np.array_equal(
            self.vertex_involution[self.vertex_involution],
            np.arange(len(self.vertices)),
        ):
            raise ValueError("vertex reflection is not an involution")
        if not np.array_equal(
            self.face_involution[self.face_involution],
            np.arange(len(self.faces)),
        ):
            raise ValueError("face reflection is not an involution")
        if not np.all(self.physical_vertex_mask[: self.north_vertex_count]):
            raise ValueError("northern subdivision vertices must be physical")
        if np.any(self.physical_vertex_mask[self.north_vertex_count :]):
            raise ValueError("southern vertices must remain virtual")
        if not np.all(self.physical_face_mask[: self.north_face_count]):
            raise ValueError("northern subdivision faces must be physical")
        if np.any(self.physical_face_mask[self.north_face_count :]):
            raise ValueError("southern faces must remain virtual")


@dataclass(frozen=True, slots=True)
class DiskTransportRecord:
    """Bound physical metric and reconstruction data for one carrier."""

    carrier: CertifiedDiskHemisphereCarrier
    planar_pullback_metric: np.ndarray = field(repr=False, compare=False)
    planar_to_physical_jacobian: np.ndarray = field(repr=False, compare=False)
    physical_tangent_basis: np.ndarray = field(repr=False, compare=False)
    planar_face_areas: np.ndarray = field(repr=False, compare=False)
    physical_face_areas: np.ndarray = field(repr=False, compare=False)
    planar_inverse_edges: np.ndarray = field(repr=False, compare=False)
    physical_area_total: float
    metric_sha256: str
    inverse_sha256: str
    record_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError(
                "DiskTransportRecord must be created by build_disk_transport"
            )
        if type(self.carrier) is not CertifiedDiskHemisphereCarrier:
            raise TypeError("carrier must have exact certified carrier type")
        self.carrier.validate_integrity()
        shapes = {
            "planar_pullback_metric": (self.carrier.face_count, 2, 2),
            "planar_to_physical_jacobian": (self.carrier.face_count, 3, 2),
            "physical_tangent_basis": (self.carrier.face_count, 3, 2),
            "planar_face_areas": (self.carrier.face_count,),
            "physical_face_areas": (self.carrier.face_count,),
            "planar_inverse_edges": (self.carrier.face_count, 2, 2),
        }
        for name, shape in shapes.items():
            values = _readonly(getattr(self, name))
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} has invalid shape or values")
            object.__setattr__(self, name, values)
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Check carrier/metric bindings, positive definiteness and total physical area.

        Return None on success. A stale digest, nonpositive pullback metric or
        inconsistent/nonfinite area raises ValueError. The check preserves the
        stored reconstruction; it does not refit geometry.
        """
        self.carrier.validate_integrity()
        expected_metric = _array_digest(
            self.planar_pullback_metric,
            tag=b"disk-transport/planar-metric/f64le/v1\0",
        )
        expected_inverse = _array_digest(
            self.planar_inverse_edges,
            tag=b"disk-transport/planar-inverse/f64le/v1\0",
        )
        expected_record = _record_digest(
            carrier_sha256=self.carrier.carrier_sha256,
            planar_pullback_metric=self.planar_pullback_metric,
            planar_to_physical_jacobian=self.planar_to_physical_jacobian,
            physical_tangent_basis=self.physical_tangent_basis,
            planar_face_areas=self.planar_face_areas,
            physical_face_areas=self.physical_face_areas,
            planar_inverse_edges=self.planar_inverse_edges,
            physical_area_total=self.physical_area_total,
            metric_sha256=self.metric_sha256,
            inverse_sha256=self.inverse_sha256,
        )
        if (
            self.metric_sha256 != expected_metric
            or self.inverse_sha256 != expected_inverse
            or self.record_sha256 != expected_record
        ):
            raise ValueError("disk transport digest is stale")
        if np.any(np.linalg.eigvalsh(self.planar_pullback_metric) <= 0.0):
            raise ValueError("planar pullback metric must be positive definite")
        if not math.isfinite(self.physical_area_total) or self.physical_area_total <= 0:
            raise ValueError("physical area total must be positive and finite")
        if self.physical_area_total != float(np.sum(self.physical_face_areas)):
            raise ValueError("physical area total does not match face areas")

    def _validated_face_index(self, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("native face index must be an integer")
        index = int(value)
        if index < 0 or index >= self.carrier.face_count:
            raise IndexError("native face index is outside the carrier")
        return index

    def sector_resolved_planar_face(
        self,
        native_face_index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the positive fan-sector partition of one native planar face.

        This is the supported replay boundary for streamed integrations that
        need to respect the exact projective fan seams without depending on
        the fan's private search state.
        """

        face_index = self._validated_face_index(native_face_index)
        triangles, sectors, _ = self.sector_resolved_planar_faces(
            np.asarray([face_index], dtype=np.int64)
        )
        return triangles, sectors

    def sector_resolved_planar_faces(
        self,
        native_face_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return positive fan-sector partitions for native planar faces.

        Integrity validation and exact fan replay occur once for the complete
        request.  The third array carries original native face indices for
        streamed consumers that must preserve native face identity.
        """

        raw_indices = np.asarray(native_face_indices)
        if raw_indices.ndim != 1:
            raise ValueError("native face indices must be one-dimensional")
        if raw_indices.dtype.kind not in "iu" or raw_indices.dtype.kind == "b":
            raise TypeError("native face indices must be integers")
        if len(raw_indices) == 0:
            raise ValueError("native face indices must be nonempty")
        indices = np.asarray(raw_indices, dtype=np.int64)
        if len(np.unique(indices)) != len(indices):
            raise ValueError("native face indices must be unique")
        if np.any(indices < 0) or np.any(indices >= self.carrier.face_count):
            raise IndexError("native face index is outside the carrier")

        self.validate_integrity()
        fan = self.carrier.reconstruct_fan()
        triangles: list[np.ndarray] = []
        sectors: list[np.ndarray] = []
        owners: list[np.ndarray] = []
        for face_index in indices:
            face = self.carrier.source_faces[face_index]
            face_triangles, face_sectors = _sector_resolved_face_triangles(
                fan,
                self.carrier.uv[face],
            )
            triangles.append(face_triangles)
            sectors.append(face_sectors)
            owners.append(np.full(len(face_triangles), face_index, dtype=np.int64))
        return (
            _readonly(np.concatenate(triangles, axis=0)),
            _readonly(np.concatenate(sectors), dtype=np.int64),
            _readonly(np.concatenate(owners), dtype=np.int64),
        )

    def evaluate_native(
        self,
        native_face_index: int,
        barycentric: np.ndarray,
    ) -> DiskMappedPoint:
        """Map one native face and barycentric triple to physical, planar and sphere points.

        The face index is zero-based in the original triangle table. The finite
        (3,) weights must satisfy the barycentric validator. Return native
        identity, selected fan sector, stratum and exceptional-set status.
        Invalid binding, face or weights raise ValueError. Fan-boundary handling
        follows the carrier's deterministic sector convention.
        """
        self.validate_integrity()
        face_index = self._validated_face_index(native_face_index)
        weights = _validated_barycentric(barycentric)
        face = self.carrier.source_faces[face_index]
        planar = weights @ self.carrier.uv[face]
        physical = weights @ self.carrier.source_vertices[face]
        fan = self.carrier.reconstruct_fan()
        sector = int(fan.planar_sector_indices(planar))
        spherical = fan.forward(planar, sector_indices=sector)
        exceptional = _fan_exceptional(fan, planar)
        return DiskMappedPoint(
            native_face_index=face_index,
            native_barycentric=weights,
            physical_point=physical,
            planar_point=planar,
            spherical_point=spherical,
            fan_sector_index=sector,
            exceptional=exceptional,
            stratum=_stratum(weights),
        )

    def _locate_planar(self, point: np.ndarray) -> tuple[int, np.ndarray]:
        planar = np.asarray(point, dtype=np.float64)
        if planar.shape != (2,) or not np.isfinite(planar).all():
            raise ValueError("planar query must be a finite two-vector")
        triangles = self.carrier.uv[self.carrier.source_faces]
        delta = planar[None, :] - triangles[:, 0]
        edge_weights = np.einsum("fij,fj->fi", self.planar_inverse_edges, delta)
        weights = np.column_stack((1.0 - np.sum(edge_weights, axis=1), edge_weights))
        inside = np.flatnonzero(
            np.all(weights >= -_BARYCENTRIC_TOLERANCE, axis=1)
            & np.all(weights <= 1.0 + _BARYCENTRIC_TOLERANCE, axis=1)
        )
        if len(inside) == 0:
            raise ValueError("planar query lies outside the certified disk")
        face_index = int(inside[0])
        selected = weights[face_index]
        selected[np.abs(selected) <= _BARYCENTRIC_TOLERANCE] = 0.0
        selected /= np.sum(selected)
        return face_index, selected

    def locate_hemisphere(self, spherical_point: np.ndarray) -> DiskMappedPoint:
        """Locate a finite (3,) hemisphere query on the native physical surface.

        Invert the carrier, locate a planar face and recover barycentric/physical
        coordinates. The returned sphere point is normalized; validation of the
        query and allowable hemisphere follows the fan inverse. Invalid queries
        or unresolved planar location raise ValueError. The chosen face/sector
        records the convention at shared strata.
        """
        self.validate_integrity()
        fan = self.carrier.reconstruct_fan()
        spherical = np.asarray(spherical_point, dtype=np.float64)
        if spherical.shape != (3,) or not np.isfinite(spherical).all():
            raise ValueError("spherical query must be a finite three-vector")
        planar = np.asarray(fan.inverse(spherical), dtype=np.float64)
        normalized_spherical = spherical / np.linalg.norm(spherical)
        face_index, barycentric = self._locate_planar(planar)
        face = self.carrier.source_faces[face_index]
        physical = barycentric @ self.carrier.source_vertices[face]
        sector = int(fan.planar_sector_indices(planar))
        exceptional = _fan_exceptional(fan, planar)
        return DiskMappedPoint(
            native_face_index=face_index,
            native_barycentric=barycentric,
            physical_point=physical,
            planar_point=planar,
            spherical_point=normalized_spherical,
            fan_sector_index=sector,
            exceptional=exceptional,
            stratum=_stratum(barycentric),
        )

    def evaluate_spherical_metric(
        self,
        native_face_index: int,
        barycentric: np.ndarray,
        *,
        allow_exceptional_trace: bool = False,
    ) -> DiskSphericalMetricSample:
        """Evaluate the physical metric in a local orthonormal sphere tangent basis.

        Use a zero-based native face and a (3,) barycentric triple. The result
        contains both (2, 2) differential maps, g = J_inverse.T @ J_inverse,
        and physical area per unit-sphere area. By default, fan exceptional
        points raise ValueError. Explicit trace permission uses the recorded
        counterclockwise one-sided sector; it does not make the differential
        smooth there. Lost rank raises ArithmeticError; a non-boolean trace
        option raises TypeError. No source arrays are changed.
        """
        if type(allow_exceptional_trace) is not bool:
            raise TypeError("allow_exceptional_trace must be boolean")
        mapped = self.evaluate_native(native_face_index, barycentric)
        if mapped.exceptional and not allow_exceptional_trace:
            raise ValueError(
                "spherical metric is undefined on the declared fan exceptional set"
            )
        face_index = mapped.native_face_index
        fan = self.carrier.reconstruct_fan()
        sphere_jacobian = np.asarray(
            fan.jacobian(
                mapped.planar_point,
                sector_indices=mapped.fan_sector_index,
            ),
            dtype=np.float64,
        )
        sphere_basis = _canonical_sphere_basis(mapped.spherical_point)
        planar_to_sphere = sphere_basis.T @ sphere_jacobian
        physical_components = (
            self.physical_tangent_basis[face_index].T
            @ self.planar_to_physical_jacobian[face_index]
        )
        if (
            np.linalg.matrix_rank(planar_to_sphere) != 2
            or np.linalg.matrix_rank(physical_components) != 2
        ):
            raise ArithmeticError("carrier differential lost rank at metric query")
        physical_to_sphere = planar_to_sphere @ np.linalg.inv(physical_components)
        sphere_to_physical = np.linalg.inv(physical_to_sphere)
        metric = sphere_to_physical.T @ sphere_to_physical
        area_density = abs(float(np.linalg.det(sphere_to_physical)))
        return _issue_disk_spherical_metric_sample(
            carrier_binding_digest=self.carrier.carrier_sha256,
            native_face_index=face_index,
            native_barycentric=mapped.native_barycentric,
            physical_point=mapped.physical_point,
            spherical_point=mapped.spherical_point,
            physical_tangent_basis=self.physical_tangent_basis[face_index],
            spherical_tangent_basis=sphere_basis,
            physical_to_sphere_jacobian=physical_to_sphere,
            sphere_to_physical_jacobian=sphere_to_physical,
            physical_metric=metric,
            physical_area_density=area_density,
            native_face_area=float(self.physical_face_areas[face_index]),
            jacobian_rank=2,
            fan_sector_index=mapped.fan_sector_index,
            exceptional=mapped.exceptional,
            one_sided_convention="counterclockwise_fan_sector_trace",
        )


def build_disk_transport(
    carrier: CertifiedDiskHemisphereCarrier,
) -> DiskTransportRecord:
    """Build exact facewise planar metric data for a certified carrier."""

    if type(carrier) is not CertifiedDiskHemisphereCarrier:
        raise TypeError("carrier must have exact certified carrier type")
    carrier.validate_integrity()
    faces = carrier.source_faces
    planar_triangles = carrier.uv[faces]
    physical_triangles = carrier.source_vertices[faces]
    planar_edges = np.stack(
        (
            planar_triangles[:, 1] - planar_triangles[:, 0],
            planar_triangles[:, 2] - planar_triangles[:, 0],
        ),
        axis=2,
    )
    physical_edges = np.stack(
        (
            physical_triangles[:, 1] - physical_triangles[:, 0],
            physical_triangles[:, 2] - physical_triangles[:, 0],
        ),
        axis=2,
    )
    determinants = np.linalg.det(planar_edges)
    if np.any(determinants <= 0.0) or not np.isfinite(determinants).all():
        raise ValueError("certified disk contains a nonpositive planar face")
    inverse_edges = np.linalg.inv(planar_edges)
    planar_to_physical = physical_edges @ inverse_edges
    metric = np.einsum("fji,fjk->fik", planar_to_physical, planar_to_physical)
    planar_areas = 0.5 * determinants
    cross = np.cross(physical_edges[:, :, 0], physical_edges[:, :, 1])
    physical_areas = 0.5 * np.linalg.norm(cross, axis=1)
    first_basis = physical_edges[:, :, 0]
    first_basis = first_basis / np.linalg.norm(first_basis, axis=1)[:, None]
    second_direction = (
        physical_edges[:, :, 1]
        - np.einsum("fi,fi->f", physical_edges[:, :, 1], first_basis)[:, None]
        * first_basis
    )
    second_basis = second_direction / np.linalg.norm(second_direction, axis=1)[:, None]
    tangent_basis = np.stack((first_basis, second_basis), axis=2)
    metric_digest = _array_digest(
        metric,
        tag=b"disk-transport/planar-metric/f64le/v1\0",
    )
    inverse_digest = _array_digest(
        inverse_edges,
        tag=b"disk-transport/planar-inverse/f64le/v1\0",
    )
    return DiskTransportRecord(
        carrier=carrier,
        planar_pullback_metric=metric,
        planar_to_physical_jacobian=planar_to_physical,
        physical_tangent_basis=tangent_basis,
        planar_face_areas=planar_areas,
        physical_face_areas=physical_areas,
        planar_inverse_edges=inverse_edges,
        physical_area_total=float(np.sum(physical_areas)),
        metric_sha256=metric_digest,
        inverse_sha256=inverse_digest,
        record_sha256=_record_digest(
            carrier_sha256=carrier.carrier_sha256,
            planar_pullback_metric=metric,
            planar_to_physical_jacobian=planar_to_physical,
            physical_tangent_basis=tangent_basis,
            planar_face_areas=planar_areas,
            physical_face_areas=physical_areas,
            planar_inverse_edges=inverse_edges,
            physical_area_total=float(np.sum(physical_areas)),
            metric_sha256=metric_digest,
            inverse_sha256=inverse_digest,
        ),
        _factory_token=_FACTORY_TOKEN,
    )


def build_doubled_disk_domain(
    transport: DiskTransportRecord,
) -> DoubledDiskDomain:
    """Barycentrically subdivide and reflect a disk into a simplicial sphere."""

    if type(transport) is not DiskTransportRecord:
        raise TypeError("transport must have exact DiskTransportRecord type")
    transport.validate_integrity()
    carrier = transport.carrier
    native_count = carrier.vertex_count
    native_faces = np.asarray(carrier.source_faces, dtype=np.int64)
    native_edges, native_edge_incidences = _unique_undirected_edges(
        native_faces,
        vertex_count=native_count,
    )
    edge_count = len(native_edges)
    face_count = carrier.face_count
    if edge_count != carrier.topology.edge_count:
        raise ArithmeticError("native edge table disagrees with topology certificate")

    fan = carrier.reconstruct_fan()
    edge_planar_midpoints = np.mean(carrier.uv[native_edges], axis=1)
    face_planar_barycenters = np.mean(carrier.uv[native_faces], axis=1)
    edge_spherical_midpoints = np.asarray(
        fan.forward(edge_planar_midpoints), dtype=np.float64
    )
    face_spherical_barycenters = np.asarray(
        fan.forward(face_planar_barycenters), dtype=np.float64
    )
    edge_spherical_midpoints /= np.linalg.norm(edge_spherical_midpoints, axis=1)[
        :, None
    ]
    face_spherical_barycenters /= np.linalg.norm(face_spherical_barycenters, axis=1)[
        :, None
    ]
    north_vertices = np.vstack(
        (
            carrier.hemisphere_vertices,
            edge_spherical_midpoints,
            face_spherical_barycenters,
        )
    )
    north_vertex_count = len(north_vertices)

    boundary_vertex_mask = np.zeros(native_count, dtype=bool)
    boundary_vertex_mask[np.asarray(carrier.boundary_loop, dtype=np.int64)] = True
    seam_mask = np.zeros(north_vertex_count, dtype=bool)
    seam_mask[:native_count] = boundary_vertex_mask
    seam_mask[native_count : native_count + edge_count] = native_edge_incidences == 1
    north_interior = np.flatnonzero(~seam_mask)
    if np.any(north_vertices[north_interior, 2] <= 0.0):
        raise ArithmeticError(
            "subdivision vertices away from the true boundary must lie in the open north"
        )

    north_to_south = np.arange(north_vertex_count, dtype=np.int64)
    north_to_south[north_interior] = north_vertex_count + np.arange(
        len(north_interior), dtype=np.int64
    )
    southern_vertices = north_vertices[north_interior] @ _REFLECTION.T
    if len(southern_vertices) and np.any(southern_vertices[:, 2] >= 0.0):
        raise ArithmeticError("reflected interior vertices must lie in the open south")
    vertices = np.vstack((north_vertices, southern_vertices))

    edge_lookup = {
        (int(edge[0]), int(edge[1])): native_count + index
        for index, edge in enumerate(native_edges)
    }
    northern_rows: list[tuple[int, int, int]] = []
    for face_index, (a_raw, b_raw, c_raw) in enumerate(native_faces):
        a, b, c = int(a_raw), int(b_raw), int(c_raw)
        m_ab = edge_lookup[tuple(sorted((a, b)))]
        m_bc = edge_lookup[tuple(sorted((b, c)))]
        m_ca = edge_lookup[tuple(sorted((c, a)))]
        q = native_count + edge_count + face_index
        northern_rows.extend(
            (
                (a, m_ab, q),
                (m_ab, b, q),
                (b, m_bc, q),
                (m_bc, c, q),
                (c, m_ca, q),
                (m_ca, a, q),
            )
        )
    northern_faces = np.asarray(northern_rows, dtype=np.int64)
    north_face_count = len(northern_faces)
    southern_faces = north_to_south[northern_faces][:, [0, 2, 1]]
    faces = np.vstack((northern_faces, southern_faces))

    vertex_involution = np.arange(len(vertices), dtype=np.int64)
    vertex_involution[north_interior] = north_to_south[north_interior]
    vertex_involution[north_to_south[north_interior]] = north_interior
    face_involution = np.concatenate(
        (
            np.arange(north_face_count, 2 * north_face_count, dtype=np.int64),
            np.arange(north_face_count, dtype=np.int64),
        )
    )
    if not np.array_equal(
        vertex_involution[vertex_involution], np.arange(len(vertices))
    ):
        raise ArithmeticError("vertex reflection failed to form an involution")
    if not np.array_equal(face_involution[face_involution], np.arange(len(faces))):
        raise ArithmeticError("face reflection failed to form an involution")

    unique_edges, incidences = _unique_undirected_edges(
        faces,
        vertex_count=len(vertices),
    )
    if len(incidences) == 0 or np.any(incidences != 2):
        raise ArithmeticError("reflected domain is not a closed two-manifold")
    euler_characteristic = len(vertices) - len(unique_edges) + len(faces)
    if euler_characteristic != 2:
        raise ArithmeticError("reflected domain does not have sphere topology")

    physical_vertex_mask = np.zeros(len(vertices), dtype=bool)
    physical_vertex_mask[:north_vertex_count] = True
    physical_face_mask = np.zeros(len(faces), dtype=bool)
    physical_face_mask[:north_face_count] = True
    vertices_digest = _array_digest(
        vertices,
        tag=b"disk-double/vertices/f64le/v2\0",
    )
    faces_digest = _array_digest(
        faces.astype(np.dtype("<i8"), copy=False),
        tag=b"disk-double/faces/i64le/v2\0",
    )
    domain_digest = _domain_digest(
        transport_sha256=transport.record_sha256,
        vertices=vertices,
        faces=faces,
        native_edges=native_edges,
        north_to_south=north_to_south,
        vertex_involution=vertex_involution,
        face_involution=face_involution,
        physical_vertex_mask=physical_vertex_mask,
        physical_face_mask=physical_face_mask,
        native_vertex_count=native_count,
        native_edge_count=edge_count,
        native_face_count=face_count,
        north_vertex_count=north_vertex_count,
        north_face_count=north_face_count,
        euler_characteristic=euler_characteristic,
        second_sheet_role="virtual_computational_extension",
        vertices_sha256=vertices_digest,
        faces_sha256=faces_digest,
    )
    return DoubledDiskDomain(
        transport=transport,
        vertices=vertices,
        faces=faces,
        native_edges=native_edges,
        north_to_south=north_to_south,
        vertex_involution=vertex_involution,
        face_involution=face_involution,
        physical_vertex_mask=physical_vertex_mask,
        physical_face_mask=physical_face_mask,
        native_vertex_count=native_count,
        native_edge_count=edge_count,
        native_face_count=face_count,
        north_vertex_count=north_vertex_count,
        north_face_count=north_face_count,
        euler_characteristic=euler_characteristic,
        second_sheet_role="virtual_computational_extension",
        vertices_sha256=vertices_digest,
        faces_sha256=faces_digest,
        domain_sha256=domain_digest,
        _factory_token=_FACTORY_TOKEN,
    )


__all__ = [
    "DiskMappedPoint",
    "DiskSphericalMetricSample",
    "DiskTransportRecord",
    "DoubledDiskDomain",
    "build_disk_transport",
    "build_doubled_disk_domain",
]
