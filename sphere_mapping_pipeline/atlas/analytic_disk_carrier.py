"""Analytic lift of a certified polygonal disk image."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
import hashlib
import json
import math

import numpy as np

from ._validation import (
    _require_bytes_backed,
    _validate_digest,
    _validated_barycentric,
    _validated_index,
)
from .disk_candidates import disk_uv_digest
from .disk_certificate import DiskMapCertificate, _validated_uv
from .disk_topology import (
    DiskTopologyCertificate,
    capture_disk_topology_source,
    require_disk_topology_source_binding,
    require_matching_disk_topology,
)
from .hemisphere import (
    disk_to_hemisphere,
    disk_to_hemisphere_jacobian,
    hemisphere_conformal_scale,
)


_FACTORY_TOKEN = object()
_PLANAR_IMAGE_KIND = "independently_certified_pl_disk_image_P_h"
_SPHERICAL_DOMAIN_KIND = "masked_spherical_subdomain_H(P_h)"
_MAX_DISK_TRIANGLE_CONDITION = 1_000.0
_MAX_METRIC_REPLAY_RELATIVE_ERROR = 1.0e-11


def _bytes_backed(values: np.ndarray, *, dtype: np.dtype) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    shape = array.shape
    canonical = np.ascontiguousarray(array, dtype=dtype.newbyteorder("<"))
    return np.frombuffer(canonical.tobytes(order="C"), dtype=canonical.dtype).reshape(
        shape
    )


def _carrier_digest(
    *,
    topology_sha256: str,
    source_vertices_sha256: str,
    source_faces_sha256: str,
    uv_sha256: str,
    certificate_sha256: str,
) -> str:
    payload = {
        "certificate_sha256": certificate_sha256,
        "closed_unit_disk_image": True,
        "equatorial_boundary_coverage": False,
        "full_hemisphere_coverage": False,
        "inverse_map_available": False,
        "planar_image_kind": _PLANAR_IMAGE_KIND,
        "source_faces_sha256": source_faces_sha256,
        "source_vertices_sha256": source_vertices_sha256,
        "spherical_domain_kind": _SPHERICAL_DOMAIN_KIND,
        "topology_sha256": topology_sha256,
        "uv_sha256": uv_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(b"analytic-disk-subdomain-carrier/v1\0" + encoded).hexdigest()


def disk_pullback_metric(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
) -> np.ndarray:
    """Return the exact P1 physical metric in global disk coordinates."""

    source_vertices, source_faces = capture_disk_topology_source(vertices, faces)
    planar_uv = _validated_uv(uv, len(source_vertices))
    disk_triangles = planar_uv[source_faces]
    physical_triangles = source_vertices[source_faces]
    disk_edges = np.stack(
        (
            disk_triangles[:, 1] - disk_triangles[:, 0],
            disk_triangles[:, 2] - disk_triangles[:, 0],
        ),
        axis=2,
    )
    disk_00 = disk_edges[:, 0, 0]
    disk_01 = disk_edges[:, 0, 1]
    disk_10 = disk_edges[:, 1, 0]
    disk_11 = disk_edges[:, 1, 1]
    disk_determinants = disk_00 * disk_11 - disk_01 * disk_10
    if np.any(disk_determinants <= 0.0):
        raise ValueError("disk faces must have positive orientation")
    disk_scales = np.linalg.norm(disk_edges, axis=(1, 2))
    scaled_disk_edges = disk_edges / disk_scales[:, None, None]
    disk_conditions = np.linalg.cond(scaled_disk_edges)
    if not np.isfinite(disk_conditions).all() or np.any(
        disk_conditions > _MAX_DISK_TRIANGLE_CONDITION
    ):
        raise ValueError(
            "disk face condition exceeds the pullback metric accuracy bound"
        )
    physical_edges = np.stack(
        (
            physical_triangles[:, 1] - physical_triangles[:, 0],
            physical_triangles[:, 2] - physical_triangles[:, 0],
        ),
        axis=2,
    )
    physical_edge_0 = physical_edges[:, :, 0]
    physical_edge_1 = physical_edges[:, :, 1]
    disk_to_physical_0 = (
        disk_11[:, None] * physical_edge_0 - disk_10[:, None] * physical_edge_1
    ) / disk_determinants[:, None]
    disk_to_physical_1 = (
        -disk_01[:, None] * physical_edge_0 + disk_00[:, None] * physical_edge_1
    ) / disk_determinants[:, None]
    metric_00 = (
        disk_to_physical_0[:, 0] * disk_to_physical_0[:, 0]
        + disk_to_physical_0[:, 1] * disk_to_physical_0[:, 1]
        + disk_to_physical_0[:, 2] * disk_to_physical_0[:, 2]
    )
    metric_01 = (
        disk_to_physical_0[:, 0] * disk_to_physical_1[:, 0]
        + disk_to_physical_0[:, 1] * disk_to_physical_1[:, 1]
        + disk_to_physical_0[:, 2] * disk_to_physical_1[:, 2]
    )
    metric_11 = (
        disk_to_physical_1[:, 0] * disk_to_physical_1[:, 0]
        + disk_to_physical_1[:, 1] * disk_to_physical_1[:, 1]
        + disk_to_physical_1[:, 2] * disk_to_physical_1[:, 2]
    )
    metric = np.empty((len(source_faces), 2, 2), dtype=np.float64)
    metric[:, 0, 0] = metric_00
    metric[:, 0, 1] = metric_01
    metric[:, 1, 0] = metric_01
    metric[:, 1, 1] = metric_11
    if not np.isfinite(metric).all() or np.any(np.linalg.eigvalsh(metric) <= 0.0):
        raise ArithmeticError("disk pullback metric is not finite positive definite")

    all_disk_edges = np.stack(
        (
            disk_triangles[:, 1] - disk_triangles[:, 0],
            disk_triangles[:, 2] - disk_triangles[:, 0],
            disk_triangles[:, 2] - disk_triangles[:, 1],
        ),
        axis=1,
    )
    all_physical_edges = np.stack(
        (
            physical_triangles[:, 1] - physical_triangles[:, 0],
            physical_triangles[:, 2] - physical_triangles[:, 0],
            physical_triangles[:, 2] - physical_triangles[:, 1],
        ),
        axis=1,
    )
    reconstructed_squared_lengths = np.einsum(
        "fei,fij,fej->fe",
        all_disk_edges,
        metric,
        all_disk_edges,
    )
    physical_squared_lengths = np.einsum(
        "fei,fei->fe",
        all_physical_edges,
        all_physical_edges,
    )
    edge_relative_error = (
        np.abs(reconstructed_squared_lengths - physical_squared_lengths)
        / physical_squared_lengths
    )
    physical_double_areas = np.linalg.norm(
        np.cross(physical_edges[:, :, 0], physical_edges[:, :, 1]),
        axis=1,
    )
    expected_area_density = physical_double_areas / disk_determinants
    metric_area_density = np.sqrt(np.linalg.det(metric))
    area_relative_error = (
        np.abs(metric_area_density - expected_area_density) / expected_area_density
    )
    if (
        not np.isfinite(edge_relative_error).all()
        or not np.isfinite(area_relative_error).all()
        or np.any(edge_relative_error > _MAX_METRIC_REPLAY_RELATIVE_ERROR)
        or np.any(area_relative_error > _MAX_METRIC_REPLAY_RELATIVE_ERROR)
    ):
        raise ArithmeticError("pullback metric failed edge or area replay")
    return _bytes_backed(metric, dtype=np.dtype("<f8"))


def disk_pullback_metric_digest(metric: np.ndarray) -> str:
    """Return the shape- and dtype-tagged digest of a pullback metric."""

    values = np.asarray(metric)
    if (
        values.ndim != 3
        or values.shape[1:] != (2, 2)
        or len(values) == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError("metric must be one finite F-by-2-by-2 array")
    canonical = np.ascontiguousarray(values, dtype=np.dtype("<f8"))
    shape = np.asarray(canonical.shape, dtype=np.dtype("<i8"))
    digest = hashlib.sha256()
    digest.update(b"circle-targeted/disk-pullback-metric/f64le/v1\0")
    digest.update(shape.tobytes(order="C"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class AnalyticDiskSubdomainSample:
    """One native material point and the exact differential through ``H(P_h)``."""

    carrier_sha256: str
    native_face_index: int
    native_barycentric: np.ndarray = field(repr=False, compare=False)
    physical_point: np.ndarray = field(repr=False, compare=False)
    disk_point: np.ndarray = field(repr=False, compare=False)
    spherical_point: np.ndarray = field(repr=False, compare=False)
    physical_tangent_basis: np.ndarray = field(repr=False, compare=False)
    physical_to_disk_jacobian: np.ndarray = field(repr=False, compare=False)
    disk_to_sphere_jacobian: np.ndarray = field(repr=False, compare=False)
    physical_to_sphere_jacobian: np.ndarray = field(repr=False, compare=False)
    disk_orientation: float
    spherical_orientation: float
    jacobian_rank: int
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError("AnalyticDiskSubdomainSample must be factory-issued")
        for name in (
            "native_barycentric",
            "physical_point",
            "disk_point",
            "spherical_point",
            "physical_tangent_basis",
            "physical_to_disk_jacobian",
            "disk_to_sphere_jacobian",
            "physical_to_sphere_jacobian",
        ):
            object.__setattr__(
                self,
                name,
                _bytes_backed(getattr(self, name), dtype=np.dtype("<f8")),
            )
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Recheck the bound point, tangent frames and composed differential."""
        _validate_digest(self.carrier_sha256, name="carrier_sha256")
        if type(self.native_face_index) is not int or self.native_face_index < 0:
            raise ValueError("native_face_index must be a nonnegative integer")
        expected_shapes = {
            "native_barycentric": (3,),
            "physical_point": (3,),
            "disk_point": (2,),
            "spherical_point": (3,),
            "physical_tangent_basis": (3, 2),
            "physical_to_disk_jacobian": (2, 2),
            "disk_to_sphere_jacobian": (3, 2),
            "physical_to_sphere_jacobian": (3, 2),
        }
        for name, shape in expected_shapes.items():
            values = getattr(self, name)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} is malformed")
            _require_bytes_backed(values, name=name)
        expected_sphere = disk_to_hemisphere(self.disk_point[None, :])[0]
        expected_lift = disk_to_hemisphere_jacobian(self.disk_point[None, :])[0]
        if not np.array_equal(self.spherical_point, expected_sphere):
            raise ValueError("spherical point is not the analytic lift of disk_point")
        if not np.array_equal(self.disk_to_sphere_jacobian, expected_lift):
            raise ValueError("stored analytic lift differential is stale")
        expected_composed = expected_lift @ self.physical_to_disk_jacobian
        if not np.array_equal(self.physical_to_sphere_jacobian, expected_composed):
            raise ValueError("stored material differential is stale")
        disk_orientation = float(np.linalg.det(self.physical_to_disk_jacobian))
        sphere_orientation = float(
            np.dot(
                np.cross(
                    self.physical_to_sphere_jacobian[:, 0],
                    self.physical_to_sphere_jacobian[:, 1],
                ),
                self.spherical_point,
            )
        )
        scale = max(1.0, abs(disk_orientation), abs(sphere_orientation))
        tolerance = 256.0 * np.finfo(np.float64).eps * scale
        if (
            self.jacobian_rank != 2
            or disk_orientation <= 0.0
            or sphere_orientation <= 0.0
            or not math.isclose(
                self.disk_orientation,
                disk_orientation,
                rel_tol=0.0,
                abs_tol=tolerance,
            )
            or not math.isclose(
                self.spherical_orientation,
                sphere_orientation,
                rel_tol=0.0,
                abs_tol=tolerance,
            )
        ):
            raise ValueError("analytic material differential lost orientation or rank")

    @property
    def spherical_tangent_basis(self) -> np.ndarray:
        """Return the lift-aligned orthonormal tangent basis at this point."""

        lift_scale = float(hemisphere_conformal_scale(self.disk_point[None, :])[0])
        return _bytes_backed(
            self.disk_to_sphere_jacobian / lift_scale,
            dtype=np.dtype("<f8"),
        )

    @property
    def sphere_to_physical_jacobian(self) -> np.ndarray:
        """Map lift-aligned spherical components to physical tangent components."""

        physical_to_sphere = (
            self.spherical_tangent_basis.T @ self.physical_to_sphere_jacobian
        )
        if np.linalg.matrix_rank(physical_to_sphere) != 2:
            raise ArithmeticError("material differential lost rank")
        return _bytes_backed(
            np.linalg.inv(physical_to_sphere),
            dtype=np.dtype("<f8"),
        )

    @property
    def spherical_pullback_metric(self) -> np.ndarray:
        """Return ``(phi^-1)*g_M`` in the lift-aligned spherical basis."""

        sphere_to_physical = self.sphere_to_physical_jacobian
        return _bytes_backed(
            sphere_to_physical.T @ sphere_to_physical,
            dtype=np.dtype("<f8"),
        )

    @property
    def physical_area_density(self) -> float:
        """Return physical area per unit round-spherical area."""

        return abs(float(np.linalg.det(self.sphere_to_physical_jacobian)))

    @property
    def isotropic_log_scale(self) -> float:
        """Return the area-equivalent conformal log length scale."""

        return 0.5 * math.log(self.physical_area_density)

    @property
    def trace_free_metric(self) -> np.ndarray:
        """Return the trace-free directional residual of the spherical metric."""

        metric = self.spherical_pullback_metric
        isotropic = 0.5 * float(np.trace(metric)) * np.eye(2)
        return _bytes_backed(metric - isotropic, dtype=np.dtype("<f8"))


@dataclass(frozen=True, slots=True)
class AnalyticDiskSubdomainCarrier:
    """Analytic lift of a certified PL image into the masked subdomain ``H(P_h)``.

    The planar image ``P_h`` is contained in the closed unit disk. Its analytic
    lift is a masked spherical subdomain; this record makes no full-hemisphere
    or equatorial-boundary coverage claim.
    """

    topology: DiskTopologyCertificate
    disk_map_certificate: DiskMapCertificate
    source_vertices: np.ndarray = field(repr=False, compare=False)
    source_faces: np.ndarray = field(repr=False, compare=False)
    uv: np.ndarray = field(repr=False, compare=False)
    topology_sha256: str
    source_vertices_sha256: str
    source_faces_sha256: str
    uv_sha256: str
    certificate_sha256: str
    planar_image_kind: str
    spherical_domain_kind: str
    closed_unit_disk_image: bool
    full_hemisphere_coverage: bool
    equatorial_boundary_coverage: bool
    inverse_map_available: bool
    carrier_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError(
                "AnalyticDiskSubdomainCarrier must be created by its factory"
            )
        object.__setattr__(
            self,
            "source_vertices",
            _bytes_backed(self.source_vertices, dtype=np.dtype("<f8")),
        )
        object.__setattr__(
            self,
            "source_faces",
            _bytes_backed(self.source_faces, dtype=np.dtype("<i8")),
        )
        object.__setattr__(
            self,
            "uv",
            _bytes_backed(self.uv, dtype=np.dtype("<f8")),
        )
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Verify the source arrays, disk certificate, domain and carrier digest."""
        if type(self.topology) is not DiskTopologyCertificate:
            raise TypeError("topology must be a DiskTopologyCertificate")
        if type(self.disk_map_certificate) is not DiskMapCertificate:
            raise TypeError("disk_map_certificate must be a DiskMapCertificate")
        require_disk_topology_source_binding(
            self.topology,
            self.source_vertices,
            self.source_faces,
        )
        self.disk_map_certificate.validate_integrity()
        for name in (
            "topology_sha256",
            "source_vertices_sha256",
            "source_faces_sha256",
            "uv_sha256",
            "certificate_sha256",
            "carrier_sha256",
        ):
            _validate_digest(getattr(self, name), name=name)
        if (
            self.topology_sha256 != self.topology.certificate_sha256
            or self.source_vertices_sha256 != self.topology.vertices_sha256
            or self.source_faces_sha256 != self.topology.faces_sha256
            or self.disk_map_certificate.topology_sha256 != self.topology_sha256
            or self.uv_sha256 != disk_uv_digest(self.uv)
            or self.disk_map_certificate.uv_sha256 != self.uv_sha256
            or self.certificate_sha256 != self.disk_map_certificate.certificate_sha256
        ):
            raise ValueError("analytic carrier source or certificate binding is stale")
        if (
            self.source_vertices.shape != (self.topology.vertex_count, 3)
            or self.source_faces.shape != (self.topology.face_count, 3)
            or self.uv.shape != (self.topology.vertex_count, 2)
        ):
            raise ValueError("analytic carrier arrays do not match certified topology")
        disk_to_hemisphere(self.uv)
        if (
            self.planar_image_kind != _PLANAR_IMAGE_KIND
            or self.spherical_domain_kind != _SPHERICAL_DOMAIN_KIND
            or self.closed_unit_disk_image is not True
            or self.full_hemisphere_coverage is not False
            or self.equatorial_boundary_coverage is not False
            or self.inverse_map_available is not False
        ):
            raise ValueError("analytic carrier domain claims are inconsistent")
        expected_digest = _carrier_digest(
            topology_sha256=self.topology_sha256,
            source_vertices_sha256=self.source_vertices_sha256,
            source_faces_sha256=self.source_faces_sha256,
            uv_sha256=self.uv_sha256,
            certificate_sha256=self.certificate_sha256,
        )
        if self.carrier_sha256 != expected_digest:
            raise ValueError("analytic carrier digest is stale")
        _require_bytes_backed(self.source_vertices, name="source_vertices")
        _require_bytes_backed(self.source_faces, name="source_faces")
        _require_bytes_backed(self.uv, name="uv")

    @property
    def disk_pullback_metric(self) -> np.ndarray:
        """Return the exact P1 physical metric in global disk coordinates.

        The inverse embedding is affine on each disk triangle, so this tensor
        is constant per native face. On the sphere, in the tangent basis formed
        by the normalized columns of ``dH/du`` and ``dH/dv``, divide it by the
        square of ``hemisphere_conformal_scale(u)``.
        """

        return disk_pullback_metric(
            self.source_vertices,
            self.source_faces,
            self.uv,
        )

    def evaluate_native(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> AnalyticDiskSubdomainSample:
        """Evaluate ``H`` of the affine PL disk point and its exact differential."""

        self.validate_integrity()
        face_index = _validated_index(
            native_face_index,
            upper=self.topology.face_count,
            name="native_face_index",
        )
        barycentric = _validated_barycentric(native_barycentric)
        face = self.source_faces[face_index]
        physical_triangle = self.source_vertices[face]
        disk_triangle = self.uv[face]
        physical_point = barycentric @ physical_triangle
        disk_point = barycentric @ disk_triangle
        spherical_point = disk_to_hemisphere(disk_point[None, :])[0]

        physical_edges = np.column_stack(
            (
                physical_triangle[1] - physical_triangle[0],
                physical_triangle[2] - physical_triangle[0],
            )
        )
        first_basis = physical_edges[:, 0] / np.linalg.norm(physical_edges[:, 0])
        second_direction = physical_edges[:, 1] - (
            float(np.dot(physical_edges[:, 1], first_basis)) * first_basis
        )
        second_basis = second_direction / np.linalg.norm(second_direction)
        physical_basis = np.column_stack((first_basis, second_basis))
        physical_components = physical_basis.T @ physical_edges
        disk_edges = np.column_stack(
            (disk_triangle[1] - disk_triangle[0], disk_triangle[2] - disk_triangle[0])
        )
        physical_to_disk = disk_edges @ np.linalg.inv(physical_components)
        lift_jacobian = disk_to_hemisphere_jacobian(disk_point[None, :])[0]
        physical_to_sphere = lift_jacobian @ physical_to_disk
        disk_orientation = float(np.linalg.det(physical_to_disk))
        spherical_orientation = float(
            np.dot(
                np.cross(
                    physical_to_sphere[:, 0],
                    physical_to_sphere[:, 1],
                ),
                spherical_point,
            )
        )
        rank = int(np.linalg.matrix_rank(physical_to_sphere))
        if disk_orientation <= 0.0 or spherical_orientation <= 0.0 or rank != 2:
            raise ArithmeticError(
                "analytic material differential lost orientation or rank"
            )
        return AnalyticDiskSubdomainSample(
            carrier_sha256=self.carrier_sha256,
            native_face_index=face_index,
            native_barycentric=barycentric,
            physical_point=physical_point,
            disk_point=disk_point,
            spherical_point=spherical_point,
            physical_tangent_basis=physical_basis,
            physical_to_disk_jacobian=physical_to_disk,
            disk_to_sphere_jacobian=lift_jacobian,
            physical_to_sphere_jacobian=physical_to_sphere,
            disk_orientation=disk_orientation,
            spherical_orientation=spherical_orientation,
            jacobian_rank=rank,
            _factory_token=_FACTORY_TOKEN,
        )

    def evaluate_spherical_metric(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> AnalyticDiskSubdomainSample:
        """Evaluate the exact spherical pullback metric at one material point."""

        return self.evaluate_native(native_face_index, native_barycentric)


def build_analytic_disk_subdomain_carrier(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    uv: np.ndarray,
    disk_map_certificate: DiskMapCertificate,
) -> AnalyticDiskSubdomainCarrier:
    """Bind and lift one independently certified PL image inside the unit disk."""

    if type(topology) is not DiskTopologyCertificate:
        raise TypeError("topology must be a DiskTopologyCertificate")
    if type(disk_map_certificate) is not DiskMapCertificate:
        raise TypeError("disk_map_certificate must be a DiskMapCertificate")
    source_vertices, source_faces = capture_disk_topology_source(vertices, faces)
    require_matching_disk_topology(topology, source_vertices, source_faces)
    disk_map_certificate.validate_integrity()
    planar_uv = _bytes_backed(
        _validated_uv(uv, topology.vertex_count),
        dtype=np.dtype("<f8"),
    )
    uv_sha256 = disk_uv_digest(planar_uv)
    if (
        disk_map_certificate.topology_sha256 != topology.certificate_sha256
        or disk_map_certificate.uv_sha256 != uv_sha256
    ):
        raise ValueError("disk map certificate is cross-bound to another source")
    disk_to_hemisphere(planar_uv)
    carrier_sha256 = _carrier_digest(
        topology_sha256=topology.certificate_sha256,
        source_vertices_sha256=topology.vertices_sha256,
        source_faces_sha256=topology.faces_sha256,
        uv_sha256=uv_sha256,
        certificate_sha256=disk_map_certificate.certificate_sha256,
    )
    return AnalyticDiskSubdomainCarrier(
        topology=topology,
        disk_map_certificate=disk_map_certificate,
        source_vertices=source_vertices,
        source_faces=source_faces,
        uv=planar_uv,
        topology_sha256=topology.certificate_sha256,
        source_vertices_sha256=topology.vertices_sha256,
        source_faces_sha256=topology.faces_sha256,
        uv_sha256=uv_sha256,
        certificate_sha256=disk_map_certificate.certificate_sha256,
        planar_image_kind=_PLANAR_IMAGE_KIND,
        spherical_domain_kind=_SPHERICAL_DOMAIN_KIND,
        closed_unit_disk_image=True,
        full_hemisphere_coverage=False,
        equatorial_boundary_coverage=False,
        inverse_map_available=False,
        carrier_sha256=carrier_sha256,
        _factory_token=_FACTORY_TOKEN,
    )


__all__ = [
    "AnalyticDiskSubdomainCarrier",
    "AnalyticDiskSubdomainSample",
    "build_analytic_disk_subdomain_carrier",
    "disk_pullback_metric",
    "disk_pullback_metric_digest",
]
