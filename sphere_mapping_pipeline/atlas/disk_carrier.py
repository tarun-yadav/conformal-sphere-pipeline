"""Certified native-indexed disk-to-hemisphere carriers.

The physical disk is represented once on the closed northern hemisphere.  The
projective fan supplies a topology-certified completion of the convex polygon
occupied by a piecewise-linear disk map.  It is a carrier construction: it
records no conformality, anatomical correspondence, or quality threshold.
Stored hashes provide deterministic consistency checks in a non-adversarial
setting.  Scientific use requires reconstruction through
``require_matching_disk_hemisphere_carrier``.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import InitVar, dataclass, field
from enum import Enum
from types import SimpleNamespace

import numpy as np

from .disk_candidates import disk_uv_digest
from .disk_certificate import (
    DiskMapCertificate,
    DiskMapCertificationError,
    DiskMapFailureKind,
    certify_disk_map,
)
from .disk_topology import (
    DiskTopologyCertificate,
    capture_disk_topology_source,
    require_disk_topology_source_binding,
)
from .hemisphere_fan import (
    HemisphereFanConstructionCertificate,
    HemisphereFanError,
    HemisphereFanFailureKind,
    HemisphereFanReplayPayload,
    ProjectiveHemisphereFan,
    build_projective_hemisphere_fan,
    fan_canonical_digest,
    replay_projective_hemisphere_fan,
)


_FACTORY_TOKEN = object()
_FACTORY_SEAL = object()
_BOUNDARY_CONTRACT = "strict_convex_polygon_plus_phase_homeomorphism"
_COMPOSITION_THEOREM = (
    "degree_one_pl_disk_embedding_composed_with_certified_projective_"
    "convex_polygon_to_closed_northern_hemisphere_homeomorphism"
)
_EXCEPTIONAL_SET = "fan_center_and_radial_seams"
_INTEGRITY_SCOPE = "deterministic_nonadversarial_consistency"
_PHASE_TOLERANCE = 4096.0 * np.finfo(np.float64).eps
_CYCLE_TOLERANCE = 8192.0 * np.finfo(np.float64).eps
_JACOBIAN_TOLERANCE = 256.0 * np.finfo(np.float64).eps


class DiskCarrierFailureKind(str, Enum):
    """Disposition of a disk-to-hemisphere carrier request."""

    INPUT_BINDING = "input_binding"
    GEOMETRIC_INVALID = "geometric_invalid"
    CERTIFICATION_RESOURCE_LIMIT = "certification_resource_limit"
    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


class DiskCarrierCertificationError(RuntimeError):
    """The requested disk-to-hemisphere carrier could not be certified."""

    def __init__(self, kind: DiskCarrierFailureKind, message: str) -> None:
        self.kind = kind
        super().__init__(message)


def _read_only(values: np.ndarray, *, dtype: np.dtype) -> np.ndarray:
    copied = np.array(values, dtype=dtype, order="C", copy=True)
    copied.setflags(write=False)
    return copied


def _validated_phase_source(values: np.ndarray) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) < 3:
        raise ValueError("boundary phases must be a one-dimensional cycle")
    if np.iscomplexobj(raw) or raw.dtype.kind not in {"f", "i", "u"}:
        raise ValueError("boundary phases must use a real numeric source dtype")

    source = np.array(raw, order="C", copy=True)
    if not np.isfinite(source).all():
        raise ValueError("boundary phases must contain only finite values")
    with np.errstate(all="ignore"):
        canonical = np.array(source, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(canonical).all():
        raise ValueError("boundary phases must be representable as float64")

    if source.dtype.kind == "f":
        with np.errstate(all="ignore"):
            round_trip = canonical.astype(source.dtype)
        if not np.array_equal(round_trip, source):
            raise ValueError(
                "boundary phases must be losslessly representable as float64"
            )
    else:
        exact_integer_limit = 1 << 53
        if source.dtype.kind == "u":
            requires_check = source > exact_integer_limit
        else:
            requires_check = (source < -exact_integer_limit) | (
                source > exact_integer_limit
            )
        for value in source[requires_check]:
            integer = int(value)
            if int(float(integer)) != integer:
                raise ValueError(
                    "boundary phases must be losslessly representable as float64"
                )
    canonical.setflags(write=False)
    return canonical


def _array_digest(values: np.ndarray, *, dtype: np.dtype, tag: bytes) -> str:
    canonical = np.ascontiguousarray(values, dtype=dtype)
    if np.issubdtype(canonical.dtype, np.floating):
        canonical = canonical.copy()
        canonical[canonical == 0.0] = 0.0
    digest = hashlib.sha256()
    digest.update(tag)
    digest.update(struct.pack("<Q", canonical.ndim))
    digest.update(struct.pack(f"<{canonical.ndim}Q", *canonical.shape))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _validate_sha256(value: object, *, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _finite_scalar(value: object, *, name: str, lower: float | None = None) -> float:
    if type(value) not in {int, float}:
        raise ValueError(f"{name} must be a Python numeric scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if lower is not None and result < lower:
        raise ValueError(f"{name} must be at least {lower}")
    return result


def _maximum_absolute_residual(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        raise ArithmeticError("cycle witnesses have incompatible shapes")
    with np.errstate(all="ignore"):
        difference = np.abs(first - second)
    if not np.isfinite(difference).all():
        raise ArithmeticError("cycle witness is nonfinite")
    return float(np.max(difference, initial=0.0))


def _phase_evidence(phases: np.ndarray) -> tuple[float, float, int]:
    if phases.ndim != 1 or len(phases) < 3 or not np.isfinite(phases).all():
        raise ValueError("boundary phases must be a finite one-dimensional cycle")
    differences = np.diff(phases)
    closing = 2.0 * np.pi - float(phases[-1] - phases[0])
    spans = np.concatenate((differences, [closing]))
    if np.any(spans <= 0.0):
        raise ValueError("boundary phases must be strictly increasing over one cycle")
    if not np.isfinite(spans).all():
        raise ArithmeticError("boundary phase span calculation is nonfinite")
    span_sum = float(math.fsum(float(span) for span in spans))
    residual = abs(span_sum - 2.0 * np.pi)
    if residual > _PHASE_TOLERANCE:
        raise ArithmeticError("boundary phase cycle does not sum to two pi")
    return span_sum, residual, 1


def _deterministic_polygon_center(polygon: np.ndarray) -> np.ndarray:
    with np.errstate(all="raise"):
        try:
            center = np.mean(polygon, axis=0, dtype=np.float64)
        except FloatingPointError as error:
            raise ArithmeticError("polygon arithmetic mean is unresolved") from error
    if not np.isfinite(center).all():
        raise ArithmeticError("polygon arithmetic mean is nonfinite")
    return center


def _fan_cycle_evidence(
    fan: ProjectiveHemisphereFan,
    uv: np.ndarray,
    boundary_loop: tuple[int, ...],
) -> tuple[dict[str, float | int | bool], np.ndarray]:
    hemisphere = np.asarray(fan.forward(uv), dtype=np.float64)
    recovered = np.asarray(fan.inverse(hemisphere), dtype=np.float64)
    inverse_forward = _maximum_absolute_residual(recovered, uv)
    reconstructed = np.asarray(fan.forward(recovered), dtype=np.float64)
    forward_inverse = _maximum_absolute_residual(reconstructed, hemisphere)

    sector_indices = np.arange(fan.sector_count, dtype=np.int64)
    barycentric = np.broadcast_to(
        np.array((0.31, 0.29, 0.40), dtype=np.float64),
        (fan.sector_count, 3),
    )
    sector_sphere = np.asarray(
        fan.forward_barycentric(sector_indices, barycentric), dtype=np.float64
    )
    sector_planar = np.asarray(fan.inverse(sector_sphere), dtype=np.float64)
    sector_sphere_reconstructed = np.asarray(
        fan.forward(sector_planar), dtype=np.float64
    )
    inverse_forward = max(
        inverse_forward,
        _maximum_absolute_residual(
            fan.planar_barycentric_coordinates(
                sector_planar,
                sector_indices=sector_indices,
            ),
            barycentric,
        ),
    )
    forward_inverse = max(
        forward_inverse,
        _maximum_absolute_residual(sector_sphere_reconstructed, sector_sphere),
    )

    norms = np.linalg.norm(hemisphere, axis=1)
    if not np.isfinite(norms).all():
        raise ArithmeticError("hemisphere norm witness is nonfinite")
    norm_residual = float(np.max(np.abs(norms - 1.0), initial=0.0))
    minimum_z = float(np.min(hemisphere[:, 2], initial=math.inf))
    negative_violation = max(0.0, -minimum_z)
    boundary_z = np.abs(hemisphere[np.asarray(boundary_loop), 2])
    equator_residual = float(np.max(boundary_z, initial=0.0))

    sector_points = np.einsum(
        "ij,ijk->ik",
        barycentric,
        fan.planar_sector_vertices,
    )
    if np.any(fan.exceptional_mask(sector_points)):
        raise ArithmeticError("fan sector interior sample lies on an exceptional ray")
    seam_points = fan.center + 0.43 * (fan.virtual_boundary_vertices - fan.center)
    clockwise_sectors = (sector_indices - 1) % fan.sector_count
    samples = np.vstack((sector_points, seam_points, seam_points))
    sample_sectors = np.concatenate((sector_indices, sector_indices, clockwise_sectors))
    jacobian = np.asarray(
        fan.jacobian(samples, sector_indices=sample_sectors),
        dtype=np.float64,
    )
    sphere = np.asarray(
        fan.forward(samples, sector_indices=sample_sectors),
        dtype=np.float64,
    )
    if not np.isfinite(jacobian).all() or not np.isfinite(sphere).all():
        raise ArithmeticError("fan Jacobian witness is nonfinite")
    ranks = np.linalg.matrix_rank(jacobian)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    minimum_singular_value = float(np.min(singular_values[:, 1], initial=math.inf))
    orientation = np.einsum(
        "ij,ij->i",
        sphere,
        np.cross(jacobian[:, :, 0], jacobian[:, :, 1]),
    )
    minimum_orientation = float(np.min(orientation, initial=math.inf))
    if (
        not math.isfinite(minimum_singular_value)
        or not math.isfinite(minimum_orientation)
        or np.any(ranks != 2)
        or minimum_singular_value <= _JACOBIAN_TOLERANCE
        or minimum_orientation <= _JACOBIAN_TOLERANCE
    ):
        raise ArithmeticError("fan Jacobian rank or orientation is unresolved")
    if (
        inverse_forward > _CYCLE_TOLERANCE
        or forward_inverse > _CYCLE_TOLERANCE
        or norm_residual > _CYCLE_TOLERANCE
        or negative_violation > _CYCLE_TOLERANCE
        or equator_residual > _CYCLE_TOLERANCE
    ):
        raise ArithmeticError("fan cycle or hemisphere witness exceeds tolerance")
    return (
        {
            "hemisphere_forward_inverse_cycle_max": forward_inverse,
            "hemisphere_inverse_forward_cycle_max": inverse_forward,
            "hemisphere_norm_residual_max": norm_residual,
            "minimum_hemisphere_z": minimum_z,
            "hemisphere_side_violation_max": negative_violation,
            "boundary_equator_residual_max": equator_residual,
            "regular_jacobian_sector_count": fan.sector_count,
            "one_sided_seam_branch_count": 2 * fan.sector_count,
            "regular_jacobian_sample_count": int(len(samples)),
            "minimum_regular_jacobian_rank": int(np.min(ranks)),
            "minimum_regular_jacobian_singular_value": minimum_singular_value,
            "minimum_oriented_area_density": minimum_orientation,
            "jacobian_orientation_positive": True,
        },
        hemisphere,
    )


def _carrier_fan_payload(
    carrier: "CertifiedDiskHemisphereCarrier",
) -> HemisphereFanReplayPayload:
    return HemisphereFanReplayPayload(
        canonical_digest=carrier.fan_construction_sha256,
        polygon_vertices=carrier.fan_polygon_vertices,
        center=carrier.polygon_center,
        boundary_phases=carrier.boundary_phases,
        virtual_boundary_vertices=carrier.fan_virtual_vertices,
        virtual_phase_breaks=carrier.fan_phase_breaks,
        virtual_source_edges=carrier.fan_source_edges,
        virtual_source_parameters=carrier.fan_source_parameters,
        planar_sector_vertices=carrier.fan_planar_sector_vertices,
        planar_sector_determinants=carrier.fan_planar_sector_determinants,
        spherical_sector_matrices=carrier.fan_spherical_sector_matrices,
        spherical_sector_inverse_matrices=(
            carrier.fan_spherical_sector_inverse_matrices
        ),
        spherical_sector_determinants=carrier.fan_spherical_sector_determinants,
        barycentric_derivatives=carrier.fan_barycentric_derivatives,
        planar_inverse_edges=carrier.fan_planar_inverse_edges,
        planar_ray_breaks=carrier.fan_planar_ray_breaks,
        planar_ray_base=carrier.fan_planar_ray_base,
        spherical_phase_breaks=carrier.fan_spherical_phase_breaks,
        spherical_phase_base=carrier.fan_spherical_phase_base,
        spherical_cone_tolerances=carrier.fan_spherical_cone_tolerances,
        construction_certificate=carrier.fan_construction_certificate,
        exceptional_center=carrier.polygon_center,
        exceptional_ray_endpoints=carrier.fan_virtual_vertices,
        exceptional_jacobian_convention=carrier.exceptional_jacobian_convention,
    )


@dataclass(frozen=True, slots=True)
class CertifiedDiskHemisphereCarrier:
    """Sealed, replayable geometric carrier for one native disk mesh."""

    topology: DiskTopologyCertificate
    disk_map_certificate: DiskMapCertificate
    backend: str
    maximum_candidate_pairs: int
    source_vertices: np.ndarray
    source_faces: np.ndarray
    uv: np.ndarray
    boundary_loop: tuple[int, ...]
    boundary_phases: np.ndarray
    polygon_center: np.ndarray
    fan_polygon_vertices: np.ndarray
    fan_virtual_vertices: np.ndarray
    fan_phase_breaks: np.ndarray
    fan_source_edges: np.ndarray
    fan_source_parameters: np.ndarray
    fan_planar_sector_vertices: np.ndarray
    fan_planar_sector_determinants: np.ndarray
    fan_planar_inverse_edges: np.ndarray
    fan_planar_ray_breaks: np.ndarray
    fan_planar_ray_base: float
    fan_spherical_sector_matrices: np.ndarray
    fan_spherical_sector_inverse_matrices: np.ndarray
    fan_spherical_sector_determinants: np.ndarray
    fan_spherical_phase_breaks: np.ndarray
    fan_spherical_phase_base: float
    fan_spherical_cone_tolerances: np.ndarray
    fan_barycentric_derivatives: np.ndarray
    fan_construction_certificate: HemisphereFanConstructionCertificate
    exceptional_jacobian_convention: str
    hemisphere_vertices: np.ndarray
    boundary_contract: str
    boundary_winding_number: int
    boundary_degree: int
    phase_degree: int
    phase_span_sum: float
    phase_span_sum_residual: float
    disk_inverse_cycle_witness: float
    hemisphere_forward_inverse_cycle_max: float
    hemisphere_inverse_forward_cycle_max: float
    hemisphere_norm_residual_max: float
    minimum_hemisphere_z: float
    hemisphere_side_violation_max: float
    boundary_equator_residual_max: float
    regular_jacobian_sector_count: int
    one_sided_seam_branch_count: int
    regular_jacobian_sample_count: int
    minimum_regular_jacobian_rank: int
    minimum_regular_jacobian_singular_value: float
    minimum_oriented_area_density: float
    jacobian_orientation_positive: bool
    exceptional_set: str
    virtual_sector_count: int
    composition_theorem: str
    integrity_scope: str
    replay_required: bool
    topology_sha256: str
    source_vertices_sha256: str
    source_faces_sha256: str
    uv_sha256: str
    boundary_loop_sha256: str
    boundary_phases_sha256: str
    polygon_center_sha256: str
    fan_construction_sha256: str
    hemisphere_vertices_sha256: str
    carrier_sha256: str
    _factory_token: InitVar[object | None] = None
    _factory_seal: object = field(init=False, repr=False, compare=False)

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError(
                "CertifiedDiskHemisphereCarrier must be created by the carrier factory"
            )
        object.__setattr__(self, "_factory_seal", _FACTORY_SEAL)
        self.validate_integrity()

    def __copy__(self) -> "CertifiedDiskHemisphereCarrier":
        self.validate_integrity()
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> "CertifiedDiskHemisphereCarrier":
        self.validate_integrity()
        memo[id(self)] = self
        return self

    def __reduce_ex__(self, protocol: int) -> tuple[object, tuple[object, ...]]:
        del protocol
        self.validate_integrity()
        return _reconstruct_disk_hemisphere_carrier, (
            self.source_vertices,
            self.source_faces,
            self.topology,
            self.uv,
            self.boundary_phases,
            self.backend,
            self.maximum_candidate_pairs,
            self.carrier_sha256,
        )

    @property
    def vertex_count(self) -> int:
        """Native vertex count retained by the carrier."""

        return int(len(self.source_vertices))

    @property
    def face_count(self) -> int:
        """Native face count retained by the carrier."""

        return int(len(self.source_faces))

    def reconstruct_fan(self) -> ProjectiveHemisphereFan:
        """Rebuild the nonlinear fan from the stored, bound construction data."""

        self.validate_integrity()
        return replay_projective_hemisphere_fan(_carrier_fan_payload(self))

    def validate_integrity(self) -> None:
        """Check deterministic field consistency before mandatory replay."""

        if object.__getattribute__(self, "_factory_seal") is not _FACTORY_SEAL:
            raise ValueError("carrier is not factory-sealed")
        if type(self.topology) is not DiskTopologyCertificate:
            raise ValueError("carrier topology must have exact certificate type")
        if type(self.disk_map_certificate) is not DiskMapCertificate:
            raise ValueError("carrier map certificate must have exact certificate type")
        if (
            type(self.fan_construction_certificate)
            is not HemisphereFanConstructionCertificate
        ):
            raise ValueError("carrier fan evidence must have exact certificate type")
        if type(self.backend) is not str or not self.backend:
            raise ValueError("carrier backend must be a nonempty string")
        if (
            type(self.maximum_candidate_pairs) is not int
            or self.maximum_candidate_pairs <= 0
        ):
            raise ValueError("maximum_candidate_pairs must be a positive integer")
        for name, values, dtype, shape in (
            ("source_vertices", self.source_vertices, np.dtype("<f8"), (None, 3)),
            ("source_faces", self.source_faces, np.dtype("<i8"), (None, 3)),
            ("uv", self.uv, np.dtype("<f8"), (None, 2)),
            ("boundary_phases", self.boundary_phases, np.dtype("<f8"), (None,)),
            ("polygon_center", self.polygon_center, np.dtype("<f8"), (2,)),
            (
                "fan_polygon_vertices",
                self.fan_polygon_vertices,
                np.dtype("<f8"),
                (None, 2),
            ),
            (
                "fan_virtual_vertices",
                self.fan_virtual_vertices,
                np.dtype("<f8"),
                (None, 2),
            ),
            ("fan_phase_breaks", self.fan_phase_breaks, np.dtype("<f8"), (None,)),
            ("fan_source_edges", self.fan_source_edges, np.dtype("<i8"), (None,)),
            (
                "fan_source_parameters",
                self.fan_source_parameters,
                np.dtype("<f8"),
                (None,),
            ),
            (
                "fan_planar_sector_vertices",
                self.fan_planar_sector_vertices,
                np.dtype("<f8"),
                (None, 3, 2),
            ),
            (
                "fan_planar_sector_determinants",
                self.fan_planar_sector_determinants,
                np.dtype("<f8"),
                (None,),
            ),
            (
                "fan_planar_inverse_edges",
                self.fan_planar_inverse_edges,
                np.dtype("<f8"),
                (None, 2, 2),
            ),
            (
                "fan_planar_ray_breaks",
                self.fan_planar_ray_breaks,
                np.dtype("<f8"),
                (None,),
            ),
            (
                "fan_spherical_sector_matrices",
                self.fan_spherical_sector_matrices,
                np.dtype("<f8"),
                (None, 3, 3),
            ),
            (
                "fan_spherical_sector_inverse_matrices",
                self.fan_spherical_sector_inverse_matrices,
                np.dtype("<f8"),
                (None, 3, 3),
            ),
            (
                "fan_spherical_sector_determinants",
                self.fan_spherical_sector_determinants,
                np.dtype("<f8"),
                (None,),
            ),
            (
                "fan_spherical_phase_breaks",
                self.fan_spherical_phase_breaks,
                np.dtype("<f8"),
                (None,),
            ),
            (
                "fan_spherical_cone_tolerances",
                self.fan_spherical_cone_tolerances,
                np.dtype("<f8"),
                (None,),
            ),
            (
                "fan_barycentric_derivatives",
                self.fan_barycentric_derivatives,
                np.dtype("<f8"),
                (None, 3, 2),
            ),
            (
                "hemisphere_vertices",
                self.hemisphere_vertices,
                np.dtype("<f8"),
                (None, 3),
            ),
        ):
            if type(values) is not np.ndarray or values.dtype != dtype:
                raise ValueError(f"{name} has the wrong owned array dtype")
            if not values.flags.c_contiguous or values.flags.writeable:
                raise ValueError(f"{name} must be a read-only C-contiguous snapshot")
            if values.ndim != len(shape) or any(
                expected is not None and actual != expected
                for actual, expected in zip(values.shape, shape, strict=True)
            ):
                raise ValueError(f"{name} has the wrong owned array shape")
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must contain only finite values")

        if (
            self.vertex_count != self.topology.vertex_count
            or self.face_count != self.topology.face_count
        ):
            raise ValueError("carrier native array counts do not match topology")
        if self.uv.shape[0] != self.vertex_count:
            raise ValueError("carrier uv rows must match native vertices")
        if self.hemisphere_vertices.shape != (self.vertex_count, 3):
            raise ValueError("hemisphere vertices must preserve native indexing")
        if self.boundary_loop != self.topology.boundary_loop:
            raise ValueError("carrier boundary loop does not match topology")
        if len(self.boundary_loop) != len(self.boundary_phases):
            raise ValueError("carrier phases must bind the ordered boundary loop")
        if not all(type(vertex) is int for vertex in self.boundary_loop):
            raise ValueError("carrier boundary loop must be a tuple of native indices")
        if self.fan_polygon_vertices.shape != (len(self.boundary_loop), 2):
            raise ValueError("fan polygon must contain the ordered boundary vertices")
        if not np.array_equal(
            self.fan_polygon_vertices,
            self.uv[np.asarray(self.boundary_loop, dtype=np.int64)],
        ):
            raise ValueError("fan polygon does not match the ordered UV boundary")
        expected_center = _deterministic_polygon_center(self.fan_polygon_vertices)
        if not np.array_equal(expected_center, self.polygon_center):
            raise ValueError("fan center is not the deterministic polygon mean")
        _phase_evidence(self.boundary_phases)

        require_disk_topology_source_binding(
            self.topology,
            self.source_vertices,
            self.source_faces,
        )
        self.disk_map_certificate.validate_integrity()
        if (
            self.disk_map_certificate.topology_sha256
            != self.topology.certificate_sha256
        ):
            raise ValueError("map certificate topology binding is stale")
        if self.disk_map_certificate.backend != self.backend:
            raise ValueError("map certificate backend does not match carrier backend")
        if self.disk_map_certificate.uv_sha256 != disk_uv_digest(self.uv):
            raise ValueError("map certificate UV binding is stale")
        if self.boundary_contract != _BOUNDARY_CONTRACT:
            raise ValueError("carrier boundary contract is invalid")
        if self.boundary_winding_number != 1 or self.boundary_degree != 1:
            raise ValueError("carrier requires the certified degree-one disk witness")
        if (
            self.boundary_winding_number
            != self.disk_map_certificate.boundary_winding_number
            or self.boundary_degree != self.disk_map_certificate.boundary_degree
        ):
            raise ValueError("carrier degree witness disagrees with disk certificate")
        if self.phase_degree != 1:
            raise ValueError("carrier boundary phase must have degree one")
        span_sum, span_residual, _ = _phase_evidence(self.boundary_phases)
        if (
            abs(self.phase_span_sum - span_sum) > _PHASE_TOLERANCE
            or abs(self.phase_span_sum_residual - span_residual) > _PHASE_TOLERANCE
        ):
            raise ValueError("stored phase-cycle witness is stale")
        if (
            abs(
                self.disk_inverse_cycle_witness
                - self.disk_map_certificate.barycentric_inverse_cycle_max
            )
            > _CYCLE_TOLERANCE
        ):
            raise ValueError("stored disk inverse witness is stale")
        if self.exceptional_set != _EXCEPTIONAL_SET:
            raise ValueError("carrier exceptional-set convention is invalid")
        if self.composition_theorem != _COMPOSITION_THEOREM:
            raise ValueError("carrier composition theorem label is invalid")
        if self.integrity_scope != _INTEGRITY_SCOPE or self.replay_required is not True:
            raise ValueError(
                "carrier integrity scope must require deterministic replay"
            )
        if self.virtual_sector_count != len(self.fan_virtual_vertices):
            raise ValueError("virtual sector count does not match fan evidence")
        certificate = self.fan_construction_certificate
        if not all(
            (
                certificate.strict_convex_polygon,
                certificate.center_strictly_interior,
                certificate.positive_planar_sectors,
                certificate.positive_spherical_sectors,
                certificate.hemisphere_coverage_prerequisites,
            )
        ):
            raise ValueError("fan construction prerequisites are incomplete")
        if certificate.virtual_sector_count != self.virtual_sector_count:
            raise ValueError("fan construction sector count is stale")
        if (
            abs(certificate.phase_span_sum - self.phase_span_sum) > _PHASE_TOLERANCE
            or certificate.maximum_phase_span <= 0.0
            or certificate.maximum_phase_span >= np.pi
        ):
            raise ValueError("fan phase-span evidence is stale or invalid")
        if (
            type(self.exceptional_jacobian_convention) is not str
            or not self.exceptional_jacobian_convention
        ):
            raise ValueError("fan Jacobian convention must be recorded")
        for name in (
            "phase_span_sum",
            "phase_span_sum_residual",
            "disk_inverse_cycle_witness",
            "hemisphere_forward_inverse_cycle_max",
            "hemisphere_inverse_forward_cycle_max",
            "hemisphere_norm_residual_max",
            "minimum_hemisphere_z",
            "hemisphere_side_violation_max",
            "boundary_equator_residual_max",
            "minimum_regular_jacobian_singular_value",
            "minimum_oriented_area_density",
            "fan_planar_ray_base",
            "fan_spherical_phase_base",
        ):
            _finite_scalar(getattr(self, name), name=name)
        if self.regular_jacobian_sector_count != self.virtual_sector_count:
            raise ValueError("carrier must sample every regular fan sector")
        if self.one_sided_seam_branch_count != 2 * self.virtual_sector_count:
            raise ValueError("carrier must sample both branches of every fan seam")
        if self.regular_jacobian_sample_count != (
            self.regular_jacobian_sector_count + self.one_sided_seam_branch_count
        ):
            raise ValueError("carrier Jacobian sample counts are inconsistent")
        if self.minimum_regular_jacobian_rank != 2:
            raise ValueError("carrier must retain rank-two regular fan Jacobians")
        if self.jacobian_orientation_positive is not True:
            raise ValueError("carrier must retain positive regular orientation")
        if (
            self.hemisphere_forward_inverse_cycle_max > _CYCLE_TOLERANCE
            or self.hemisphere_inverse_forward_cycle_max > _CYCLE_TOLERANCE
            or self.hemisphere_norm_residual_max > _CYCLE_TOLERANCE
            or self.hemisphere_side_violation_max > _CYCLE_TOLERANCE
            or self.boundary_equator_residual_max > _CYCLE_TOLERANCE
            or self.minimum_regular_jacobian_singular_value <= _JACOBIAN_TOLERANCE
            or self.minimum_oriented_area_density <= _JACOBIAN_TOLERANCE
        ):
            raise ValueError("stored carrier numerical witness is outside tolerance")

        expected_digests = {
            "topology_sha256": self.topology.certificate_sha256,
            "source_vertices_sha256": _array_digest(
                self.source_vertices,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/source-vertices/f64le/v1\0",
            ),
            "source_faces_sha256": _array_digest(
                self.source_faces,
                dtype=np.dtype("<i8"),
                tag=b"disk-carrier/source-faces/i64le/v1\0",
            ),
            "uv_sha256": _array_digest(
                self.uv,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/uv/f64le/v1\0",
            ),
            "boundary_loop_sha256": _array_digest(
                np.asarray(self.boundary_loop, dtype=np.int64),
                dtype=np.dtype("<i8"),
                tag=b"disk-carrier/boundary-loop/i64le/v1\0",
            ),
            "boundary_phases_sha256": _array_digest(
                self.boundary_phases,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/boundary-phases/f64le/v1\0",
            ),
            "polygon_center_sha256": _array_digest(
                self.polygon_center,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/polygon-center/f64le/v1\0",
            ),
            "fan_construction_sha256": _carrier_fan_digest(self),
            "hemisphere_vertices_sha256": _array_digest(
                self.hemisphere_vertices,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/hemisphere-vertices/f64le/v1\0",
            ),
        }
        for name, expected in expected_digests.items():
            if getattr(self, name) != expected:
                raise ValueError(f"{name} does not match stored carrier evidence")
            _validate_sha256(getattr(self, name), name=name)
        _validate_sha256(self.carrier_sha256, name="carrier_sha256")
        if self.carrier_sha256 != _carrier_digest(self):
            raise ValueError("carrier SHA-256 does not match stored fields")


def _carrier_fan_digest(carrier: CertifiedDiskHemisphereCarrier) -> str:
    replayed = replay_projective_hemisphere_fan(_carrier_fan_payload(carrier))
    return fan_canonical_digest(replayed)


def _carrier_digest(carrier: CertifiedDiskHemisphereCarrier) -> str:
    fields = {
        "backend": carrier.backend,
        "boundary_contract": carrier.boundary_contract,
        "boundary_degree": carrier.boundary_degree,
        "boundary_equator_residual_max": carrier.boundary_equator_residual_max,
        "boundary_loop_sha256": carrier.boundary_loop_sha256,
        "boundary_phases_sha256": carrier.boundary_phases_sha256,
        "boundary_winding_number": carrier.boundary_winding_number,
        "composition_theorem": carrier.composition_theorem,
        "disk_inverse_cycle_witness": carrier.disk_inverse_cycle_witness,
        "disk_map_certificate_sha256": carrier.disk_map_certificate.certificate_sha256,
        "exceptional_jacobian_convention": carrier.exceptional_jacobian_convention,
        "exceptional_set": carrier.exceptional_set,
        "fan_construction_sha256": carrier.fan_construction_sha256,
        "hemisphere_forward_inverse_cycle_max": (
            carrier.hemisphere_forward_inverse_cycle_max
        ),
        "hemisphere_inverse_forward_cycle_max": (
            carrier.hemisphere_inverse_forward_cycle_max
        ),
        "hemisphere_norm_residual_max": carrier.hemisphere_norm_residual_max,
        "hemisphere_side_violation_max": carrier.hemisphere_side_violation_max,
        "hemisphere_vertices_sha256": carrier.hemisphere_vertices_sha256,
        "jacobian_orientation_positive": carrier.jacobian_orientation_positive,
        "integrity_scope": carrier.integrity_scope,
        "maximum_candidate_pairs": carrier.maximum_candidate_pairs,
        "minimum_hemisphere_z": carrier.minimum_hemisphere_z,
        "minimum_oriented_area_density": carrier.minimum_oriented_area_density,
        "minimum_regular_jacobian_rank": carrier.minimum_regular_jacobian_rank,
        "minimum_regular_jacobian_singular_value": (
            carrier.minimum_regular_jacobian_singular_value
        ),
        "phase_degree": carrier.phase_degree,
        "phase_span_sum": carrier.phase_span_sum,
        "phase_span_sum_residual": carrier.phase_span_sum_residual,
        "polygon_center_sha256": carrier.polygon_center_sha256,
        "regular_jacobian_sector_count": carrier.regular_jacobian_sector_count,
        "one_sided_seam_branch_count": carrier.one_sided_seam_branch_count,
        "regular_jacobian_sample_count": carrier.regular_jacobian_sample_count,
        "replay_required": carrier.replay_required,
        "source_faces_sha256": carrier.source_faces_sha256,
        "source_vertices_sha256": carrier.source_vertices_sha256,
        "topology_sha256": carrier.topology_sha256,
        "uv_sha256": carrier.uv_sha256,
        "virtual_sector_count": carrier.virtual_sector_count,
    }
    encoded = json.dumps(
        fields,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(
        b"certified-disk-hemisphere-carrier/v1\0" + encoded
    ).hexdigest()


def _translate_error(
    error: Exception,
    *,
    stage: str,
) -> DiskCarrierCertificationError | None:
    if isinstance(error, DiskCarrierCertificationError):
        return error
    if isinstance(error, DiskMapCertificationError):
        kind = {
            DiskMapFailureKind.INPUT_BINDING: DiskCarrierFailureKind.INPUT_BINDING,
            DiskMapFailureKind.GEOMETRIC_INVALID: (
                DiskCarrierFailureKind.GEOMETRIC_INVALID
            ),
            DiskMapFailureKind.CERTIFICATION_RESOURCE_LIMIT: (
                DiskCarrierFailureKind.CERTIFICATION_RESOURCE_LIMIT
            ),
            DiskMapFailureKind.NUMERICALLY_UNRESOLVED: (
                DiskCarrierFailureKind.NUMERICALLY_UNRESOLVED
            ),
        }[error.kind]
        return DiskCarrierCertificationError(kind, str(error))
    if isinstance(error, HemisphereFanError):
        if error.kind is HemisphereFanFailureKind.NUMERICALLY_UNRESOLVED:
            return DiskCarrierCertificationError(
                DiskCarrierFailureKind.NUMERICALLY_UNRESOLVED,
                str(error),
            )
    if isinstance(error, MemoryError):
        return DiskCarrierCertificationError(
            DiskCarrierFailureKind.CERTIFICATION_RESOURCE_LIMIT,
            str(error) or "carrier construction exhausted available memory",
        )
    if stage == "binding" and isinstance(
        error,
        (TypeError, ValueError, OverflowError),
    ):
        return DiskCarrierCertificationError(
            DiskCarrierFailureKind.INPUT_BINDING,
            str(error),
        )
    if isinstance(error, (ArithmeticError, FloatingPointError, np.linalg.LinAlgError)):
        return DiskCarrierCertificationError(
            DiskCarrierFailureKind.NUMERICALLY_UNRESOLVED,
            str(error),
        )
    if stage == "fan" and isinstance(error, ValueError):
        return DiskCarrierCertificationError(
            DiskCarrierFailureKind.GEOMETRIC_INVALID,
            str(error),
        )
    if stage == "cycle" and isinstance(error, ValueError):
        return DiskCarrierCertificationError(
            DiskCarrierFailureKind.NUMERICALLY_UNRESOLVED,
            str(error),
        )
    return None


def _require_matching_disk_map_certificate(
    certificate: DiskMapCertificate,
    topology: DiskTopologyCertificate,
    uv: np.ndarray,
    *,
    backend: str,
    maximum_candidate_pairs: int,
) -> DiskMapCertificate:
    if type(certificate) is not DiskMapCertificate:
        raise TypeError("disk_map_certificate must have exact certificate type")
    certificate.validate_integrity()
    if type(backend) is not str or not backend.strip():
        raise ValueError("backend must be a nonempty string")
    if certificate.topology_sha256 != topology.certificate_sha256:
        raise ValueError("disk-map certificate topology binding is stale")
    if certificate.uv_sha256 != disk_uv_digest(uv):
        raise ValueError("disk-map certificate UV binding is stale")
    if certificate.backend != backend.strip():
        raise ValueError("disk-map certificate backend binding is stale")
    if certificate.pair_budget_limit != maximum_candidate_pairs:
        raise ValueError("disk-map certificate pair-budget binding is stale")
    if (
        certificate.vertex_count != topology.vertex_count
        or certificate.face_count != topology.face_count
    ):
        raise ValueError("disk-map certificate mesh counts are stale")
    return certificate


def build_certified_disk_hemisphere_carrier(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    uv: np.ndarray,
    boundary_phases: np.ndarray,
    *,
    backend: str,
    maximum_candidate_pairs: int = 10_000_000,
    disk_map_certificate: DiskMapCertificate | None = None,
) -> CertifiedDiskHemisphereCarrier:
    """Build a sealed carrier and record the full replay evidence."""

    stage = "binding"
    try:
        source_vertices, source_faces = capture_disk_topology_source(
            vertices,
            faces,
        )
        require_disk_topology_source_binding(
            topology,
            source_vertices,
            source_faces,
        )
        phases = _validated_phase_source(boundary_phases)
        if phases.shape != (len(topology.boundary_loop),):
            raise ValueError("boundary phases must match the ordered topology loop")
        phase_span_sum, phase_span_residual, phase_degree = _phase_evidence(phases)
        if disk_map_certificate is None:
            stage = "map"
            map_certificate = certify_disk_map(
                source_vertices,
                source_faces,
                topology,
                uv,
                backend=backend,
                maximum_candidate_pairs=maximum_candidate_pairs,
            )
        else:
            stage = "binding"
            map_certificate = _require_matching_disk_map_certificate(
                disk_map_certificate,
                topology,
                uv,
                backend=backend,
                maximum_candidate_pairs=maximum_candidate_pairs,
            )
        planar_uv = _read_only(uv, dtype=np.dtype("<f8"))
        if planar_uv.shape != (topology.vertex_count, 2):
            raise ValueError("uv must preserve native vertex indexing")
        polygon = _read_only(
            planar_uv[np.asarray(topology.boundary_loop, dtype=np.int64)],
            dtype=np.dtype("<f8"),
        )
        center = _read_only(
            _deterministic_polygon_center(polygon), dtype=np.dtype("<f8")
        )
        stage = "fan"
        fan = build_projective_hemisphere_fan(polygon, center, phases)
        stage = "cycle"
        cycle, hemisphere = _fan_cycle_evidence(
            fan,
            planar_uv,
            topology.boundary_loop,
        )
        fan_payload = fan.replay_payload()
        fan_digest = fan_payload.canonical_digest
        stage = "assembly"
        field_values: dict[str, object] = {
            "topology": topology,
            "disk_map_certificate": map_certificate,
            "backend": map_certificate.backend,
            "maximum_candidate_pairs": maximum_candidate_pairs,
            "source_vertices": source_vertices,
            "source_faces": source_faces,
            "uv": planar_uv,
            "boundary_loop": topology.boundary_loop,
            "boundary_phases": phases,
            "polygon_center": center,
            "fan_polygon_vertices": _read_only(
                fan.polygon_vertices, dtype=np.dtype("<f8")
            ),
            "fan_virtual_vertices": _read_only(
                fan.virtual_boundary_vertices, dtype=np.dtype("<f8")
            ),
            "fan_phase_breaks": _read_only(
                fan.virtual_phase_breaks, dtype=np.dtype("<f8")
            ),
            "fan_source_edges": _read_only(
                fan.virtual_source_edges, dtype=np.dtype("<i8")
            ),
            "fan_source_parameters": _read_only(
                fan.virtual_source_parameters, dtype=np.dtype("<f8")
            ),
            "fan_planar_sector_vertices": _read_only(
                fan.planar_sector_vertices, dtype=np.dtype("<f8")
            ),
            "fan_planar_sector_determinants": _read_only(
                fan.planar_sector_determinants, dtype=np.dtype("<f8")
            ),
            "fan_planar_inverse_edges": _read_only(
                fan_payload.planar_inverse_edges, dtype=np.dtype("<f8")
            ),
            "fan_planar_ray_breaks": _read_only(
                fan_payload.planar_ray_breaks, dtype=np.dtype("<f8")
            ),
            "fan_planar_ray_base": fan_payload.planar_ray_base,
            "fan_spherical_sector_matrices": _read_only(
                fan.spherical_sector_matrices, dtype=np.dtype("<f8")
            ),
            "fan_spherical_sector_inverse_matrices": _read_only(
                fan.spherical_sector_inverse_matrices, dtype=np.dtype("<f8")
            ),
            "fan_spherical_sector_determinants": _read_only(
                fan.spherical_sector_determinants, dtype=np.dtype("<f8")
            ),
            "fan_spherical_phase_breaks": _read_only(
                fan_payload.spherical_phase_breaks, dtype=np.dtype("<f8")
            ),
            "fan_spherical_phase_base": fan_payload.spherical_phase_base,
            "fan_spherical_cone_tolerances": _read_only(
                fan_payload.spherical_cone_tolerances,
                dtype=np.dtype("<f8"),
            ),
            "fan_barycentric_derivatives": _read_only(
                fan.barycentric_derivatives, dtype=np.dtype("<f8")
            ),
            "fan_construction_certificate": fan.certificate,
            "exceptional_jacobian_convention": fan.exceptional_set.jacobian_convention,
            "hemisphere_vertices": _read_only(hemisphere, dtype=np.dtype("<f8")),
            "boundary_contract": _BOUNDARY_CONTRACT,
            "boundary_winding_number": map_certificate.boundary_winding_number,
            "boundary_degree": map_certificate.boundary_degree,
            "phase_degree": phase_degree,
            "phase_span_sum": phase_span_sum,
            "phase_span_sum_residual": phase_span_residual,
            "disk_inverse_cycle_witness": (
                map_certificate.barycentric_inverse_cycle_max
            ),
            "exceptional_set": _EXCEPTIONAL_SET,
            "virtual_sector_count": fan.sector_count,
            "composition_theorem": _COMPOSITION_THEOREM,
            "integrity_scope": _INTEGRITY_SCOPE,
            "replay_required": True,
            "topology_sha256": topology.certificate_sha256,
            "source_vertices_sha256": _array_digest(
                source_vertices,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/source-vertices/f64le/v1\0",
            ),
            "source_faces_sha256": _array_digest(
                source_faces,
                dtype=np.dtype("<i8"),
                tag=b"disk-carrier/source-faces/i64le/v1\0",
            ),
            "uv_sha256": _array_digest(
                planar_uv,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/uv/f64le/v1\0",
            ),
            "boundary_loop_sha256": _array_digest(
                np.asarray(topology.boundary_loop, dtype=np.int64),
                dtype=np.dtype("<i8"),
                tag=b"disk-carrier/boundary-loop/i64le/v1\0",
            ),
            "boundary_phases_sha256": _array_digest(
                phases,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/boundary-phases/f64le/v1\0",
            ),
            "polygon_center_sha256": _array_digest(
                center,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/polygon-center/f64le/v1\0",
            ),
            "fan_construction_sha256": fan_digest,
            "hemisphere_vertices_sha256": _array_digest(
                hemisphere,
                dtype=np.dtype("<f8"),
                tag=b"disk-carrier/hemisphere-vertices/f64le/v1\0",
            ),
        }
        field_values.update(cycle)
        carrier_digest = _carrier_digest(SimpleNamespace(**field_values))
        return CertifiedDiskHemisphereCarrier(
            **field_values,
            carrier_sha256=carrier_digest,
            _factory_token=_FACTORY_TOKEN,
        )
    except Exception as error:
        translated = _translate_error(error, stage=stage)
        if translated is None:
            raise
        raise translated from error


def _carrier_records_match(
    first: CertifiedDiskHemisphereCarrier,
    second: CertifiedDiskHemisphereCarrier,
) -> bool:
    scalar_names = (
        "topology",
        "disk_map_certificate",
        "backend",
        "maximum_candidate_pairs",
        "boundary_loop",
        "fan_construction_certificate",
        "exceptional_jacobian_convention",
        "fan_planar_ray_base",
        "fan_spherical_phase_base",
        "boundary_contract",
        "boundary_winding_number",
        "boundary_degree",
        "phase_degree",
        "phase_span_sum",
        "phase_span_sum_residual",
        "disk_inverse_cycle_witness",
        "hemisphere_forward_inverse_cycle_max",
        "hemisphere_inverse_forward_cycle_max",
        "hemisphere_norm_residual_max",
        "minimum_hemisphere_z",
        "hemisphere_side_violation_max",
        "boundary_equator_residual_max",
        "regular_jacobian_sector_count",
        "one_sided_seam_branch_count",
        "regular_jacobian_sample_count",
        "minimum_regular_jacobian_rank",
        "minimum_regular_jacobian_singular_value",
        "minimum_oriented_area_density",
        "jacobian_orientation_positive",
        "exceptional_set",
        "virtual_sector_count",
        "composition_theorem",
        "integrity_scope",
        "replay_required",
        "topology_sha256",
        "source_vertices_sha256",
        "source_faces_sha256",
        "uv_sha256",
        "boundary_loop_sha256",
        "boundary_phases_sha256",
        "polygon_center_sha256",
        "fan_construction_sha256",
        "hemisphere_vertices_sha256",
        "carrier_sha256",
    )
    array_names = (
        "source_vertices",
        "source_faces",
        "uv",
        "boundary_phases",
        "polygon_center",
        "fan_polygon_vertices",
        "fan_virtual_vertices",
        "fan_phase_breaks",
        "fan_source_edges",
        "fan_source_parameters",
        "fan_planar_sector_vertices",
        "fan_planar_sector_determinants",
        "fan_planar_inverse_edges",
        "fan_planar_ray_breaks",
        "fan_spherical_sector_matrices",
        "fan_spherical_sector_inverse_matrices",
        "fan_spherical_sector_determinants",
        "fan_spherical_phase_breaks",
        "fan_spherical_cone_tolerances",
        "fan_barycentric_derivatives",
        "hemisphere_vertices",
    )
    return all(
        getattr(first, name) == getattr(second, name) for name in scalar_names
    ) and all(
        np.array_equal(getattr(first, name), getattr(second, name))
        for name in array_names
    )


def _reconstruct_disk_hemisphere_carrier(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    uv: np.ndarray,
    boundary_phases: np.ndarray,
    backend: str,
    maximum_candidate_pairs: int,
    expected_carrier_sha256: str,
) -> CertifiedDiskHemisphereCarrier:
    restored = build_certified_disk_hemisphere_carrier(
        vertices,
        faces,
        topology,
        uv,
        boundary_phases,
        backend=backend,
        maximum_candidate_pairs=maximum_candidate_pairs,
    )
    if restored.carrier_sha256 != expected_carrier_sha256:
        raise ValueError("serialized carrier does not replay to its recorded digest")
    return restored


def require_matching_disk_hemisphere_carrier(
    carrier: CertifiedDiskHemisphereCarrier,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> CertifiedDiskHemisphereCarrier:
    """Replay every construction stage against candidate native mesh arrays."""

    try:
        if type(carrier) is not CertifiedDiskHemisphereCarrier:
            raise ValueError(
                "carrier must have exact CertifiedDiskHemisphereCarrier type"
            )
        carrier.validate_integrity()
        replayed = build_certified_disk_hemisphere_carrier(
            vertices,
            faces,
            carrier.topology,
            carrier.uv,
            carrier.boundary_phases,
            backend=carrier.backend,
            maximum_candidate_pairs=carrier.maximum_candidate_pairs,
        )
        if not _carrier_records_match(carrier, replayed):
            raise ValueError(
                "carrier replay disagrees with stored arrays or scalar witnesses"
            )
        return carrier
    except DiskCarrierCertificationError as error:
        if error.kind is DiskCarrierFailureKind.INPUT_BINDING:
            raise
        raise DiskCarrierCertificationError(
            DiskCarrierFailureKind.INPUT_BINDING,
            f"carrier replay did not bind the supplied source: {error}",
        ) from error
    except Exception as error:
        raise DiskCarrierCertificationError(
            DiskCarrierFailureKind.INPUT_BINDING,
            f"carrier record or source binding is invalid: {error}",
        ) from error


__all__ = [
    "CertifiedDiskHemisphereCarrier",
    "DiskCarrierCertificationError",
    "DiskCarrierFailureKind",
    "build_certified_disk_hemisphere_carrier",
    "require_matching_disk_hemisphere_carrier",
]
