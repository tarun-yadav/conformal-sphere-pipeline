"""Certified disk-to-sphere atlas assembly with an explicit residual gauge."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import InitVar, dataclass, field
from enum import Enum
from numbers import Integral, Real

import numpy as np

from ._validation import (
    _require_bytes_backed,
)
from ..geometry.curvature import angular_deficit_curvature_masses
from . import disk_transport as _disk_transport_module
from ._sector_duffy import cross_2d as _cross_2d
from ._sector_duffy import sector_duffy_rule as _sector_duffy_rule
from .disk_candidates import (
    CertifiedDiskCandidateSelection,
    build_certified_conformal_disk_candidates,
    disk_uv_digest,
)
from .disk_carrier import (
    CertifiedDiskHemisphereCarrier,
    build_certified_disk_hemisphere_carrier,
)
from .disk_certificate import DiskMapCertificate
from .curvature_meridian import (
    CurvatureMeridian,
    CurvatureMeridianError,
    _fit_from_area_batches,
)
from .disk_gauge import (
    DiskPhaseState,
    HyperbolicAreaCentering,
    LandmarkDiskPhase,
    LandmarkDiskPhaseSourceEvidence,
    PointCircleGaugeCertificate,
    apply_disk_automorphism,
    build_landmark_disk_phase_source_evidence,
    canonicalize_disk_boundary_image,
    certify_point_circle_gauge,
    declare_residual_disk_phase_orbit_evidence,
    disk_automorphism_jacobian,
    fit_hyperbolic_area_centering_streaming,
    inverse_disk_automorphism,
    require_matching_point_circle_gauge,
)
from .hemisphere import (
    disk_to_hemisphere,
    disk_to_hemisphere_jacobian,
    hemisphere_to_disk,
)
from .disk_topology import DiskTopologyCertificate, certify_disk_topology
from .disk_transport import (
    DiskMappedPoint,
    DiskSphericalMetricSample,
    DiskTransportRecord,
    DoubledDiskDomain,
    build_disk_transport,
    build_doubled_disk_domain,
)


_FACTORY_TOKEN = object()
_EXACT_MATERIAL_MAP_KIND = "certified_base_fan_then_exact_disk_automorphism"
_EXACT_DISK_DOMAIN = "complete_closed_normalized_unit_disk"
_SAMPLED_REALIZATION_KIND = "vertex_sampled_projective_fan_approximation"
_RESIDUAL_SAMPLING_RULE = "native_face_three_point_degree_two_rule"
_CENTERING_QUADRATURE_RULE = "sector_resolved_duffy_gauss_legendre_boundary_power_4"
_CENTERING_BOUNDARY_POWER = 4
_CENTERING_DEFAULT_TOLERANCE = 1.0e-5
_CENTERING_DEFAULT_INITIAL_ORDER = 3
_CENTERING_DEFAULT_MAXIMUM_ORDER = 24
_CENTERING_DEFAULT_MAXIMUM_BATCH_NODES = 65_536
_CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES = 2
_CENTERING_CONVERGENCE_STATEMENT = (
    "observed_successive_order_doubling_barycenter_displacement"
)


def _readonly(values: np.ndarray, *, dtype: np.dtype) -> np.ndarray:
    copied = np.array(values, dtype=dtype, order="C", copy=True)
    copied.setflags(write=False)
    return copied


def _bytes_backed(values: np.ndarray, *, dtype: np.dtype) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    shape = array.shape
    canonical = np.ascontiguousarray(array, dtype=dtype.newbyteorder("<"))
    return np.frombuffer(canonical.tobytes(order="C"), dtype=canonical.dtype).reshape(
        shape
    )


def _canonical_array_sha256(values: np.ndarray, *, dtype: np.dtype) -> str:
    array = np.ascontiguousarray(values, dtype=dtype)
    if np.issubdtype(array.dtype, np.floating):
        array = array.copy()
        array[array == 0.0] = 0.0
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _topology_boundary_mask(topology: DiskTopologyCertificate) -> np.ndarray:
    mask = np.zeros(topology.vertex_count, dtype=bool)
    mask[np.asarray(topology.boundary_loop, dtype=np.int64)] = True
    return mask


def _material_point_is_on_boundary(
    topology: DiskTopologyCertificate,
    face: np.ndarray,
    barycentric: np.ndarray,
) -> bool:
    loop = topology.boundary_loop
    boundary_edges = {
        frozenset((loop[index], loop[(index + 1) % len(loop)]))
        for index in range(len(loop))
    }
    for opposite in range(3):
        if barycentric[opposite] != 0.0:
            continue
        edge = frozenset(int(face[index]) for index in range(3) if index != opposite)
        if edge in boundary_edges:
            return True
    return False


def _phase_value(phase: LandmarkDiskPhase) -> float:
    return 0.0 if phase.phase is None else float(phase.phase)


def _exact_carrier_digest(
    *,
    base_carrier_sha256: str,
    center: np.ndarray,
    phase: float,
    disk_vertex_samples: np.ndarray,
) -> str:
    payload = {
        "base_carrier_sha256": base_carrier_sha256,
        "center": [float(value).hex() for value in center],
        "certified_disk_domain": _EXACT_DISK_DOMAIN,
        "disk_vertex_samples_sha256": disk_uv_digest(disk_vertex_samples),
        "maps_complete_normalized_disk": True,
        "material_map_kind": _EXACT_MATERIAL_MAP_KIND,
        "phase": float(phase).hex(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(b"exact-gauged-disk-carrier/v1\0" + encoded).hexdigest()


def _sampled_realization_digest(
    *,
    exact_carrier_sha256: str,
    carrier_sha256: str,
    certificate_sha256: str,
    doubled_domain_sha256: str,
    residual_sample_count: int,
    sampled_rms_disk_residual: float,
    sampled_maximum_disk_residual: float,
) -> str:
    payload = {
        "carrier_sha256": carrier_sha256,
        "certificate_sha256": certificate_sha256,
        "doubled_domain_sha256": doubled_domain_sha256,
        "exact_carrier_sha256": exact_carrier_sha256,
        "exact_material_map": False,
        "realization_kind": _SAMPLED_REALIZATION_KIND,
        "residual_sample_count": residual_sample_count,
        "residual_sampling_rule": _RESIDUAL_SAMPLING_RULE,
        "sampled_maximum_disk_residual": sampled_maximum_disk_residual.hex(),
        "sampled_rms_disk_residual": sampled_rms_disk_residual.hex(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(b"vertex-sampled-disk-gauge/v1\0" + encoded).hexdigest()


class DiskSphereAtlasFailureKind(str, Enum):
    """Stage at which atlas construction stopped."""

    TOPOLOGY = "topology"
    CANDIDATE = "candidate"
    GAUGE = "gauge"
    CARRIER = "carrier"
    TRANSPORT = "transport"


class DiskSphereAtlasError(RuntimeError):
    """Typed terminal failure from the disk atlas pipeline."""

    def __init__(
        self,
        kind: DiskSphereAtlasFailureKind,
        message: str,
        *,
        cause_type: str,
    ) -> None:
        self.kind = kind
        self.cause_type = cause_type
        super().__init__(f"{kind.value}: {message}")


class PhysicalAreaCenteringQuadratureError(ArithmeticError):
    """A deterministic quadrature sequence exhausted its declared order budget."""

    def __init__(
        self,
        *,
        final_order: int,
        center_discrepancy: float,
        center_tolerance: float,
    ) -> None:
        self.final_order = final_order
        self.center_discrepancy = center_discrepancy
        self.center_tolerance = center_tolerance
        super().__init__(
            "physical-area centering quadrature did not converge: "
            f"need {_CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES} consecutive "
            f"displacements at or below {center_tolerance:.6g}, "
            f"last displacement {center_discrepancy:.6g} at order {final_order}"
        )


class DiskAtlasState(str, Enum):
    """Address claim carried by a certified atlas."""

    CERTIFIED_RESIDUAL_PHASE_ORBIT = "certified_residual_phase_orbit"
    CERTIFIED_PHASE_FIXED_NO_ADDRESS = "certified_phase_fixed_no_address"


@dataclass(frozen=True, slots=True)
class ExactGaugedDiskCarrier:
    """Exact analytic gauge composed after one certified base fan."""

    topology: DiskTopologyCertificate
    base_carrier: CertifiedDiskHemisphereCarrier
    base_transport: DiskTransportRecord
    center: np.ndarray = field(repr=False, compare=False)
    phase: float
    disk_vertex_samples: np.ndarray = field(repr=False, compare=False)
    material_map_kind: str
    certified_disk_domain: str
    maps_complete_normalized_disk: bool
    carrier_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError("ExactGaugedDiskCarrier must be created by its factory")
        object.__setattr__(
            self,
            "center",
            _bytes_backed(self.center, dtype=np.dtype("<f8")),
        )
        object.__setattr__(
            self,
            "disk_vertex_samples",
            _bytes_backed(self.disk_vertex_samples, dtype=np.dtype("<f8")),
        )
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Replay the exact gauge binding after storage or handoff."""

        if type(self.base_carrier) is not CertifiedDiskHemisphereCarrier:
            raise TypeError("base_carrier must have exact certified carrier type")
        if type(self.base_transport) is not DiskTransportRecord:
            raise TypeError("base_transport must have exact transport type")
        self.base_carrier.validate_integrity()
        self.base_transport.validate_integrity()
        if (
            self.base_carrier.topology.certificate_sha256
            != self.topology.certificate_sha256
        ):
            raise ValueError("exact carrier topology binding is stale")
        if (
            self.base_transport.carrier.carrier_sha256
            != self.base_carrier.carrier_sha256
        ):
            raise ValueError("exact carrier transport binding is stale")
        if not (
            self.base_carrier.fan_construction_certificate.hemisphere_coverage_prerequisites
        ):
            raise ValueError("base fan lacks its hemisphere coverage prerequisites")
        center = np.asarray(self.center, dtype=np.float64)
        samples = np.asarray(self.disk_vertex_samples, dtype=np.float64)
        if (
            center.shape != (2,)
            or not np.isfinite(center).all()
            or float(np.dot(center, center)) >= 1.0
        ):
            raise ValueError("exact gauge center must lie in the open unit disk")
        if not math.isfinite(self.phase):
            raise ValueError("exact gauge phase must be finite")
        if samples.shape != (self.topology.vertex_count, 2):
            raise ValueError("exact carrier vertex samples do not match topology")
        expected_digest = _exact_carrier_digest(
            base_carrier_sha256=self.base_carrier.carrier_sha256,
            center=center,
            phase=self.phase,
            disk_vertex_samples=samples,
        )
        if self.carrier_sha256 != expected_digest:
            raise ValueError("exact gauged carrier digest is stale")
        expected_samples = apply_disk_automorphism(
            hemisphere_to_disk(self.base_carrier.hemisphere_vertices),
            center=center,
            phase=self.phase,
        )
        expected_samples = canonicalize_disk_boundary_image(
            expected_samples,
            _topology_boundary_mask(self.topology),
        )
        if not np.allclose(samples, expected_samples, atol=5e-15, rtol=0.0):
            raise ValueError(
                "disk vertex samples do not follow the exact analytic gauge"
            )
        if self.material_map_kind != _EXACT_MATERIAL_MAP_KIND:
            raise ValueError("unknown exact material-map kind")
        if self.certified_disk_domain != _EXACT_DISK_DOMAIN:
            raise ValueError("exact carrier disk domain is invalid")
        if self.maps_complete_normalized_disk is not True:
            raise ValueError("exact fan-plus-automorphism carrier must cover the disk")
        _require_bytes_backed(self.center, name="center")
        _require_bytes_backed(self.disk_vertex_samples, name="disk_vertex_samples")

    def evaluate_base_disk(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the certified base fan at one native material point."""

        self.validate_integrity()
        mapped = self.base_transport.evaluate_native(
            native_face_index,
            native_barycentric,
        )
        return hemisphere_to_disk(mapped.spherical_point[None, :])[0]

    def evaluate_native(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the exact analytic gauge at one native material point."""

        self.validate_integrity()
        base_mapped = self.base_transport.evaluate_native(
            native_face_index,
            native_barycentric,
        )
        base_point = hemisphere_to_disk(base_mapped.spherical_point[None, :])[0]
        mapped = apply_disk_automorphism(
            base_point[None, :],
            center=self.center,
            phase=self.phase,
        )
        face = self.base_carrier.source_faces[base_mapped.native_face_index]
        if _material_point_is_on_boundary(
            self.topology,
            face,
            base_mapped.native_barycentric,
        ):
            mapped = canonicalize_disk_boundary_image(
                mapped,
                np.ones(1, dtype=bool),
            )
        return mapped[0]

    def evaluate_sphere(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the exact gauged material point on the hemisphere."""

        disk_point = self.evaluate_native(native_face_index, native_barycentric)
        return disk_to_hemisphere(disk_point[None, :])[0]

    def evaluate_spherical_metric(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
        *,
        allow_exceptional_trace: bool = False,
    ) -> DiskSphericalMetricSample:
        """Evaluate the exact post-gauge material differential.

        This composes the certified fan differential with inverse
        stereographic coordinates, the analytic point--circle automorphism,
        and the final hemisphere embedding.  The optional exceptional trace
        retains the base fan's declared one-sided convention.
        """

        self.validate_integrity()
        base = self.base_transport.evaluate_spherical_metric(
            native_face_index,
            native_barycentric,
            allow_exceptional_trace=allow_exceptional_trace,
        )
        base_disk = hemisphere_to_disk(base.spherical_point[None, :])[0]
        final_disk = self.evaluate_native(
            base.native_face_index,
            base.native_barycentric,
        )
        final_sphere = disk_to_hemisphere(final_disk[None, :])[0]
        final_basis = _disk_transport_module._canonical_sphere_basis(final_sphere)
        base_disk_to_sphere = (
            base.spherical_tangent_basis.T
            @ disk_to_hemisphere_jacobian(base_disk[None, :])[0]
        )
        final_disk_to_sphere = (
            final_basis.T @ disk_to_hemisphere_jacobian(final_disk[None, :])[0]
        )
        gauge_jacobian = disk_automorphism_jacobian(
            base_disk[None, :],
            center=self.center,
            phase=self.phase,
        )[0]
        try:
            base_sphere_to_disk = np.linalg.inv(base_disk_to_sphere)
        except np.linalg.LinAlgError as error:
            raise ArithmeticError(
                "inverse stereographic differential lost rank"
            ) from error
        physical_to_sphere = (
            final_disk_to_sphere
            @ gauge_jacobian
            @ base_sphere_to_disk
            @ base.physical_to_sphere_jacobian
        )
        determinant = float(np.linalg.det(physical_to_sphere))
        if not math.isfinite(determinant) or determinant <= 0.0:
            raise ArithmeticError("exact post-gauge differential lost orientation")
        try:
            sphere_to_physical = np.linalg.inv(physical_to_sphere)
        except np.linalg.LinAlgError as error:
            raise ArithmeticError("exact post-gauge differential lost rank") from error
        return _disk_transport_module._issue_disk_spherical_metric_sample(
            carrier_binding_digest=self.carrier_sha256,
            native_face_index=base.native_face_index,
            native_barycentric=base.native_barycentric,
            physical_point=base.physical_point,
            spherical_point=final_sphere,
            physical_tangent_basis=base.physical_tangent_basis,
            spherical_tangent_basis=final_basis,
            physical_to_sphere_jacobian=physical_to_sphere,
            sphere_to_physical_jacobian=sphere_to_physical,
            physical_metric=sphere_to_physical.T @ sphere_to_physical,
            physical_area_density=1.0 / determinant,
            native_face_area=base.native_face_area,
            jacobian_rank=2,
            fan_sector_index=base.fan_sector_index,
            exceptional=base.exceptional,
            one_sided_convention=base.one_sided_convention,
        )

    def locate_disk(self, disk_point: np.ndarray) -> DiskMappedPoint:
        """Invert the exact gauge and certified fan on the complete disk."""

        self.validate_integrity()
        point = np.asarray(disk_point, dtype=np.float64)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("disk query must be one finite two-vector")
        spherical_point = disk_to_hemisphere(point[None, :])[0]
        base_point = inverse_disk_automorphism(
            point[None, :],
            center=self.center,
            phase=self.phase,
        )
        try:
            base_sphere_point = disk_to_hemisphere(base_point)[0]
        except ValueError:
            # The exact automorphism preserves the closed disk. Correct
            # boundary roundoff only after validating the original query.
            if np.linalg.norm(base_point[0]) > 1.0 + 1e-12:
                raise ArithmeticError(
                    "inverse disk gauge exceeded the boundary rounding band"
                )
            base_point = canonicalize_disk_boundary_image(
                base_point, np.ones(1, dtype=bool)
            )
            base_sphere_point = disk_to_hemisphere(base_point)[0]
        located = self.base_transport.locate_hemisphere(base_sphere_point)
        return DiskMappedPoint(
            native_face_index=located.native_face_index,
            native_barycentric=located.native_barycentric,
            physical_point=located.physical_point,
            planar_point=point,
            spherical_point=spherical_point,
            fan_sector_index=located.fan_sector_index,
            exceptional=located.exceptional,
            stratum=located.stratum,
        )


@dataclass(frozen=True, slots=True)
class VertexSampledDiskGaugeRealization:
    """Certified projective fan rebuilt from exact-gauge vertex samples."""

    canonical_carrier: ExactGaugedDiskCarrier
    uv: np.ndarray = field(repr=False, compare=False)
    certificate: DiskMapCertificate
    carrier: CertifiedDiskHemisphereCarrier
    transport: DiskTransportRecord
    doubled_domain: DoubledDiskDomain
    realization_kind: str
    exact_material_map: bool
    residual_sampling_rule: str
    residual_sample_count: int
    sampled_rms_disk_residual: float
    sampled_maximum_disk_residual: float
    realization_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError(
                "VertexSampledDiskGaugeRealization must be created by its factory"
            )
        if type(self.canonical_carrier) is not ExactGaugedDiskCarrier:
            raise TypeError("sampled realization requires an exact canonical carrier")
        if type(self.carrier) is not CertifiedDiskHemisphereCarrier:
            raise TypeError("sampled carrier must have exact certified carrier type")
        if type(self.transport) is not DiskTransportRecord:
            raise TypeError("sampled transport must have exact transport type")
        if type(self.doubled_domain) is not DoubledDiskDomain:
            raise TypeError("sampled doubled domain must have exact domain type")
        uv = _readonly(self.uv, dtype=np.dtype("<f8"))
        if not np.array_equal(uv, self.canonical_carrier.disk_vertex_samples):
            raise ValueError("sampled realization vertices differ from exact samples")
        if self.certificate.uv_sha256 != disk_uv_digest(uv):
            raise ValueError("sampled realization certificate binding is stale")
        if (
            self.carrier.disk_map_certificate.certificate_sha256
            != self.certificate.certificate_sha256
        ):
            raise ValueError("sampled carrier and certificate are inconsistent")
        if self.transport.carrier.carrier_sha256 != self.carrier.carrier_sha256:
            raise ValueError("sampled transport binding is stale")
        if self.doubled_domain.transport.record_sha256 != self.transport.record_sha256:
            raise ValueError("sampled doubled-domain binding is stale")
        if self.realization_kind != _SAMPLED_REALIZATION_KIND:
            raise ValueError("unknown sampled realization kind")
        if self.exact_material_map is not False:
            raise ValueError(
                "vertex-sampled projective fan cannot claim exact gauge action"
            )
        if self.residual_sampling_rule != _RESIDUAL_SAMPLING_RULE:
            raise ValueError("unknown sampled residual rule")
        if (
            type(self.residual_sample_count) is not int
            or self.residual_sample_count < 1
        ):
            raise ValueError("sampled residual record requires at least one sample")
        for name in (
            "sampled_rms_disk_residual",
            "sampled_maximum_disk_residual",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            self.sampled_rms_disk_residual
            > self.sampled_maximum_disk_residual + np.finfo(np.float64).eps
        ):
            raise ValueError("sampled RMS residual exceeds the sampled maximum")
        expected_digest = _sampled_realization_digest(
            exact_carrier_sha256=self.canonical_carrier.carrier_sha256,
            carrier_sha256=self.carrier.carrier_sha256,
            certificate_sha256=self.certificate.certificate_sha256,
            doubled_domain_sha256=self.doubled_domain.domain_sha256,
            residual_sample_count=self.residual_sample_count,
            sampled_rms_disk_residual=self.sampled_rms_disk_residual,
            sampled_maximum_disk_residual=self.sampled_maximum_disk_residual,
        )
        if self.realization_sha256 != expected_digest:
            raise ValueError("sampled realization digest is stale")
        object.__setattr__(self, "uv", uv)


def _centering_quadrature_digest(
    *,
    topology_sha256: str,
    base_carrier_sha256: str,
    sector_partition_sha256: str,
    centering_barycenter: np.ndarray,
    center_sequence: np.ndarray,
    order_sequence: tuple[int, ...],
    center_discrepancies: tuple[float, ...],
    optimizer_gradient_residuals: tuple[float, ...],
    frechet_objective_sequence: tuple[float, ...],
    optimizer_iteration_counts: tuple[int, ...],
    logical_node_counts: tuple[int, ...],
    required_consecutive_convergences: int,
    center_tolerance: float,
    maximum_order: int,
    maximum_batch_node_count: int,
    peak_batch_node_count: int,
    sector_piece_count: int,
    total_physical_area: float,
) -> str:
    payload = {
        "base_carrier_sha256": base_carrier_sha256,
        "boundary_power": _CENTERING_BOUNDARY_POWER,
        "center_discrepancies": [value.hex() for value in center_discrepancies],
        "center_tolerance": center_tolerance.hex(),
        "centering_barycenter": [float(value).hex() for value in centering_barycenter],
        "center_sequence_sha256": _canonical_array_sha256(
            center_sequence,
            dtype=np.dtype("<f8"),
        ),
        "continuum_integration_exact": False,
        "convergence_statement": _CENTERING_CONVERGENCE_STATEMENT,
        "logical_node_counts": list(logical_node_counts),
        "maximum_batch_node_count": maximum_batch_node_count,
        "maximum_order": maximum_order,
        "optimizer_gradient_residuals": [
            value.hex() for value in optimizer_gradient_residuals
        ],
        "frechet_objective_sequence": [
            value.hex() for value in frechet_objective_sequence
        ],
        "optimizer_iteration_counts": list(optimizer_iteration_counts),
        "order_sequence": list(order_sequence),
        "peak_batch_node_count": peak_batch_node_count,
        "quadrature_rule": _CENTERING_QUADRATURE_RULE,
        "required_consecutive_convergences": required_consecutive_convergences,
        "retained_node_count": 0,
        "sector_partition_sha256": sector_partition_sha256,
        "sector_piece_count": sector_piece_count,
        "topology_sha256": topology_sha256,
        "total_physical_area": total_physical_area.hex(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(
        b"physical-area-centering-quadrature/v1\0" + encoded
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class PhysicalAreaCenteringQuadratureEvidence:
    """Compact order-doubling evidence for a numerical physical-area center."""

    topology_sha256: str
    base_carrier_sha256: str
    sector_partition_sha256: str
    centering_barycenter: np.ndarray = field(repr=False, compare=False)
    center_sequence: np.ndarray = field(repr=False, compare=False)
    quadrature_rule: str
    boundary_power: int
    order_sequence: tuple[int, ...]
    center_discrepancies: tuple[float, ...]
    optimizer_gradient_residuals: tuple[float, ...]
    frechet_objective_sequence: tuple[float, ...]
    optimizer_iteration_counts: tuple[int, ...]
    logical_node_counts: tuple[int, ...]
    required_consecutive_convergences: int
    center_tolerance: float
    maximum_order: int
    maximum_batch_node_count: int
    peak_batch_node_count: int
    sector_piece_count: int
    total_physical_area: float
    retained_node_count: int
    converged: bool
    continuum_integration_exact: bool
    convergence_statement: str
    evidence_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError(
                "PhysicalAreaCenteringQuadratureEvidence must be created by its factory"
            )
        center = _readonly(self.centering_barycenter, dtype=np.dtype("<f8"))
        center_sequence = _readonly(self.center_sequence, dtype=np.dtype("<f8"))
        object.__setattr__(self, "centering_barycenter", center)
        object.__setattr__(self, "center_sequence", center_sequence)
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Deterministically replay the convergence record and its digest."""

        center = _readonly(self.centering_barycenter, dtype=np.dtype("<f8"))
        center_sequence = _readonly(self.center_sequence, dtype=np.dtype("<f8"))
        if (
            center.shape != (2,)
            or not np.isfinite(center).all()
            or float(np.dot(center, center)) >= 1.0
        ):
            raise ValueError("quadrature center must lie in the open unit disk")
        if self.quadrature_rule != _CENTERING_QUADRATURE_RULE:
            raise ValueError("unknown physical-area centering quadrature rule")
        if self.boundary_power != _CENTERING_BOUNDARY_POWER:
            raise ValueError("quadrature boundary transform is inconsistent")
        if len(self.order_sequence) < 2 or any(
            type(value) is not int or value < 2 for value in self.order_sequence
        ):
            raise ValueError("quadrature requires at least two valid orders")
        if (
            center_sequence.shape != (len(self.order_sequence), 2)
            or not np.isfinite(center_sequence).all()
            or np.any(np.einsum("ij,ij->i", center_sequence, center_sequence) >= 1.0)
            or not np.array_equal(center_sequence[-1], center)
        ):
            raise ValueError("quadrature center sequence is inconsistent")
        if any(
            second != 2 * first
            for first, second in zip(
                self.order_sequence,
                self.order_sequence[1:],
            )
        ):
            raise ValueError("quadrature orders must form a doubling sequence")
        if (
            len(self.center_discrepancies) != len(self.order_sequence) - 1
            or len(self.optimizer_gradient_residuals) != len(self.order_sequence)
            or len(self.frechet_objective_sequence) != len(self.order_sequence)
            or len(self.optimizer_iteration_counts) != len(self.order_sequence)
            or len(self.logical_node_counts) != len(self.order_sequence)
        ):
            raise ValueError("quadrature convergence vectors are inconsistent")
        if (
            self.required_consecutive_convergences
            != _CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES
            or len(self.center_discrepancies) < self.required_consecutive_convergences
        ):
            raise ValueError("quadrature convergence count is insufficient")
        observed_discrepancies = np.linalg.norm(
            np.diff(center_sequence, axis=0),
            axis=1,
        )
        if not np.array_equal(
            observed_discrepancies,
            np.asarray(self.center_discrepancies, dtype=np.float64),
        ):
            raise ValueError("quadrature center discrepancies are stale")
        if any(
            not math.isfinite(value) or value < 0.0
            for value in (
                *self.center_discrepancies,
                *self.optimizer_gradient_residuals,
                *self.frechet_objective_sequence,
            )
        ):
            raise ValueError("quadrature residuals must be finite and nonnegative")
        if any(
            type(value) is not int or value < 1
            for value in self.optimizer_iteration_counts
        ):
            raise ValueError("quadrature optimizer iteration counts are invalid")
        if (
            not math.isfinite(self.center_tolerance)
            or self.center_tolerance <= 0.0
            or self.maximum_order < self.order_sequence[-1]
            or self.maximum_batch_node_count < self.maximum_order**2
            or self.peak_batch_node_count < 1
            or self.peak_batch_node_count > self.maximum_batch_node_count
            or self.sector_piece_count < 1
            or not math.isfinite(self.total_physical_area)
            or self.total_physical_area <= 0.0
        ):
            raise ValueError("quadrature scalar evidence is invalid")
        if any(
            count != self.sector_piece_count * order**2
            for count, order in zip(
                self.logical_node_counts,
                self.order_sequence,
                strict=True,
            )
        ):
            raise ValueError("quadrature logical node counts are inconsistent")
        if (
            self.retained_node_count != 0
            or self.converged is not True
            or self.continuum_integration_exact is not False
            or self.convergence_statement != _CENTERING_CONVERGENCE_STATEMENT
            or any(
                value > self.center_tolerance
                for value in self.center_discrepancies[
                    -self.required_consecutive_convergences :
                ]
            )
        ):
            raise ValueError("quadrature claim exceeds its numerical evidence")
        expected = _centering_quadrature_digest(
            topology_sha256=self.topology_sha256,
            base_carrier_sha256=self.base_carrier_sha256,
            sector_partition_sha256=self.sector_partition_sha256,
            centering_barycenter=center,
            center_sequence=center_sequence,
            order_sequence=self.order_sequence,
            center_discrepancies=self.center_discrepancies,
            optimizer_gradient_residuals=self.optimizer_gradient_residuals,
            frechet_objective_sequence=self.frechet_objective_sequence,
            optimizer_iteration_counts=self.optimizer_iteration_counts,
            logical_node_counts=self.logical_node_counts,
            required_consecutive_convergences=(self.required_consecutive_convergences),
            center_tolerance=self.center_tolerance,
            maximum_order=self.maximum_order,
            maximum_batch_node_count=self.maximum_batch_node_count,
            peak_batch_node_count=self.peak_batch_node_count,
            sector_piece_count=self.sector_piece_count,
            total_physical_area=self.total_physical_area,
        )
        if self.evidence_sha256 != expected:
            raise ValueError("physical-area centering evidence digest is stale")
        object.__setattr__(self, "centering_barycenter", center)
        object.__setattr__(self, "center_sequence", center_sequence)

    def validate_final_fit(self, centering: HyperbolicAreaCentering) -> None:
        """Bind the retained final optimizer state to its centering record."""

        self.validate_integrity()
        if type(centering) is not HyperbolicAreaCentering:
            raise TypeError("final centering fit has the wrong record type")
        centering.validate_integrity()
        if (
            centering.centering_measure
            != "physical_area_hyperbolic_frechet_numerical_quadrature"
            or len(centering.centered_points) != 0
            or len(centering.normalized_weights) != 0
            or not np.array_equal(
                centering.barycenter,
                self.centering_barycenter,
            )
            or centering.iteration_count != self.optimizer_iteration_counts[-1]
            or centering.hyperbolic_gradient_residual
            != self.optimizer_gradient_residuals[-1]
            or centering.frechet_objective != self.frechet_objective_sequence[-1]
        ):
            raise ValueError(
                "final centering fit does not replay from quadrature evidence"
            )


@dataclass(frozen=True, slots=True)
class CertifiedDiskSphereAtlas:
    """Certified exact carrier plus a separately labeled sampled realization."""

    state: DiskAtlasState
    topology: DiskTopologyCertificate
    selection: CertifiedDiskCandidateSelection
    centering: HyperbolicAreaCentering
    centering_quadrature: PhysicalAreaCenteringQuadratureEvidence
    phase: LandmarkDiskPhase
    phase_source_evidence: LandmarkDiskPhaseSourceEvidence
    gauge_certificate: PointCircleGaugeCertificate
    canonical_carrier: ExactGaugedDiskCarrier
    vertex_sampled_realization: VertexSampledDiskGaugeRealization | None
    base_disk_vertex_samples: np.ndarray = field(repr=False, compare=False)
    centered_vertex_samples: np.ndarray = field(repr=False, compare=False)
    material_quadrature_face_indices: np.ndarray = field(repr=False, compare=False)
    material_quadrature_barycentric: np.ndarray = field(repr=False, compare=False)
    material_quadrature_base_disk_points: np.ndarray = field(
        repr=False,
        compare=False,
    )
    material_quadrature_gauged_disk_points: np.ndarray = field(
        repr=False,
        compare=False,
    )
    material_quadrature_physical_weights: np.ndarray = field(
        repr=False,
        compare=False,
    )
    has_anatomical_address: bool
    gauge_statement: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError("CertifiedDiskSphereAtlas must be created by its factory")
        if type(self.canonical_carrier) is not ExactGaugedDiskCarrier:
            raise TypeError("atlas canonical carrier has the wrong type")
        if type(self.gauge_certificate) is not PointCircleGaugeCertificate:
            raise TypeError("atlas point-circle gauge has the wrong type")
        if (
            type(self.centering_quadrature)
            is not PhysicalAreaCenteringQuadratureEvidence
        ):
            raise TypeError("atlas centering quadrature has the wrong type")
        self.centering_quadrature.validate_integrity()
        self.centering.validate_integrity()
        if type(self.phase_source_evidence) is not LandmarkDiskPhaseSourceEvidence:
            raise TypeError("atlas phase source evidence has the wrong type")
        if self.vertex_sampled_realization is not None and (
            type(self.vertex_sampled_realization)
            is not VertexSampledDiskGaugeRealization
        ):
            raise TypeError("atlas sampled realization has the wrong type")
        base_disk = _readonly(
            self.base_disk_vertex_samples,
            dtype=np.dtype("<f8"),
        )
        centered = _readonly(
            self.centered_vertex_samples,
            dtype=np.dtype("<f8"),
        )
        expected_shape = (
            self.topology.vertex_count,
            2,
        )
        if base_disk.shape != expected_shape or centered.shape != expected_shape:
            raise ValueError("atlas vertex samples do not match native topology")
        self.phase_source_evidence.validate_subject_binding(centered)
        if self.phase is not self.phase_source_evidence.phase:
            raise ValueError("atlas phase does not bind its source evidence")
        if (
            self.canonical_carrier.base_carrier.disk_map_certificate.uv_sha256
            != self.selection.selected_certificate.uv_sha256
        ):
            raise ValueError("base carrier does not bind the selected disk candidate")
        if (
            self.canonical_carrier.topology.certificate_sha256
            != self.topology.certificate_sha256
        ):
            raise ValueError("canonical carrier does not bind the atlas topology")
        if (
            self.centering_quadrature.topology_sha256
            != self.topology.certificate_sha256
            or self.centering_quadrature.base_carrier_sha256
            != self.canonical_carrier.base_carrier.carrier_sha256
            or not np.array_equal(
                self.centering_quadrature.centering_barycenter,
                self.centering.barycenter,
            )
        ):
            raise ValueError("atlas centering quadrature binding is stale")
        require_matching_point_circle_gauge(
            self.gauge_certificate,
            topology_sha256=self.topology.certificate_sha256,
            base_carrier_sha256=self.canonical_carrier.base_carrier.carrier_sha256,
            canonical_carrier_sha256=self.canonical_carrier.carrier_sha256,
            centering_evidence=self.centering_quadrature,
            boundary_disk_points=self.canonical_carrier.disk_vertex_samples[
                np.asarray(self.topology.boundary_loop, dtype=np.int64)
            ],
            centering=self.centering,
            phase_evidence=self.phase_source_evidence,
        )
        if not np.array_equal(
            self.gauge_certificate.center,
            self.centering.barycenter,
        ):
            raise ValueError("atlas point-circle center binding is stale")
        if self.vertex_sampled_realization is not None:
            if (
                self.vertex_sampled_realization.canonical_carrier.carrier_sha256
                != self.canonical_carrier.carrier_sha256
            ):
                raise ValueError(
                    "sampled realization does not bind the canonical carrier"
                )
        expected_base = hemisphere_to_disk(
            self.canonical_carrier.base_carrier.hemisphere_vertices
        )
        if not np.allclose(base_disk, expected_base, atol=5e-15, rtol=0.0):
            raise ValueError("base disk vertex samples are stale")
        expected_centered = apply_disk_automorphism(
            base_disk,
            center=self.centering.barycenter,
        )
        if not np.allclose(centered, expected_centered, atol=5e-15, rtol=0.0):
            raise ValueError("centered disk vertex samples are stale")
        if self.vertex_sampled_realization is not None:
            if not np.array_equal(
                self.canonical_carrier.disk_vertex_samples,
                self.vertex_sampled_realization.uv,
            ):
                raise ValueError(
                    "sampled realization does not use exact-gauge vertex samples"
                )
        if not np.allclose(
            self.canonical_carrier.center,
            self.centering.barycenter,
            atol=0.0,
            rtol=0.0,
        ) or self.canonical_carrier.phase != _phase_value(self.phase):
            raise ValueError("canonical carrier gauge record is stale")
        if self.has_anatomical_address:
            raise ValueError(
                "carrier gauge evidence cannot establish anatomical address"
            )
        phase_fixed = self.phase.state is DiskPhaseState.FIXED
        expected_state = (
            DiskAtlasState.CERTIFIED_PHASE_FIXED_NO_ADDRESS
            if phase_fixed
            else DiskAtlasState.CERTIFIED_RESIDUAL_PHASE_ORBIT
        )
        if self.state is not expected_state:
            raise ValueError("atlas state disagrees with its residual gauge")
        expected_statement = (
            "coordinate_phase_fixed; anatomical_address_requires_heldout_validation"
            if phase_fixed
            else "hyperbolically_centered_with_residual_SO2_orbit"
        )
        if self.gauge_statement != expected_statement:
            raise ValueError("atlas gauge statement is inconsistent")
        face_indices = _readonly(
            self.material_quadrature_face_indices,
            dtype=np.dtype("<i8"),
        )
        barycentric = _readonly(
            self.material_quadrature_barycentric,
            dtype=np.dtype("<f8"),
        )
        base_points = _readonly(
            self.material_quadrature_base_disk_points,
            dtype=np.dtype("<f8"),
        )
        gauged_points = _readonly(
            self.material_quadrature_gauged_disk_points,
            dtype=np.dtype("<f8"),
        )
        weights = _readonly(
            self.material_quadrature_physical_weights,
            dtype=np.dtype("<f8"),
        )
        sample_count = 3 * self.topology.face_count
        if (
            face_indices.shape != (sample_count,)
            or barycentric.shape != (sample_count, 3)
            or base_points.shape != (sample_count, 2)
            or gauged_points.shape != (sample_count, 2)
            or weights.shape != (sample_count,)
            or np.any(weights <= 0.0)
        ):
            raise ValueError("material quadrature record is incomplete")
        expected_gauged = apply_disk_automorphism(
            base_points,
            center=self.centering.barycenter,
            phase=_phase_value(self.phase),
        )
        if not np.allclose(expected_gauged, gauged_points, atol=5e-13, rtol=0.0):
            raise ValueError("material quadrature does not follow the analytic gauge")
        if self.vertex_sampled_realization is not None:
            realized_points = _evaluate_sampled_disk_points(
                self.vertex_sampled_realization.transport,
                face_indices,
                barycentric,
            )
            residuals = np.linalg.norm(gauged_points - realized_points, axis=1)
            observed_rms = float(np.sqrt(np.mean(np.square(residuals))))
            observed_maximum = float(np.max(residuals, initial=0.0))
            if not math.isclose(
                observed_rms,
                self.vertex_sampled_realization.sampled_rms_disk_residual,
                rel_tol=0.0,
                abs_tol=4.0 * np.finfo(np.float64).eps,
            ) or not math.isclose(
                observed_maximum,
                self.vertex_sampled_realization.sampled_maximum_disk_residual,
                rel_tol=0.0,
                abs_tol=4.0 * np.finfo(np.float64).eps,
            ):
                raise ValueError("sampled realization residual evidence is stale")
        object.__setattr__(self, "base_disk_vertex_samples", base_disk)
        object.__setattr__(self, "centered_vertex_samples", centered)
        object.__setattr__(self, "material_quadrature_face_indices", face_indices)
        object.__setattr__(self, "material_quadrature_barycentric", barycentric)
        object.__setattr__(
            self,
            "material_quadrature_base_disk_points",
            base_points,
        )
        object.__setattr__(
            self,
            "material_quadrature_gauged_disk_points",
            gauged_points,
        )
        object.__setattr__(self, "material_quadrature_physical_weights", weights)

    @property
    def phase_fixed(self) -> bool:
        """Whether the residual coordinate phase has been selected."""

        return self.phase.state is DiskPhaseState.FIXED

    @property
    def base_carrier(self) -> CertifiedDiskHemisphereCarrier:
        """Certified ungauged fan used by the exact carrier."""

        return self.canonical_carrier.base_carrier

    @property
    def base_transport(self) -> DiskTransportRecord:
        """Native transport for the certified ungauged fan."""

        return self.canonical_carrier.base_transport

    @property
    def vertex_sampled_uv(self) -> np.ndarray:
        """Vertex samples of the exact gauge; not the exact material map."""

        return self._require_vertex_sampled_realization().uv

    @property
    def base_disk_uv(self) -> np.ndarray:
        """Compatibility alias for base disk vertex samples."""

        return self.base_disk_vertex_samples

    @property
    def centered_uv(self) -> np.ndarray:
        """Compatibility alias for centered disk vertex samples."""

        return self.centered_vertex_samples

    @property
    def final_uv(self) -> np.ndarray:
        """Compatibility alias for the lossy vertex-sampled realization."""

        return self._require_vertex_sampled_realization().uv

    @property
    def final_certificate(self) -> DiskMapCertificate:
        """Certificate for the vertex-sampled realization only."""

        return self._require_vertex_sampled_realization().certificate

    @property
    def carrier(self) -> CertifiedDiskHemisphereCarrier:
        """Compatibility alias for the sampled projective-fan approximation."""

        return self._require_vertex_sampled_realization().carrier

    @property
    def transport(self) -> DiskTransportRecord:
        """Compatibility alias for sampled-realization transport."""

        return self._require_vertex_sampled_realization().transport

    @property
    def doubled_domain(self) -> DoubledDiskDomain:
        """Compatibility alias for the sampled-realization doubled domain."""

        return self._require_vertex_sampled_realization().doubled_domain

    def _require_vertex_sampled_realization(
        self,
    ) -> VertexSampledDiskGaugeRealization:
        realization = self.vertex_sampled_realization
        if realization is None:
            raise RuntimeError(
                "this exact atlas was built without the optional "
                "vertex-sampled surrogate"
            )
        return realization

    def evaluate_base_disk(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the certified pre-gauge carrier in the complete unit disk."""

        return self.canonical_carrier.evaluate_base_disk(
            native_face_index,
            native_barycentric,
        )

    def evaluate_disk(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the analytic gauge on one fixed material point."""

        return self.canonical_carrier.evaluate_native(
            native_face_index,
            native_barycentric,
        )

    def evaluate_spherical_metric(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
        *,
        allow_exceptional_trace: bool = False,
    ) -> DiskSphericalMetricSample:
        """Evaluate the exact differential of the canonical carrier."""

        return self.canonical_carrier.evaluate_spherical_metric(
            native_face_index,
            native_barycentric,
            allow_exceptional_trace=allow_exceptional_trace,
        )


@dataclass(frozen=True, slots=True)
class _CenteringSectorPartition:
    planar_triangles: np.ndarray = field(repr=False, compare=False)
    sector_indices: np.ndarray = field(repr=False, compare=False)
    physical_areas: np.ndarray = field(repr=False, compare=False)
    boundary_modes: np.ndarray = field(repr=False, compare=False)
    total_physical_area: float
    partition_sha256: str

    def __post_init__(self) -> None:
        triangles = _readonly(self.planar_triangles, dtype=np.dtype("<f8"))
        sectors = _readonly(self.sector_indices, dtype=np.dtype("<i8"))
        areas = _readonly(self.physical_areas, dtype=np.dtype("<f8"))
        modes = _readonly(self.boundary_modes, dtype=np.dtype("i1"))
        count = len(triangles)
        if (
            triangles.shape != (count, 3, 2)
            or sectors.shape != (count,)
            or areas.shape != (count,)
            or modes.shape != (count,)
            or count == 0
            or not np.isfinite(triangles).all()
            or not np.isfinite(areas).all()
            or np.any(areas <= 0.0)
            or np.any((modes < 0) | (modes > 2))
        ):
            raise ValueError("centering sector partition is invalid")
        observed_total = math.fsum(float(value) for value in areas)
        closure_tolerance = (
            512.0 * np.finfo(np.float64).eps * max(1.0, self.total_physical_area)
        )
        if not math.isclose(
            observed_total,
            self.total_physical_area,
            rel_tol=0.0,
            abs_tol=closure_tolerance,
        ):
            raise ArithmeticError("centering sector pieces do not close physical area")
        expected_digest = hashlib.sha256(
            b"centering-sector-partition/v1\0"
            + _canonical_array_sha256(
                triangles,
                dtype=np.dtype("<f8"),
            ).encode("ascii")
            + _canonical_array_sha256(
                sectors,
                dtype=np.dtype("<i8"),
            ).encode("ascii")
            + _canonical_array_sha256(
                areas,
                dtype=np.dtype("<f8"),
            ).encode("ascii")
            + _canonical_array_sha256(
                modes,
                dtype=np.dtype("i1"),
            ).encode("ascii")
        ).hexdigest()
        if self.partition_sha256 != expected_digest:
            raise ValueError("centering sector partition digest is stale")
        object.__setattr__(self, "planar_triangles", triangles)
        object.__setattr__(self, "sector_indices", sectors)
        object.__setattr__(self, "physical_areas", areas)
        object.__setattr__(self, "boundary_modes", modes)


def _normalize_positive_weights_to_total(
    raw_weights: np.ndarray,
    total_weight: float,
) -> np.ndarray:
    weights = np.asarray(raw_weights, dtype=np.float64)
    if (
        weights.ndim != 1
        or len(weights) == 0
        or not np.isfinite(weights).all()
        or np.any(weights <= 0.0)
        or not math.isfinite(total_weight)
        or total_weight <= 0.0
    ):
        raise ValueError("positive weight normalization received invalid inputs")
    observed = math.fsum(float(value) for value in weights)
    normalized = np.ascontiguousarray(weights * (total_weight / observed))
    correction_index = int(np.argmax(normalized))
    normalized[correction_index] += total_weight - math.fsum(
        float(value) for value in normalized
    )
    allowed = 512.0 * np.finfo(np.float64).eps * max(1.0, total_weight)
    if (
        not np.isfinite(normalized).all()
        or np.any(normalized <= 0.0)
        or not math.isclose(
            math.fsum(float(value) for value in normalized),
            total_weight,
            rel_tol=0.0,
            abs_tol=allowed,
        )
    ):
        raise ArithmeticError("positive weights cannot be normalized to total")
    return normalized


def _build_centering_sector_partition(
    transport: DiskTransportRecord,
) -> _CenteringSectorPartition:
    transport.validate_integrity()
    fan = transport.carrier.reconstruct_fan()
    native_faces = transport.carrier.source_faces
    planar_faces = transport.carrier.uv[native_faces]
    centroids = np.mean(planar_faces, axis=1)
    vectors = centroids - fan.center
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    relative = np.mod(angles - fan._planar_ray_base, 2.0 * np.pi)
    candidates = (
        np.searchsorted(fan._planar_ray_breaks, relative, side="right") - 1
    ) % fan.sector_count
    candidate_inverse = fan._planar_inverse_edges[candidates]
    edge_weights = np.einsum(
        "fab,fkb->fka",
        candidate_inverse,
        planar_faces - fan.center,
    )
    fan_barycentric = np.concatenate(
        (
            (1.0 - np.sum(edge_weights, axis=2))[..., None],
            edge_weights,
        ),
        axis=2,
    )
    containment_tolerance = 2048.0 * np.finfo(np.float64).eps
    single_sector = np.all(fan_barycentric >= -containment_tolerance, axis=(1, 2))
    single_sector &= np.linalg.norm(vectors, axis=1) > containment_tolerance

    pieces: list[np.ndarray] = []
    sectors: list[int] = []
    physical_areas: list[float] = []
    modes: list[int] = []
    for face_index, planar_triangle in enumerate(planar_faces):
        if single_sector[face_index]:
            face_pieces = planar_triangle[None, :, :]
            face_sectors = np.asarray([candidates[face_index]], dtype=np.int64)
        else:
            face_pieces, face_sectors = (
                _disk_transport_module._sector_resolved_face_triangles(
                    fan,
                    planar_triangle,
                )
            )
        planar_area = float(transport.planar_face_areas[face_index])
        physical_scale = float(transport.physical_face_areas[face_index]) / planar_area
        for raw_piece, sector_value in zip(
            face_pieces,
            face_sectors,
            strict=True,
        ):
            piece = np.asarray(raw_piece, dtype=np.float64)
            sector = int(sector_value)
            local_edges = (piece - fan.center) @ fan._planar_inverse_edges[sector].T
            center_weights = 1.0 - np.sum(local_edges, axis=1)
            boundary_tolerance = 4096.0 * np.finfo(np.float64).eps
            boundary = np.abs(center_weights) <= boundary_tolerance
            boundary_count = int(np.count_nonzero(boundary))
            if boundary_count >= 2:
                interior_vertex = int(np.argmax(center_weights))
                if center_weights[interior_vertex] <= boundary_tolerance:
                    raise ArithmeticError(
                        "positive sector piece lies entirely on the fan boundary"
                    )
                piece = np.roll(piece, -interior_vertex, axis=0)
                mode = 1
            elif boundary_count == 1:
                boundary_vertex = int(np.flatnonzero(boundary)[0])
                piece = np.roll(piece, -boundary_vertex, axis=0)
                mode = 2
            else:
                mode = 0
            piece_area = 0.5 * abs(
                float(_cross_2d(piece[1] - piece[0], piece[2] - piece[0]))
            )
            if not math.isfinite(piece_area) or piece_area <= 0.0:
                raise ArithmeticError("centering sector piece has nonpositive area")
            pieces.append(piece)
            sectors.append(sector)
            physical_areas.append(physical_scale * piece_area)
            modes.append(mode)

    triangle_array = np.asarray(pieces, dtype=np.float64)
    sector_array = np.asarray(sectors, dtype=np.int64)
    area_array = _normalize_positive_weights_to_total(
        np.asarray(physical_areas, dtype=np.float64),
        float(transport.physical_area_total),
    )
    mode_array = np.asarray(modes, dtype=np.int8)
    partition_digest = hashlib.sha256(
        b"centering-sector-partition/v1\0"
        + _canonical_array_sha256(
            triangle_array,
            dtype=np.dtype("<f8"),
        ).encode("ascii")
        + _canonical_array_sha256(
            sector_array,
            dtype=np.dtype("<i8"),
        ).encode("ascii")
        + _canonical_array_sha256(
            area_array,
            dtype=np.dtype("<f8"),
        ).encode("ascii")
        + _canonical_array_sha256(
            mode_array,
            dtype=np.dtype("i1"),
        ).encode("ascii")
    ).hexdigest()
    return _CenteringSectorPartition(
        planar_triangles=triangle_array,
        sector_indices=sector_array,
        physical_areas=area_array,
        boundary_modes=mode_array,
        total_physical_area=float(transport.physical_area_total),
        partition_sha256=partition_digest,
    )


def _duffy_quadrature_rule(
    order: int,
    *,
    boundary_mode: int,
) -> tuple[np.ndarray, np.ndarray]:
    return _sector_duffy_rule(
        order,
        boundary_mode=boundary_mode,
        boundary_power=_CENTERING_BOUNDARY_POWER,
    )


def _centering_batch_factory(
    partition: _CenteringSectorPartition,
    transport: DiskTransportRecord,
    *,
    order: int,
    maximum_batch_node_count: int,
):
    fan = transport.carrier.reconstruct_fan()
    rules = {
        mode: _duffy_quadrature_rule(order, boundary_mode=mode) for mode in (0, 1, 2)
    }
    nodes_per_piece = order**2
    pieces_per_batch = max(1, maximum_batch_node_count // nodes_per_piece)
    peak_batch = 0
    for mode in (0, 1, 2):
        count = int(np.count_nonzero(partition.boundary_modes == mode))
        if count:
            peak_batch = max(peak_batch, min(count, pieces_per_batch) * nodes_per_piece)

    def batches():
        for mode in (0, 1, 2):
            selected = np.flatnonzero(partition.boundary_modes == mode)
            if len(selected) == 0:
                continue
            barycentric, normalized_weights = rules[mode]
            for start in range(0, len(selected), pieces_per_batch):
                piece_indices = selected[start : start + pieces_per_batch]
                triangles = partition.planar_triangles[piece_indices]
                planar_points = np.einsum(
                    "qi,tij->tqj",
                    barycentric,
                    triangles,
                ).reshape(-1, 2)
                sector_indices = np.repeat(
                    partition.sector_indices[piece_indices],
                    nodes_per_piece,
                )
                spherical_points = _disk_transport_module._sector_forward_unchecked(
                    fan,
                    planar_points,
                    sector_indices,
                )
                disk_points = hemisphere_to_disk(spherical_points)
                physical_weights = np.repeat(
                    partition.physical_areas[piece_indices],
                    nodes_per_piece,
                ) * np.tile(normalized_weights, len(piece_indices))
                yield disk_points, physical_weights

    return batches, peak_batch


def orient_disk_by_curvature(atlas: CertifiedDiskSphereAtlas) -> CurvatureMeridian:
    """Place a certified disk on a spherical cap using its native wall alone.

    Integrate across the carrier's fan sectors over the full native wall.
    Require two successive quadrature orders to agree within 0.05 degrees
    in frame angle and 2e-5 in center displacement in the unit ball.
    """
    if atlas.phase_fixed:
        raise ValueError("curvature meridian requires a disk without landmark phase")
    carrier = atlas.canonical_carrier
    base = atlas.base_carrier
    masses = angular_deficit_curvature_masses(
        base.source_vertices,
        base.source_faces,
        boundary_policy="boundary_trimmed",
    )
    vertices = disk_to_hemisphere(carrier.disk_vertex_samples)
    partition = _build_centering_sector_partition(atlas.base_transport)
    north = np.array([0.0, 0.0, 1.0])
    frame_tolerance = 2.0 * math.sqrt(2.0) * math.sin(math.radians(0.05) / 2.0)
    previous = None
    for order in (4, 5, 8, 12, 16, 24):
        quadrature, _ = _centering_batch_factory(
            partition,
            atlas.base_transport,
            order=order,
            maximum_batch_node_count=_CENTERING_DEFAULT_MAXIMUM_BATCH_NODES,
        )

        def sphere_batches():
            for disk, weights in quadrature():
                canonical = apply_disk_automorphism(
                    disk,
                    center=carrier.center,
                    phase=carrier.phase,
                )
                yield disk_to_hemisphere(canonical), weights

        placement = _fit_from_area_batches(sphere_batches, vertices, masses, north)
        if previous is not None:
            frame_displacement = np.linalg.norm(
                np.asarray(placement.frame) - np.asarray(previous.frame)
            )
            center_displacement = math.dist(placement.boost, previous.boost)
            if frame_displacement <= frame_tolerance and center_displacement <= 2e-5:
                return placement
        previous = placement
    raise CurvatureMeridianError(
        "curvature meridian did not converge under area quadrature"
    )


def _positive_real(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive")
    return result


def _positive_integer(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _fit_physical_area_centering_quadrature(
    topology: DiskTopologyCertificate,
    transport: DiskTransportRecord,
    *,
    center_tolerance: float,
    initial_order: int,
    maximum_order: int,
    maximum_batch_node_count: int,
) -> tuple[HyperbolicAreaCentering, PhysicalAreaCenteringQuadratureEvidence]:
    tolerance = _positive_real(center_tolerance, name="centering quadrature tolerance")
    first_order = _positive_integer(
        initial_order,
        name="centering quadrature initial order",
    )
    last_order = _positive_integer(
        maximum_order,
        name="centering quadrature maximum order",
    )
    batch_limit = _positive_integer(
        maximum_batch_node_count,
        name="centering quadrature maximum batch nodes",
    )
    if first_order < 2 or last_order < 2 * first_order:
        raise ValueError(
            "centering quadrature requires two or more orders in a doubling sequence"
        )
    if batch_limit < last_order**2:
        raise ValueError(
            "centering quadrature batch budget must hold one maximum-order piece"
        )

    partition = _build_centering_sector_partition(transport)
    fits: list[HyperbolicAreaCentering] = []
    orders: list[int] = []
    discrepancies: list[float] = []
    gradient_residuals: list[float] = []
    frechet_objectives: list[float] = []
    optimizer_iteration_counts: list[int] = []
    logical_node_counts: list[int] = []
    peak_batch_node_count = 0
    order = first_order
    while order <= last_order:
        batch_factory, peak_batch = _centering_batch_factory(
            partition,
            transport,
            order=order,
            maximum_batch_node_count=batch_limit,
        )
        fit = fit_hyperbolic_area_centering_streaming(
            batch_factory,
            total_weight=partition.total_physical_area,
            tolerance=1.0e-12,
        )
        fits.append(fit)
        orders.append(order)
        gradient_residuals.append(fit.hyperbolic_gradient_residual)
        frechet_objectives.append(fit.frechet_objective)
        optimizer_iteration_counts.append(fit.iteration_count)
        logical_node_counts.append(len(partition.planar_triangles) * order**2)
        peak_batch_node_count = max(peak_batch_node_count, peak_batch)
        if len(fits) >= 2:
            discrepancy = float(
                np.linalg.norm(fits[-1].barycenter - fits[-2].barycenter)
            )
            discrepancies.append(discrepancy)
            if len(
                discrepancies
            ) >= _CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES and all(
                value <= tolerance
                for value in discrepancies[
                    -_CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES:
                ]
            ):
                break
        order *= 2

    if len(discrepancies) < _CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES or any(
        value > tolerance
        for value in discrepancies[-_CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES:]
    ):
        raise PhysicalAreaCenteringQuadratureError(
            final_order=orders[-1],
            center_discrepancy=(math.inf if not discrepancies else discrepancies[-1]),
            center_tolerance=tolerance,
        )

    final_fit = fits[-1]
    center_sequence = np.asarray(
        [fit.barycenter for fit in fits],
        dtype=np.float64,
    )
    canonical_discrepancies = tuple(
        float(value)
        for value in np.linalg.norm(np.diff(center_sequence, axis=0), axis=1)
    )
    digest = _centering_quadrature_digest(
        topology_sha256=topology.certificate_sha256,
        base_carrier_sha256=transport.carrier.carrier_sha256,
        sector_partition_sha256=partition.partition_sha256,
        centering_barycenter=final_fit.barycenter,
        center_sequence=center_sequence,
        order_sequence=tuple(orders),
        center_discrepancies=canonical_discrepancies,
        optimizer_gradient_residuals=tuple(gradient_residuals),
        frechet_objective_sequence=tuple(frechet_objectives),
        optimizer_iteration_counts=tuple(optimizer_iteration_counts),
        logical_node_counts=tuple(logical_node_counts),
        required_consecutive_convergences=(
            _CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES
        ),
        center_tolerance=tolerance,
        maximum_order=last_order,
        maximum_batch_node_count=batch_limit,
        peak_batch_node_count=peak_batch_node_count,
        sector_piece_count=len(partition.planar_triangles),
        total_physical_area=partition.total_physical_area,
    )
    evidence = PhysicalAreaCenteringQuadratureEvidence(
        topology_sha256=topology.certificate_sha256,
        base_carrier_sha256=transport.carrier.carrier_sha256,
        sector_partition_sha256=partition.partition_sha256,
        centering_barycenter=final_fit.barycenter,
        center_sequence=center_sequence,
        quadrature_rule=_CENTERING_QUADRATURE_RULE,
        boundary_power=_CENTERING_BOUNDARY_POWER,
        order_sequence=tuple(orders),
        center_discrepancies=canonical_discrepancies,
        optimizer_gradient_residuals=tuple(gradient_residuals),
        frechet_objective_sequence=tuple(frechet_objectives),
        optimizer_iteration_counts=tuple(optimizer_iteration_counts),
        logical_node_counts=tuple(logical_node_counts),
        required_consecutive_convergences=(
            _CENTERING_REQUIRED_CONSECUTIVE_CONVERGENCES
        ),
        center_tolerance=tolerance,
        maximum_order=last_order,
        maximum_batch_node_count=batch_limit,
        peak_batch_node_count=peak_batch_node_count,
        sector_piece_count=len(partition.planar_triangles),
        total_physical_area=partition.total_physical_area,
        retained_node_count=0,
        converged=True,
        continuum_integration_exact=False,
        convergence_statement=_CENTERING_CONVERGENCE_STATEMENT,
        evidence_sha256=digest,
        _factory_token=_FACTORY_TOKEN,
    )
    return final_fit, evidence


def _physical_quadrature(
    vertices: np.ndarray,
    faces: np.ndarray,
    transport: DiskTransportRecord,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        ),
        axis=1,
    )
    if not np.isfinite(areas).all() or np.any(areas <= 0.0):
        raise ValueError("physical quadrature requires positive finite face areas")
    barycentric = np.asarray(
        [
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ]
    )
    face_indices = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    barycentric_rows = np.tile(barycentric, (len(faces), 1))
    points = _evaluate_transport_disk_points(
        transport,
        face_indices,
        barycentric_rows,
    )
    weights = np.repeat(areas / 3.0, 3)
    return face_indices, barycentric_rows, points, weights


def _evaluate_transport_disk_points(
    transport: DiskTransportRecord,
    face_indices: np.ndarray,
    barycentric: np.ndarray,
) -> np.ndarray:
    transport.validate_integrity()
    indices = np.asarray(face_indices, dtype=np.int64)
    weights = np.asarray(barycentric, dtype=np.float64)
    if indices.ndim != 1 or weights.shape != (len(indices), 3):
        raise ValueError("batch transport queries have inconsistent shapes")
    if (
        np.any(indices < 0)
        or np.any(indices >= transport.carrier.face_count)
        or not np.isfinite(weights).all()
        or np.any(weights < 0.0)
        or np.any(weights > 1.0)
        or not np.allclose(np.sum(weights, axis=1), 1.0, atol=1e-12, rtol=0.0)
    ):
        raise ValueError("batch transport queries are outside the native faces")
    native_faces = transport.carrier.source_faces[indices]
    planar_points = np.einsum(
        "ni,nij->nj",
        weights,
        transport.carrier.uv[native_faces],
    )
    fan = transport.carrier.reconstruct_fan()
    sectors = fan.planar_sector_indices(planar_points)
    sphere_points = np.asarray(
        fan.forward(planar_points, sector_indices=sectors),
        dtype=np.float64,
    )
    return hemisphere_to_disk(sphere_points)


def _evaluate_sampled_disk_points(
    transport: DiskTransportRecord,
    face_indices: np.ndarray,
    barycentric: np.ndarray,
) -> np.ndarray:
    return _evaluate_transport_disk_points(transport, face_indices, barycentric)


def _boundary_phases(uv: np.ndarray, loop: tuple[int, ...]) -> np.ndarray:
    boundary = uv[np.asarray(loop, dtype=np.int64)]
    complex_boundary = boundary[:, 0] + 1j * boundary[:, 1]
    raw = np.angle(complex_boundary)
    increments = np.mod(np.roll(raw, -1) - raw, 2.0 * np.pi)
    if (
        not np.isfinite(increments).all()
        or np.any(increments <= 64.0 * np.finfo(np.float64).eps)
        or abs(math.fsum(float(value) for value in increments) - 2.0 * np.pi)
        > 4096.0 * np.finfo(np.float64).eps
    ):
        raise ArithmeticError("certified boundary phase lift is unresolved")
    phases = np.empty(len(loop), dtype=np.float64)
    phases[0] = raw[0]
    phases[1:] = raw[0] + np.cumsum(increments[:-1])
    return phases


def build_disk_sphere_atlas(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    include_bff: bool = True,
    include_double_cover: bool = True,
    include_slim: bool = True,
    include_vertex_sampled_realization: bool = True,
    landmark_vertex_indices: np.ndarray | None = None,
    reference_landmarks: np.ndarray | None = None,
    maximum_candidate_pairs: int = 10_000_000,
    centering_quadrature_tolerance: float = _CENTERING_DEFAULT_TOLERANCE,
    centering_quadrature_initial_order: int = _CENTERING_DEFAULT_INITIAL_ORDER,
    centering_quadrature_maximum_order: int = _CENTERING_DEFAULT_MAXIMUM_ORDER,
    centering_quadrature_maximum_batch_nodes: int = (
        _CENTERING_DEFAULT_MAXIMUM_BATCH_NODES
    ),
) -> CertifiedDiskSphereAtlas:
    """Build the certified hemisphere carrier and state its remaining address orbit."""

    stage = DiskSphereAtlasFailureKind.TOPOLOGY
    try:
        if type(include_vertex_sampled_realization) is not bool:
            raise TypeError("include_vertex_sampled_realization must be boolean")
        topology = certify_disk_topology(vertices, faces)
        native_vertices = np.asarray(vertices, dtype=np.float64)
        native_faces = np.asarray(faces, dtype=np.int64)
        stage = DiskSphereAtlasFailureKind.CANDIDATE
        selection = build_certified_conformal_disk_candidates(
            native_vertices,
            native_faces,
            topology,
            include_bff=include_bff,
            include_double_cover=include_double_cover,
            include_slim=include_slim,
            maximum_candidate_pairs=maximum_candidate_pairs,
        )
        stage = DiskSphereAtlasFailureKind.CARRIER
        base_carrier = build_certified_disk_hemisphere_carrier(
            native_vertices,
            native_faces,
            topology,
            selection.selected_uv,
            _boundary_phases(selection.selected_uv, topology.boundary_loop),
            backend=selection.selected_certificate.backend,
            maximum_candidate_pairs=maximum_candidate_pairs,
            disk_map_certificate=selection.selected_certificate,
        )
        stage = DiskSphereAtlasFailureKind.TRANSPORT
        base_transport = build_disk_transport(base_carrier)
        stage = DiskSphereAtlasFailureKind.GAUGE
        centering, centering_quadrature = _fit_physical_area_centering_quadrature(
            topology,
            base_transport,
            center_tolerance=centering_quadrature_tolerance,
            initial_order=centering_quadrature_initial_order,
            maximum_order=centering_quadrature_maximum_order,
            maximum_batch_node_count=(centering_quadrature_maximum_batch_nodes),
        )
        (
            quadrature_face_indices,
            quadrature_barycentric,
            quadrature_points,
            quadrature_weights,
        ) = _physical_quadrature(
            native_vertices,
            native_faces,
            base_transport,
        )
        base_disk_vertex_samples = hemisphere_to_disk(base_carrier.hemisphere_vertices)
        centered_vertex_samples = apply_disk_automorphism(
            base_disk_vertex_samples,
            center=centering.barycenter,
        )
        centered_vertex_samples = canonicalize_disk_boundary_image(
            centered_vertex_samples,
            _topology_boundary_mask(topology),
        )
        if (landmark_vertex_indices is None) != (reference_landmarks is None):
            raise ValueError(
                "landmark indices and reference coordinates must be supplied together"
            )
        if landmark_vertex_indices is None:
            phase_source_evidence = declare_residual_disk_phase_orbit_evidence()
            phase = phase_source_evidence.phase
            disk_vertex_samples = centered_vertex_samples
        else:
            indices = np.asarray(landmark_vertex_indices)
            if (
                indices.ndim != 1
                or indices.dtype.kind not in {"i", "u"}
                or len(indices) == 0
            ):
                raise ValueError(
                    "landmark vertex indices must be a nonempty integer array"
                )
            indices = np.asarray(indices, dtype=np.int64)
            if np.any(indices < 0) or np.any(indices >= topology.vertex_count):
                raise ValueError("landmark vertex index is outside the native mesh")
            phase_source_evidence = build_landmark_disk_phase_source_evidence(
                indices,
                centered_vertex_samples[indices],
                np.asarray(reference_landmarks),
            )
            phase = phase_source_evidence.phase
            disk_vertex_samples = (
                centered_vertex_samples
                if phase.phase is None
                else apply_disk_automorphism(
                    centered_vertex_samples,
                    center=np.zeros(2),
                    phase=phase.phase,
                )
            )
            disk_vertex_samples = canonicalize_disk_boundary_image(
                disk_vertex_samples,
                _topology_boundary_mask(topology),
            )
        quadrature_gauged = apply_disk_automorphism(
            quadrature_points,
            center=centering.barycenter,
            phase=_phase_value(phase),
        )
        exact_carrier_digest = _exact_carrier_digest(
            base_carrier_sha256=base_carrier.carrier_sha256,
            center=centering.barycenter,
            phase=_phase_value(phase),
            disk_vertex_samples=disk_vertex_samples,
        )
        canonical_carrier = ExactGaugedDiskCarrier(
            topology=topology,
            base_carrier=base_carrier,
            base_transport=base_transport,
            center=centering.barycenter,
            phase=_phase_value(phase),
            disk_vertex_samples=disk_vertex_samples,
            material_map_kind=_EXACT_MATERIAL_MAP_KIND,
            certified_disk_domain=_EXACT_DISK_DOMAIN,
            maps_complete_normalized_disk=True,
            carrier_sha256=exact_carrier_digest,
            _factory_token=_FACTORY_TOKEN,
        )
        gauge_certificate = certify_point_circle_gauge(
            topology_sha256=topology.certificate_sha256,
            base_carrier_sha256=base_carrier.carrier_sha256,
            canonical_carrier_sha256=canonical_carrier.carrier_sha256,
            centering_evidence=centering_quadrature,
            boundary_disk_points=disk_vertex_samples[
                np.asarray(topology.boundary_loop, dtype=np.int64)
            ],
            centering=centering,
            phase_evidence=phase_source_evidence,
        )
        sampled_realization = None
        if include_vertex_sampled_realization:
            stage = DiskSphereAtlasFailureKind.CARRIER
            sampled_carrier = build_certified_disk_hemisphere_carrier(
                native_vertices,
                native_faces,
                topology,
                disk_vertex_samples,
                _boundary_phases(disk_vertex_samples, topology.boundary_loop),
                backend=(
                    f"{selection.selected_backend}+vertex_sampled_gauge_realization"
                ),
                maximum_candidate_pairs=maximum_candidate_pairs,
            )
            stage = DiskSphereAtlasFailureKind.TRANSPORT
            sampled_transport = build_disk_transport(sampled_carrier)
            sampled_doubled = build_doubled_disk_domain(sampled_transport)
            sampled_quadrature = _evaluate_sampled_disk_points(
                sampled_transport,
                quadrature_face_indices,
                quadrature_barycentric,
            )
            residuals = np.linalg.norm(quadrature_gauged - sampled_quadrature, axis=1)
            sampled_rms_residual = float(np.sqrt(np.mean(np.square(residuals))))
            sampled_maximum_residual = float(np.max(residuals, initial=0.0))
            realization_digest = _sampled_realization_digest(
                exact_carrier_sha256=canonical_carrier.carrier_sha256,
                carrier_sha256=sampled_carrier.carrier_sha256,
                certificate_sha256=(
                    sampled_carrier.disk_map_certificate.certificate_sha256
                ),
                doubled_domain_sha256=sampled_doubled.domain_sha256,
                residual_sample_count=len(residuals),
                sampled_rms_disk_residual=sampled_rms_residual,
                sampled_maximum_disk_residual=sampled_maximum_residual,
            )
            sampled_realization = VertexSampledDiskGaugeRealization(
                canonical_carrier=canonical_carrier,
                uv=disk_vertex_samples,
                certificate=sampled_carrier.disk_map_certificate,
                carrier=sampled_carrier,
                transport=sampled_transport,
                doubled_domain=sampled_doubled,
                realization_kind=_SAMPLED_REALIZATION_KIND,
                exact_material_map=False,
                residual_sampling_rule=_RESIDUAL_SAMPLING_RULE,
                residual_sample_count=len(residuals),
                sampled_rms_disk_residual=sampled_rms_residual,
                sampled_maximum_disk_residual=sampled_maximum_residual,
                realization_sha256=realization_digest,
                _factory_token=_FACTORY_TOKEN,
            )
    except DiskSphereAtlasError:
        raise
    except Exception as error:
        raise DiskSphereAtlasError(
            stage,
            str(error),
            cause_type=type(error).__name__,
        ) from error

    phase_fixed = phase.state is DiskPhaseState.FIXED
    return CertifiedDiskSphereAtlas(
        state=(
            DiskAtlasState.CERTIFIED_PHASE_FIXED_NO_ADDRESS
            if phase_fixed
            else DiskAtlasState.CERTIFIED_RESIDUAL_PHASE_ORBIT
        ),
        topology=topology,
        selection=selection,
        centering=centering,
        centering_quadrature=centering_quadrature,
        phase=phase,
        phase_source_evidence=phase_source_evidence,
        gauge_certificate=gauge_certificate,
        canonical_carrier=canonical_carrier,
        vertex_sampled_realization=sampled_realization,
        base_disk_vertex_samples=base_disk_vertex_samples,
        centered_vertex_samples=centered_vertex_samples,
        material_quadrature_face_indices=quadrature_face_indices,
        material_quadrature_barycentric=quadrature_barycentric,
        material_quadrature_base_disk_points=quadrature_points,
        material_quadrature_gauged_disk_points=quadrature_gauged,
        material_quadrature_physical_weights=quadrature_weights,
        has_anatomical_address=False,
        gauge_statement=(
            "coordinate_phase_fixed; anatomical_address_requires_heldout_validation"
            if phase_fixed
            else "hyperbolically_centered_with_residual_SO2_orbit"
        ),
        _factory_token=_FACTORY_TOKEN,
    )


__all__ = [
    "CertifiedDiskSphereAtlas",
    "DiskAtlasState",
    "DiskSphereAtlasError",
    "DiskSphereAtlasFailureKind",
    "ExactGaugedDiskCarrier",
    "PhysicalAreaCenteringQuadratureEvidence",
    "PhysicalAreaCenteringQuadratureError",
    "VertexSampledDiskGaugeRealization",
    "build_disk_sphere_atlas",
]
