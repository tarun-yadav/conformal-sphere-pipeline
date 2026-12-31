"""Maintained BFF circle-targeted map for one-boundary surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import TYPE_CHECKING

import numpy as np

from .analytic_disk_carrier import (
    AnalyticDiskSubdomainCarrier,
    AnalyticDiskSubdomainSample,
    build_analytic_disk_subdomain_carrier,
)
from .disk_candidates import disk_uv_digest
from .disk_certificate import DiskMapCertificate, certify_disk_map
from .disk_topology import DiskTopologyCertificate, certify_disk_topology
from .hemisphere import disk_to_hemisphere

if TYPE_CHECKING:
    from ..backends.bff_disk import BFFDiskCandidate, BFFDiskResult


_REPRESENTATION = "vertex_circular_chordal_pl_disk"
_CERTIFICATE_BACKEND = "bff_informed_circle_targeted_pl_disk_v1"


class CircleTargetedDiskError(RuntimeError):
    """The fixed circle-targeted construction did not produce a map."""


def _in_closed_unit_disk(point: np.ndarray) -> bool:
    first = Fraction.from_float(float(point[0]))
    second = Fraction.from_float(float(point[1]))
    return first * first + second * second <= 1


def _circle_boundary(phases: tuple[float, ...]) -> np.ndarray:
    boundary = np.column_stack((np.cos(phases), np.sin(phases)))
    for point in boundary:
        for _ in range(8):
            if _in_closed_unit_disk(point):
                break
            point[:] = np.nextafter(point, 0.0)
        else:
            raise ArithmeticError("circle target could not enter the closed unit disk")
    boundary.setflags(write=False)
    return boundary


@dataclass(frozen=True, slots=True)
class CircleTargetedDiskAtlas:
    """Certified PL disk and its analytic lift to a masked spherical subdomain."""

    topology: DiskTopologyCertificate
    source_bff_candidate: BFFDiskCandidate
    boundary_phases: tuple[float, ...]
    certificate: DiskMapCertificate
    carrier: AnalyticDiskSubdomainCarrier
    harmonic_solve_residual: float
    representation: str = _REPRESENTATION
    no_fallback_selected: bool = True

    def __post_init__(self) -> None:
        self.validate_integrity()

    @property
    def uv(self) -> np.ndarray:
        """Return the disk coordinates bound into the analytic carrier."""

        return self.carrier.uv

    def validate_integrity(self) -> None:
        """Check the small set of bindings needed by the maintained route."""

        from ..backends.bff_disk import BFFDiskCandidate

        if type(self.topology) is not DiskTopologyCertificate:
            raise TypeError("topology must be a DiskTopologyCertificate")
        if type(self.source_bff_candidate) is not BFFDiskCandidate:
            raise TypeError("source_bff_candidate must be a BFFDiskCandidate")
        if type(self.certificate) is not DiskMapCertificate:
            raise TypeError("certificate must be a DiskMapCertificate")
        if type(self.carrier) is not AnalyticDiskSubdomainCarrier:
            raise TypeError("carrier must be an AnalyticDiskSubdomainCarrier")
        self.certificate.validate_integrity()
        self.carrier.validate_integrity()

        candidate = self.source_bff_candidate
        if (
            candidate.topology.certificate_sha256 != self.topology.certificate_sha256
            or candidate.topology_sha256 != self.topology.certificate_sha256
            or candidate.boundary_loop != self.topology.boundary_loop
            or disk_uv_digest(candidate.uv) != candidate.uv_sha256
        ):
            raise ValueError("source BFF candidate is not bound to this topology")
        if self.boundary_phases != candidate.boundary_phases:
            raise ValueError("circle phases must come from the fixed BFF candidate")
        phases = np.asarray(self.boundary_phases, dtype=np.float64)
        if (
            len(phases) != len(self.topology.boundary_loop)
            or phases[0] != 0.0
            or np.any(np.diff(phases) <= 0.0)
            or phases[-1] >= 2.0 * math.pi
        ):
            raise ValueError("boundary phases must be a positive degree-one lift")

        if (
            self.certificate.topology_sha256 != self.topology.certificate_sha256
            or self.certificate.uv_sha256 != disk_uv_digest(self.uv)
            or self.carrier.topology_sha256 != self.topology.certificate_sha256
            or self.carrier.certificate_sha256 != self.certificate.certificate_sha256
            or not np.array_equal(self.carrier.uv, self.uv)
        ):
            raise ValueError(
                "circle map certificate or analytic carrier is cross-bound"
            )
        boundary_indices = np.asarray(self.topology.boundary_loop, dtype=np.int64)
        if not np.array_equal(
            self.uv[boundary_indices],
            _circle_boundary(self.boundary_phases),
        ):
            raise ValueError("circle map does not retain its declared boundary target")
        if (
            not math.isfinite(self.harmonic_solve_residual)
            or self.harmonic_solve_residual < 0.0
            or self.representation != _REPRESENTATION
            or self.no_fallback_selected is not True
        ):
            raise ValueError("circle-targeted construction metadata is invalid")
        if (
            self.carrier.full_hemisphere_coverage is not False
            or self.carrier.equatorial_boundary_coverage is not False
        ):
            raise ValueError("a chordal PL boundary cannot claim full equator coverage")

    @property
    def sphere_vertices(self) -> np.ndarray:
        """Analytically lift the stored disk vertices."""

        return disk_to_hemisphere(self.uv)

    @property
    def disk_pullback_metric(self) -> np.ndarray:
        """Return the exact P1 physical metric in global disk coordinates."""

        return self.carrier.disk_pullback_metric

    def evaluate_native(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> AnalyticDiskSubdomainSample:
        """Evaluate the map and differential at one native material point."""

        return self.carrier.evaluate_native(native_face_index, native_barycentric)

    def evaluate_spherical_metric(
        self,
        native_face_index: int,
        native_barycentric: np.ndarray,
    ) -> AnalyticDiskSubdomainSample:
        """Evaluate the physical pullback metric on the spherical image."""

        return self.carrier.evaluate_spherical_metric(
            native_face_index,
            native_barycentric,
        )


def _require_bff_candidate(attempt: BFFDiskResult) -> BFFDiskCandidate:
    candidate = attempt.candidate
    if candidate is not None:
        return candidate
    failure = attempt.failure
    detail = attempt.state.value
    if failure is not None:
        detail = f"{failure.stage.value}: {failure.reason}"
    raise CircleTargetedDiskError(
        f"the fixed BFF construction failed; its fallback was not selected ({detail})"
    )


def build_circle_targeted_disk_atlas(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    maximum_candidate_pairs: int = 10_000_000,
    maximum_bff_iterations: int = 10,
) -> CircleTargetedDiskAtlas:
    """Build the maintained one-boundary coordinate map.

    BFF supplies the ordered boundary phase. Those phases are placed on the
    unit circle and extended with the same cotangent operator. The final PL map
    is certified independently before the analytic hemisphere lift is exposed.
    """

    from ..backends.bff_disk import (
        build_bff_disk_candidate,
        extend_bff_dirichlet_boundary,
    )

    topology = certify_disk_topology(vertices, faces)
    candidate = _require_bff_candidate(
        build_bff_disk_candidate(
            vertices,
            faces,
            topology,
            maximum_iterations=maximum_bff_iterations,
        )
    )
    phases = candidate.boundary_phases
    boundary = _circle_boundary(phases)
    uv, residual = extend_bff_dirichlet_boundary(
        vertices,
        faces,
        topology,
        boundary,
    )
    certificate = certify_disk_map(
        vertices,
        faces,
        topology,
        uv,
        backend=_CERTIFICATE_BACKEND,
        maximum_candidate_pairs=maximum_candidate_pairs,
    )
    carrier = build_analytic_disk_subdomain_carrier(
        vertices,
        faces,
        topology,
        uv,
        certificate,
    )
    return CircleTargetedDiskAtlas(
        topology=topology,
        source_bff_candidate=candidate,
        boundary_phases=phases,
        certificate=certificate,
        carrier=carrier,
        harmonic_solve_residual=residual,
    )


__all__ = [
    "CircleTargetedDiskAtlas",
    "CircleTargetedDiskError",
    "build_circle_targeted_disk_atlas",
]
