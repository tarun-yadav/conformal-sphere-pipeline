"""A certified projective fan from a convex polygon to a hemisphere.

The construction is piecewise projective.  It maps the fan center to the
north pole and the polygon boundary to the equator.  Radial fan seams and the
center are the declared measure-zero set where only one-sided Jacobians are
defined.  No conformality or anatomical correspondence is implied.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction

import numpy as np


_TWO_PI = 2.0 * np.pi
_MACHINE_EPSILON = np.finfo(np.float64).eps
_NUMERICAL_RESOLUTION = np.sqrt(_MACHINE_EPSILON)
_BARYCENTRIC_TOLERANCE = 512.0 * _MACHINE_EPSILON
_CONE_TOLERANCE_MULTIPLIER = 16.0
_SEAM_TOLERANCE_MULTIPLIER = 4.0
_MINIMUM_SPHERICAL_DETERMINANT = _NUMERICAL_RESOLUTION
_MAXIMUM_CONDITION_NUMBER = 1.0 / _NUMERICAL_RESOLUTION
_UNIT_SPHERE_TOLERANCE = 1e-12
_REPLAY_PAYLOAD_VERSION = b"projective-hemisphere-fan/replay/v1\0"


class HemisphereFanFailureKind(str, Enum):
    """Disposition of a failed projective-fan construction."""

    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


class HemisphereFanError(ValueError):
    """A valid geometric question exceeded the finite numerical contract."""

    def __init__(self, kind: HemisphereFanFailureKind, message: str) -> None:
        self.kind = kind
        super().__init__(message)


def _read_only(values: np.ndarray, *, dtype=None) -> np.ndarray:
    snapshot = np.array(values, dtype=dtype, copy=True, order="C")
    snapshot.setflags(write=False)
    return snapshot


def _validated_real_array(
    values,
    *,
    name: str,
    ndim: int,
    final_coordinate_count: int | None = None,
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if final_coordinate_count is not None and raw.shape[-1] != final_coordinate_count:
        raise ValueError(f"{name} must have shape (..., {final_coordinate_count})")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real values")
    if raw.dtype.kind not in {"f", "i", "u"}:
        raise ValueError(
            f"{name} source dtype must be a real floating or integer dtype"
        )
    if not np.isfinite(raw).all():
        raise ValueError(f"{name} must contain only finite values")

    with np.errstate(all="ignore"):
        converted = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} must be losslessly representable as float64")

    if raw.dtype.kind == "f":
        with np.errstate(all="ignore"):
            round_trip = converted.astype(raw.dtype)
        if not np.array_equal(round_trip, raw):
            raise ValueError(f"{name} must be losslessly representable as float64")
        return converted

    exact_integer_limit = 1 << 53
    if raw.dtype.kind == "u":
        requires_check = raw > exact_integer_limit
    else:
        requires_check = (raw < -exact_integer_limit) | (raw > exact_integer_limit)
    for value in raw[requires_check]:
        integer = int(value)
        if int(float(integer)) != integer:
            raise ValueError(f"{name} must be losslessly representable as float64")
    return converted


def _validated_points(values, *, coordinate_count: int, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim < 1 or raw.shape[-1] != coordinate_count:
        raise ValueError(f"{name} must have shape (..., {coordinate_count})")
    return _validated_real_array(
        raw,
        name=name,
        ndim=raw.ndim,
        final_coordinate_count=coordinate_count,
    )


def _fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def _exact_orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Fraction:
    ax, ay = (_fraction(a[0]), _fraction(a[1]))
    bx, by = (_fraction(b[0]), _fraction(b[1]))
    cx, cy = (_fraction(c[0]), _fraction(c[1]))
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _exact_forward_dot(
    center: np.ndarray,
    endpoint: np.ndarray,
    point: np.ndarray,
) -> Fraction:
    return sum(
        (
            (_fraction(point[axis]) - _fraction(center[axis]))
            * (_fraction(endpoint[axis]) - _fraction(center[axis]))
            for axis in range(2)
        ),
        start=Fraction(0),
    )


def _exact_on_segment(a: np.ndarray, b: np.ndarray, point: np.ndarray) -> bool:
    if _exact_orientation(a, b, point) != 0:
        return False
    for axis in range(2):
        coordinate = _fraction(point[axis])
        lower = min(_fraction(a[axis]), _fraction(b[axis]))
        upper = max(_fraction(a[axis]), _fraction(b[axis]))
        if coordinate < lower or coordinate > upper:
            return False
    return True


def _validate_strict_convex_polygon(
    polygon: np.ndarray,
    center: np.ndarray,
) -> None:
    vertex_count = len(polygon)
    if vertex_count < 3:
        raise ValueError("polygon must contain at least three vertices")
    if len({tuple(vertex) for vertex in polygon}) != vertex_count:
        raise ValueError("polygon must have distinct vertices")

    for vertex in range(vertex_count):
        previous = polygon[(vertex - 1) % vertex_count]
        current = polygon[vertex]
        following = polygon[(vertex + 1) % vertex_count]
        if _exact_orientation(previous, current, following) <= 0:
            raise ValueError("polygon must be strictly convex with CCW order")

    for edge in range(vertex_count):
        if (
            _exact_orientation(
                polygon[edge], polygon[(edge + 1) % vertex_count], center
            )
            <= 0
        ):
            raise ValueError("fan center must lie strictly inside the polygon")


def _validated_phases(values, *, vertex_count: int) -> tuple[np.ndarray, np.ndarray]:
    phases = _validated_real_array(
        values,
        name="boundary phases",
        ndim=1,
    )
    if len(phases) != vertex_count:
        raise ValueError("boundary phases must provide one phase per polygon vertex")
    if not np.all(np.diff(phases) > 0.0):
        raise ValueError("boundary phases must be strictly increasing")

    relative = phases - phases[0]
    if not np.isfinite(relative).all():
        raise ValueError("boundary phases must define a finite two-pi cycle")
    closing_span = _TWO_PI - relative[-1]
    if closing_span <= 0.0:
        raise ValueError("boundary phase closing span must be positive")
    spans = np.concatenate((np.diff(relative), [closing_span]))
    if np.any(spans <= _NUMERICAL_RESOLUTION):
        raise HemisphereFanError(
            HemisphereFanFailureKind.NUMERICALLY_UNRESOLVED,
            "boundary phase spans are numerically unresolvable at finite precision",
        )
    return phases, spans


def _virtual_subdivision(
    polygon: np.ndarray,
    phases: np.ndarray,
    spans: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices: list[np.ndarray] = []
    phase_breaks: list[float] = []
    source_edges: list[int] = []
    source_parameters: list[float] = []
    first_phase = float(phases[0])

    for edge, span in enumerate(spans):
        pieces = 1
        if span >= np.pi:
            pieces = max(2, int(np.ceil(span / (0.5 * np.pi))))
        start = polygon[edge]
        end = polygon[(edge + 1) % len(polygon)]
        phase_start = first_phase + (float(phases[edge]) - first_phase)
        if edge == len(polygon) - 1:
            phase_start = first_phase + (float(phases[-1]) - first_phase)
        for part in range(pieces):
            parameter = part / pieces
            vertices.append((1.0 - parameter) * start + parameter * end)
            phase_breaks.append(phase_start + parameter * float(span))
            source_edges.append(edge)
            source_parameters.append(parameter)

    phase_breaks.append(first_phase + _TWO_PI)
    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(phase_breaks, dtype=np.float64),
        np.asarray(source_edges, dtype=np.int64),
        np.asarray(source_parameters, dtype=np.float64),
    )


def _coerce_sector_indices(
    values,
    *,
    leading_shape: tuple[int, ...],
    sector_count: int,
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind not in {"i", "u"} or raw.dtype.kind == "b":
        raise ValueError("sector indices must be integer values")
    try:
        broadcast = np.broadcast_to(raw, leading_shape)
    except ValueError as error:
        raise ValueError("sector indices must match the point batch shape") from error
    indices = np.asarray(broadcast, dtype=np.int64).reshape(-1)
    if np.any(indices < 0) or np.any(indices >= sector_count):
        raise ValueError("sector index is outside the fan")
    return indices


def _canonical_phase_base(phase: float) -> float:
    return float(np.remainder(phase + np.pi, _TWO_PI) - np.pi)


def _relative_angle(angle: np.ndarray, base: float) -> np.ndarray:
    return np.mod(angle - base, _TWO_PI)


@dataclass(frozen=True, slots=True)
class HemisphereFanExceptionalSet:
    """The points where the piecewise map has only one-sided derivatives."""

    center: np.ndarray
    ray_endpoints: np.ndarray
    jacobian_convention: str


@dataclass(frozen=True, slots=True)
class HemisphereFanConstructionCertificate:
    """Finite construction facts established before a fan is returned."""

    strict_convex_polygon: bool
    center_strictly_interior: bool
    positive_planar_sectors: bool
    positive_spherical_sectors: bool
    phase_span_sum: float
    maximum_phase_span: float
    virtual_sector_count: int
    hemisphere_coverage_prerequisites: bool


@dataclass(frozen=True, slots=True)
class HemisphereFanReplayPayload:
    """Immutable complete evidence for deterministic fan reconstruction."""

    canonical_digest: str
    polygon_vertices: np.ndarray
    center: np.ndarray
    boundary_phases: np.ndarray
    virtual_boundary_vertices: np.ndarray
    virtual_phase_breaks: np.ndarray
    virtual_source_edges: np.ndarray
    virtual_source_parameters: np.ndarray
    planar_sector_vertices: np.ndarray
    planar_sector_determinants: np.ndarray
    spherical_sector_matrices: np.ndarray
    spherical_sector_inverse_matrices: np.ndarray
    spherical_sector_determinants: np.ndarray
    barycentric_derivatives: np.ndarray
    planar_inverse_edges: np.ndarray
    planar_ray_breaks: np.ndarray
    planar_ray_base: float
    spherical_phase_breaks: np.ndarray
    spherical_phase_base: float
    spherical_cone_tolerances: np.ndarray
    construction_certificate: HemisphereFanConstructionCertificate
    exceptional_center: np.ndarray
    exceptional_ray_endpoints: np.ndarray
    exceptional_jacobian_convention: str


def _update_payload_array_digest(
    digest: hashlib._Hash,
    *,
    name: str,
    values: np.ndarray,
    dtype: np.dtype,
) -> None:
    canonical = np.ascontiguousarray(values, dtype=dtype)
    if np.issubdtype(canonical.dtype, np.floating):
        canonical = canonical.copy()
        canonical[canonical == 0.0] = 0.0
    encoded_name = name.encode("ascii")
    digest.update(struct.pack("<Q", len(encoded_name)))
    digest.update(encoded_name)
    digest.update(struct.pack("<Q", canonical.ndim))
    digest.update(struct.pack(f"<{canonical.ndim}Q", *canonical.shape))
    digest.update(canonical.tobytes(order="C"))


def _replay_payload_digest(payload: HemisphereFanReplayPayload) -> str:
    digest = hashlib.sha256(_REPLAY_PAYLOAD_VERSION)
    for name, values, dtype in (
        ("polygon_vertices", payload.polygon_vertices, np.dtype("<f8")),
        ("center", payload.center, np.dtype("<f8")),
        ("boundary_phases", payload.boundary_phases, np.dtype("<f8")),
        (
            "virtual_boundary_vertices",
            payload.virtual_boundary_vertices,
            np.dtype("<f8"),
        ),
        ("virtual_phase_breaks", payload.virtual_phase_breaks, np.dtype("<f8")),
        ("virtual_source_edges", payload.virtual_source_edges, np.dtype("<i8")),
        (
            "virtual_source_parameters",
            payload.virtual_source_parameters,
            np.dtype("<f8"),
        ),
        (
            "planar_sector_vertices",
            payload.planar_sector_vertices,
            np.dtype("<f8"),
        ),
        (
            "planar_sector_determinants",
            payload.planar_sector_determinants,
            np.dtype("<f8"),
        ),
        (
            "spherical_sector_matrices",
            payload.spherical_sector_matrices,
            np.dtype("<f8"),
        ),
        (
            "spherical_sector_inverse_matrices",
            payload.spherical_sector_inverse_matrices,
            np.dtype("<f8"),
        ),
        (
            "spherical_sector_determinants",
            payload.spherical_sector_determinants,
            np.dtype("<f8"),
        ),
        (
            "barycentric_derivatives",
            payload.barycentric_derivatives,
            np.dtype("<f8"),
        ),
        ("planar_inverse_edges", payload.planar_inverse_edges, np.dtype("<f8")),
        ("planar_ray_breaks", payload.planar_ray_breaks, np.dtype("<f8")),
        (
            "spherical_phase_breaks",
            payload.spherical_phase_breaks,
            np.dtype("<f8"),
        ),
        (
            "spherical_cone_tolerances",
            payload.spherical_cone_tolerances,
            np.dtype("<f8"),
        ),
        ("exceptional_center", payload.exceptional_center, np.dtype("<f8")),
        (
            "exceptional_ray_endpoints",
            payload.exceptional_ray_endpoints,
            np.dtype("<f8"),
        ),
    ):
        _update_payload_array_digest(digest, name=name, values=values, dtype=dtype)
    digest.update(struct.pack("<d", payload.planar_ray_base))
    digest.update(struct.pack("<d", payload.spherical_phase_base))
    certificate = payload.construction_certificate
    for value in (
        certificate.strict_convex_polygon,
        certificate.center_strictly_interior,
        certificate.positive_planar_sectors,
        certificate.positive_spherical_sectors,
        certificate.hemisphere_coverage_prerequisites,
    ):
        digest.update(struct.pack("<?", value))
    digest.update(struct.pack("<d", certificate.phase_span_sum))
    digest.update(struct.pack("<d", certificate.maximum_phase_span))
    digest.update(struct.pack("<Q", certificate.virtual_sector_count))
    convention = payload.exceptional_jacobian_convention.encode("ascii")
    digest.update(struct.pack("<Q", len(convention)))
    digest.update(convention)
    return digest.hexdigest()


def _payloads_match(
    expected: HemisphereFanReplayPayload,
    observed: HemisphereFanReplayPayload,
) -> bool:
    if expected.canonical_digest != observed.canonical_digest:
        return False
    if expected.construction_certificate != observed.construction_certificate:
        return False
    if (
        expected.planar_ray_base != observed.planar_ray_base
        or expected.spherical_phase_base != observed.spherical_phase_base
        or expected.exceptional_jacobian_convention
        != observed.exceptional_jacobian_convention
    ):
        return False
    for name in (
        "polygon_vertices",
        "center",
        "boundary_phases",
        "virtual_boundary_vertices",
        "virtual_phase_breaks",
        "virtual_source_edges",
        "virtual_source_parameters",
        "planar_sector_vertices",
        "planar_sector_determinants",
        "spherical_sector_matrices",
        "spherical_sector_inverse_matrices",
        "spherical_sector_determinants",
        "barycentric_derivatives",
        "planar_inverse_edges",
        "planar_ray_breaks",
        "spherical_phase_breaks",
        "spherical_cone_tolerances",
        "exceptional_center",
        "exceptional_ray_endpoints",
    ):
        if not np.array_equal(getattr(expected, name), getattr(observed, name)):
            return False
    return True


@dataclass(frozen=True, slots=True)
class ProjectiveHemisphereFan:
    """Validated piecewise-projective homeomorphism onto a hemisphere."""

    polygon_vertices: np.ndarray
    center: np.ndarray
    boundary_phases: np.ndarray
    virtual_boundary_vertices: np.ndarray
    virtual_phase_breaks: np.ndarray
    virtual_source_edges: np.ndarray
    virtual_source_parameters: np.ndarray
    planar_sector_vertices: np.ndarray
    planar_sector_determinants: np.ndarray
    spherical_sector_matrices: np.ndarray
    spherical_sector_inverse_matrices: np.ndarray
    spherical_sector_determinants: np.ndarray
    barycentric_derivatives: np.ndarray
    exceptional_set: HemisphereFanExceptionalSet
    certificate: HemisphereFanConstructionCertificate
    _planar_inverse_edges: np.ndarray
    _planar_ray_breaks: np.ndarray
    _planar_ray_base: float
    _spherical_phase_breaks: np.ndarray
    _spherical_phase_base: float
    _spherical_cone_tolerances: np.ndarray

    @property
    def sector_count(self) -> int:
        """Return the number of projective fan sectors after virtual boundary subdivision."""
        return len(self.virtual_boundary_vertices)

    def replay_payload(self) -> HemisphereFanReplayPayload:
        """Return immutable complete evidence for deterministic reconstruction."""

        return _fan_replay_payload(self)

    def canonical_digest(self) -> str:
        """Return the canonical digest of the complete fan construction."""

        return self.replay_payload().canonical_digest

    def _canonical_planar_indices(self, flat_points: np.ndarray) -> np.ndarray:
        indices = np.empty(len(flat_points), dtype=np.int64)
        for row, point in enumerate(flat_points):
            if np.array_equal(point, self.center):
                indices[row] = 0
                continue
            vector = point - self.center
            angle = np.arctan2(vector[1], vector[0])
            relative = float(_relative_angle(np.asarray(angle), self._planar_ray_base))
            candidate = int(
                np.searchsorted(self._planar_ray_breaks, relative, side="right") - 1
            )
            candidate %= self.sector_count

            neighboring_rays = (
                candidate,
                (candidate + 1) % self.sector_count,
                (candidate - 1) % self.sector_count,
            )
            seam_index = None
            for ray in neighboring_rays:
                endpoint = self.virtual_boundary_vertices[ray]
                if (
                    _exact_orientation(self.center, endpoint, point) == 0
                    and _exact_forward_dot(self.center, endpoint, point) >= 0
                ):
                    seam_index = ray
                    break
            indices[row] = candidate if seam_index is None else seam_index
        return indices

    def _barycentric_for_indices(
        self,
        flat_points: np.ndarray,
        indices: np.ndarray,
        *,
        forced: bool,
    ) -> np.ndarray:
        barycentric = np.empty((len(flat_points), 3), dtype=np.float64)
        for row, (point, sector_value) in enumerate(zip(flat_points, indices)):
            sector = int(sector_value)
            delta = point - self.center
            edge_weights = self._planar_inverse_edges[sector] @ delta
            weights = np.array(
                [1.0 - edge_weights.sum(), edge_weights[0], edge_weights[1]],
                dtype=np.float64,
            )
            if np.any(weights < -_BARYCENTRIC_TOLERANCE):
                triangle = self.planar_sector_vertices[sector]
                determinant = _exact_orientation(triangle[0], triangle[1], triangle[2])
                exact_inside = (
                    _exact_orientation(triangle[1], triangle[2], point) >= 0
                    and _exact_orientation(triangle[2], triangle[0], point) >= 0
                    and _exact_orientation(triangle[0], triangle[1], point) >= 0
                )
                if determinant <= 0:
                    raise ArithmeticError(
                        "stored planar sector lost positive orientation"
                    )
                if not exact_inside:
                    location = "selected sector" if forced else "polygon"
                    raise ValueError(f"point lies outside the {location}")
                raise ArithmeticError(
                    "planar barycentric solve disagrees with exact containment"
                )
            weights[np.abs(weights) <= _BARYCENTRIC_TOLERANCE] = 0.0
            weights[np.abs(weights - 1.0) <= _BARYCENTRIC_TOLERANCE] = 1.0
            total = weights.sum()
            if not np.isfinite(total) or total <= 0.0:
                raise ArithmeticError("planar barycentric coordinates are invalid")
            barycentric[row] = weights / total
        return barycentric

    def planar_sector_indices(self, points):
        """Return the canonical sector, choosing the counterclockwise side."""

        planar = _validated_points(points, coordinate_count=2, name="polygon points")
        flat = planar.reshape(-1, 2)
        indices = self._canonical_planar_indices(flat)
        self._barycentric_for_indices(flat, indices, forced=False)
        if planar.ndim == 1:
            return int(indices[0])
        return indices.reshape(planar.shape[:-1])

    def planar_barycentric_coordinates(self, points, *, sector_indices=None):
        """Return fan-sector barycentric coordinates for polygon points."""

        planar = _validated_points(points, coordinate_count=2, name="polygon points")
        flat = planar.reshape(-1, 2)
        if sector_indices is None:
            indices = self._canonical_planar_indices(flat)
            forced = False
        else:
            indices = _coerce_sector_indices(
                sector_indices,
                leading_shape=planar.shape[:-1],
                sector_count=self.sector_count,
            )
            forced = True
        barycentric = self._barycentric_for_indices(
            flat,
            indices,
            forced=forced,
        )
        return barycentric.reshape(planar.shape[:-1] + (3,))

    def forward_barycentric(self, sector_indices, barycentric):
        """Map validated sector barycentric coordinates to the hemisphere."""

        weights = _validated_points(
            barycentric,
            coordinate_count=3,
            name="barycentric coordinates",
        )
        indices = _coerce_sector_indices(
            sector_indices,
            leading_shape=weights.shape[:-1],
            sector_count=self.sector_count,
        )
        flat_weights = weights.reshape(-1, 3).copy()
        if np.any(flat_weights < -_BARYCENTRIC_TOLERANCE):
            raise ValueError("barycentric coordinates must be nonnegative")
        sums = flat_weights.sum(axis=1)
        if np.any(np.abs(sums - 1.0) > _BARYCENTRIC_TOLERANCE):
            raise ValueError("barycentric coordinates must sum to one")
        flat_weights[np.abs(flat_weights) <= _BARYCENTRIC_TOLERANCE] = 0.0
        flat_weights /= flat_weights.sum(axis=1, keepdims=True)

        output = np.empty((len(flat_weights), 3), dtype=np.float64)
        for row, (sector_value, weight) in enumerate(zip(indices, flat_weights)):
            matrix = self.spherical_sector_matrices[int(sector_value)]
            unnormalized = matrix @ weight
            norm = np.linalg.norm(unnormalized)
            if not np.isfinite(norm) or norm <= 0.0:
                raise ArithmeticError("projective normalization is zero or non-finite")
            output[row] = unnormalized / norm
        return output.reshape(weights.shape[:-1] + (3,))

    def forward(self, points, *, sector_indices=None):
        """Map polygon points to the closed northern hemisphere."""

        planar = _validated_points(points, coordinate_count=2, name="polygon points")
        if sector_indices is None:
            indices = self.planar_sector_indices(planar)
        else:
            indices = sector_indices
        barycentric = self.planar_barycentric_coordinates(
            planar,
            sector_indices=indices,
        )
        return self.forward_barycentric(indices, barycentric)

    def _validated_hemisphere(self, points) -> np.ndarray:
        sphere = _validated_points(
            points,
            coordinate_count=3,
            name="hemisphere points",
        )
        if np.any(sphere[..., 2] < 0.0):
            raise ValueError("hemisphere points must lie on the northern hemisphere")
        norms = np.linalg.norm(sphere, axis=-1)
        if (
            np.any(norms == 0.0)
            or not np.isfinite(norms).all()
            or np.any(np.abs(norms - 1.0) > _UNIT_SPHERE_TOLERANCE)
        ):
            raise ValueError("hemisphere points must lie on the unit sphere")
        return sphere / norms[..., None]

    def _angular_hemisphere_candidate(self, point: np.ndarray) -> int:
        angle = np.arctan2(point[1], point[0])
        relative = float(_relative_angle(np.asarray(angle), self._spherical_phase_base))
        return (
            int(
                np.searchsorted(
                    self._spherical_phase_breaks,
                    relative,
                    side="right",
                )
                - 1
            )
            % self.sector_count
        )

    def _canonical_hemisphere_cones(
        self,
        flat_sphere: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        indices = np.empty(len(flat_sphere), dtype=np.int64)
        selected_alpha = np.empty((len(flat_sphere), 3), dtype=np.float64)
        for row, point in enumerate(flat_sphere):
            if point[0] == 0.0 and point[1] == 0.0:
                indices[row] = 0
                selected_alpha[row] = self.spherical_sector_inverse_matrices[0] @ point
                continue
            candidate = self._angular_hemisphere_candidate(point)
            sector_candidates = tuple(
                dict.fromkeys(
                    (
                        candidate,
                        (candidate + 1) % self.sector_count,
                        (candidate - 1) % self.sector_count,
                    )
                )
            )
            alpha = np.asarray(
                [
                    self.spherical_sector_inverse_matrices[sector] @ point
                    for sector in sector_candidates
                ],
                dtype=np.float64,
            )
            if not np.isfinite(alpha).all():
                raise HemisphereFanError(
                    HemisphereFanFailureKind.NUMERICALLY_UNRESOLVED,
                    "hemisphere cone coordinates are non-finite",
                )
            tolerances = self._spherical_cone_tolerances[
                np.asarray(sector_candidates, dtype=np.int64)
            ]
            admissible = np.min(alpha, axis=1) >= -tolerances
            if not np.any(admissible):
                raise ValueError(
                    "hemisphere point lies outside every adjacent positive cone"
                )

            seam_tolerances = (
                _SEAM_TOLERANCE_MULTIPLIER / _CONE_TOLERANCE_MULTIPLIER * tolerances
            )
            seam_candidates = np.flatnonzero(
                admissible
                & (alpha[:, 1] > seam_tolerances)
                & (np.abs(alpha[:, 2]) <= seam_tolerances)
            )
            if len(seam_candidates):
                choice = int(seam_candidates[0])
            else:
                scales = np.maximum(np.sum(np.abs(alpha), axis=1), 1.0)
                scores = np.min(alpha, axis=1) / scales
                scores[~admissible] = -np.inf
                choice = int(np.argmax(scores))
            indices[row] = sector_candidates[choice]
            selected_alpha[row] = alpha[choice]
        return indices, selected_alpha

    def hemisphere_sector_indices(self, points):
        """Return the canonical spherical sector for hemisphere points."""

        sphere = self._validated_hemisphere(points)
        indices, _ = self._canonical_hemisphere_cones(sphere.reshape(-1, 3))
        if sphere.ndim == 1:
            return int(indices[0])
        return indices.reshape(sphere.shape[:-1])

    def inverse(self, points):
        """Invert the projective fan by ``B^-1 s`` and weight normalization."""

        sphere = self._validated_hemisphere(points)
        flat = sphere.reshape(-1, 3)
        indices, alphas = self._canonical_hemisphere_cones(flat)
        polygon = np.empty((len(flat), 2), dtype=np.float64)
        for row, (point, sector_value, alpha) in enumerate(zip(flat, indices, alphas)):
            sector = int(sector_value)
            tolerance = self._spherical_cone_tolerances[sector]
            if point[2] == 0.0 and abs(alpha[0]) <= tolerance:
                alpha[0] = 0.0
            if np.any(alpha < -tolerance):
                raise ArithmeticError(
                    "hemisphere sector inverse left its positive cone"
                )
            alpha[np.abs(alpha) <= tolerance] = 0.0
            total = alpha.sum()
            if not np.isfinite(total) or total <= 0.0:
                raise ArithmeticError("inverse barycentric normalization is invalid")
            weights = alpha / total
            polygon[row] = weights @ self.planar_sector_vertices[sector]
        if not np.isfinite(polygon).all():
            raise ArithmeticError("projective inverse produced non-finite coordinates")
        return polygon.reshape(sphere.shape[:-1] + (2,))

    def jacobian(self, points, *, sector_indices=None):
        """Return the analytic one-sided ``3 x 2`` projective Jacobian."""

        planar = _validated_points(points, coordinate_count=2, name="polygon points")
        if sector_indices is None:
            indices_value = self.planar_sector_indices(planar)
        else:
            indices_value = sector_indices
        indices = _coerce_sector_indices(
            indices_value,
            leading_shape=planar.shape[:-1],
            sector_count=self.sector_count,
        )
        weights = self.planar_barycentric_coordinates(
            planar,
            sector_indices=indices_value,
        ).reshape(-1, 3)
        output = np.empty((len(weights), 3, 2), dtype=np.float64)
        identity = np.eye(3)
        for row, (sector_value, weight) in enumerate(zip(indices, weights)):
            sector = int(sector_value)
            matrix = self.spherical_sector_matrices[sector]
            unnormalized = matrix @ weight
            norm = np.linalg.norm(unnormalized)
            if not np.isfinite(norm) or norm <= 0.0:
                raise ArithmeticError("projective normalization is zero or non-finite")
            sphere = unnormalized / norm
            output[row] = (
                (identity - np.outer(sphere, sphere))
                @ matrix
                @ self.barycentric_derivatives[sector]
                / norm
            )
        if not np.isfinite(output).all():
            raise ArithmeticError("projective Jacobian produced non-finite values")
        return output.reshape(planar.shape[:-1] + (3, 2))

    def exceptional_mask(self, points) -> np.ndarray:
        """Mark the center and radial fan seams."""

        planar = _validated_points(points, coordinate_count=2, name="polygon points")
        flat = planar.reshape(-1, 2)
        indices = self._canonical_planar_indices(flat)
        mask = np.zeros(len(flat), dtype=bool)
        for row, (point, sector_value) in enumerate(zip(flat, indices)):
            if np.array_equal(point, self.center):
                mask[row] = True
                continue
            sector = int(sector_value)
            endpoint = self.virtual_boundary_vertices[sector]
            mask[row] = (
                _exact_orientation(self.center, endpoint, point) == 0
                and _exact_forward_dot(self.center, endpoint, point) >= 0
                and _exact_on_segment(self.center, endpoint, point)
            )
        if planar.ndim == 1:
            return np.bool_(mask[0])
        return mask.reshape(planar.shape[:-1])


def build_projective_hemisphere_fan(
    polygon_vertices,
    center,
    boundary_phases,
) -> ProjectiveHemisphereFan:
    """Validate and build a projective convex-polygon hemisphere fan."""

    polygon = _validated_real_array(
        polygon_vertices,
        name="polygon vertices",
        ndim=2,
        final_coordinate_count=2,
    )
    fan_center = _validated_real_array(
        center,
        name="fan center",
        ndim=1,
        final_coordinate_count=2,
    )
    _validate_strict_convex_polygon(polygon, fan_center)
    phases, spans = _validated_phases(boundary_phases, vertex_count=len(polygon))
    virtual_vertices, phase_breaks, source_edges, source_parameters = (
        _virtual_subdivision(polygon, phases, spans)
    )
    sector_spans = np.diff(phase_breaks)
    if np.any(sector_spans <= 0.0) or np.any(sector_spans >= np.pi):
        raise ValueError(
            "virtual phase sectors must have spans strictly between zero and pi"
        )

    sector_count = len(virtual_vertices)
    next_vertices = np.roll(virtual_vertices, -1, axis=0)
    planar_triangles = np.stack(
        (
            np.broadcast_to(fan_center, (sector_count, 2)),
            virtual_vertices,
            next_vertices,
        ),
        axis=1,
    )
    planar_determinants = np.empty(sector_count, dtype=np.float64)
    inverse_edges = np.empty((sector_count, 2, 2), dtype=np.float64)
    derivatives = np.empty((sector_count, 3, 2), dtype=np.float64)
    for sector, triangle in enumerate(planar_triangles):
        exact_determinant = _exact_orientation(triangle[0], triangle[1], triangle[2])
        if exact_determinant <= 0:
            raise ValueError("fan sectors must have positive planar determinants")
        edge_matrix = np.column_stack(
            (triangle[1] - triangle[0], triangle[2] - triangle[0])
        )
        determinant = float(np.linalg.det(edge_matrix))
        condition = float(np.linalg.cond(edge_matrix))
        if (
            not np.isfinite(determinant)
            or determinant <= 0.0
            or not np.isfinite(condition)
            or condition > _MAXIMUM_CONDITION_NUMBER
        ):
            raise HemisphereFanError(
                HemisphereFanFailureKind.NUMERICALLY_UNRESOLVED,
                "planar fan sector is numerically singular",
            )
        inverse = np.linalg.inv(edge_matrix)
        planar_determinants[sector] = determinant
        inverse_edges[sector] = inverse
        derivatives[sector, 1:] = inverse
        derivatives[sector, 0] = -inverse.sum(axis=0)

    phase_base = _canonical_phase_base(float(phases[0]))
    relative_breaks = phase_breaks - phase_breaks[0]
    equator_angles = phase_base + relative_breaks[:-1]
    equator_vertices = np.column_stack(
        (
            np.cos(equator_angles),
            np.sin(equator_angles),
            np.zeros(sector_count),
        )
    )
    north = np.array([0.0, 0.0, 1.0])
    spherical_matrices = np.empty((sector_count, 3, 3), dtype=np.float64)
    spherical_inverses = np.empty_like(spherical_matrices)
    spherical_determinants = np.empty(sector_count, dtype=np.float64)
    spherical_cone_tolerances = np.empty(sector_count, dtype=np.float64)
    for sector in range(sector_count):
        matrix = np.column_stack(
            (
                north,
                equator_vertices[sector],
                equator_vertices[(sector + 1) % sector_count],
            )
        )
        determinant = float(np.linalg.det(matrix))
        condition = float(np.linalg.cond(matrix))
        if (
            not np.isfinite(determinant)
            or determinant <= _MINIMUM_SPHERICAL_DETERMINANT
            or not np.isfinite(condition)
            or condition > _MAXIMUM_CONDITION_NUMBER
        ):
            raise HemisphereFanError(
                HemisphereFanFailureKind.NUMERICALLY_UNRESOLVED,
                "spherical sector is antipodal or numerically singular",
            )
        spherical_matrices[sector] = matrix
        spherical_inverses[sector] = np.linalg.inv(matrix)
        spherical_determinants[sector] = determinant
        inverse_scale = float(np.linalg.norm(spherical_inverses[sector], ord=np.inf))
        tolerance = (
            _CONE_TOLERANCE_MULTIPLIER
            * _MACHINE_EPSILON
            * max(
                1.0,
                inverse_scale,
            )
        )
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise HemisphereFanError(
                HemisphereFanFailureKind.NUMERICALLY_UNRESOLVED,
                "spherical cone tolerance is numerically unresolved",
            )
        spherical_cone_tolerances[sector] = tolerance

    planar_vectors = virtual_vertices - fan_center
    planar_angles = np.unwrap(np.arctan2(planar_vectors[:, 1], planar_vectors[:, 0]))
    planar_relative = planar_angles - planar_angles[0]
    if np.any(np.diff(planar_relative) <= 0.0):
        raise ValueError("planar fan rays must increase counterclockwise")
    planar_closing = _TWO_PI - planar_relative[-1]
    if planar_closing <= 0.0:
        raise ValueError("planar fan rays do not cover one counterclockwise cycle")
    planar_ray_breaks = np.concatenate((planar_relative, [_TWO_PI]))

    polygon_snapshot = _read_only(polygon, dtype=np.float64)
    center_snapshot = _read_only(fan_center, dtype=np.float64)
    virtual_snapshot = _read_only(virtual_vertices, dtype=np.float64)
    exceptional_set = HemisphereFanExceptionalSet(
        center=center_snapshot,
        ray_endpoints=virtual_snapshot,
        jacobian_convention="counterclockwise one-sided sector; center uses sector 0",
    )
    certificate = HemisphereFanConstructionCertificate(
        strict_convex_polygon=True,
        center_strictly_interior=True,
        positive_planar_sectors=True,
        positive_spherical_sectors=True,
        phase_span_sum=float(np.sum(sector_spans)),
        maximum_phase_span=float(np.max(sector_spans)),
        virtual_sector_count=sector_count,
        hemisphere_coverage_prerequisites=True,
    )
    return ProjectiveHemisphereFan(
        polygon_vertices=polygon_snapshot,
        center=center_snapshot,
        boundary_phases=_read_only(phases, dtype=np.float64),
        virtual_boundary_vertices=virtual_snapshot,
        virtual_phase_breaks=_read_only(phase_breaks, dtype=np.float64),
        virtual_source_edges=_read_only(source_edges, dtype=np.int64),
        virtual_source_parameters=_read_only(source_parameters, dtype=np.float64),
        planar_sector_vertices=_read_only(planar_triangles, dtype=np.float64),
        planar_sector_determinants=_read_only(planar_determinants, dtype=np.float64),
        spherical_sector_matrices=_read_only(spherical_matrices, dtype=np.float64),
        spherical_sector_inverse_matrices=_read_only(
            spherical_inverses,
            dtype=np.float64,
        ),
        spherical_sector_determinants=_read_only(
            spherical_determinants,
            dtype=np.float64,
        ),
        barycentric_derivatives=_read_only(derivatives, dtype=np.float64),
        exceptional_set=exceptional_set,
        certificate=certificate,
        _planar_inverse_edges=_read_only(inverse_edges, dtype=np.float64),
        _planar_ray_breaks=_read_only(planar_ray_breaks, dtype=np.float64),
        _planar_ray_base=float(planar_angles[0]),
        _spherical_phase_breaks=_read_only(relative_breaks, dtype=np.float64),
        _spherical_phase_base=phase_base,
        _spherical_cone_tolerances=_read_only(
            spherical_cone_tolerances,
            dtype=np.float64,
        ),
    )


def _fan_replay_payload(fan: ProjectiveHemisphereFan) -> HemisphereFanReplayPayload:
    payload = HemisphereFanReplayPayload(
        canonical_digest="",
        polygon_vertices=_read_only(fan.polygon_vertices, dtype=np.float64),
        center=_read_only(fan.center, dtype=np.float64),
        boundary_phases=_read_only(fan.boundary_phases, dtype=np.float64),
        virtual_boundary_vertices=_read_only(
            fan.virtual_boundary_vertices,
            dtype=np.float64,
        ),
        virtual_phase_breaks=_read_only(fan.virtual_phase_breaks, dtype=np.float64),
        virtual_source_edges=_read_only(fan.virtual_source_edges, dtype=np.int64),
        virtual_source_parameters=_read_only(
            fan.virtual_source_parameters,
            dtype=np.float64,
        ),
        planar_sector_vertices=_read_only(fan.planar_sector_vertices, dtype=np.float64),
        planar_sector_determinants=_read_only(
            fan.planar_sector_determinants,
            dtype=np.float64,
        ),
        spherical_sector_matrices=_read_only(
            fan.spherical_sector_matrices,
            dtype=np.float64,
        ),
        spherical_sector_inverse_matrices=_read_only(
            fan.spherical_sector_inverse_matrices,
            dtype=np.float64,
        ),
        spherical_sector_determinants=_read_only(
            fan.spherical_sector_determinants,
            dtype=np.float64,
        ),
        barycentric_derivatives=_read_only(
            fan.barycentric_derivatives,
            dtype=np.float64,
        ),
        planar_inverse_edges=_read_only(fan._planar_inverse_edges, dtype=np.float64),
        planar_ray_breaks=_read_only(fan._planar_ray_breaks, dtype=np.float64),
        planar_ray_base=float(fan._planar_ray_base),
        spherical_phase_breaks=_read_only(
            fan._spherical_phase_breaks,
            dtype=np.float64,
        ),
        spherical_phase_base=float(fan._spherical_phase_base),
        spherical_cone_tolerances=_read_only(
            fan._spherical_cone_tolerances,
            dtype=np.float64,
        ),
        construction_certificate=fan.certificate,
        exceptional_center=_read_only(
            fan.exceptional_set.center,
            dtype=np.float64,
        ),
        exceptional_ray_endpoints=_read_only(
            fan.exceptional_set.ray_endpoints,
            dtype=np.float64,
        ),
        exceptional_jacobian_convention=fan.exceptional_set.jacobian_convention,
    )
    return replace(payload, canonical_digest=_replay_payload_digest(payload))


def fan_canonical_digest(fan: ProjectiveHemisphereFan) -> str:
    """Return a canonical digest over every construction and evidence field."""

    if type(fan) is not ProjectiveHemisphereFan:
        raise ValueError("fan must have the exact ProjectiveHemisphereFan type")
    return fan.canonical_digest()


def replay_projective_hemisphere_fan(
    payload: HemisphereFanReplayPayload,
) -> ProjectiveHemisphereFan:
    """Rebuild a fan and reject stale derived evidence deterministically."""

    if type(payload) is not HemisphereFanReplayPayload:
        raise ValueError("payload must have the exact HemisphereFanReplayPayload type")
    if (
        type(payload.construction_certificate)
        is not HemisphereFanConstructionCertificate
    ):
        raise ValueError("payload construction certificate has an invalid type")
    observed_digest = _replay_payload_digest(payload)
    if observed_digest != payload.canonical_digest:
        raise HemisphereFanError(
            HemisphereFanFailureKind.NUMERICALLY_UNRESOLVED,
            "fan replay payload differs from its canonical digest",
        )
    replayed = build_projective_hemisphere_fan(
        payload.polygon_vertices,
        payload.center,
        payload.boundary_phases,
    )
    expected = replayed.replay_payload()
    if not _payloads_match(expected, payload):
        raise HemisphereFanError(
            HemisphereFanFailureKind.NUMERICALLY_UNRESOLVED,
            "fan replay payload differs from deterministic reconstruction",
        )
    return replayed


__all__ = [
    "HemisphereFanError",
    "HemisphereFanFailureKind",
    "HemisphereFanConstructionCertificate",
    "HemisphereFanExceptionalSet",
    "HemisphereFanReplayPayload",
    "ProjectiveHemisphereFan",
    "build_projective_hemisphere_fan",
    "fan_canonical_digest",
    "replay_projective_hemisphere_fan",
]
