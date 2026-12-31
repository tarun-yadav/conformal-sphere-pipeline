"""Schottky-double candidates for native-indexed triangular disks.

The doubled sheet is a computational device.  Nothing in this module certifies
that a returned planar candidate is injective or otherwise valid; that decision
belongs to the independent disk-map certificate owned by the parent pipeline.

The combinatorial construction follows Algorithm 1 of Choi and Lui,
"A Linear Formulation for Disk Conformal Parameterization of Simply-Connected
Open Surfaces", Adv. Comput. Math. 44 (2018), 87--114,
doi:10.1007/s10444-017-9536-x.
"""

from __future__ import annotations

import importlib.metadata
import math
import threading
import warnings
from dataclasses import InitVar, dataclass
from enum import Enum

import numpy as np
from scipy.optimize import least_squares

from ..atlas.disk_topology import (
    DiskTopologyCertificate,
    require_matching_disk_topology,
)
from ..atlas.disk_candidates import disk_uv_digest


_FACTORY_TOKEN = object()
_CANDIDATE_FACTORY_TOKEN = object()
_REQUIRED_LAPY_VERSION = "1.6.0"
_DISK_METHOD_DOI = "10.1007/s10444-017-9536-x"
_FLOAT_EPSILON = np.finfo(np.float64).eps
_SEAM_RESIDUAL_TOLERANCE = 1.0e-6
_INVOLUTION_RESIDUAL_TOLERANCE = 1.0e-6
_LAPY_COMPATIBILITY_LOCK = threading.RLock()


class _NumpyTwoDimensionalCrossCompatibility:
    """Narrow proxy for the NumPy 2.0--2.5 transition used by LaPy 1.6.0."""

    def __init__(self, module: object) -> None:
        self._module = module

    def __getattr__(self, name: str) -> object:
        return getattr(self._module, name)

    def cross(
        self, first: object, second: object, *args: object, **kwargs: object
    ) -> object:
        first_array = np.asarray(first)
        second_array = np.asarray(second)
        if (
            not args
            and not kwargs
            and first_array.ndim >= 1
            and second_array.ndim >= 1
            and first_array.shape[-1] == 2
            and second_array.shape[-1] == 2
        ):
            return (
                first_array[..., 0] * second_array[..., 1]
                - first_array[..., 1] * second_array[..., 0]
            )
        return self._module.cross(first, second, *args, **kwargs)


class DoubleCoverDiskState(str, Enum):
    """Typed terminal state of a double-cover candidate request."""

    UNCERTIFIED_CANDIDATE = "uncertified_candidate"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


class DoubleCoverDiskStage(str, Enum):
    """Stage responsible for an unavailable candidate."""

    BACKEND_DISCOVERY = "backend_discovery"
    SPHERICAL_BACKEND = "spherical_backend"
    INVOLUTION_CONJUGATION = "involution_conjugation"
    DISK_EXTRACTION = "disk_extraction"


@dataclass(frozen=True, slots=True)
class SphericalBackendProvenance:
    """Version and algorithm identity for the spherical backend."""

    package_name: str
    required_version: str
    installed_version: str | None
    callable_name: str
    disk_method_reference_doi: str
    compatibility_policy: str

    def __post_init__(self) -> None:
        if self.package_name != "lapy":
            raise ValueError("the double-cover spherical backend must be lapy")
        if self.required_version != _REQUIRED_LAPY_VERSION:
            raise ValueError("the required lapy version is fixed by this adapter")
        if self.installed_version is not None and (
            not isinstance(self.installed_version, str) or not self.installed_version
        ):
            raise ValueError("installed_version must be a nonempty string or None")
        if self.callable_name != "lapy.conformal.spherical_conformal_map":
            raise ValueError("unexpected spherical backend callable")
        if self.disk_method_reference_doi != _DISK_METHOD_DOI:
            raise ValueError("unexpected double-cover method reference")
        if self.compatibility_policy != "lapy_1_6_numpy_2d_cross_compatibility_only":
            raise ValueError("unexpected spherical backend compatibility policy")


def _read_only(values: np.ndarray, *, dtype: np.dtype) -> np.ndarray:
    copied = np.array(values, dtype=dtype, order="C", copy=True)
    copied.setflags(write=False)
    return copied


@dataclass(frozen=True, slots=True)
class SchottkyDouble:
    """Native-index-preserving double of one certified triangular disk."""

    doubled_vertices: np.ndarray
    doubled_faces: np.ndarray
    physical_to_mirror: np.ndarray
    vertex_involution: np.ndarray
    face_involution: np.ndarray
    physical_vertex_indices: np.ndarray
    physical_face_indices: np.ndarray
    mirror_face_indices: np.ndarray
    boundary_loop: tuple[int, ...]
    native_vertex_count: int
    native_face_count: int
    vertex_count: int
    edge_count: int
    face_count: int
    euler_characteristic: int
    boundary_fixed_point_count: int
    topology_sha256: str
    second_sheet_role: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError("SchottkyDouble must be created by build_schottky_double")
        arrays = {
            "doubled_vertices": (self.doubled_vertices, np.dtype(np.float64)),
            "doubled_faces": (self.doubled_faces, np.dtype(np.int64)),
            "physical_to_mirror": (self.physical_to_mirror, np.dtype(np.int64)),
            "vertex_involution": (self.vertex_involution, np.dtype(np.int64)),
            "face_involution": (self.face_involution, np.dtype(np.int64)),
            "physical_vertex_indices": (
                self.physical_vertex_indices,
                np.dtype(np.int64),
            ),
            "physical_face_indices": (
                self.physical_face_indices,
                np.dtype(np.int64),
            ),
            "mirror_face_indices": (
                self.mirror_face_indices,
                np.dtype(np.int64),
            ),
        }
        for name, (values, dtype) in arrays.items():
            object.__setattr__(self, name, _read_only(values, dtype=dtype))
        if self.doubled_vertices.shape != (self.vertex_count, 3):
            raise ValueError("doubled_vertices has an inconsistent shape")
        if self.doubled_faces.shape != (self.face_count, 3):
            raise ValueError("doubled_faces has an inconsistent shape")
        if self.physical_to_mirror.shape != (self.native_vertex_count,):
            raise ValueError("physical_to_mirror has an inconsistent shape")
        if self.vertex_involution.shape != (self.vertex_count,):
            raise ValueError("vertex_involution has an inconsistent shape")
        if self.face_involution.shape != (self.face_count,):
            raise ValueError("face_involution has an inconsistent shape")
        if self.euler_characteristic != 2:
            raise ValueError(
                "a one-boundary disk double must have Euler characteristic two"
            )
        if self.second_sheet_role != "computational_only":
            raise ValueError("the mirror sheet must be recorded as computational only")

    @property
    def vertices(self) -> np.ndarray:
        """Alias for the doubled backend vertex array."""

        return self.doubled_vertices

    @property
    def faces(self) -> np.ndarray:
        """Alias for the doubled backend face array."""

        return self.doubled_faces

    @property
    def native_indexing_preserved(self) -> bool:
        """Whether physical vertices and faces occupy their native indices."""

        return True


@dataclass(frozen=True, slots=True)
class DoubleCoverDiskCandidate:
    """Native-indexed, explicitly uncertified Choi--Lui-style candidate."""

    state: DoubleCoverDiskState
    schottky_double: SchottkyDouble
    uv: np.ndarray
    raw_uv: np.ndarray
    doubled_sphere: np.ndarray
    backend_provenance: SphericalBackendProvenance
    topology_sha256: str
    uv_sha256: str
    seam_equator_residual: float
    involution_residual: float
    boundary_radius_residual_before: float
    boundary_radius_residual_after: float
    independent_certificate_required: bool
    independent_certificate_accepted: bool
    second_sheet_role: str
    boundary_normalization: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _CANDIDATE_FACTORY_TOKEN:
            raise TypeError(
                "DoubleCoverDiskCandidate must be created by "
                "build_double_cover_disk_candidate"
            )
        if self.state is not DoubleCoverDiskState.UNCERTIFIED_CANDIDATE:
            raise ValueError("a candidate must remain explicitly uncertified")
        if not isinstance(self.schottky_double, SchottkyDouble):
            raise TypeError("schottky_double must be a SchottkyDouble")
        if not isinstance(self.backend_provenance, SphericalBackendProvenance):
            raise TypeError("backend_provenance has an invalid type")
        uv = _read_only(self.uv, dtype=np.dtype(np.float64))
        raw_uv = _read_only(self.raw_uv, dtype=np.dtype(np.float64))
        doubled_sphere = _read_only(
            self.doubled_sphere,
            dtype=np.dtype(np.float64),
        )
        native_shape = (self.schottky_double.native_vertex_count, 2)
        if uv.shape != native_shape or raw_uv.shape != native_shape:
            raise ValueError("candidate UV arrays must preserve native vertex indexing")
        if doubled_sphere.shape != (self.schottky_double.vertex_count, 3):
            raise ValueError("doubled_sphere has an inconsistent shape")
        if not (
            np.isfinite(uv).all()
            and np.isfinite(raw_uv).all()
            and np.isfinite(doubled_sphere).all()
        ):
            raise ValueError("candidate coordinate arrays must be finite")
        residuals = (
            self.seam_equator_residual,
            self.involution_residual,
            self.boundary_radius_residual_before,
            self.boundary_radius_residual_after,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in residuals):
            raise ValueError("candidate residuals must be finite and nonnegative")
        if self.independent_certificate_required is not True:
            raise ValueError("the independent disk certificate must remain required")
        if self.independent_certificate_accepted is not False:
            raise ValueError("this backend cannot accept the independent certificate")
        if self.second_sheet_role != "computational_only":
            raise ValueError("the second sheet cannot be labeled as physical tissue")
        if self.boundary_normalization != "radial_vertices_only":
            raise ValueError("unexpected circular boundary normalization")
        if self.topology_sha256 != self.schottky_double.topology_sha256:
            raise ValueError("candidate topology binding is inconsistent")
        if self.uv_sha256 != disk_uv_digest(uv):
            raise ValueError("candidate UV digest is stale")
        object.__setattr__(self, "uv", uv)
        object.__setattr__(self, "raw_uv", raw_uv)
        object.__setattr__(self, "doubled_sphere", doubled_sphere)

    @property
    def certified(self) -> bool:
        """The backend never certifies its own candidate."""

        return False

    @property
    def seam_equator_residual_max(self) -> float:
        """Alias making the maximum norm explicit."""

        return self.seam_equator_residual

    @property
    def involution_residual_max(self) -> float:
        """Alias making the maximum norm explicit."""

        return self.involution_residual


@dataclass(frozen=True, slots=True)
class DoubleCoverDiskFailure:
    """Typed absence of a double-cover disk candidate."""

    state: DoubleCoverDiskState
    stage: DoubleCoverDiskStage
    reason: str
    exception_type: str
    schottky_double: SchottkyDouble
    backend_provenance: SphericalBackendProvenance
    seam_equator_residual: float | None = None
    involution_residual: float | None = None
    initial_involution_residual: float | None = None
    alignment_condition_number: float | None = None

    def __post_init__(self) -> None:
        if self.state not in {
            DoubleCoverDiskState.BACKEND_UNAVAILABLE,
            DoubleCoverDiskState.NUMERICALLY_UNRESOLVED,
        }:
            raise ValueError("failure must have an unavailable terminal state")
        if not isinstance(self.stage, DoubleCoverDiskStage):
            raise TypeError("stage must be a DoubleCoverDiskStage")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("failure reason must be a nonempty string")
        if not isinstance(self.exception_type, str) or not self.exception_type:
            raise ValueError("exception_type must be a nonempty string")
        if not isinstance(self.schottky_double, SchottkyDouble):
            raise TypeError("schottky_double must be a SchottkyDouble")
        if not isinstance(self.backend_provenance, SphericalBackendProvenance):
            raise TypeError("backend_provenance has an invalid type")
        conjugacy_evidence = (
            self.seam_equator_residual,
            self.involution_residual,
            self.initial_involution_residual,
            self.alignment_condition_number,
        )
        evidence_present = tuple(value is not None for value in conjugacy_evidence)
        if any(evidence_present) and not all(evidence_present):
            raise ValueError("conjugacy residuals must be retained as one evidence set")
        if all(evidence_present):
            assert all(value is not None for value in conjugacy_evidence)
            if any(
                not math.isfinite(value) or value < 0.0
                for value in conjugacy_evidence[:3]
                if value is not None
            ):
                raise ValueError(
                    "conjugacy residual evidence must be finite and nonnegative"
                )
            condition_number = self.alignment_condition_number
            if (
                condition_number is None
                or math.isnan(condition_number)
                or condition_number < 0.0
            ):
                raise ValueError(
                    "alignment condition evidence must be nonnegative and not NaN"
                )
            if self.stage is not DoubleCoverDiskStage.INVOLUTION_CONJUGATION:
                raise ValueError(
                    "conjugacy residuals belong to the involution-conjugation stage"
                )

    @property
    def candidate(self) -> None:
        """Failures cannot expose partial candidate coordinates."""

        return None

    @property
    def independent_certificate_accepted(self) -> bool:
        """No backend failure can carry certificate acceptance."""

        return False


def _edge_incidence_counts(faces: np.ndarray) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for face in faces:
        for local_index in range(3):
            first = int(face[local_index])
            second = int(face[(local_index + 1) % 3])
            edge = (min(first, second), max(first, second))
            counts[edge] = counts.get(edge, 0) + 1
    return counts


def build_schottky_double(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
) -> SchottkyDouble:
    """Glue a reversed computational copy to a certified disk boundary.

    Physical vertices retain indices ``0..V-1`` and physical faces retain
    indices ``0..F-1``.  Only interior mirror vertices are appended, in native
    vertex-index order.  Boundary vertices are fixed points of the involution.
    """

    require_matching_disk_topology(topology, vertices, faces)
    native_vertices = np.array(vertices, dtype=np.float64, order="C", copy=True)
    native_faces = np.array(faces, dtype=np.int64, order="C", copy=True)
    native_vertex_count = len(native_vertices)
    native_face_count = len(native_faces)
    boundary = np.asarray(topology.boundary_loop, dtype=np.int64)
    boundary_mask = np.zeros(native_vertex_count, dtype=bool)
    boundary_mask[boundary] = True
    interior = np.flatnonzero(~boundary_mask).astype(np.int64, copy=False)

    physical_to_mirror = np.arange(native_vertex_count, dtype=np.int64)
    physical_to_mirror[interior] = native_vertex_count + np.arange(
        len(interior), dtype=np.int64
    )
    doubled_vertices = np.vstack((native_vertices, native_vertices[interior]))
    vertex_count = len(doubled_vertices)

    vertex_involution = np.arange(vertex_count, dtype=np.int64)
    vertex_involution[:native_vertex_count] = physical_to_mirror
    vertex_involution[physical_to_mirror[interior]] = interior

    mirror_faces = physical_to_mirror[native_faces[:, [0, 2, 1]]]
    doubled_faces = np.vstack((native_faces, mirror_faces))
    face_count = len(doubled_faces)
    face_involution = np.concatenate(
        (
            np.arange(native_face_count, face_count, dtype=np.int64),
            np.arange(native_face_count, dtype=np.int64),
        )
    )

    incidences = _edge_incidence_counts(doubled_faces)
    if any(count != 2 for count in incidences.values()):
        raise ArithmeticError("the constructed Schottky double is not closed")
    edge_count = len(incidences)
    expected_vertex_count = 2 * topology.vertex_count - len(boundary)
    expected_edge_count = 2 * topology.edge_count - len(boundary)
    expected_face_count = 2 * topology.face_count
    if (
        vertex_count != expected_vertex_count
        or edge_count != expected_edge_count
        or face_count != expected_face_count
    ):
        raise ArithmeticError("the Schottky double has inconsistent topology counts")
    euler_characteristic = vertex_count - edge_count + face_count
    if euler_characteristic != 2:
        raise ArithmeticError("the Schottky double is not a genus-zero closed mesh")

    return SchottkyDouble(
        doubled_vertices=doubled_vertices,
        doubled_faces=doubled_faces,
        physical_to_mirror=physical_to_mirror,
        vertex_involution=vertex_involution,
        face_involution=face_involution,
        physical_vertex_indices=np.arange(native_vertex_count, dtype=np.int64),
        physical_face_indices=np.arange(native_face_count, dtype=np.int64),
        mirror_face_indices=np.arange(native_face_count, face_count, dtype=np.int64),
        boundary_loop=topology.boundary_loop,
        native_vertex_count=native_vertex_count,
        native_face_count=native_face_count,
        vertex_count=vertex_count,
        edge_count=edge_count,
        face_count=face_count,
        euler_characteristic=euler_characteristic,
        boundary_fixed_point_count=len(boundary),
        topology_sha256=topology.certificate_sha256,
        second_sheet_role="computational_only",
        _factory_token=_FACTORY_TOKEN,
    )


def _backend_provenance(installed_version: str | None) -> SphericalBackendProvenance:
    return SphericalBackendProvenance(
        package_name="lapy",
        required_version=_REQUIRED_LAPY_VERSION,
        installed_version=installed_version,
        callable_name="lapy.conformal.spherical_conformal_map",
        disk_method_reference_doi=_DISK_METHOD_DOI,
        compatibility_policy="lapy_1_6_numpy_2d_cross_compatibility_only",
    )


def _installed_lapy_version() -> str:
    return importlib.metadata.version("lapy")


def _call_lapy_spherical_map(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    from lapy import TriaMesh
    from lapy import conformal as lapy_conformal

    tria = TriaMesh(
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int32),
    )
    if int(tria.euler()) != 2:
        raise ValueError("the doubled backend mesh must have Euler characteristic two")
    with _LAPY_COMPATIBILITY_LOCK:
        original_numpy = lapy_conformal.np
        lapy_conformal.np = _NumpyTwoDimensionalCrossCompatibility(original_numpy)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Arrays of 2-dimensional vectors are deprecated\..*",
                    category=DeprecationWarning,
                    module=r"lapy\.conformal",
                )
                result = lapy_conformal.spherical_conformal_map(tria)
        finally:
            lapy_conformal.np = original_numpy
    return np.asarray(result, dtype=np.float64)


def _validated_backend_sphere(
    values: np.ndarray,
    *,
    vertex_count: int,
) -> np.ndarray:
    sphere = np.asarray(values, dtype=np.float64)
    if sphere.shape != (vertex_count, 3):
        raise ArithmeticError("lapy returned an array with the wrong shape")
    if not np.isfinite(sphere).all():
        raise ArithmeticError("lapy returned nonfinite spherical coordinates")
    norms = np.linalg.norm(sphere, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= np.finfo(np.float64).tiny):
        raise ArithmeticError("lapy returned a zero or unresolved sphere vector")
    normalized = sphere / norms[:, None]
    if not np.isfinite(normalized).all():
        raise ArithmeticError("sphere normalization is numerically unresolved")
    return normalized


def _rotation_to_north(normal: np.ndarray) -> np.ndarray:
    north = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    cosine = float(np.dot(normal, north))
    cosine = min(1.0, max(-1.0, cosine))
    axis = np.cross(normal, north)
    sine = float(np.linalg.norm(axis))
    if sine <= 64.0 * _FLOAT_EPSILON:
        if cosine >= 0.0:
            return np.eye(3, dtype=np.float64)
        return np.diag((1.0, -1.0, -1.0)).astype(np.float64)
    axis /= sine
    x_value, y_value, z_value = axis
    cross_matrix = np.array(
        (
            (0.0, -z_value, y_value),
            (z_value, 0.0, -x_value),
            (-y_value, x_value, 0.0),
        ),
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + sine * cross_matrix
        + (1.0 - cosine) * (cross_matrix @ cross_matrix)
    )


def _stereographic_scale_on_sphere(
    sphere: np.ndarray,
    scale: float,
) -> np.ndarray:
    if not math.isfinite(scale) or scale <= 0.0:
        raise ArithmeticError("seam Mobius scale is not finite and positive")
    x_values = sphere[:, 0]
    y_values = sphere[:, 1]
    z_values = sphere[:, 2]
    scale_squared = scale * scale
    denominator = (1.0 - z_values) + scale_squared * (1.0 + z_values)
    if not np.isfinite(denominator).all() or np.any(denominator <= 0.0):
        raise ArithmeticError("seam Mobius denominator is numerically unresolved")
    transformed = np.column_stack(
        (
            2.0 * scale * x_values / denominator,
            2.0 * scale * y_values / denominator,
            (scale_squared * (1.0 + z_values) - (1.0 - z_values)) / denominator,
        )
    )
    norms = np.linalg.norm(transformed, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0.0):
        raise ArithmeticError("seam Mobius transform returned invalid coordinates")
    return transformed / norms[:, None]


@dataclass(frozen=True, slots=True)
class _InvolutionAlignment:
    sphere: np.ndarray
    seam_equator_residual: float
    involution_residual: float
    initial_involution_residual: float
    condition_number: float
    optimizer_success: bool
    optimizer_message: str


def _initial_fixed_circle(
    sphere: np.ndarray,
    doubled: SchottkyDouble,
) -> tuple[np.ndarray, float, float]:
    """Estimate the involution's fixed circle from its fixed vertices."""

    boundary = np.asarray(doubled.boundary_loop, dtype=np.int64)
    seam = sphere[boundary]
    center = np.mean(seam, axis=0, dtype=np.float64)
    centered = seam - center
    try:
        _, singular_values, right_vectors = np.linalg.svd(
            centered,
            full_matrices=False,
        )
    except np.linalg.LinAlgError as error:
        raise ArithmeticError("seam-circle fit did not converge") from error
    if len(singular_values) < 2 or singular_values[0] <= 0.0:
        raise ArithmeticError("seam-circle fit is degenerate")
    rank_tolerance = 4096.0 * _FLOAT_EPSILON * singular_values[0]
    if singular_values[1] <= rank_tolerance:
        raise ArithmeticError("seam vertices do not resolve a spherical circle")
    normal = np.asarray(right_vectors[-1], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    offset = float(np.dot(center, normal))
    tie_tolerance = 1024.0 * _FLOAT_EPSILON
    if abs(offset) <= tie_tolerance:
        pivot = int(np.argmax(np.abs(normal)))
        if normal[pivot] < 0.0:
            normal = -normal
            offset = -offset
    elif offset > 0.0:
        normal = -normal
        offset = -offset
    if not math.isfinite(offset) or abs(offset) >= 1.0 - 4096.0 * _FLOAT_EPSILON:
        raise ArithmeticError("fitted seam circle has unresolved spherical radius")
    seam_condition = float(singular_values[0] / singular_values[1])
    if not math.isfinite(seam_condition):
        raise ArithmeticError("seam-circle conditioning is nonfinite")
    return normal, offset, seam_condition


def _normal_tangent_frame(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pivot = int(np.argmin(np.abs(normal)))
    axis = np.zeros(3, dtype=np.float64)
    axis[pivot] = 1.0
    first = axis - float(np.dot(axis, normal)) * normal
    first_norm = float(np.linalg.norm(first))
    if not math.isfinite(first_norm) or first_norm <= 4096.0 * _FLOAT_EPSILON:
        raise ArithmeticError("fixed-circle tangent frame is unresolved")
    first /= first_norm
    second = np.cross(normal, first)
    second_norm = float(np.linalg.norm(second))
    if not math.isfinite(second_norm) or second_norm <= 4096.0 * _FLOAT_EPSILON:
        raise ArithmeticError("fixed-circle tangent frame is degenerate")
    second /= second_norm
    return first, second


def _circle_parameters(
    parameters: np.ndarray,
    *,
    initial_normal: np.ndarray,
    tangent_first: np.ndarray,
    tangent_second: np.ndarray,
) -> tuple[np.ndarray, float]:
    normal = (
        initial_normal
        + float(parameters[0]) * tangent_first
        + float(parameters[1]) * tangent_second
    )
    normal_norm = float(np.linalg.norm(normal))
    if not math.isfinite(normal_norm) or normal_norm <= 4096.0 * _FLOAT_EPSILON:
        raise ArithmeticError("fitted fixed-circle normal is unresolved")
    normal /= normal_norm
    offset = math.tanh(float(parameters[2]))
    margin = 4096.0 * _FLOAT_EPSILON
    offset = min(1.0 - margin, max(-1.0 + margin, offset))
    return normal, offset


def _align_fixed_circle(
    sphere: np.ndarray,
    *,
    normal: np.ndarray,
    offset: float,
) -> np.ndarray:
    """Map one oriented spherical circle to the equator by a Mobius map."""

    rotation = _rotation_to_north(normal)
    rotated = sphere @ rotation.T
    scale = math.sqrt((1.0 - offset) / (1.0 + offset))
    return _stereographic_scale_on_sphere(rotated, scale)


def _involution_residual_vectors(
    aligned: np.ndarray,
    doubled: SchottkyDouble,
) -> np.ndarray:
    physical = np.arange(doubled.native_vertex_count, dtype=np.int64)
    reflected_physical = aligned[physical].copy()
    reflected_physical[:, 2] *= -1.0
    return aligned[doubled.physical_to_mirror] - reflected_physical


def _maximum_involution_residual(
    aligned: np.ndarray,
    doubled: SchottkyDouble,
) -> float:
    return float(
        np.max(
            np.linalg.norm(_involution_residual_vectors(aligned, doubled), axis=1),
            initial=0.0,
        )
    )


def _fit_and_align_involution(
    sphere: np.ndarray,
    doubled: SchottkyDouble,
) -> _InvolutionAlignment:
    """Conjugate sheet exchange to reflection using every involution pair.

    An anti-Mobius involution with fixed circle ``C`` is conjugate to
    ``R(x,y,z)=(x,y,-z)`` by any orientation-preserving Mobius map taking
    ``C`` to the equator.  We fit the three parameters of ``C`` by solving

    ``min_C sum_i ||M_C(sphere[tau(i)]) - R M_C(sphere[i])||^2``

    over every native physical vertex, including the fixed seam vertices.
    This is a single global Mobius correction.  Coordinates are never adjusted
    pair by pair; failure to reach the declared maximum residual is retained as
    a numerical failure rather than hidden by artificial symmetrization.
    """

    normal, offset, seam_condition = _initial_fixed_circle(sphere, doubled)
    tie_tolerance = 1024.0 * _FLOAT_EPSILON
    tangent_first, tangent_second = _normal_tangent_frame(normal)
    initial_parameters = np.array(
        (0.0, 0.0, math.atanh(offset)),
        dtype=np.float64,
    )

    def aligned_at(parameters: np.ndarray) -> np.ndarray:
        fitted_normal, fitted_offset = _circle_parameters(
            parameters,
            initial_normal=normal,
            tangent_first=tangent_first,
            tangent_second=tangent_second,
        )
        return _align_fixed_circle(
            sphere,
            normal=fitted_normal,
            offset=fitted_offset,
        )

    initial_aligned = aligned_at(initial_parameters)
    initial_residual = _maximum_involution_residual(initial_aligned, doubled)
    boundary = np.asarray(doubled.boundary_loop, dtype=np.int64)
    initial_seam_residual = float(
        np.max(np.abs(initial_aligned[boundary, 2]), initial=0.0)
    )
    if (
        initial_residual <= _INVOLUTION_RESIDUAL_TOLERANCE
        and initial_seam_residual <= _SEAM_RESIDUAL_TOLERANCE
    ):
        aligned = initial_aligned
        condition_number = seam_condition
        optimizer_success = True
        optimizer_message = "fixed-circle initialization met tolerance"
    else:

        def objective(parameters: np.ndarray) -> np.ndarray:
            return _involution_residual_vectors(
                aligned_at(parameters),
                doubled,
            ).ravel()

        try:
            fit = least_squares(
                objective,
                initial_parameters,
                method="trf",
                x_scale=np.ones(3, dtype=np.float64),
                ftol=1.0e-13,
                xtol=1.0e-13,
                gtol=1.0e-13,
                max_nfev=512,
            )
        except (ArithmeticError, FloatingPointError, ValueError) as error:
            raise ArithmeticError(
                "all-pair involution-conjugation solve was numerically unresolved"
            ) from error
        aligned = aligned_at(fit.x)
        try:
            singular_values = np.linalg.svd(
                np.asarray(fit.jac, dtype=np.float64),
                compute_uv=False,
            )
        except np.linalg.LinAlgError as error:
            raise ArithmeticError(
                "involution-conjugation Jacobian factorization did not converge"
            ) from error
        if len(singular_values) < 3 or singular_values[0] <= 0.0:
            condition_number = math.inf
        else:
            rank_tolerance = 4096.0 * _FLOAT_EPSILON * singular_values[0]
            condition_number = (
                math.inf
                if singular_values[-1] <= rank_tolerance
                else float(singular_values[0] / singular_values[-1])
            )
        optimizer_success = bool(fit.success and math.isfinite(condition_number))
        optimizer_message = str(fit.message).strip() or "no optimizer detail"

    involution_residual = _maximum_involution_residual(aligned, doubled)
    seam_equator_residual = float(np.max(np.abs(aligned[boundary, 2]), initial=0.0))
    residuals = (
        seam_equator_residual,
        involution_residual,
        initial_residual,
    )
    if any(not math.isfinite(value) or value < 0.0 for value in residuals):
        raise ArithmeticError("involution-conjugation evidence is nonfinite")
    if math.isnan(condition_number) or condition_number < 0.0:
        raise ArithmeticError("involution-conjugation conditioning is invalid")

    physical = np.arange(doubled.native_vertex_count, dtype=np.int64)
    interior = physical[doubled.physical_to_mirror != physical]
    if len(interior) == 0:
        raise ArithmeticError(
            "the two computational sheets have no distinct interior vertices"
        )
    mirror = doubled.physical_to_mirror[interior]
    sheet_contrast = float(np.mean(aligned[interior, 2] - aligned[mirror, 2]))
    if not math.isfinite(sheet_contrast) or abs(sheet_contrast) <= tie_tolerance:
        raise ArithmeticError("the spherical backend did not resolve the two sheets")
    if sheet_contrast > 0.0:
        aligned = aligned.copy()
        aligned[:, 1] *= -1.0
        aligned[:, 2] *= -1.0
    return _InvolutionAlignment(
        sphere=aligned,
        seam_equator_residual=seam_equator_residual,
        involution_residual=involution_residual,
        initial_involution_residual=initial_residual,
        condition_number=condition_number,
        optimizer_success=optimizer_success,
        optimizer_message=optimizer_message,
    )


def _raw_physical_uv(
    sphere: np.ndarray,
    *,
    native_vertex_count: int,
) -> np.ndarray:
    physical = sphere[:native_vertex_count]
    denominator = 1.0 - physical[:, 2]
    if not np.isfinite(denominator).all() or np.any(
        denominator <= 4096.0 * _FLOAT_EPSILON
    ):
        raise ArithmeticError(
            "physical-sheet stereographic projection meets the projection pole"
        )
    uv = physical[:, :2] / denominator[:, None]
    if not np.isfinite(uv).all():
        raise ArithmeticError("physical-sheet stereographic projection is nonfinite")
    return uv


def _orient_and_phase_sphere(
    sphere: np.ndarray,
    doubled: SchottkyDouble,
) -> np.ndarray:
    boundary = np.asarray(doubled.boundary_loop, dtype=np.int64)
    oriented = sphere.copy()
    raw_uv = _raw_physical_uv(
        oriented,
        native_vertex_count=doubled.native_vertex_count,
    )
    boundary_uv = raw_uv[boundary]
    next_boundary_uv = np.roll(boundary_uv, -1, axis=0)
    signed_double_area = float(
        math.fsum(
            float(first[0] * second[1] - first[1] * second[0])
            for first, second in zip(
                boundary_uv,
                next_boundary_uv,
                strict=True,
            )
        )
    )
    area_scale = max(1.0, float(np.max(np.abs(boundary_uv), initial=0.0)) ** 2)
    if (
        not math.isfinite(signed_double_area)
        or abs(signed_double_area) <= 4096.0 * _FLOAT_EPSILON * area_scale
    ):
        raise ArithmeticError("the extracted boundary orientation is unresolved")
    if signed_double_area < 0.0:
        oriented[:, 1] *= -1.0

    origin = oriented[boundary[0], :2]
    origin_radius = float(np.linalg.norm(origin))
    if not math.isfinite(origin_radius) or origin_radius <= 4096.0 * _FLOAT_EPSILON:
        raise ArithmeticError("the boundary phase origin is unresolved")
    cosine = float(origin[0] / origin_radius)
    sine = float(origin[1] / origin_radius)
    x_values = oriented[:, 0].copy()
    y_values = oriented[:, 1].copy()
    oriented[:, 0] = cosine * x_values + sine * y_values
    oriented[:, 1] = -sine * x_values + cosine * y_values
    norms = np.linalg.norm(oriented, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0.0):
        raise ArithmeticError("phase normalization returned invalid sphere coordinates")
    return oriented / norms[:, None]


def _extract_disk_candidate_arrays(
    sphere: np.ndarray,
    doubled: SchottkyDouble,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    boundary = np.asarray(doubled.boundary_loop, dtype=np.int64)
    raw_uv = _raw_physical_uv(
        sphere,
        native_vertex_count=doubled.native_vertex_count,
    )
    boundary_radii = np.linalg.norm(raw_uv[boundary], axis=1)
    if not np.isfinite(boundary_radii).all() or np.any(
        boundary_radii <= np.finfo(np.float64).tiny
    ):
        raise ArithmeticError("radial boundary normalization is unresolved")
    boundary_radius_residual_before = float(
        np.max(np.abs(boundary_radii - 1.0), initial=0.0)
    )
    uv = raw_uv.copy()
    uv[boundary] /= boundary_radii[:, None]
    if not np.isfinite(uv).all():
        raise ArithmeticError("radial boundary normalization returned nonfinite UVs")
    boundary_radius_residual_after = float(
        np.max(
            np.abs(np.linalg.norm(uv[boundary], axis=1) - 1.0),
            initial=0.0,
        )
    )
    seam_equator_residual = float(np.max(np.abs(sphere[boundary, 2]), initial=0.0))
    reflected = sphere.copy()
    reflected[:, 2] *= -1.0
    involution_residual = float(
        np.max(
            np.linalg.norm(
                sphere[doubled.vertex_involution] - reflected,
                axis=1,
            ),
            initial=0.0,
        )
    )
    residuals = (
        seam_equator_residual,
        involution_residual,
        boundary_radius_residual_before,
        boundary_radius_residual_after,
    )
    if not np.isfinite(residuals).all():
        raise ArithmeticError("candidate residual calculation is nonfinite")
    if seam_equator_residual > _SEAM_RESIDUAL_TOLERANCE:
        raise ArithmeticError(
            "fitted double seam does not resolve to the equator within tolerance"
        )
    if involution_residual > _INVOLUTION_RESIDUAL_TOLERANCE:
        raise ArithmeticError(
            "spherical double does not realize equatorial reflection within tolerance"
        )
    return (
        uv,
        raw_uv,
        seam_equator_residual,
        involution_residual,
        boundary_radius_residual_before,
        boundary_radius_residual_after,
    )


def _failure(
    *,
    state: DoubleCoverDiskState,
    stage: DoubleCoverDiskStage,
    error: BaseException,
    doubled: SchottkyDouble,
    provenance: SphericalBackendProvenance,
    seam_equator_residual: float | None = None,
    involution_residual: float | None = None,
    initial_involution_residual: float | None = None,
    alignment_condition_number: float | None = None,
) -> DoubleCoverDiskFailure:
    detail = str(error).strip() or "no backend detail was provided"
    return DoubleCoverDiskFailure(
        state=state,
        stage=stage,
        reason=f"{type(error).__name__}: {detail}",
        exception_type=type(error).__name__,
        schottky_double=doubled,
        backend_provenance=provenance,
        seam_equator_residual=seam_equator_residual,
        involution_residual=involution_residual,
        initial_involution_residual=initial_involution_residual,
        alignment_condition_number=alignment_condition_number,
    )


def build_double_cover_disk_candidate(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
) -> DoubleCoverDiskCandidate | DoubleCoverDiskFailure:
    """Build an uncertified Choi--Lui-style physical-sheet disk candidate.

    LaPy supplies only the spherical map of the computational Schottky double.
    This adapter conjugates the fitted seam circle to the equator, extracts the
    physical sheet by stereographic projection, and applies the paper's radial
    boundary-vertex normalization.  It does not implement the paper's later
    linear Beltrami correction and does not establish injectivity.  The parent
    pipeline must independently certify any returned candidate.
    """

    doubled = build_schottky_double(vertices, faces, topology)
    try:
        installed_version = _installed_lapy_version()
    except (
        ImportError,
        ModuleNotFoundError,
        importlib.metadata.PackageNotFoundError,
    ) as error:
        provenance = _backend_provenance(None)
        return _failure(
            state=DoubleCoverDiskState.BACKEND_UNAVAILABLE,
            stage=DoubleCoverDiskStage.BACKEND_DISCOVERY,
            error=error,
            doubled=doubled,
            provenance=provenance,
        )
    provenance = _backend_provenance(installed_version)
    if installed_version != _REQUIRED_LAPY_VERSION:
        error = RuntimeError(
            f"double-cover backend requires lapy=={_REQUIRED_LAPY_VERSION}; "
            f"found {installed_version}"
        )
        return _failure(
            state=DoubleCoverDiskState.BACKEND_UNAVAILABLE,
            stage=DoubleCoverDiskStage.BACKEND_DISCOVERY,
            error=error,
            doubled=doubled,
            provenance=provenance,
        )

    try:
        backend_values = _call_lapy_spherical_map(
            doubled.doubled_vertices,
            doubled.doubled_faces,
        )
        sphere = _validated_backend_sphere(
            backend_values,
            vertex_count=doubled.vertex_count,
        )
    except (ImportError, ModuleNotFoundError) as error:
        return _failure(
            state=DoubleCoverDiskState.BACKEND_UNAVAILABLE,
            stage=DoubleCoverDiskStage.SPHERICAL_BACKEND,
            error=error,
            doubled=doubled,
            provenance=provenance,
        )
    except Exception as error:
        return _failure(
            state=DoubleCoverDiskState.NUMERICALLY_UNRESOLVED,
            stage=DoubleCoverDiskStage.SPHERICAL_BACKEND,
            error=error,
            doubled=doubled,
            provenance=provenance,
        )

    try:
        alignment = _fit_and_align_involution(sphere, doubled)
    except Exception as error:
        return _failure(
            state=DoubleCoverDiskState.NUMERICALLY_UNRESOLVED,
            stage=DoubleCoverDiskStage.INVOLUTION_CONJUGATION,
            error=error,
            doubled=doubled,
            provenance=provenance,
        )
    if (
        not alignment.optimizer_success
        or alignment.seam_equator_residual > _SEAM_RESIDUAL_TOLERANCE
        or alignment.involution_residual > _INVOLUTION_RESIDUAL_TOLERANCE
    ):
        error = ArithmeticError(
            "all-pair Mobius conjugation did not realize equatorial reflection; "
            f"involution_residual={alignment.involution_residual:.17g}; "
            "initial_involution_residual="
            f"{alignment.initial_involution_residual:.17g}; "
            f"seam_equator_residual={alignment.seam_equator_residual:.17g}; "
            f"condition_number={alignment.condition_number:.17g}; "
            f"optimizer={alignment.optimizer_message}"
        )
        return _failure(
            state=DoubleCoverDiskState.NUMERICALLY_UNRESOLVED,
            stage=DoubleCoverDiskStage.INVOLUTION_CONJUGATION,
            error=error,
            doubled=doubled,
            provenance=provenance,
            seam_equator_residual=alignment.seam_equator_residual,
            involution_residual=alignment.involution_residual,
            initial_involution_residual=alignment.initial_involution_residual,
            alignment_condition_number=alignment.condition_number,
        )
    try:
        sphere = _orient_and_phase_sphere(alignment.sphere, doubled)
    except Exception as error:
        return _failure(
            state=DoubleCoverDiskState.NUMERICALLY_UNRESOLVED,
            stage=DoubleCoverDiskStage.INVOLUTION_CONJUGATION,
            error=error,
            doubled=doubled,
            provenance=provenance,
            seam_equator_residual=alignment.seam_equator_residual,
            involution_residual=alignment.involution_residual,
            initial_involution_residual=alignment.initial_involution_residual,
            alignment_condition_number=alignment.condition_number,
        )

    try:
        (
            uv,
            raw_uv,
            seam_residual,
            involution_residual,
            radius_residual_before,
            radius_residual_after,
        ) = _extract_disk_candidate_arrays(sphere, doubled)
    except Exception as error:
        return _failure(
            state=DoubleCoverDiskState.NUMERICALLY_UNRESOLVED,
            stage=DoubleCoverDiskStage.DISK_EXTRACTION,
            error=error,
            doubled=doubled,
            provenance=provenance,
        )

    return DoubleCoverDiskCandidate(
        state=DoubleCoverDiskState.UNCERTIFIED_CANDIDATE,
        schottky_double=doubled,
        uv=uv,
        raw_uv=raw_uv,
        doubled_sphere=sphere,
        backend_provenance=provenance,
        topology_sha256=topology.certificate_sha256,
        uv_sha256=disk_uv_digest(uv),
        seam_equator_residual=seam_residual,
        involution_residual=involution_residual,
        boundary_radius_residual_before=radius_residual_before,
        boundary_radius_residual_after=radius_residual_after,
        independent_certificate_required=True,
        independent_certificate_accepted=False,
        second_sheet_role="computational_only",
        boundary_normalization="radial_vertices_only",
        _factory_token=_CANDIDATE_FACTORY_TOKEN,
    )


__all__ = [
    "DoubleCoverDiskCandidate",
    "DoubleCoverDiskFailure",
    "DoubleCoverDiskStage",
    "DoubleCoverDiskState",
    "SchottkyDouble",
    "SphericalBackendProvenance",
    "build_double_cover_disk_candidate",
    "build_schottky_double",
]
