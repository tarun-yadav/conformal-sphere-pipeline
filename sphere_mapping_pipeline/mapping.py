"""Topology-aware entry points for the supported surface maps."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .atlas.annular_pipeline import (
    AnnularAtlasConfig,
    AnnularAtlasResult,
    build_annular_spherical_atlas,
)
from .atlas.balanced_circle import (
    BALANCED_CIRCLE_NAMES,
    BalancedCircle,
    fit_balanced_circle,
)
from .atlas.band import ReferenceModulusChoice
from .atlas.curvature_meridian import CurvatureMeridian
from .atlas.disk_pipeline import (
    CertifiedDiskSphereAtlas,
    build_disk_sphere_atlas,
    orient_disk_by_curvature,
)
from .atlas.topology import DeclaredCutMetadata, GeometryOrigin
from .boundary import extract_boundary_loops
from .geometry.boundary import oriented_boundary_edges
from .mesh_qc import validate_triangle_mesh
from .spherical.parameterize import ParameterizationResult, parameterize_sphere

DEFAULT_DISK_CHART = "selected-fan"
DISK_CHARTS = (*BALANCED_CIRCLE_NAMES, DEFAULT_DISK_CHART)


class SurfaceKind(str, Enum):
    """Supported native topologies; branch openings remain boundaries."""

    CLOSED = "closed"
    DISK = "disk"
    ANNULUS = "annulus"


@dataclass(frozen=True, slots=True)
class SurfaceTopology:
    """Validated topology signature and native boundary vertex cycles."""

    kind: SurfaceKind
    euler_characteristic: int
    boundary_loops: tuple[np.ndarray, ...]


@dataclass(frozen=True, slots=True)
class DiskInputs:
    """Choose the fixed balanced circle or the candidate-selected fan.

    "balanced-circle" and "balanced-circle-v1" both fit the supplied
    triangles and orient the analytic lift by curvature. The default
    selected fan supports paired landmarks or a curvature meridian.
    """

    landmark_vertex_indices: np.ndarray | None = None
    reference_landmarks: np.ndarray | None = None
    orientation: str | None = None
    chart: str = DEFAULT_DISK_CHART


@dataclass(frozen=True, slots=True)
class AnnulusInputs:
    """Boundary roles, cut provenance, and training-bound reference modulus."""

    start_boundary: np.ndarray
    end_boundary: np.ndarray
    start_cut_metadata: DeclaredCutMetadata
    end_cut_metadata: DeclaredCutMetadata
    geometry_origin: GeometryOrigin
    reference_choice: ReferenceModulusChoice
    config: AnnularAtlasConfig | None = None


@dataclass(frozen=True, slots=True)
class MappingResult:
    """Native mesh plus a topology-specific coordinate and certificate payload."""

    topology: SurfaceTopology
    native_vertices: np.ndarray
    native_faces: np.ndarray
    payload: (
        ParameterizationResult
        | CertifiedDiskSphereAtlas
        | BalancedCircle
        | AnnularAtlasResult
    )
    curvature_meridian: CurvatureMeridian | None = None


class UnsupportedTopologyError(ValueError):
    """Input cannot use the requested maintained topology route."""


class MissingMappingInputError(ValueError):
    """Required topology-specific metadata has not been supplied."""


def classify_surface(vertices: np.ndarray, faces: np.ndarray) -> SurfaceTopology:
    """Classify a connected, oriented genus-zero triangular surface.

    Parameters
    ----------
    vertices : array_like, shape (V, 3)
        Native physical coordinates in one consistent length unit.
    faces : array_like, shape (F, 3)
        Integer zero-based vertex indices with consistent orientation.

    Returns
    -------
    SurfaceTopology
        Closed (chi=2), disk (chi=1), or annulus (chi=0), with native
        boundary loops. Classification preserves the supplied mesh.

    Raises
    ------
    UnsupportedTopologyError
        The surface is disconnected or has unsupported topology, including
        genus-zero walls with three or more boundaries.
    ValueError
        Mesh validation finds invalid geometry, connectivity, or orientation.
    """

    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces)
    if not np.issubdtype(face_array.dtype, np.integer):
        raise ValueError("faces must contain integer vertex indices")
    report = validate_triangle_mesh(
        vertex_array,
        face_array,
        require_manifold=True,
    )
    if report.connected_components != 1:
        raise UnsupportedTopologyError("mesh must have one connected component")

    oriented_boundary_edges(vertex_array, face_array)
    loops = tuple(
        np.asarray(loop.vertex_indices, dtype=np.int64)
        for loop in extract_boundary_loops(vertex_array, face_array)
    )
    signature = (report.euler_characteristic, len(loops))
    kind = {
        (2, 0): SurfaceKind.CLOSED,
        (1, 1): SurfaceKind.DISK,
        (0, 2): SurfaceKind.ANNULUS,
    }.get(signature)
    if kind is None:
        raise UnsupportedTopologyError(
            "unsupported surface topology: "
            f"chi={signature[0]}, boundaries={signature[1]}"
        )
    return SurfaceTopology(
        kind=kind,
        euler_characteristic=report.euler_characteristic,
        boundary_loops=loops,
    )


def map_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    route: str | SurfaceKind = "auto",
    disk_inputs: DiskInputs | None = None,
    annulus_inputs: AnnulusInputs | None = None,
) -> MappingResult:
    """Construct topology-matched coordinates while retaining the native mesh.

    ``vertices`` has shape (V, 3) in consistent physical length units;
    ``faces`` has shape (F, 3) with oriented zero-based indices. ``route``
    is auto, closed, disk, or annulus. An explicit route must match topology.
    Disk landmarks must be supplied as paired native indices and reference
    positions. For a one-rim wall use DiskInputs(chart="balanced-circle")
    to request the fixed analytic construction with its orientation. Setting
    orientation alone retains the selected fan for compatibility. Annular input
    requires named boundary roles, declared cuts,
    and a reference modulus chosen from the declared training partition.

    Returns MappingResult containing native arrays and the route-specific
    certified payload. Spherical/disk addresses are dimensionless; physical
    measurements use the native metric. A map certificate is not a curvature
    accuracy or anatomical correspondence certificate. The disk gauge may
    retain an unfixed rotation. The optional curvature meridian composes with
    the continuous hemisphere carrier and refuses an ambiguous wall.

    Raises UnsupportedTopologyError for unsupported or mismatched topology,
    MissingMappingInputError for incomplete route metadata, ValueError for
    inputs intended for a different surface, and TypeError for metadata of
    the wrong type. Numerical construction/certification failures
    propagate; the function adds no physical caps or alternative topology.
    """

    mesh = _Surface(vertices, faces)
    return mesh.map(route, disk_inputs, annulus_inputs)


class _Surface:
    """Bind a validated topology to its arrays for the duration of a single fit."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        original_faces = np.asarray(faces)
        self.topology = classify_surface(self.vertices, original_faces)
        self.faces = np.asarray(original_faces, dtype=np.int64)

    def map(
        self,
        route: str | SurfaceKind,
        disk_inputs: DiskInputs | None,
        annulus_inputs: AnnulusInputs | None,
    ) -> MappingResult:
        """Route this mesh without a second topology pass after reading metadata."""
        topology = self.topology
        _validate_route(route, topology.kind, disk_inputs, annulus_inputs)
        if topology.kind is SurfaceKind.DISK:
            options = DiskInputs() if disk_inputs is None else disk_inputs
            return _map_disk(topology, self.vertices, self.faces, options)
        if topology.kind is SurfaceKind.ANNULUS:
            payload = _map_annulus(self.vertices, self.faces, annulus_inputs)
        else:
            payload = parameterize_sphere(self.vertices, self.faces, method="conformal")
        return MappingResult(topology, self.vertices, self.faces, payload)


def _validate_route(
    route: str | SurfaceKind,
    kind: SurfaceKind,
    disk: DiskInputs | None,
    annulus: AnnulusInputs | None,
) -> None:
    if route != "auto":
        try:
            requested = SurfaceKind(route)
        except ValueError as error:
            raise ValueError("route must be auto, closed, disk, or annulus") from error
        if requested is not kind:
            raise UnsupportedTopologyError(
                f"requested {requested.value} route for a {kind.value} mesh"
            )
    if disk is not None and kind is not SurfaceKind.DISK:
        raise ValueError("disk_inputs require a one-boundary surface")
    if annulus is not None and kind is not SurfaceKind.ANNULUS:
        raise ValueError("annulus_inputs require a two-boundary surface")


def _map_disk(
    topology: SurfaceTopology,
    vertices: np.ndarray,
    faces: np.ndarray,
    options: DiskInputs,
) -> MappingResult:
    if not isinstance(options, DiskInputs):
        raise TypeError("disk_inputs must be DiskInputs")
    indices = options.landmark_vertex_indices
    landmarks = options.reference_landmarks
    if (indices is None) != (landmarks is None):
        raise MissingMappingInputError(
            "disk landmark indices and reference landmarks must be supplied together"
        )
    if options.orientation not in (None, "curvature-meridian"):
        raise ValueError("unknown disk orientation")
    if options.orientation is not None and indices is not None:
        raise ValueError("use either curvature meridian or paired landmarks")

    if options.chart in BALANCED_CIRCLE_NAMES:
        if indices is not None:
            raise ValueError("the balanced circle uses curvature without landmarks")
        circle = fit_balanced_circle(vertices, faces)
        return MappingResult(
            topology,
            circle.native.source_vertices,
            circle.native.source_faces,
            circle,
            circle.placement,
        )
    if options.chart != "selected-fan":
        raise ValueError("unknown disk chart")

    orient = options.orientation == "curvature-meridian"
    centering = {"centering_quadrature_maximum_order": 48} if orient else {}
    fan = build_disk_sphere_atlas(
        vertices,
        faces,
        landmark_vertex_indices=indices,
        reference_landmarks=landmarks,
        **centering,
    )
    meridian = orient_disk_by_curvature(fan) if orient else None
    return MappingResult(topology, vertices, faces, fan, meridian)


def _map_annulus(
    vertices: np.ndarray, faces: np.ndarray, options: AnnulusInputs | None
) -> AnnularAtlasResult:
    if options is None:
        raise MissingMappingInputError(
            "annular mapping requires AnnulusInputs with boundary roles and cut metadata"
        )
    if not isinstance(options, AnnulusInputs):
        raise TypeError("annulus_inputs must be AnnulusInputs")
    return build_annular_spherical_atlas(
        vertices,
        faces,
        start_boundary=options.start_boundary,
        end_boundary=options.end_boundary,
        start_cut_metadata=options.start_cut_metadata,
        end_cut_metadata=options.end_cut_metadata,
        annular_wall_geometry_origin=options.geometry_origin,
        reference_choice=options.reference_choice,
        config=options.config,
    )
