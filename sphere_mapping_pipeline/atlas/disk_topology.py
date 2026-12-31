"""Certified topology gate for native triangular disk meshes.

Vertex sources use real floating or integer NumPy dtypes whose finite values
are exactly representable in binary64. Array digests bind the canonical
binary64 coordinates and int64 faces, preserving semantic equivalence across
lossless source dtypes and memory layouts.

Callers synchronize writes while canonical input snapshots are captured.
Certification operations use owned read-only snapshots after capture.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import InitVar, dataclass
from fractions import Fraction
from typing import ClassVar

import numpy as np

_DISK_TOPOLOGY_FACTORY_TOKEN = object()
_FLOAT_EPSILON = np.finfo(np.float64).eps
_FLOAT_TINY = np.finfo(np.float64).tiny
_ORIENT2D_ERROR_BOUND = (3.0 + 16.0 * _FLOAT_EPSILON) * _FLOAT_EPSILON
_CERTIFICATE_FIELD_NAMES = (
    "vertex_count",
    "edge_count",
    "face_count",
    "euler_characteristic",
    "boundary_edge_count",
    "boundary_loop_count",
    "boundary_loop",
    "component_count",
    "is_manifold",
    "is_orientable",
    "is_oriented",
    "boundary_orientation_convention",
    "boundary_phase_origin",
    "boundary_phase_is_index_derived",
    "boundary_phase_has_anatomical_meaning",
    "vertices_sha256",
    "faces_sha256",
    "certificate_sha256",
)


class _FactoryIssuedCertificate:
    __slots__ = ("_factory_seal",)

    _seal: ClassVar[object] = object()

    def _seal_certificate(self, token: object | None) -> None:
        if token is not _DISK_TOPOLOGY_FACTORY_TOKEN:
            raise TypeError(
                "DiskTopologyCertificate must be created by the "
                "certify_disk_topology factory"
            )
        object.__setattr__(self, "_factory_seal", type(self)._seal)


def _validate_digest(value: str, *, name: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class DiskTopologyCertificate(_FactoryIssuedCertificate):
    """Factory-issued certificate for one oriented triangular disk."""

    vertex_count: int
    edge_count: int
    face_count: int
    euler_characteristic: int
    boundary_edge_count: int
    boundary_loop_count: int
    boundary_loop: tuple[int, ...]
    component_count: int
    is_manifold: bool
    is_orientable: bool
    is_oriented: bool
    boundary_orientation_convention: str
    boundary_phase_origin: str
    boundary_phase_is_index_derived: bool
    boundary_phase_has_anatomical_meaning: bool
    vertices_sha256: str
    faces_sha256: str
    certificate_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        _validate_certificate_fields(self)
        self._seal_certificate(_factory_token)

    def __reduce_ex__(self, protocol: int) -> tuple[object, tuple[object, ...]]:
        del protocol
        _require_valid_certificate_record(self)
        values = tuple(getattr(self, name) for name in _CERTIFICATE_FIELD_NAMES)
        return _reconstruct_disk_topology_certificate, (values,)

    @property
    def V(self) -> int:
        """Vertex count in Euler notation."""

        return self.vertex_count

    @property
    def E(self) -> int:
        """Edge count in Euler notation."""

        return self.edge_count

    @property
    def F(self) -> int:
        """Face count in Euler notation."""

        return self.face_count

    @property
    def chi(self) -> int:
        """Euler characteristic."""

        return self.euler_characteristic

    @property
    def manifold_state(self) -> str:
        """Validated manifold state label."""

        return "triangular_2_manifold"

    @property
    def orientability_state(self) -> str:
        """Validated orientation state label."""

        return "consistently_oriented"

    @property
    def vertices_digest(self) -> str:
        """Alias for the canonical native-vertex digest."""

        return self.vertices_sha256

    @property
    def faces_digest(self) -> str:
        """Alias for the canonical native-face digest."""

        return self.faces_sha256

    @property
    def certificate_digest(self) -> str:
        """Alias for the certificate digest."""

        return self.certificate_sha256


def _has_factory_seal(value: object) -> bool:
    if type(value) is not DiskTopologyCertificate:
        return False
    try:
        seal = object.__getattribute__(value, "_factory_seal")
    except (AttributeError, TypeError):
        return False
    return seal is DiskTopologyCertificate._seal


def _certificate_digest_fields(
    certificate: DiskTopologyCertificate,
) -> dict[str, object]:
    return {
        name: getattr(certificate, name)
        for name in _CERTIFICATE_FIELD_NAMES
        if name != "certificate_sha256"
    }


def _validate_certificate_fields(certificate: DiskTopologyCertificate) -> None:
    for name in (
        "vertex_count",
        "edge_count",
        "face_count",
        "euler_characteristic",
        "boundary_edge_count",
        "boundary_loop_count",
        "component_count",
    ):
        if type(getattr(certificate, name)) is not int:
            raise TypeError(f"{name} must be an integer")
    if certificate.vertex_count < 3:
        raise ValueError("vertex_count must be at least three")
    if certificate.edge_count < 3:
        raise ValueError("edge_count must be at least three")
    if certificate.face_count < 1:
        raise ValueError("face_count must be positive")
    if certificate.euler_characteristic != 1:
        raise ValueError("euler_characteristic must equal one")
    if certificate.vertex_count - certificate.edge_count + certificate.face_count != 1:
        raise ValueError("topology counts must satisfy V - E + F = 1")
    if (
        3 * certificate.face_count
        != 2 * certificate.edge_count - certificate.boundary_edge_count
    ):
        raise ValueError("topology counts violate triangular edge incidence")
    if certificate.boundary_loop_count != 1:
        raise ValueError("boundary_loop_count must equal one")
    if certificate.component_count != 1:
        raise ValueError("component_count must equal one")
    if (
        type(certificate.boundary_loop) is not tuple
        or len(certificate.boundary_loop) < 3
        or any(type(vertex) is not int for vertex in certificate.boundary_loop)
    ):
        raise ValueError(
            "boundary_loop must be a tuple with at least three integer vertices"
        )
    if len(set(certificate.boundary_loop)) != len(certificate.boundary_loop):
        raise ValueError("boundary_loop must be simple")
    if (
        min(certificate.boundary_loop) < 0
        or max(certificate.boundary_loop) >= certificate.vertex_count
    ):
        raise ValueError("boundary_loop contains an invalid vertex index")
    if certificate.boundary_edge_count != len(certificate.boundary_loop):
        raise ValueError("boundary_edge_count must equal the boundary loop length")
    if certificate.boundary_loop[0] != min(certificate.boundary_loop):
        raise ValueError("boundary_loop must start at its minimum vertex index")
    for state_name in ("is_manifold", "is_orientable", "is_oriented"):
        if getattr(certificate, state_name) is not True:
            raise ValueError(f"{state_name} must be true")
    if certificate.boundary_orientation_convention != "face_induced_interior_left":
        raise ValueError(
            "boundary_orientation_convention must be face_induced_interior_left"
        )
    if certificate.boundary_phase_origin != "minimum_vertex_index":
        raise ValueError("boundary_phase_origin must be minimum_vertex_index")
    if certificate.boundary_phase_is_index_derived is not True:
        raise ValueError("boundary phase must be index-derived")
    if certificate.boundary_phase_has_anatomical_meaning is not False:
        raise ValueError("boundary phase anatomical meaning flag must be false")
    _validate_digest(certificate.vertices_sha256, name="vertices_sha256")
    _validate_digest(certificate.faces_sha256, name="faces_sha256")
    _validate_digest(certificate.certificate_sha256, name="certificate_sha256")
    expected_digest = _certificate_digest(**_certificate_digest_fields(certificate))
    if certificate.certificate_sha256 != expected_digest:
        raise ValueError("certificate_sha256 does not match certificate fields")


def _require_valid_certificate_record(
    certificate: object,
) -> DiskTopologyCertificate:
    if type(certificate) is not DiskTopologyCertificate:
        raise TypeError("certificate must have exact type DiskTopologyCertificate")
    if not _has_factory_seal(certificate):
        raise TypeError("certificate must be a sealed factory-issued record")
    _validate_certificate_fields(certificate)
    return certificate


def _reconstruct_disk_topology_certificate(
    values: tuple[object, ...],
) -> DiskTopologyCertificate:
    if type(values) is not tuple or len(values) != len(_CERTIFICATE_FIELD_NAMES):
        raise TypeError("serialized certificate fields are malformed")
    return DiskTopologyCertificate(
        **dict(zip(_CERTIFICATE_FIELD_NAMES, values, strict=True)),
        _factory_token=_DISK_TOPOLOGY_FACTORY_TOKEN,
    )


def _canonical_array_digest(
    values: np.ndarray,
    *,
    dtype: np.dtype,
    tag: bytes,
) -> str:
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


def _validated_vertex_source(vertices: np.ndarray) -> np.ndarray:
    """Return finite real coordinates that round-trip through binary64 exactly."""

    raw = np.asarray(vertices)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if len(raw) == 0:
        raise ValueError("vertices must be nonempty")
    if np.iscomplexobj(raw):
        raise ValueError("vertices must contain real coordinates")
    if raw.dtype.kind not in {"f", "i", "u"}:
        raise ValueError(
            "vertices source dtype must be a real floating or integer dtype"
        )
    source = np.array(raw, order="C", copy=True)
    source.setflags(write=False)
    if not np.isfinite(source).all():
        raise ValueError("vertices must contain only finite coordinates")

    with np.errstate(all="ignore"):
        canonical = np.array(source, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(canonical).all():
        raise ValueError("vertices must be losslessly representable as float64")

    if source.dtype.kind == "f":
        with np.errstate(all="ignore"):
            round_trip = canonical.astype(source.dtype)
        if not np.array_equal(round_trip, source):
            raise ValueError("vertices must be losslessly representable as float64")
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
                raise ValueError("vertices must be losslessly representable as float64")
    canonical.setflags(write=False)
    return canonical


def _normal_or_zero(value: float) -> bool:
    return math.isfinite(value) and (value == 0.0 or abs(value) >= _FLOAT_TINY)


def _safe_product(first: float, second: float, product: float) -> bool:
    return _normal_or_zero(product) and not (
        first != 0.0 and second != 0.0 and product == 0.0
    )


def _dyadic(value: float) -> Fraction:
    numerator, denominator = float(value).as_integer_ratio()
    return Fraction(numerator, denominator)


def _exact_orient2d_sign(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> int:
    acx = _dyadic(a[0]) - _dyadic(c[0])
    bcx = _dyadic(b[0]) - _dyadic(c[0])
    acy = _dyadic(a[1]) - _dyadic(c[1])
    bcy = _dyadic(b[1]) - _dyadic(c[1])
    determinant = acx * bcy - acy * bcx
    return int(determinant > 0) - int(determinant < 0)


def _adaptive_orient2d_sign(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> int:
    acx = float(a[0]) - float(c[0])
    bcx = float(b[0]) - float(c[0])
    acy = float(a[1]) - float(c[1])
    bcy = float(b[1]) - float(c[1])
    left = acx * bcy
    right = acy * bcx
    determinant = left - right
    permanent = abs(left) + abs(right)
    error_bound = _ORIENT2D_ERROR_BOUND * permanent
    filter_is_sound = (
        all(_normal_or_zero(value) for value in (acx, bcx, acy, bcy))
        and _safe_product(acx, bcy, left)
        and _safe_product(acy, bcx, right)
        and all(
            _normal_or_zero(value) for value in (determinant, permanent, error_bound)
        )
        and _safe_product(_ORIENT2D_ERROR_BOUND, permanent, error_bound)
        and error_bound > 0.0
    )
    if filter_is_sound and abs(determinant) > error_bound:
        return 1 if determinant > 0.0 else -1
    return _exact_orient2d_sign(a, b, c)


def _face_is_exactly_degenerate(triangle: np.ndarray) -> bool:
    first, second, third = triangle
    with np.errstate(all="ignore"):
        first_direction = second - first
        second_direction = third - first
        normal = np.cross(first_direction, second_direction)
    dropped_axes = sorted(
        range(3),
        key=lambda axis: (
            math.inf if not math.isfinite(float(normal[axis])) else abs(normal[axis])
        ),
        reverse=True,
    )
    for dropped_axis in dropped_axes:
        kept_axes = [axis for axis in range(3) if axis != dropped_axis]
        if (
            _adaptive_orient2d_sign(
                first[kept_axes],
                second[kept_axes],
                third[kept_axes],
            )
            != 0
        ):
            return False
    return True


def _certificate_digest(
    *,
    vertex_count: int,
    edge_count: int,
    face_count: int,
    euler_characteristic: int,
    boundary_edge_count: int,
    boundary_loop_count: int,
    boundary_loop: tuple[int, ...],
    component_count: int,
    is_manifold: bool,
    is_orientable: bool,
    is_oriented: bool,
    boundary_orientation_convention: str,
    boundary_phase_origin: str,
    boundary_phase_is_index_derived: bool,
    boundary_phase_has_anatomical_meaning: bool,
    vertices_sha256: str,
    faces_sha256: str,
) -> str:
    payload = {
        "boundary_edge_count": boundary_edge_count,
        "boundary_loop": list(boundary_loop),
        "boundary_loop_count": boundary_loop_count,
        "boundary_orientation_convention": boundary_orientation_convention,
        "boundary_phase_has_anatomical_meaning": (
            boundary_phase_has_anatomical_meaning
        ),
        "boundary_phase_is_index_derived": boundary_phase_is_index_derived,
        "boundary_phase_origin": boundary_phase_origin,
        "component_count": component_count,
        "edge_count": edge_count,
        "euler_characteristic": euler_characteristic,
        "face_count": face_count,
        "faces_sha256": faces_sha256,
        "is_manifold": is_manifold,
        "is_orientable": is_orientable,
        "is_oriented": is_oriented,
        "vertex_count": vertex_count,
        "vertices_sha256": vertices_sha256,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(
        b"sphere-mapping-pipeline/disk-topology-certificate/v1\0" + encoded
    ).hexdigest()


def _edge_incidence(
    faces: np.ndarray,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    incidence: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for a, b, c in faces:
        for start, end in ((a, b), (b, c), (c, a)):
            directed = (int(start), int(end))
            key = (min(directed), max(directed))
            incidence.setdefault(key, []).append(directed)
    return incidence


def _validated_topology_faces(
    faces: np.ndarray,
    *,
    vertex_count: int,
) -> np.ndarray:
    raw = np.asarray(faces)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if len(raw) == 0:
        raise ValueError("faces must be nonempty")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("faces must contain integer vertex indices")

    source = np.array(raw, order="C", copy=True)
    source.setflags(write=False)
    validated = np.array(source, dtype=np.int64, order="C", copy=True)
    validated.setflags(write=False)
    if validated.min() < 0 or validated.max() >= vertex_count:
        raise ValueError("faces contain vertex indices outside the vertex array")
    if np.any(
        (validated[:, 0] == validated[:, 1])
        | (validated[:, 1] == validated[:, 2])
        | (validated[:, 2] == validated[:, 0])
    ):
        raise ValueError("faces contain duplicate vertex indices")
    canonical_simplices = np.sort(validated, axis=1)
    if len(np.unique(canonical_simplices, axis=0)) != len(validated):
        raise ValueError("faces contain duplicate triangles")
    if len(np.unique(validated)) != vertex_count:
        raise ValueError("mesh contains unreferenced vertices")
    return validated


def _validate_vertex_links(faces: np.ndarray, vertex_count: int) -> None:
    link_edges: list[list[tuple[int, int]]] = [[] for _ in range(vertex_count)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        link_edges[ia].append((ib, ic))
        link_edges[ib].append((ic, ia))
        link_edges[ic].append((ia, ib))

    for vertex, edges in enumerate(link_edges):
        adjacency: dict[int, set[int]] = {}
        for first, second in edges:
            adjacency.setdefault(first, set()).add(second)
            adjacency.setdefault(second, set()).add(first)

        degrees = [len(neighbors) for neighbors in adjacency.values()]
        if any(degree not in {1, 2} for degree in degrees):
            raise ValueError(f"mesh has a non-manifold vertex link at vertex {vertex}")

        start = next(iter(adjacency))
        seen = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        if len(seen) != len(adjacency):
            raise ValueError(f"mesh has a disconnected vertex link at vertex {vertex}")

        endpoint_count = sum(degree == 1 for degree in degrees)
        if endpoint_count not in {0, 2}:
            raise ValueError(
                f"mesh has an invalid boundary vertex link at vertex {vertex}"
            )


def _oriented_boundary_edges(
    incidence: dict[tuple[int, int], list[tuple[int, int]]],
) -> tuple[tuple[int, int], ...]:
    boundary: list[tuple[int, int]] = []
    for edge in sorted(incidence):
        directed_edges = incidence[edge]
        if len(directed_edges) not in {1, 2}:
            raise ValueError("disk mesh edge incidence must equal one or two")
        if len(directed_edges) == 1:
            boundary.append(directed_edges[0])
            continue
        first, second = directed_edges
        if first != (second[1], second[0]):
            raise ValueError(
                "adjacent faces have inconsistent orientation across an interior edge"
            )
    return tuple(boundary)


def _ordered_boundary_loops(
    edges: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, ...], ...]:
    if not edges:
        return ()
    if len(set(edges)) != len(edges):
        raise ValueError("boundary edges must be unique")

    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    for start, end in edges:
        if start == end:
            raise ValueError("boundary edges must avoid self-loops")
        if start in successor or end in predecessor:
            raise ValueError("boundary edges form a branched boundary")
        successor[start] = end
        predecessor[end] = start
    if set(successor) != set(predecessor):
        raise ValueError("boundary edges must form closed cycles")

    remaining = set(successor)
    loops: list[tuple[int, ...]] = []
    while remaining:
        first = min(remaining)
        current = first
        ordered: list[int] = []
        visited: set[int] = set()
        while True:
            if current in visited:
                raise ValueError("boundary loop must be simple")
            if current not in remaining:
                raise ValueError("boundary loops must be vertex-disjoint")
            visited.add(current)
            ordered.append(current)
            current = successor[current]
            if current == first:
                break
        remaining.difference_update(visited)
        loops.append(tuple(ordered))

    covered = {
        (loop[index], loop[(index + 1) % len(loop)])
        for loop in loops
        for index in range(len(loop))
    }
    if covered != set(edges):
        raise ValueError("boundary loops must cover every boundary edge once")
    return tuple(loops)


def _vertex_component_count(faces: np.ndarray, vertex_count: int) -> int:
    adjacency: list[set[int]] = [set() for _ in range(vertex_count)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        adjacency[ia].update((ib, ic))
        adjacency[ib].update((ia, ic))
        adjacency[ic].update((ia, ib))

    unseen = set(range(vertex_count))
    component_count = 0
    while unseen:
        component_count += 1
        stack = [min(unseen)]
        unseen.remove(stack[0])
        while stack:
            current = stack.pop()
            neighbors = adjacency[current] & unseen
            unseen.difference_update(neighbors)
            stack.extend(neighbors)
    return component_count


def certify_disk_topology(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> DiskTopologyCertificate:
    """Certify a synchronized snapshot of an oriented triangular disk."""

    validated_vertices = _validated_vertex_source(vertices)
    validated_faces = _validated_topology_faces(
        faces,
        vertex_count=len(validated_vertices),
    )
    if any(
        _face_is_exactly_degenerate(validated_vertices[face])
        for face in validated_faces
    ):
        raise ValueError("mesh contains an exact-degenerate face")
    incidence = _edge_incidence(validated_faces)
    if any(len(records) not in {1, 2} for records in incidence.values()):
        raise ValueError("mesh contains non-manifold edges")
    _validate_vertex_links(validated_faces, len(validated_vertices))
    component_count = _vertex_component_count(
        validated_faces,
        len(validated_vertices),
    )
    if component_count != 1:
        raise ValueError("disk mesh must be connected")

    boundary_edges = _oriented_boundary_edges(incidence)
    boundary_loops = _ordered_boundary_loops(boundary_edges)
    if len(boundary_loops) != 1:
        raise ValueError("disk mesh must have exactly one simple boundary loop")

    vertex_count = int(len(validated_vertices))
    edge_count = int(len(incidence))
    face_count = int(len(validated_faces))
    euler_characteristic = vertex_count - edge_count + face_count
    if euler_characteristic != 1:
        raise ValueError("disk mesh Euler characteristic must equal one")

    boundary_loop = boundary_loops[0]
    vertices_sha256 = _canonical_array_digest(
        validated_vertices,
        dtype=np.dtype("<f8"),
        tag=b"disk-topology/native-vertices/f64le/v1\0",
    )
    faces_sha256 = _canonical_array_digest(
        validated_faces,
        dtype=np.dtype("<i8"),
        tag=b"disk-topology/native-faces/i64le/v1\0",
    )
    fields = {
        "vertex_count": vertex_count,
        "edge_count": edge_count,
        "face_count": face_count,
        "euler_characteristic": euler_characteristic,
        "boundary_edge_count": len(boundary_edges),
        "boundary_loop_count": len(boundary_loops),
        "boundary_loop": boundary_loop,
        "component_count": component_count,
        "is_manifold": True,
        "is_orientable": True,
        "is_oriented": True,
        "boundary_orientation_convention": "face_induced_interior_left",
        "boundary_phase_origin": "minimum_vertex_index",
        "boundary_phase_is_index_derived": True,
        "boundary_phase_has_anatomical_meaning": False,
        "vertices_sha256": vertices_sha256,
        "faces_sha256": faces_sha256,
    }
    return DiskTopologyCertificate(
        **fields,
        certificate_sha256=_certificate_digest(**fields),
        _factory_token=_DISK_TOPOLOGY_FACTORY_TOKEN,
    )


def validate_disk_topology(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> DiskTopologyCertificate:
    """Return the disk topology certificate for native mesh arrays."""

    return certify_disk_topology(vertices, faces)


def capture_disk_topology_source(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Capture owned canonical arrays after lossless source validation."""

    native_vertices = _validated_vertex_source(vertices)
    native_faces = _validated_topology_faces(
        faces,
        vertex_count=len(native_vertices),
    )
    return native_vertices, native_faces


def require_disk_topology_source_binding(
    certificate: DiskTopologyCertificate,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> DiskTopologyCertificate:
    """Check the sealed certificate's source digests without graph replay.

    This is an internal-consistency check for a certificate that has already
    passed ``require_matching_disk_topology`` in the current construction.
    External validation continues to use the full replay function.
    """

    validated = _require_valid_certificate_record(certificate)
    native_vertices = _validated_vertex_source(vertices)
    native_faces = _validated_topology_faces(
        faces,
        vertex_count=len(native_vertices),
    )
    vertices_sha256 = _canonical_array_digest(
        native_vertices,
        dtype=np.dtype("<f8"),
        tag=b"disk-topology/native-vertices/f64le/v1\0",
    )
    faces_sha256 = _canonical_array_digest(
        native_faces,
        dtype=np.dtype("<i8"),
        tag=b"disk-topology/native-faces/i64le/v1\0",
    )
    if (
        len(native_vertices) != validated.vertex_count
        or len(native_faces) != validated.face_count
        or vertices_sha256 != validated.vertices_sha256
        or faces_sha256 != validated.faces_sha256
    ):
        raise ValueError("disk topology certificate source binding is stale")
    return validated


def require_matching_disk_topology(
    certificate: DiskTopologyCertificate,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> DiskTopologyCertificate:
    """Replay a sealed disk certificate against canonical source arrays."""

    validated = _require_valid_certificate_record(certificate)
    replayed = certify_disk_topology(vertices, faces)
    if replayed != validated:
        raise ValueError("disk topology certificate source binding is stale")
    return validated


__all__ = [
    "DiskTopologyCertificate",
    "capture_disk_topology_source",
    "certify_disk_topology",
    "require_disk_topology_source_binding",
    "require_matching_disk_topology",
    "validate_disk_topology",
]
