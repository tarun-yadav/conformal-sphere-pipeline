"""Evaluate the annular map in native and spherical coordinates."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from enum import Enum
import hashlib
import json
import math
from typing import ClassVar

import numpy as np

from ._validation import (
    AtlasTransportError,
    _validated_barycentric,
    _validated_index,
)
from .band import (
    ReferenceBandGeometry,
    ReferenceModulusChoice,
    evaluate_reference_band,
    invert_reference_band,
)
from .certificate import (
    FloaterRescueConstruction,
    MapState,
    MetricState,
    NumericalQualityState,
    PeriodicAtlasMapCertificate,
    _validate_exact_refinement_diagram,
    require_matching_floater_rescue,
    require_matching_periodic_certificate,
)
from .embedding import PhysicalEmbeddingCertificate, _require_matching_certificate
from .topology import (
    AnnularTopology,
    _FactoryIssuedRecord,
    _is_factory_issued_record,
    _require_factory_issued_record,
)


_TRANSPORT_FACTORY_TOKEN = object()
_TRANSPORT_SEAL_TOKEN = object()
_NATIVE_RECORD_SCHEMA = "native-annular-atlas-record-v2"
_TWO_PI = 2.0 * math.pi
_POINT_LOCATION_CACHE_LIMIT = 8
_POINT_LOCATION_CACHE: dict[str, "_PeriodicPointLocationIndex"] = {}


class AtlasPointStratum(str, Enum):
    """Simplex stratum of a deterministic point-location result."""

    FACE_INTERIOR = "face_interior"
    EDGE = "edge"
    VERTEX = "vertex"


def _bytes_backed(values: object, dtype: np.dtype) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    original_shape = array.shape
    canonical = np.ascontiguousarray(array, dtype=dtype.newbyteorder("<"))
    return np.frombuffer(canonical.tobytes(order="C"), dtype=canonical.dtype).reshape(
        original_shape
    )


def _digest_array(values: np.ndarray, *, tag: str) -> str:
    array = np.ascontiguousarray(values)
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": list(array.shape), "tag": tag},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\0" + array.tobytes(order="C")).hexdigest()


def _digest_payload(payload: dict[str, object]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(
        b"sphere-mapping-pipeline/native-atlas-record/v1\0" + canonical
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class LocatedAtlasPoint:
    """Deterministic inverse result with native and working simplex provenance.

    The certified PL inverse is single-valued on face interiors.  Mesh edges and
    vertices have measure zero; there the returned simplex follows the recorded
    trace and tie conventions.
    """

    working_face_index: int
    working_barycentric: np.ndarray = field(compare=False, repr=False)
    native_face_index: int
    native_barycentric: np.ndarray = field(compare=False, repr=False)
    stratum: AtlasPointStratum
    inverse_validity_scope: str
    trace_convention: str
    tie_policy: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "working_barycentric",
            _bytes_backed(self.working_barycentric, np.dtype(np.float64)),
        )
        object.__setattr__(
            self,
            "native_barycentric",
            _bytes_backed(self.native_barycentric, np.dtype(np.float64)),
        )
        if not isinstance(self.stratum, AtlasPointStratum):
            raise TypeError("point stratum must be declared")
        if self.trace_convention != "native-finite-element-trace-v1":
            raise ValueError("point trace convention is unsupported")
        if type(self.tie_policy) is not str or not self.tie_policy:
            raise ValueError("point tie policy must be nonempty")


class _PeriodicPointLocationIndex:
    """Conservative uniform-grid index on the periodic lifted cylinder."""

    __slots__ = (
        "bins",
        "face_count",
        "n_theta",
        "n_y",
        "y_lower",
        "y_upper",
    )

    def __init__(self, record: "NativeAtlasRecord") -> None:
        triangles = np.asarray(
            record.certificate.lifted_cylinder_coordinates,
            dtype=np.float64,
        )
        face_count = len(triangles)
        n_theta = max(8, int(math.ceil(math.sqrt(face_count))))
        n_y = max(4, int(math.ceil(face_count / n_theta)))
        y_lower = float(np.min(triangles[:, :, 1]))
        y_upper = float(np.max(triangles[:, :, 1]))
        if not y_upper > y_lower:
            raise AtlasTransportError("point-location cylinder has zero height")
        mutable_bins: list[set[int]] = [set() for _ in range(n_theta * n_y)]
        tolerance = 1024.0 * np.finfo(float).eps

        def theta_bin(value: float) -> int:
            scaled = value / _TWO_PI * n_theta
            return min(n_theta - 1, max(0, int(math.floor(scaled))))

        def y_bin(value: float) -> int:
            scaled = (value - y_lower) / (y_upper - y_lower) * n_y
            return min(n_y - 1, max(0, int(math.floor(scaled))))

        for face_index, triangle in enumerate(triangles):
            face_y_lower = float(np.min(triangle[:, 1])) - tolerance
            face_y_upper = float(np.max(triangle[:, 1])) + tolerance
            y_first = y_bin(face_y_lower)
            y_last = y_bin(face_y_upper)
            theta_lower = float(np.min(triangle[:, 0]))
            theta_upper = float(np.max(triangle[:, 0]))
            theta_span = theta_upper - theta_lower
            theta_ranges: list[tuple[int, int]] = []
            if theta_span >= _TWO_PI - tolerance:
                theta_ranges.append((0, n_theta - 1))
            else:
                minimum_shift = math.ceil((-theta_upper - tolerance) / _TWO_PI)
                maximum_shift = math.floor(
                    (_TWO_PI - theta_lower + tolerance) / _TWO_PI
                )
                for shift in range(minimum_shift, maximum_shift + 1):
                    shifted_lower = max(
                        0.0,
                        theta_lower + shift * _TWO_PI - tolerance,
                    )
                    shifted_upper = min(
                        _TWO_PI,
                        theta_upper + shift * _TWO_PI + tolerance,
                    )
                    if shifted_lower <= shifted_upper:
                        theta_ranges.append(
                            (
                                theta_bin(shifted_lower),
                                theta_bin(
                                    min(
                                        shifted_upper,
                                        np.nextafter(_TWO_PI, 0.0),
                                    )
                                ),
                            )
                        )
            for theta_first, theta_last in theta_ranges:
                for theta_index in range(theta_first, theta_last + 1):
                    for y_index in range(y_first, y_last + 1):
                        mutable_bins[y_index * n_theta + theta_index].add(face_index)
        self.bins = tuple(tuple(sorted(values)) for values in mutable_bins)
        self.face_count = face_count
        self.n_theta = n_theta
        self.n_y = n_y
        self.y_lower = y_lower
        self.y_upper = y_upper

    def candidates(self, theta: float, y_value: float) -> tuple[int, ...]:
        theta_index = min(
            self.n_theta - 1,
            max(
                0,
                int(math.floor((theta % _TWO_PI) / _TWO_PI * self.n_theta)),
            ),
        )
        y_index = min(
            self.n_y - 1,
            max(
                0,
                int(
                    math.floor(
                        (y_value - self.y_lower)
                        / (self.y_upper - self.y_lower)
                        * self.n_y
                    )
                ),
            ),
        )
        result: set[int] = set()
        for y_neighbor in range(max(0, y_index - 1), min(self.n_y, y_index + 2)):
            for theta_offset in (-1, 0, 1):
                theta_neighbor = (theta_index + theta_offset) % self.n_theta
                result.update(self.bins[y_neighbor * self.n_theta + theta_neighbor])
        if not result:
            return tuple(range(self.face_count))
        return tuple(sorted(result))


def _point_location_candidate_faces(
    record: "NativeAtlasRecord",
    theta: float,
    y_value: float,
) -> tuple[int, ...]:
    key = record.record_binding_digest
    index = _POINT_LOCATION_CACHE.get(key)
    if index is None:
        index = _PeriodicPointLocationIndex(record)
        if len(_POINT_LOCATION_CACHE) >= _POINT_LOCATION_CACHE_LIMIT:
            _POINT_LOCATION_CACHE.pop(next(iter(_POINT_LOCATION_CACHE)))
        _POINT_LOCATION_CACHE[key] = index
    return index.candidates(theta, y_value)


@dataclass(frozen=True, slots=True)
class NativeAtlasRecord(_FactoryIssuedRecord):
    """Bit-preserved native wall plus an invertible periodic atlas carrier."""

    _factory_record_token: ClassVar[object] = _TRANSPORT_SEAL_TOKEN
    _factory_record_constructor_token: ClassVar[object] = _TRANSPORT_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    native_vertices: np.ndarray = field(compare=False, repr=False)
    native_faces: np.ndarray = field(compare=False, repr=False)
    source_vertex_ids: np.ndarray = field(compare=False, repr=False)
    topology: AnnularTopology
    embedding: PhysicalEmbeddingCertificate
    working_topology: AnnularTopology
    working_embedding: PhysicalEmbeddingCertificate
    certificate: PeriodicAtlasMapCertificate
    reference_choice: ReferenceModulusChoice
    reference_geometry: ReferenceBandGeometry
    working_vertices: np.ndarray = field(compare=False, repr=False)
    working_faces: np.ndarray = field(compare=False, repr=False)
    working_face_to_native_face: np.ndarray = field(compare=False, repr=False)
    refined_to_native_vertices: np.ndarray = field(compare=False, repr=False)
    prolongation_numerators: np.ndarray = field(compare=False, repr=False)
    prolongation_denominators: np.ndarray = field(compare=False, repr=False)
    original_vertex_working_indices: np.ndarray = field(compare=False, repr=False)
    refinement_witness: FloaterRescueConstruction | None = field(
        compare=False,
        repr=False,
    )
    refinement_witness_digest: str | None
    exact_working_coordinate_digest: str
    physical_band_mask_is_closed: bool
    virtual_caps_have_native_values: bool
    native_vertices_digest: str
    native_faces_digest: str
    record_binding_digest: str
    schema_version: str
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _TRANSPORT_FACTORY_TOKEN:
            raise TypeError("NativeAtlasRecord must be created by its factory")
        for value, expected in (
            (self.topology, AnnularTopology),
            (self.embedding, PhysicalEmbeddingCertificate),
            (self.working_topology, AnnularTopology),
            (self.working_embedding, PhysicalEmbeddingCertificate),
            (self.certificate, PeriodicAtlasMapCertificate),
            (self.reference_choice, ReferenceModulusChoice),
            (self.reference_geometry, ReferenceBandGeometry),
        ):
            _require_factory_issued_record(value, expected)
        arrays = (
            ("native_vertices", np.dtype(np.float64)),
            ("native_faces", np.dtype(np.int64)),
            ("source_vertex_ids", np.dtype(np.int64)),
            ("working_vertices", np.dtype(np.float64)),
            ("working_faces", np.dtype(np.int64)),
            ("working_face_to_native_face", np.dtype(np.int64)),
            ("refined_to_native_vertices", np.dtype(np.int64)),
            ("prolongation_numerators", np.dtype(np.int64)),
            ("prolongation_denominators", np.dtype(np.int64)),
            ("original_vertex_working_indices", np.dtype(np.int64)),
        )
        for name, dtype in arrays:
            object.__setattr__(self, name, _bytes_backed(getattr(self, name), dtype))
        if self.native_vertices.ndim != 2 or self.native_vertices.shape[1:] != (3,):
            raise ValueError("native_vertices must have shape (V, 3)")
        if self.native_faces.ndim != 2 or self.native_faces.shape[1:] != (3,):
            raise ValueError("native_faces must have shape (F, 3)")
        if self.working_vertices.ndim != 2 or self.working_vertices.shape[1:] != (3,):
            raise ValueError("working_vertices must have shape (V, 3)")
        if self.working_faces.ndim != 2 or self.working_faces.shape[1:] != (3,):
            raise ValueError("working_faces must have shape (F, 3)")
        if not np.array_equal(
            self.source_vertex_ids, np.arange(len(self.native_vertices))
        ):
            raise ValueError("source_vertex_ids must preserve native ordering")
        if self.working_face_to_native_face.shape != (len(self.working_faces),):
            raise ValueError("working_face_to_native_face has wrong shape")
        if np.any(self.working_face_to_native_face < 0) or np.any(
            self.working_face_to_native_face >= len(self.native_faces)
        ):
            raise ValueError("working face provenance is invalid")
        if self.refined_to_native_vertices.shape != (len(self.working_vertices), 3):
            raise ValueError("working vertex provenance has wrong shape")
        if self.prolongation_numerators.shape != self.refined_to_native_vertices.shape:
            raise ValueError("prolongation numerator shape mismatch")
        if self.prolongation_denominators.shape != (len(self.working_vertices),):
            raise ValueError("prolongation denominator shape mismatch")
        if np.any(self.prolongation_denominators <= 0) or not np.array_equal(
            np.sum(self.prolongation_numerators, axis=1),
            self.prolongation_denominators,
        ):
            raise ValueError("prolongation rows must be exact partitions of one")
        if self.original_vertex_working_indices.shape != (len(self.native_vertices),):
            raise ValueError("native restriction map has the wrong shape")
        if self.refinement_witness_digest is not None and (
            type(self.refinement_witness_digest) is not str
            or len(self.refinement_witness_digest) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.refinement_witness_digest
            )
        ):
            raise ValueError("refinement witness digest is malformed")
        if (
            type(self.exact_working_coordinate_digest) is not str
            or len(self.exact_working_coordinate_digest) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.exact_working_coordinate_digest
            )
        ):
            raise ValueError("exact working-coordinate digest is malformed")
        if self.refinement_witness is None:
            if self.refinement_witness_digest is not None:
                raise ValueError("refinement digest has no construction witness")
            identity_overlay = (
                np.array_equal(self.working_vertices, self.native_vertices)
                and np.array_equal(self.working_faces, self.native_faces)
                and np.array_equal(
                    self.working_face_to_native_face,
                    np.arange(len(self.native_faces), dtype=np.int64),
                )
                and np.array_equal(
                    self.original_vertex_working_indices,
                    np.arange(len(self.native_vertices), dtype=np.int64),
                )
            )
            if not identity_overlay:
                raise ValueError(
                    "nonidentity refinement requires its sealed construction witness"
                )
        else:
            if not _is_factory_issued_record(
                self.refinement_witness,
                FloaterRescueConstruction,
            ):
                raise TypeError("refinement witness must be factory-issued")
            if (
                self.refinement_witness.construction_binding_digest
                != self.refinement_witness_digest
            ):
                raise ValueError("refinement witness digest is stale")
        _validate_exact_refinement_diagram(
            native_vertices=self.native_vertices,
            native_faces=self.native_faces,
            working_vertices=self.working_vertices,
            working_faces=self.working_faces,
            working_face_to_native_face=self.working_face_to_native_face,
            refined_to_native_vertices=self.refined_to_native_vertices,
            prolongation_numerators=self.prolongation_numerators,
            prolongation_denominators=self.prolongation_denominators,
            original_vertex_working_indices=self.original_vertex_working_indices,
            exact_working_coordinate_digest=self.exact_working_coordinate_digest,
        )
        if type(self.physical_band_mask_is_closed) is not bool or not (
            self.physical_band_mask_is_closed
        ):
            raise ValueError("physical band mask must include both boundaries")
        if type(self.virtual_caps_have_native_values) is not bool or (
            self.virtual_caps_have_native_values
        ):
            raise ValueError("virtual caps cannot carry native field values")
        if self.schema_version != _NATIVE_RECORD_SCHEMA:
            raise ValueError("native atlas schema version is unsupported")
        self._seal_factory_record(_factory_token)

    def _working_vertex_native_barycentric(
        self,
        working_vertex: int,
        native_face: int,
    ) -> np.ndarray:
        result = np.zeros(3, dtype=np.float64)
        native_vertices = self.native_faces[native_face]
        parents = self.refined_to_native_vertices[working_vertex]
        numerators = self.prolongation_numerators[working_vertex]
        denominator = self.prolongation_denominators[working_vertex]
        for parent, numerator in zip(parents, numerators, strict=True):
            if parent < 0:
                continue
            positions = np.flatnonzero(native_vertices == parent)
            if len(positions) != 1:
                raise AtlasTransportError(
                    "working vertex is not contained in its declared native face"
                )
            result[int(positions[0])] += numerator / denominator
        return result

    def _working_face_native_matrix(self, working_face: int) -> np.ndarray:
        native_face = int(self.working_face_to_native_face[working_face])
        return np.vstack(
            [
                self._working_vertex_native_barycentric(int(vertex), native_face)
                for vertex in self.working_faces[working_face]
            ]
        )

    def _locate_native_barycentric(
        self,
        native_face: int,
        barycentric: np.ndarray,
    ) -> tuple[int, np.ndarray]:
        tolerance = 256.0 * np.finfo(float).eps
        candidates: list[tuple[int, np.ndarray]] = []
        for working_face in np.flatnonzero(
            self.working_face_to_native_face == native_face
        ):
            matrix = self._working_face_native_matrix(int(working_face))
            try:
                local = np.linalg.solve(matrix.T, barycentric)
            except np.linalg.LinAlgError:
                continue
            if np.all(local >= -tolerance) and np.all(local <= 1.0 + tolerance):
                candidates.append((int(working_face), local))
        if not candidates:
            raise AtlasTransportError("native point is absent from the working overlay")
        return min(candidates, key=lambda item: item[0])

    def _native_from_working(
        self,
        working_face: int,
        working_barycentric: np.ndarray,
    ) -> tuple[int, np.ndarray]:
        native_face = int(self.working_face_to_native_face[working_face])
        native_barycentric = working_barycentric @ self._working_face_native_matrix(
            working_face
        )
        return native_face, native_barycentric

    def evaluate_physical(self, face_index: int, barycentric: object) -> np.ndarray:
        """Evaluate the authoritative native PL wall."""

        face = _validated_index(
            face_index,
            upper=len(self.native_faces),
            name="face_index",
        )
        weights = _validated_barycentric(barycentric)
        return weights @ self.native_vertices[self.native_faces[face]]

    def evaluate_atlas(self, face_index: int, barycentric: object) -> np.ndarray:
        """Evaluate the analytic spherical-band embedding without resampling."""

        face = _validated_index(
            face_index,
            upper=len(self.native_faces),
            name="face_index",
        )
        weights = _validated_barycentric(barycentric)
        working_face, local = self._locate_native_barycentric(face, weights)
        theta, y_value = (
            local @ self.certificate.lifted_cylinder_coordinates[working_face]
        )
        s_value = 0.5 + float(y_value) / (
            _TWO_PI * self.reference_geometry.reference_modulus
        )
        evaluated = evaluate_reference_band(
            geometry=self.reference_geometry,
            s=np.asarray((s_value,), dtype=np.float64),
            theta=np.asarray((float(theta),), dtype=np.float64),
        )
        return np.asarray(evaluated.unit_vectors[0], dtype=np.float64)

    def locate_atlas(self, point: object) -> LocatedAtlasPoint:
        """Invert one physical-band point with deterministic skeleton ties."""

        values = np.asarray(point, dtype=np.float64)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise AtlasTransportError("atlas point must be a finite unit vector")
        inverse = invert_reference_band(
            geometry=self.reference_geometry,
            points=values[None, :],
        )
        theta = float(np.mod(inverse.principal_theta[0], _TWO_PI))
        tolerance = 512.0 * np.finfo(float).eps
        s_value = float(inverse.s[0])
        if abs(s_value) <= tolerance:
            s_value = 0.0
        elif abs(s_value - 1.0) <= tolerance:
            s_value = 1.0
        elif not 0.0 <= s_value <= 1.0:
            raise AtlasTransportError("point is outside the certified physical band")
        y_value = _TWO_PI * self.reference_geometry.reference_modulus * (s_value - 0.5)
        candidates: list[tuple[int, np.ndarray]] = []
        candidate_faces = _point_location_candidate_faces(
            self,
            theta,
            y_value,
        )
        for working_face in candidate_faces:
            triangle = self.certificate.lifted_cylinder_coordinates[working_face]
            matrix = np.column_stack(
                (triangle[1] - triangle[0], triangle[2] - triangle[0])
            )
            lower_theta = float(np.min(triangle[:, 0]))
            upper_theta = float(np.max(triangle[:, 0]))
            angular_tolerance = tolerance * max(
                1.0,
                abs(lower_theta),
                abs(upper_theta),
            )
            minimum_shift = math.ceil(
                (lower_theta - theta - angular_tolerance) / _TWO_PI
            )
            maximum_shift = math.floor(
                (upper_theta - theta + angular_tolerance) / _TWO_PI
            )
            for shift in range(minimum_shift, maximum_shift + 1):
                target = np.asarray((theta + shift * _TWO_PI, y_value))
                try:
                    tail = np.linalg.solve(matrix, target - triangle[0])
                except np.linalg.LinAlgError:
                    continue
                barycentric = np.asarray((1.0 - tail.sum(), tail[0], tail[1]))
                if np.all(barycentric >= -tolerance) and np.all(
                    barycentric <= 1.0 + tolerance
                ):
                    candidates.append((working_face, barycentric))
        if not candidates:
            raise AtlasTransportError("point is outside the certified physical band")
        working_face, working_barycentric = min(
            candidates,
            key=lambda item: item[0],
        )
        native_face, native_barycentric = self._native_from_working(
            working_face,
            working_barycentric,
        )
        zero_count = int(np.count_nonzero(np.abs(native_barycentric) <= tolerance))
        if zero_count >= 2:
            stratum = AtlasPointStratum.VERTEX
        elif zero_count == 1:
            stratum = AtlasPointStratum.EDGE
        else:
            stratum = AtlasPointStratum.FACE_INTERIOR
        return LocatedAtlasPoint(
            working_face_index=working_face,
            working_barycentric=working_barycentric,
            native_face_index=native_face,
            native_barycentric=native_barycentric,
            stratum=stratum,
            inverse_validity_scope="almost-everywhere-on-face-interiors-v1",
            trace_convention="native-finite-element-trace-v1",
            tie_policy=(self.certificate.reconstruction_evidence.skeleton_tie_policy),
        )


def _identity_provenance(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    parents = np.full((len(vertices), 3), -1, dtype=np.int64)
    numerators = np.zeros_like(parents)
    parents[:, 0] = np.arange(len(vertices))
    numerators[:, 0] = 1
    denominators = np.ones(len(vertices), dtype=np.int64)
    face_parent = np.arange(len(faces), dtype=np.int64)
    restriction = np.arange(len(vertices), dtype=np.int64)
    return parents, numerators, denominators, face_parent, restriction


def build_native_atlas_record(
    vertices: object,
    faces: object,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    certificate: PeriodicAtlasMapCertificate,
    reference_choice: ReferenceModulusChoice,
    reference_geometry: ReferenceBandGeometry,
    rescue: FloaterRescueConstruction | None = None,
) -> NativeAtlasRecord:
    """Bind the certified carrier to bit-preserved native arrays."""

    raw_vertices = np.asarray(vertices)
    raw_faces = np.asarray(faces)
    if raw_vertices.dtype != np.dtype(np.float64):
        raise TypeError(
            "native vertices must use explicit float64 storage for the "
            "bit-preserved carrier"
        )
    if raw_faces.dtype != np.dtype(np.int64):
        raise TypeError(
            "native faces must use explicit int64 storage for the bit-preserved carrier"
        )
    native_vertices = np.asarray(raw_vertices, dtype=np.float64)
    native_faces = np.asarray(raw_faces, dtype=np.int64)
    try:
        _require_matching_certificate(
            embedding,
            native_vertices,
            native_faces,
            topology,
        )
    except Exception as error:
        raise AtlasTransportError("native topology or embedding is stale") from error
    if certificate.map_state is not MapState.CERTIFIED:
        raise AtlasTransportError("native record requires a certified map")
    if certificate.metric_state is not MetricState.PASS:
        raise AtlasTransportError("native record requires passing metric evidence")
    if certificate.numerical_quality_state is not NumericalQualityState.PASS:
        raise AtlasTransportError("native record requires a numerically resolved map")
    if rescue is None:
        working_vertices = native_vertices
        working_faces = native_faces
        working_topology = topology
        working_embedding = embedding
        parents, numerators, denominators, face_parent, restriction = (
            _identity_provenance(
                native_vertices,
                native_faces,
            )
        )
        refinement_witness_digest = None
    else:
        require_matching_floater_rescue(
            rescue,
            native_vertices,
            native_faces,
            topology=topology,
            embedding=embedding,
        )
        working_vertices = rescue.working_vertices
        working_faces = rescue.working_faces
        working_topology = rescue.working_topology
        working_embedding = rescue.working_embedding
        parents = rescue.refined_to_native_vertices
        numerators = rescue.prolongation_numerators
        denominators = rescue.prolongation_denominators
        face_parent = rescue.working_face_to_native_face
        restriction = rescue.original_vertex_working_indices
        refinement_witness_digest = rescue.construction_binding_digest
    exact_working_coordinate_digest = _validate_exact_refinement_diagram(
        native_vertices=native_vertices,
        native_faces=native_faces,
        working_vertices=working_vertices,
        working_faces=working_faces,
        working_face_to_native_face=face_parent,
        refined_to_native_vertices=parents,
        prolongation_numerators=numerators,
        prolongation_denominators=denominators,
        original_vertex_working_indices=restriction,
        exact_working_coordinate_digest=(
            None if rescue is None else rescue.exact_working_coordinate_digest
        ),
    )
    require_matching_periodic_certificate(
        certificate,
        working_vertices,
        working_faces,
        topology=working_topology,
        embedding=working_embedding,
        reference_choice=reference_choice,
        reference_geometry=reference_geometry,
    )
    payload = {
        "certificate": certificate.certificate_binding_digest,
        "faces": _digest_array(native_faces, tag="native-faces"),
        "exact_working_coordinates": exact_working_coordinate_digest,
        "face_parent": _digest_array(face_parent, tag="working-face-parent"),
        "geometry": reference_geometry.geometry_binding_digest,
        "parents": _digest_array(parents, tag="working-vertex-parents"),
        "prolongation_denominators": _digest_array(
            denominators,
            tag="working-prolongation-denominators",
        ),
        "prolongation_numerators": _digest_array(
            numerators,
            tag="working-prolongation-numerators",
        ),
        "refinement_witness": refinement_witness_digest,
        "reference": reference_choice.binding_digest,
        "restriction": _digest_array(restriction, tag="native-restriction"),
        "vertices": _digest_array(native_vertices, tag="native-vertices"),
        "working_faces": working_embedding.faces_digest,
        "working_topology": working_embedding.topology_digest,
        "working_vertices": working_embedding.vertices_digest,
    }
    return NativeAtlasRecord(
        native_vertices=native_vertices,
        native_faces=native_faces,
        source_vertex_ids=np.arange(len(native_vertices), dtype=np.int64),
        topology=topology,
        embedding=embedding,
        working_topology=working_topology,
        working_embedding=working_embedding,
        certificate=certificate,
        reference_choice=reference_choice,
        reference_geometry=reference_geometry,
        working_vertices=working_vertices,
        working_faces=working_faces,
        working_face_to_native_face=face_parent,
        refined_to_native_vertices=parents,
        prolongation_numerators=numerators,
        prolongation_denominators=denominators,
        original_vertex_working_indices=restriction,
        refinement_witness=rescue,
        refinement_witness_digest=refinement_witness_digest,
        exact_working_coordinate_digest=exact_working_coordinate_digest,
        physical_band_mask_is_closed=True,
        virtual_caps_have_native_values=False,
        native_vertices_digest=embedding.vertices_digest,
        native_faces_digest=embedding.faces_digest,
        record_binding_digest=_digest_payload(payload),
        schema_version=_NATIVE_RECORD_SCHEMA,
        _factory_token=_TRANSPORT_FACTORY_TOKEN,
    )


def _native_record_payload(record: NativeAtlasRecord) -> dict[str, object]:
    return {
        "certificate": record.certificate.certificate_binding_digest,
        "exact_working_coordinates": record.exact_working_coordinate_digest,
        "faces": _digest_array(record.native_faces, tag="native-faces"),
        "face_parent": _digest_array(
            record.working_face_to_native_face,
            tag="working-face-parent",
        ),
        "geometry": record.reference_geometry.geometry_binding_digest,
        "parents": _digest_array(
            record.refined_to_native_vertices,
            tag="working-vertex-parents",
        ),
        "prolongation_denominators": _digest_array(
            record.prolongation_denominators,
            tag="working-prolongation-denominators",
        ),
        "prolongation_numerators": _digest_array(
            record.prolongation_numerators,
            tag="working-prolongation-numerators",
        ),
        "refinement_witness": record.refinement_witness_digest,
        "reference": record.reference_choice.binding_digest,
        "restriction": _digest_array(
            record.original_vertex_working_indices,
            tag="native-restriction",
        ),
        "vertices": _digest_array(record.native_vertices, tag="native-vertices"),
        "working_faces": record.working_embedding.faces_digest,
        "working_topology": record.working_embedding.topology_digest,
        "working_vertices": record.working_embedding.vertices_digest,
    }


def require_matching_native_atlas_record(
    record: NativeAtlasRecord,
) -> NativeAtlasRecord:
    """Replay every geometric binding needed by the native-lossless carrier."""

    if not _is_factory_issued_record(record, NativeAtlasRecord):
        raise AtlasTransportError("record must be a sealed NativeAtlasRecord")
    try:
        _require_matching_certificate(
            record.embedding,
            record.native_vertices,
            record.native_faces,
            record.topology,
        )
        _require_matching_certificate(
            record.working_embedding,
            record.working_vertices,
            record.working_faces,
            record.working_topology,
        )
        require_matching_periodic_certificate(
            record.certificate,
            record.working_vertices,
            record.working_faces,
            topology=record.working_topology,
            embedding=record.working_embedding,
            reference_choice=record.reference_choice,
            reference_geometry=record.reference_geometry,
        )
    except Exception as error:
        raise AtlasTransportError("native atlas evidence replay failed") from error
    if record.native_vertices_digest != record.embedding.vertices_digest or (
        record.native_faces_digest != record.embedding.faces_digest
    ):
        raise AtlasTransportError("native atlas source digests are stale")
    identity_overlay = (
        np.array_equal(record.working_vertices, record.native_vertices)
        and np.array_equal(record.working_faces, record.native_faces)
        and np.array_equal(
            record.working_face_to_native_face,
            np.arange(len(record.native_faces), dtype=np.int64),
        )
        and np.array_equal(
            record.original_vertex_working_indices,
            np.arange(len(record.native_vertices), dtype=np.int64),
        )
    )
    if record.refinement_witness is None:
        if record.refinement_witness_digest is not None:
            raise AtlasTransportError("refinement digest has no construction witness")
        if not identity_overlay:
            raise AtlasTransportError(
                "nonidentity refinement requires its sealed construction witness"
            )
    else:
        try:
            rescue = require_matching_floater_rescue(
                record.refinement_witness,
                record.native_vertices,
                record.native_faces,
                topology=record.topology,
                embedding=record.embedding,
            )
        except Exception as error:
            raise AtlasTransportError("refinement witness replay failed") from error
        witness_arrays = (
            (record.working_vertices, rescue.working_vertices),
            (record.working_faces, rescue.working_faces),
            (
                record.working_face_to_native_face,
                rescue.working_face_to_native_face,
            ),
            (
                record.refined_to_native_vertices,
                rescue.refined_to_native_vertices,
            ),
            (
                record.prolongation_numerators,
                rescue.prolongation_numerators,
            ),
            (
                record.prolongation_denominators,
                rescue.prolongation_denominators,
            ),
            (
                record.original_vertex_working_indices,
                rescue.original_vertex_working_indices,
            ),
        )
        if any(
            not np.array_equal(stored, witnessed)
            for stored, witnessed in witness_arrays
        ):
            raise AtlasTransportError(
                "refinement/prolongation and working face provenance differ from witness"
            )
        if record.refinement_witness_digest != rescue.construction_binding_digest:
            raise AtlasTransportError("refinement witness binding is stale")
        if (
            record.exact_working_coordinate_digest
            != rescue.exact_working_coordinate_digest
        ):
            raise AtlasTransportError("exact refinement coordinate binding is stale")
    try:
        _validate_exact_refinement_diagram(
            native_vertices=record.native_vertices,
            native_faces=record.native_faces,
            working_vertices=record.working_vertices,
            working_faces=record.working_faces,
            working_face_to_native_face=record.working_face_to_native_face,
            refined_to_native_vertices=record.refined_to_native_vertices,
            prolongation_numerators=record.prolongation_numerators,
            prolongation_denominators=record.prolongation_denominators,
            original_vertex_working_indices=(record.original_vertex_working_indices),
            exact_working_coordinate_digest=(record.exact_working_coordinate_digest),
        )
    except ValueError as error:
        raise AtlasTransportError(
            "refinement/prolongation and working face provenance failed replay"
        ) from error
    if _digest_payload(_native_record_payload(record)) != record.record_binding_digest:
        raise AtlasTransportError("native atlas record binding is stale")
    return record
