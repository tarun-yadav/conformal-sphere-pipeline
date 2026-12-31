"""Exact annular topology gate and ordered oriented boundary loops."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, fields
from enum import Enum
from numbers import Integral, Real
from typing import ClassVar

import numpy as np

from ..geometry.boundary import oriented_boundary_edges


_VALIDATED_TOPOLOGY_FACTORY_TOKEN = object()


class _FactoryIssuedRecord:
    """Persistent private seal and validated pickle path for factory records."""

    __slots__ = ("_factory_record_seal",)

    _factory_record_token: ClassVar[object]
    _factory_record_constructor_token: ClassVar[object]
    _factory_record_token_parameter: ClassVar[str]

    def _seal_factory_record(self, token: object) -> None:
        if token is not type(self)._factory_record_constructor_token:
            raise TypeError(f"{type(self).__name__} must be created by its factory")
        object.__setattr__(
            self,
            "_factory_record_seal",
            type(self)._factory_record_token,
        )

    def __reduce_ex__(self, protocol: int) -> tuple[object, tuple[object, ...]]:
        del protocol
        _require_factory_issued_record(self, type(self))
        field_values = tuple(
            (field.name, getattr(self, field.name)) for field in fields(self)
        )
        return _reconstruct_factory_issued_record, (type(self), field_values)


def _is_factory_issued_record(value: object, expected_type: type) -> bool:
    if type(value) is not expected_type or not issubclass(
        expected_type,
        _FactoryIssuedRecord,
    ):
        return False
    try:
        seal = object.__getattribute__(value, "_factory_record_seal")
    except (AttributeError, TypeError):
        return False
    return seal is expected_type._factory_record_token


def _require_factory_issued_record(value: object, expected_type: type) -> None:
    if not _is_factory_issued_record(value, expected_type):
        raise TypeError(
            f"{expected_type.__name__} must be a sealed factory-issued record"
        )


def _reconstruct_factory_issued_record(
    record_type: type,
    field_values: tuple[tuple[str, object], ...],
) -> _FactoryIssuedRecord:
    if not isinstance(record_type, type) or not issubclass(
        record_type,
        _FactoryIssuedRecord,
    ):
        raise TypeError("pickle record type must be factory-issued")
    if type(field_values) is not tuple or any(
        type(item) is not tuple or len(item) != 2 or type(item[0]) is not str
        for item in field_values
    ):
        raise TypeError("pickle field values are malformed")
    expected_names = tuple(field.name for field in fields(record_type))
    supplied_names = tuple(item[0] for item in field_values)
    if supplied_names != expected_names:
        raise TypeError("pickle fields do not match the factory record schema")
    token_parameter = record_type._factory_record_token_parameter
    if type(token_parameter) is not str:
        raise TypeError("factory token parameter is malformed")
    return record_type(
        **dict(field_values),
        **{token_parameter: record_type._factory_record_constructor_token},
    )


class GeometryOrigin(str, Enum):
    """Declared origin of certified boundary or wall geometry."""

    NATIVE_INPUT = "native_input"
    SYNTHETIC_PREPROCESSING = "synthetic_preprocessing"


def _validate_nonempty_text(value: str, *, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be nonempty")


@dataclass(frozen=True, slots=True)
class DeclaredCutMetadata:
    """Caller declaration for one cut, not evidence of biological homology."""

    biological_designation: str
    selection_provenance_method: str
    location_definition: str
    uncertainty_magnitude: float
    uncertainty_units: str
    declared_homology_basis: str
    geometry_origin: GeometryOrigin

    def __post_init__(self) -> None:
        for name in (
            "biological_designation",
            "selection_provenance_method",
            "location_definition",
            "uncertainty_units",
            "declared_homology_basis",
        ):
            _validate_nonempty_text(getattr(self, name), name=name)
        if isinstance(self.uncertainty_magnitude, bool) or not isinstance(
            self.uncertainty_magnitude,
            Real,
        ):
            raise TypeError("uncertainty_magnitude must be a real number")
        magnitude = float(self.uncertainty_magnitude)
        if not np.isfinite(magnitude) or magnitude < 0.0:
            raise ValueError("uncertainty_magnitude must be finite and nonnegative")
        if not isinstance(self.geometry_origin, GeometryOrigin):
            raise TypeError("geometry_origin must be a GeometryOrigin")
        object.__setattr__(self, "uncertainty_magnitude", magnitude)


@dataclass(frozen=True, slots=True)
class SyntheticPreprocessingMetadata:
    """Required declaration for synthetic boundary or annular geometry."""

    face_provenance: str
    declared_metric_effect: str
    operator_policy: str
    sensitivity_analysis_reference: str

    def __post_init__(self) -> None:
        for name in (
            "face_provenance",
            "declared_metric_effect",
            "operator_policy",
            "sensitivity_analysis_reference",
        ):
            _validate_nonempty_text(getattr(self, name), name=name)


def _validate_positive_count(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    validated = int(value)
    if validated <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return validated


def _validate_loop(
    loop: tuple[int, ...],
    *,
    name: str,
    vertex_count: int,
) -> tuple[int, ...]:
    if not isinstance(loop, tuple):
        raise TypeError(f"{name} must be a tuple of vertex indices")
    if len(loop) < 3:
        raise ValueError(f"{name} must contain at least three vertices")
    if any(
        isinstance(vertex, bool) or not isinstance(vertex, Integral) for vertex in loop
    ):
        raise TypeError(f"{name} must contain integer vertex indices")
    validated = tuple(int(vertex) for vertex in loop)
    if len(set(validated)) != len(validated):
        raise ValueError(f"{name} must contain unique vertex indices")
    if min(validated) < 0 or max(validated) >= vertex_count:
        raise ValueError(f"{name} contains indices outside the vertex array")
    return validated


@dataclass(frozen=True, slots=True)
class AnnularTopology(_FactoryIssuedRecord):
    """Immutable certificate for one connected oriented annular mesh."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = (
        _VALIDATED_TOPOLOGY_FACTORY_TOKEN
    )
    _factory_record_token_parameter: ClassVar[str] = "_validated_factory_token"

    vertex_count: int
    edge_count: int
    face_count: int
    euler_characteristic: int
    boundary_edge_count: int
    boundary_loop_count: int
    start_loop: tuple[int, ...]
    end_loop: tuple[int, ...]
    start_cut_metadata: DeclaredCutMetadata
    end_cut_metadata: DeclaredCutMetadata
    annular_wall_geometry_origin: GeometryOrigin
    synthetic_preprocessing: SyntheticPreprocessingMetadata | None
    _validated_factory_token: InitVar[object | None] = None

    def __post_init__(self, _validated_factory_token: object | None) -> None:
        if _validated_factory_token is not _VALIDATED_TOPOLOGY_FACTORY_TOKEN:
            raise TypeError(
                "AnnularTopology must be created by validate_annular_topology"
            )
        for name in (
            "vertex_count",
            "edge_count",
            "face_count",
            "boundary_edge_count",
        ):
            object.__setattr__(
                self,
                name,
                _validate_positive_count(getattr(self, name), name=name),
            )
        if isinstance(self.euler_characteristic, bool) or not isinstance(
            self.euler_characteristic,
            Integral,
        ):
            raise TypeError("euler_characteristic must be an integer")
        if int(self.euler_characteristic) != 0:
            raise ValueError("euler_characteristic must be zero")
        object.__setattr__(self, "euler_characteristic", 0)
        if isinstance(self.boundary_loop_count, bool) or not isinstance(
            self.boundary_loop_count,
            Integral,
        ):
            raise TypeError("boundary_loop_count must be an integer")
        if int(self.boundary_loop_count) != 2:
            raise ValueError("boundary_loop_count must equal 2")
        object.__setattr__(self, "boundary_loop_count", 2)

        start_loop = _validate_loop(
            self.start_loop,
            name="start_loop",
            vertex_count=self.vertex_count,
        )
        end_loop = _validate_loop(
            self.end_loop,
            name="end_loop",
            vertex_count=self.vertex_count,
        )
        if not set(start_loop).isdisjoint(end_loop):
            raise ValueError("start_loop and end_loop must be disjoint")
        object.__setattr__(self, "start_loop", start_loop)
        object.__setattr__(self, "end_loop", end_loop)

        if self.boundary_edge_count != len(start_loop) + len(end_loop):
            raise ValueError("boundary_edge_count must equal the two loop lengths")
        if (
            self.vertex_count - self.edge_count + self.face_count
            != self.euler_characteristic
        ):
            raise ValueError(
                "topology counts must satisfy V - E + F = euler_characteristic"
            )

        if not isinstance(self.start_cut_metadata, DeclaredCutMetadata):
            raise TypeError("start_cut_metadata must be a DeclaredCutMetadata")
        if not isinstance(self.end_cut_metadata, DeclaredCutMetadata):
            raise TypeError("end_cut_metadata must be a DeclaredCutMetadata")
        if not isinstance(self.annular_wall_geometry_origin, GeometryOrigin):
            raise TypeError("annular_wall_geometry_origin must be a GeometryOrigin")
        if self.synthetic_preprocessing is not None and not isinstance(
            self.synthetic_preprocessing,
            SyntheticPreprocessingMetadata,
        ):
            raise TypeError(
                "synthetic_preprocessing must be a "
                "SyntheticPreprocessingMetadata or None"
            )
        synthetic_geometry = (
            self.start_cut_metadata.geometry_origin
            is GeometryOrigin.SYNTHETIC_PREPROCESSING
            or self.end_cut_metadata.geometry_origin
            is GeometryOrigin.SYNTHETIC_PREPROCESSING
            or self.annular_wall_geometry_origin
            is GeometryOrigin.SYNTHETIC_PREPROCESSING
        )
        if synthetic_geometry and self.synthetic_preprocessing is None:
            raise ValueError(
                "synthetic_preprocessing is required for synthetic geometry"
            )
        if not synthetic_geometry and self.synthetic_preprocessing is not None:
            raise ValueError(
                "synthetic_preprocessing must be omitted when all geometry "
                "origins are native"
            )
        self._seal_factory_record(_validated_factory_token)


def _ordered_boundary_loops(
    edges: np.ndarray,
) -> tuple[tuple[int, ...], ...]:
    directed_edges = [tuple(int(value) for value in edge) for edge in edges]
    if len(set(directed_edges)) != len(directed_edges):
        raise ValueError("boundary edges must be unique")

    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    for start, end in directed_edges:
        if start == end:
            raise ValueError("boundary edges must not be self-loops")
        if start in successor:
            raise ValueError(
                "boundary edges do not form simple cycles: repeated successor"
            )
        if end in predecessor:
            raise ValueError(
                "boundary edges do not form simple cycles: repeated predecessor"
            )
        successor[start] = end
        predecessor[end] = start

    if set(successor) != set(predecessor):
        raise ValueError("boundary edges do not form closed cycles")

    remaining = set(successor)
    loops: list[tuple[int, ...]] = []
    while remaining:
        first = min(remaining)
        current = first
        ordered: list[int] = []
        local_vertices: set[int] = set()
        while True:
            if current in local_vertices:
                raise ValueError("boundary edges do not form simple cycles")
            if current not in remaining:
                raise ValueError("boundary cycles intersect")
            local_vertices.add(current)
            ordered.append(current)
            following = successor[current]
            if following == first:
                break
            current = following

        remaining.difference_update(local_vertices)
        loops.append(tuple(ordered))

    covered_edges = {
        (int(loop[index]), int(loop[(index + 1) % len(loop)]))
        for loop in loops
        for index in range(len(loop))
    }
    if covered_edges != set(directed_edges):
        raise ValueError("boundary loops must cover every boundary edge exactly once")
    return tuple(loops)


def _validated_boundary_label(
    values: np.ndarray,
    *,
    name: str,
    n_vertices: int,
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must contain integer vertex indices")
    label = np.asarray(raw, dtype=np.int64)
    if len(np.unique(label)) != len(label):
        raise ValueError(f"{name} must contain unique vertex indices")
    if label.min() < 0 or label.max() >= n_vertices:
        raise ValueError(f"{name} contains indices outside the vertex array")
    return label


def _labeled_loop_index(
    label: np.ndarray,
    loops: tuple[tuple[int, ...], ...],
    *,
    name: str,
) -> int:
    label_vertices = frozenset(int(vertex) for vertex in label)
    matches = [
        index
        for index, loop in enumerate(loops)
        if label_vertices == frozenset(int(vertex) for vertex in loop)
    ]
    if len(matches) != 1:
        raise ValueError(f"{name} must match one complete boundary loop")
    return matches[0]


def _unique_edge_count(faces: np.ndarray) -> int:
    edges = np.concatenate(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ],
        axis=0,
    )
    return int(len(np.unique(np.sort(edges, axis=1), axis=0)))


def validate_annular_topology(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    start_boundary: np.ndarray,
    end_boundary: np.ndarray,
    start_cut_metadata: DeclaredCutMetadata,
    end_cut_metadata: DeclaredCutMetadata,
    annular_wall_geometry_origin: GeometryOrigin,
    synthetic_preprocessing: SyntheticPreprocessingMetadata | None = None,
) -> AnnularTopology:
    """Validate an oriented annular mesh and preserve its boundary labels.

    The supplied boundary arrays identify components; their input ordering does
    not define orientation. Returned loops follow oriented mesh boundary edges
    and start at the smallest vertex index on their labeled component.
    """

    boundary = oriented_boundary_edges(vertices, faces)
    validated_vertices = np.asarray(vertices, dtype=np.float64)
    validated_faces = np.asarray(faces, dtype=np.int64)

    loops = _ordered_boundary_loops(boundary.edges)
    if len(loops) != 2:
        raise ValueError("annular mesh must have exactly two boundary loops")

    edge_count = _unique_edge_count(validated_faces)
    euler_characteristic = int(
        len(validated_vertices) - edge_count + len(validated_faces)
    )
    if euler_characteristic != 0:
        raise ValueError("annular mesh Euler characteristic must be zero")

    start_label = _validated_boundary_label(
        start_boundary,
        name="start_boundary",
        n_vertices=len(validated_vertices),
    )
    end_label = _validated_boundary_label(
        end_boundary,
        name="end_boundary",
        n_vertices=len(validated_vertices),
    )
    if not set(start_label).isdisjoint(int(vertex) for vertex in end_label):
        raise ValueError("start_boundary and end_boundary must be disjoint")

    start_index = _labeled_loop_index(
        start_label,
        loops,
        name="start_boundary",
    )
    end_index = _labeled_loop_index(
        end_label,
        loops,
        name="end_boundary",
    )
    if start_index == end_index:
        raise ValueError("boundary labels must identify distinct boundary loops")

    return AnnularTopology(
        vertex_count=int(len(validated_vertices)),
        edge_count=edge_count,
        face_count=int(len(validated_faces)),
        euler_characteristic=euler_characteristic,
        boundary_edge_count=int(len(boundary.edges)),
        boundary_loop_count=len(loops),
        start_loop=loops[start_index],
        end_loop=loops[end_index],
        start_cut_metadata=start_cut_metadata,
        end_cut_metadata=end_cut_metadata,
        annular_wall_geometry_origin=annular_wall_geometry_origin,
        synthetic_preprocessing=synthetic_preprocessing,
        _validated_factory_token=_VALIDATED_TOPOLOGY_FACTORY_TOKEN,
    )
