"""Proof-carrying periodic PL maps for the annular spherical atlas.

The authoritative map lives on the periodic cylinder.  Floating point values
are treated as exact dyadic rationals for the topological and orientation
predicates.  Numerical conditioning, metric transport, and reconstruction are
reported on independent evidence axes.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from enum import Enum
from fractions import Fraction
import hashlib
import json
import math
from numbers import Real
from typing import ClassVar

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from .band import (
    BandStage,
    ReferenceBandGeometry,
    ReferenceModulusChoice,
    _require_matching_reference_band_geometry,
    build_reference_band_geometry,
    evaluate_reference_band,
    select_reference_modulus,
)
from .contracts import AtlasThresholds
from .embedding import (
    PhysicalEmbeddingCertificate,
    _require_matching_certificate,
    validate_physical_embedding,
)
from .topology import (
    AnnularTopology,
    _FactoryIssuedRecord,
    _is_factory_issued_record,
    _require_factory_issued_record,
    validate_annular_topology,
)
from .uniformization import (
    AnnularCutComplex,
    AnnularUniformizationSolve,
    _build_cut_complex,
    _find_shortest_proper_seam,
    require_matching_uniformization,
)


_CERTIFICATE_FACTORY_TOKEN = object()
_CERTIFICATE_SEAL_TOKEN = object()
_CERTIFICATE_SCHEMA_VERSION = "periodic-atlas-map-certificate-v1"
_EXACT_PREDICATE_VERSION = "dyadic-periodic-pl-predicates-v1"
_TWO_PI = 2.0 * math.pi


class AtlasChartKind(str, Enum):
    """Origin of the periodic PL coordinates under certification."""

    HARMONIC_CERTIFIED = "harmonic_certified"
    FLOATER_RESCUE = "floater_rescue"
    SUBMITTED_PERIODIC_PL = "submitted_periodic_pl"


class MapState(str, Enum):
    """Exact global-map decision."""

    CERTIFIED = "certified"
    REJECTED = "rejected"
    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


class NumericalQualityState(str, Enum):
    """Independent numerical conditioning decision."""

    PASS = "pass"
    FAIL = "fail"
    NOT_EVALUATED = "not_evaluated"


class MetricState(str, Enum):
    """Independent physical-metric transport decision."""

    PASS = "pass"
    FAIL = "fail"
    NOT_EVALUATED = "not_evaluated"


class ReconstructionState(str, Enum):
    """Independent native reconstruction decision."""

    PASS = "pass"
    FAIL = "fail"
    NOT_EVALUATED = "not_evaluated"


class CertificateFailureReason(str, Enum):
    """Resolved reasons that prevent a global periodic homeomorphism."""

    EDGE_TRANSITION = "edge_transition"
    CONTRACTIBLE_COCYCLE = "contractible_cocycle"
    GENERATOR_PERIOD = "generator_period"
    BOUNDARY_STRATUM = "boundary_stratum"
    NONPOSITIVE_FACE = "nonpositive_face"
    BOUNDARY_BACKTRACKING = "boundary_backtracking"
    BOUNDARY_WINDING = "boundary_winding"
    LINK_MAP = "link_map"
    RELATIVE_DEGREE = "relative_degree"


class FloaterSolverPath(str, Enum):
    """Authoritative arithmetic path used by the Floater construction."""

    DYADIC_SPARSE = "dyadic_sparse"
    RATIONAL_JACOBI = "rational_jacobi"


class AtlasCertificateError(ValueError):
    """Malformed or stale prerequisite supplied to the map certifier."""


def _bytes_backed(values: object, dtype: np.dtype) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    canonical = np.ascontiguousarray(array, dtype=dtype.newbyteorder("<"))
    return np.frombuffer(canonical.tobytes(order="C"), dtype=canonical.dtype).reshape(
        canonical.shape
    )


def _validate_digest(value: object, *, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise AtlasCertificateError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _canonical_array_digest(values: np.ndarray, *, tag: str) -> str:
    array = np.ascontiguousarray(values)
    header = json.dumps(
        {
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "tag": tag,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\0" + array.tobytes(order="C")).hexdigest()


def _fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def _sign(value: Fraction) -> int:
    return int(value > 0) - int(value < 0)


@dataclass(frozen=True, slots=True)
class PeriodicMapCandidate:
    """Untrusted symbolic periodic coordinates submitted for certification."""

    canonical_u: np.ndarray = field(compare=False, repr=False)
    longitudinal_v: np.ndarray = field(compare=False, repr=False)
    face_corner_lifts: np.ndarray = field(compare=False, repr=False)
    chart_kind: AtlasChartKind
    raw_seam_phase_error_rad: float
    source_binding_digest: str

    def __post_init__(self) -> None:
        canonical_u = _bytes_backed(self.canonical_u, np.dtype(np.float64))
        longitudinal_v = _bytes_backed(
            self.longitudinal_v,
            np.dtype(np.float64),
        )
        raw_lifts = np.asarray(self.face_corner_lifts)
        if not np.issubdtype(raw_lifts.dtype, np.integer):
            raise TypeError("face_corner_lifts must contain integers")
        face_corner_lifts = _bytes_backed(raw_lifts, np.dtype(np.int64))
        if canonical_u.ndim != 1 or longitudinal_v.ndim != 1:
            raise ValueError("candidate vertex coordinates must be one-dimensional")
        if canonical_u.shape != longitudinal_v.shape:
            raise ValueError("canonical_u and longitudinal_v must have equal shape")
        if face_corner_lifts.ndim != 2 or face_corner_lifts.shape[1:] != (3,):
            raise ValueError("face_corner_lifts must have shape (F, 3)")
        if (
            not np.isfinite(canonical_u).all()
            or np.any(canonical_u < 0.0)
            or np.any(canonical_u >= 1.0)
        ):
            raise ValueError("canonical_u must lie in [0, 1)")
        if (
            not np.isfinite(longitudinal_v).all()
            or np.any(longitudinal_v < 0.0)
            or np.any(longitudinal_v > 1.0)
        ):
            raise ValueError("longitudinal_v must lie in [0, 1]")
        if not isinstance(self.chart_kind, AtlasChartKind):
            raise TypeError("chart_kind must be an AtlasChartKind")
        if isinstance(self.raw_seam_phase_error_rad, bool) or not isinstance(
            self.raw_seam_phase_error_rad,
            Real,
        ):
            raise TypeError("raw_seam_phase_error_rad must be real")
        seam_error = float(self.raw_seam_phase_error_rad)
        if not math.isfinite(seam_error) or seam_error < 0.0:
            raise ValueError("raw_seam_phase_error_rad must be finite and nonnegative")
        object.__setattr__(self, "canonical_u", canonical_u)
        object.__setattr__(self, "longitudinal_v", longitudinal_v)
        object.__setattr__(self, "face_corner_lifts", face_corner_lifts)
        object.__setattr__(self, "raw_seam_phase_error_rad", seam_error)
        object.__setattr__(
            self,
            "source_binding_digest",
            _validate_digest(
                self.source_binding_digest,
                name="source_binding_digest",
            ),
        )


@dataclass(frozen=True, slots=True)
class ExactPeriodicMapPredicates(_FactoryIssuedRecord):
    """Exact algebraic and PL-topological predicates for one stored map."""

    _factory_record_token: ClassVar[object] = _CERTIFICATE_SEAL_TOKEN
    _factory_record_constructor_token: ClassVar[object] = _CERTIFICATE_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    edge_transition_consistent: bool
    contractible_cocycle_zero: bool
    generator_period: int
    boundary_strata_valid: bool
    nonpositive_face_count: int
    boundary_strictly_cyclic: bool
    boundary_windings: tuple[int, int]
    interior_link_failure_count: int
    boundary_half_link_failure_count: int
    relative_degree: int
    exact_face_determinant_signs: np.ndarray = field(compare=False, repr=False)
    predicate_version: str
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _CERTIFICATE_FACTORY_TOKEN:
            raise TypeError("exact predicates must be created by the certifier")
        signs = _bytes_backed(
            self.exact_face_determinant_signs,
            np.dtype(np.int8),
        )
        if signs.ndim != 1 or np.any(~np.isin(signs, (-1, 0, 1))):
            raise ValueError("exact face determinant signs are malformed")
        for name in (
            "edge_transition_consistent",
            "contractible_cocycle_zero",
            "boundary_strata_valid",
            "boundary_strictly_cyclic",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")
        if self.nonpositive_face_count != int(np.count_nonzero(signs <= 0)):
            raise ValueError("nonpositive_face_count does not match determinant signs")
        if self.predicate_version != _EXACT_PREDICATE_VERSION:
            raise ValueError("predicate version is unsupported")
        object.__setattr__(self, "exact_face_determinant_signs", signs)
        self._seal_factory_record(_factory_token)


@dataclass(frozen=True, slots=True)
class NumericalMapQualityEvidence(_FactoryIssuedRecord):
    """Conditioning margins kept separate from exact map validity."""

    _factory_record_token: ClassVar[object] = _CERTIFICATE_SEAL_TOKEN
    _factory_record_constructor_token: ClassVar[object] = _CERTIFICATE_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    minimum_singular_value_ratio: float
    minimum_absolute_face_determinant: float
    minimum_boundary_increment: float
    raw_seam_phase_error_rad: float
    per_face_singular_value_ratio: np.ndarray = field(compare=False, repr=False)
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _CERTIFICATE_FACTORY_TOKEN:
            raise TypeError("quality evidence must be created by the certifier")
        ratios = _bytes_backed(
            self.per_face_singular_value_ratio,
            np.dtype(np.float64),
        )
        if ratios.ndim != 1 or not np.isfinite(ratios).all() or np.any(ratios < 0):
            raise ValueError("per-face singular-value ratios are malformed")
        object.__setattr__(self, "per_face_singular_value_ratio", ratios)
        self._seal_factory_record(_factory_token)


@dataclass(frozen=True, slots=True)
class AtlasMetricEvidence(_FactoryIssuedRecord):
    """Full physical pullback metric evidence on every cylinder face."""

    _factory_record_token: ClassVar[object] = _CERTIFICATE_SEAL_TOKEN
    _factory_record_constructor_token: ClassVar[object] = _CERTIFICATE_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    cylinder_metric_tensors: np.ndarray = field(compare=False, repr=False)
    centroid_spherical_tangent_metric_tensors: np.ndarray = field(
        compare=False,
        repr=False,
    )
    spherical_metric_formula_id: str
    spd_failure_count: int
    max_pullback_matrix_relative_error: float
    max_analytic_spherical_pullback_error: float
    max_relative_face_area_error: float
    relative_total_area_error: float
    max_chordal_round_metric_relative_error: float
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _CERTIFICATE_FACTORY_TOKEN:
            raise TypeError("metric evidence must be created by the certifier")
        cylinder = _bytes_backed(
            self.cylinder_metric_tensors,
            np.dtype(np.float64),
        )
        sphere = _bytes_backed(
            self.centroid_spherical_tangent_metric_tensors,
            np.dtype(np.float64),
        )
        if cylinder.ndim != 3 or cylinder.shape[1:] != (2, 2):
            raise ValueError("cylinder metric tensors must have shape (F, 2, 2)")
        if sphere.shape != cylinder.shape:
            raise ValueError("spherical tangent metric tensors must match cylinder")
        object.__setattr__(self, "cylinder_metric_tensors", cylinder)
        object.__setattr__(
            self,
            "centroid_spherical_tangent_metric_tensors",
            sphere,
        )
        if self.spherical_metric_formula_id != (
            "orthonormal-round-basis-cosh-squared-v1"
        ):
            raise ValueError("spherical metric formula is unsupported")
        self._seal_factory_record(_factory_token)


@dataclass(frozen=True, slots=True)
class AtlasReconstructionEvidence(_FactoryIssuedRecord):
    """Native simplex provenance and deterministic inverse diagnostics."""

    _factory_record_token: ClassVar[object] = _CERTIFICATE_SEAL_TOKEN
    _factory_record_constructor_token: ClassVar[object] = _CERTIFICATE_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    source_simplex_indices: np.ndarray = field(compare=False, repr=False)
    max_vertex_reconstruction_error: float
    max_barycentric_reconstruction_error: float
    surface_diameter: float
    skeleton_tie_policy: str
    native_arrays_bit_preserved: bool
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _CERTIFICATE_FACTORY_TOKEN:
            raise TypeError("reconstruction evidence must be created by the certifier")
        simplices = _bytes_backed(
            self.source_simplex_indices,
            np.dtype(np.int64),
        )
        if simplices.ndim != 1:
            raise ValueError("source_simplex_indices must be one-dimensional")
        object.__setattr__(self, "source_simplex_indices", simplices)
        self._seal_factory_record(_factory_token)


@dataclass(frozen=True, slots=True)
class PeriodicAtlasMapCertificate(_FactoryIssuedRecord):
    """Factory-issued complete evidence for one periodic annular map."""

    _factory_record_token: ClassVar[object] = _CERTIFICATE_SEAL_TOKEN
    _factory_record_constructor_token: ClassVar[object] = _CERTIFICATE_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    map_state: MapState
    numerical_quality_state: NumericalQualityState
    metric_state: MetricState
    reconstruction_state: ReconstructionState
    chart_kind: AtlasChartKind
    chart_witness: object | None = field(compare=False, repr=False)
    thresholds: AtlasThresholds
    failure_reasons: tuple[CertificateFailureReason, ...]
    exact_predicates: ExactPeriodicMapPredicates
    numerical_quality: NumericalMapQualityEvidence
    metric_evidence: AtlasMetricEvidence
    reconstruction_evidence: AtlasReconstructionEvidence
    canonical_u: np.ndarray = field(compare=False, repr=False)
    longitudinal_v: np.ndarray = field(compare=False, repr=False)
    face_corner_lifts: np.ndarray = field(compare=False, repr=False)
    lifted_cylinder_coordinates: np.ndarray = field(compare=False, repr=False)
    source_vertices_digest: str
    source_faces_digest: str
    topology_digest: str
    physical_embedding_digest: str
    reference_choice_digest: str
    reference_geometry_digest: str
    candidate_source_digest: str
    certificate_binding_digest: str
    schema_version: str
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _CERTIFICATE_FACTORY_TOKEN:
            raise TypeError("map certificate must be created by the certifier")
        if not isinstance(self.thresholds, AtlasThresholds):
            raise TypeError("thresholds must be AtlasThresholds")
        if self.chart_kind is AtlasChartKind.SUBMITTED_PERIODIC_PL:
            if self.chart_witness is not None:
                raise TypeError("submitted PL charts cannot carry a factory witness")
        elif self.chart_kind is AtlasChartKind.HARMONIC_CERTIFIED:
            if not _is_factory_issued_record(
                self.chart_witness,
                AnnularUniformizationSolve,
            ):
                raise TypeError("harmonic chart witness must be factory-issued")
        elif self.chart_kind is AtlasChartKind.FLOATER_RESCUE:
            if not _is_factory_issued_record(
                self.chart_witness,
                FloaterRescueConstruction,
            ):
                raise TypeError("Floater chart witness must be factory-issued")
        else:
            raise TypeError("chart_kind must be AtlasChartKind")
        for value, expected, name in (
            (self.exact_predicates, ExactPeriodicMapPredicates, "exact_predicates"),
            (self.numerical_quality, NumericalMapQualityEvidence, "numerical_quality"),
            (self.metric_evidence, AtlasMetricEvidence, "metric_evidence"),
            (
                self.reconstruction_evidence,
                AtlasReconstructionEvidence,
                "reconstruction_evidence",
            ),
        ):
            try:
                _require_factory_issued_record(value, expected)
            except TypeError as error:
                raise TypeError(f"{name} must be factory-issued") from error
        canonical_u = _bytes_backed(self.canonical_u, np.dtype(np.float64))
        longitudinal_v = _bytes_backed(
            self.longitudinal_v,
            np.dtype(np.float64),
        )
        lifts = _bytes_backed(self.face_corner_lifts, np.dtype(np.int64))
        cylinder = _bytes_backed(
            self.lifted_cylinder_coordinates,
            np.dtype(np.float64),
        )
        if lifts.shape != cylinder.shape[:2] or cylinder.shape[2:] != (2,):
            raise ValueError("stored lifted cylinder coordinates are malformed")
        object.__setattr__(self, "canonical_u", canonical_u)
        object.__setattr__(self, "longitudinal_v", longitudinal_v)
        object.__setattr__(self, "face_corner_lifts", lifts)
        object.__setattr__(self, "lifted_cylinder_coordinates", cylinder)
        if self.schema_version != _CERTIFICATE_SCHEMA_VERSION:
            raise ValueError("certificate schema version is unsupported")
        self._seal_factory_record(_factory_token)


@dataclass(frozen=True, slots=True)
class FloaterRescueConstruction(_FactoryIssuedRecord):
    """Finite constructive witness for a periodic homeomorphic carrier."""

    _factory_record_token: ClassVar[object] = _CERTIFICATE_SEAL_TOKEN
    _factory_record_constructor_token: ClassVar[object] = _CERTIFICATE_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    native_vertices: np.ndarray = field(compare=False, repr=False)
    native_faces: np.ndarray = field(compare=False, repr=False)
    native_topology: AnnularTopology
    native_embedding: PhysicalEmbeddingCertificate
    working_vertices: np.ndarray = field(compare=False, repr=False)
    working_faces: np.ndarray = field(compare=False, repr=False)
    working_topology: AnnularTopology
    working_embedding: PhysicalEmbeddingCertificate
    candidate: PeriodicMapCandidate
    seam_path: np.ndarray = field(compare=False, repr=False)
    seam_pairs: np.ndarray = field(compare=False, repr=False)
    cut_faces: np.ndarray = field(compare=False, repr=False)
    cut_to_original: np.ndarray = field(compare=False, repr=False)
    cut_boundary_cycle: np.ndarray = field(compare=False, repr=False)
    exact_cut_face_determinant_signs: np.ndarray = field(compare=False, repr=False)
    working_face_to_native_face: np.ndarray = field(compare=False, repr=False)
    refined_to_native_vertices: np.ndarray = field(compare=False, repr=False)
    prolongation_numerators: np.ndarray = field(compare=False, repr=False)
    prolongation_denominators: np.ndarray = field(compare=False, repr=False)
    original_vertex_working_indices: np.ndarray = field(compare=False, repr=False)
    exact_working_coordinate_digest: str
    initial_dividing_edge_count: int
    remaining_dividing_edge_count: int
    refinement_applied: bool
    original_vertex_count: int
    cut_euler_characteristic: int
    cut_boundary_cycle_count: int
    minimum_weight: float
    maximum_weight_row_sum_error: float
    every_interior_vertex_reaches_boundary: bool
    minimum_boundary_increment: float
    seam_translation_exact: bool
    solver_path: FloaterSolverPath
    sparse_solver_succeeded: bool
    floating_linear_residual: float | None
    rational_iteration_count: int
    rational_iteration_limit: int | None
    strictly_decreasing_fixed_point_residuals: tuple[float, ...]
    construction_binding_digest: str
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _CERTIFICATE_FACTORY_TOKEN:
            raise TypeError("Floater rescue must be created by its constructor")
        _require_factory_issued_record(self.working_topology, AnnularTopology)
        _require_factory_issued_record(
            self.working_embedding,
            PhysicalEmbeddingCertificate,
        )
        _require_factory_issued_record(self.native_topology, AnnularTopology)
        _require_factory_issued_record(
            self.native_embedding,
            PhysicalEmbeddingCertificate,
        )
        if not isinstance(self.candidate, PeriodicMapCandidate):
            raise TypeError("candidate must be PeriodicMapCandidate")
        candidate = PeriodicMapCandidate(
            canonical_u=self.candidate.canonical_u,
            longitudinal_v=self.candidate.longitudinal_v,
            face_corner_lifts=self.candidate.face_corner_lifts,
            chart_kind=self.candidate.chart_kind,
            raw_seam_phase_error_rad=self.candidate.raw_seam_phase_error_rad,
            source_binding_digest=self.candidate.source_binding_digest,
        )
        object.__setattr__(self, "candidate", candidate)
        arrays = (
            ("native_vertices", np.dtype(np.float64)),
            ("native_faces", np.dtype(np.int64)),
            ("working_vertices", np.dtype(np.float64)),
            ("working_faces", np.dtype(np.int64)),
            ("seam_path", np.dtype(np.int64)),
            ("seam_pairs", np.dtype(np.int64)),
            ("cut_faces", np.dtype(np.int64)),
            ("cut_to_original", np.dtype(np.int64)),
            ("cut_boundary_cycle", np.dtype(np.int64)),
            ("exact_cut_face_determinant_signs", np.dtype(np.int8)),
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
        try:
            _require_matching_certificate(
                self.native_embedding,
                self.native_vertices,
                self.native_faces,
                self.native_topology,
            )
            _require_matching_certificate(
                self.working_embedding,
                self.working_vertices,
                self.working_faces,
                self.working_topology,
            )
        except Exception as error:
            raise ValueError("rescue embedding bindings are stale") from error
        if self.candidate.chart_kind is not AtlasChartKind.FLOATER_RESCUE:
            raise ValueError("rescue candidate must declare FLOATER_RESCUE")
        if self.refined_to_native_vertices.shape != self.prolongation_numerators.shape:
            raise ValueError("refinement parent indices and numerators must match")
        if self.refined_to_native_vertices.shape != (len(self.working_vertices), 3):
            raise ValueError("refinement provenance must have shape (V_working, 3)")
        if self.working_face_to_native_face.shape != (len(self.working_faces),):
            raise ValueError("working face provenance must have shape (F_working,)")
        if np.any(self.working_face_to_native_face < 0) or np.any(
            self.working_face_to_native_face >= len(self.native_faces)
        ):
            raise ValueError("working face provenance is invalid")
        if self.prolongation_denominators.shape != (len(self.working_vertices),):
            raise ValueError("one prolongation denominator is required per vertex")
        if np.any(self.prolongation_denominators <= 0):
            raise ValueError("prolongation denominators must be positive")
        active_parent = self.refined_to_native_vertices >= 0
        if np.any(
            self.refined_to_native_vertices[active_parent] >= self.original_vertex_count
        ) or np.any(self.refined_to_native_vertices[active_parent] < 0):
            raise ValueError("refinement parent index is invalid")
        if np.any(self.prolongation_numerators < 0) or np.any(
            (self.prolongation_numerators == 0) != (~active_parent)
        ):
            raise ValueError("refinement numerator support is inconsistent")
        if not np.array_equal(
            np.sum(self.prolongation_numerators, axis=1),
            self.prolongation_denominators,
        ):
            raise ValueError("prolongation rows must sum exactly to one")
        if self.original_vertex_working_indices.shape != (self.original_vertex_count,):
            raise ValueError("original vertex restriction map has wrong shape")
        if not np.array_equal(
            self.original_vertex_working_indices,
            np.arange(self.original_vertex_count),
        ):
            raise ValueError("original degrees of freedom must be retained exactly")
        if self.original_vertex_count != len(
            self.native_vertices
        ) or not np.array_equal(
            self.working_vertices[: self.original_vertex_count],
            self.native_vertices,
        ):
            raise ValueError("working mesh must retain native vertices bit-for-bit")
        expected_native_parents = np.full(
            (self.original_vertex_count, 3),
            -1,
            dtype=np.int64,
        )
        expected_native_parents[:, 0] = np.arange(self.original_vertex_count)
        expected_native_numerators = np.zeros_like(expected_native_parents)
        expected_native_numerators[:, 0] = 1
        if (
            not np.array_equal(
                self.refined_to_native_vertices[: self.original_vertex_count],
                expected_native_parents,
            )
            or not np.array_equal(
                self.prolongation_numerators[: self.original_vertex_count],
                expected_native_numerators,
            )
            or not np.array_equal(
                self.prolongation_denominators[: self.original_vertex_count],
                np.ones(self.original_vertex_count, dtype=np.int64),
            )
        ):
            raise ValueError(
                "native restriction and prolongation must compose to identity"
            )
        replayed_coordinate_digest = _validate_exact_refinement_diagram(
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
        if replayed_coordinate_digest != self.exact_working_coordinate_digest:
            raise ValueError("exact working-coordinate evidence is stale")
        if self.remaining_dividing_edge_count != 0:
            raise ValueError("certified Floater disk must have no dividing edge")
        if self.refinement_applied != (self.initial_dividing_edge_count > 0):
            raise ValueError(
                "refinement flag must match the initial dividing-edge census"
            )
        if self.cut_euler_characteristic != 1 or self.cut_boundary_cycle_count != 1:
            raise ValueError("Floater cut complex must be a disk")
        if np.any(self.exact_cut_face_determinant_signs <= 0):
            raise ValueError("stored Floater map must have exact positive cut faces")
        if not self.every_interior_vertex_reaches_boundary:
            raise ValueError("every interior weight component must reach the boundary")
        if self.minimum_weight <= 0.0 or self.maximum_weight_row_sum_error != 0.0:
            raise ValueError("Floater weights must be positive and sum exactly to one")
        if self.minimum_boundary_increment <= 0.0 or not self.seam_translation_exact:
            raise ValueError("Floater boundary map must be strict and seam-compatible")
        if self.solver_path is FloaterSolverPath.DYADIC_SPARSE:
            if (
                not self.sparse_solver_succeeded
                or self.floating_linear_residual is None
            ):
                raise ValueError("sparse witness requires a successful sparse solve")
            if (
                self.rational_iteration_count != 0
                or self.strictly_decreasing_fixed_point_residuals
            ):
                raise ValueError(
                    "dyadic sparse witness cannot carry rational iterations"
                )
        elif self.solver_path is FloaterSolverPath.RATIONAL_JACOBI:
            if (
                self.rational_iteration_count <= 0
                or len(self.strictly_decreasing_fixed_point_residuals) < 2
            ):
                raise ValueError(
                    "rational witness requires terminating iteration evidence"
                )
            if any(
                following >= previous
                for previous, following in zip(
                    self.strictly_decreasing_fixed_point_residuals,
                    self.strictly_decreasing_fixed_point_residuals[1:],
                )
            ):
                raise ValueError("stored rational residual subsequence must decrease")
        else:
            raise TypeError("solver_path must be FloaterSolverPath")
        if type(self.refinement_applied) is not bool:
            raise TypeError("refinement_applied must be bool")
        if type(self.every_interior_vertex_reaches_boundary) is not bool:
            raise TypeError("boundary reachability must be bool")
        if type(self.seam_translation_exact) is not bool:
            raise TypeError("seam_translation_exact must be bool")
        if type(self.sparse_solver_succeeded) is not bool:
            raise TypeError("sparse_solver_succeeded must be bool")
        if self.floating_linear_residual is not None and (
            not math.isfinite(self.floating_linear_residual)
            or self.floating_linear_residual < 0.0
        ):
            raise ValueError("floating residual must be finite and nonnegative")
        if self.rational_iteration_limit is not None and (
            type(self.rational_iteration_limit) is not int
            or self.rational_iteration_limit <= 0
        ):
            raise ValueError("rational iteration limit must be positive or absent")
        _validate_digest(
            self.construction_binding_digest,
            name="construction_binding_digest",
        )
        _validate_digest(
            self.exact_working_coordinate_digest,
            name="exact_working_coordinate_digest",
        )
        self._seal_factory_record(_factory_token)


@dataclass(frozen=True, slots=True)
class _EdgeUse:
    face: int
    tail: int
    head: int


def periodic_candidate_from_uniformization(
    vertices: object,
    faces: object,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    solve: AnnularUniformizationSolve,
) -> PeriodicMapCandidate:
    """Canonicalize one bound harmonic solve into a symbolic periodic map.

    The circle phase supplies the unique representative in ``[0, 1)``.  The
    raw facewise conjugate values are used only to select integer corner lifts;
    every later predicate is recomputed from the canonical representatives and
    those integers.
    """

    try:
        require_matching_uniformization(
            solve,
            np.asarray(vertices),
            np.asarray(faces),
            topology,
            embedding,
        )
    except Exception as error:
        raise AtlasCertificateError(
            "uniformization solve is stale or malformed"
        ) from error
    face_array = np.asarray(faces, dtype=np.int64)
    principal_turns = np.angle(solve.vertex_phase) / _TWO_PI
    canonical_u = np.mod(principal_turns, 1.0)
    canonical_u[canonical_u >= 1.0] = 0.0
    raw_face_turns = np.asarray(solve.face_theta, dtype=np.float64) / _TWO_PI
    lift_residuals = raw_face_turns - canonical_u[face_array]
    nearest_lifts = np.rint(lift_residuals)
    residual = float(np.max(np.abs(lift_residuals - nearest_lifts)))
    if not math.isfinite(residual) or residual >= 0.5:
        raise AtlasCertificateError(
            "raw harmonic face phases do not determine unique integer lifts"
        )
    longitudinal_v = np.asarray(
        solve.harmonic_coordinate,
        dtype=np.float64,
    ).copy()
    longitudinal_v[np.asarray(topology.start_loop, dtype=np.int64)] = 0.0
    longitudinal_v[np.asarray(topology.end_loop, dtype=np.int64)] = 1.0
    raw_error = max(
        float(solve.seam_quotient_residual),
        _TWO_PI * residual,
    )
    return PeriodicMapCandidate(
        canonical_u=canonical_u,
        longitudinal_v=longitudinal_v,
        face_corner_lifts=nearest_lifts.astype(np.int64),
        chart_kind=AtlasChartKind.HARMONIC_CERTIFIED,
        raw_seam_phase_error_rad=raw_error,
        source_binding_digest=solve.provenance.total_binding_digest,
    )


def _candidate_matches_witness(
    candidate: PeriodicMapCandidate,
    expected: PeriodicMapCandidate,
) -> bool:
    return (
        candidate.chart_kind is expected.chart_kind
        and candidate.raw_seam_phase_error_rad == expected.raw_seam_phase_error_rad
        and candidate.source_binding_digest == expected.source_binding_digest
        and np.array_equal(candidate.canonical_u, expected.canonical_u)
        and np.array_equal(candidate.longitudinal_v, expected.longitudinal_v)
        and np.array_equal(
            candidate.face_corner_lifts,
            expected.face_corner_lifts,
        )
    )


def _dividing_edges(cut: AnnularCutComplex) -> list[tuple[int, int]]:
    boundary = set(map(int, cut.boundary_cycle))
    uses = _edge_uses(cut.cut_faces)
    return sorted(
        edge
        for edge, incidences in uses.items()
        if len(incidences) == 2 and edge[0] in boundary and edge[1] in boundary
    )


def _identity_refinement_provenance(
    vertex_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    parents = np.full((vertex_count, 3), -1, dtype=np.int64)
    numerators = np.zeros((vertex_count, 3), dtype=np.int64)
    parents[:, 0] = np.arange(vertex_count)
    numerators[:, 0] = 1
    denominators = np.ones(vertex_count, dtype=np.int64)
    restriction = np.arange(vertex_count, dtype=np.int64)
    return parents, numerators, denominators, restriction


def _exact_refined_vertex_coordinates(
    native_vertices: np.ndarray,
    refined_to_native_vertices: np.ndarray,
    prolongation_numerators: np.ndarray,
    prolongation_denominators: np.ndarray,
) -> tuple[tuple[Fraction, Fraction, Fraction], ...]:
    result: list[tuple[Fraction, Fraction, Fraction]] = []
    for working_vertex in range(len(refined_to_native_vertices)):
        active = refined_to_native_vertices[working_vertex] >= 0
        denominator = int(prolongation_denominators[working_vertex])
        coordinates: list[Fraction] = []
        for coordinate in range(3):
            coordinates.append(
                sum(
                    (
                        Fraction.from_float(float(native_vertices[parent, coordinate]))
                        * int(numerator)
                        for parent, numerator in zip(
                            refined_to_native_vertices[working_vertex, active],
                            prolongation_numerators[working_vertex, active],
                            strict=True,
                        )
                    ),
                    Fraction(0),
                )
                / denominator
            )
        result.append((coordinates[0], coordinates[1], coordinates[2]))
    return tuple(result)


def _exact_refined_coordinate_digest(
    coordinates: tuple[tuple[Fraction, Fraction, Fraction], ...],
) -> str:
    return _certificate_digest(
        {
            "tag": "exact-rational-working-vertex-coordinates-v1",
            "coordinates": [
                [(str(value.numerator), str(value.denominator)) for value in point]
                for point in coordinates
            ],
        }
    )


def _validate_exact_refinement_diagram(
    *,
    native_vertices: np.ndarray,
    native_faces: np.ndarray,
    working_vertices: np.ndarray,
    working_faces: np.ndarray,
    working_face_to_native_face: np.ndarray,
    refined_to_native_vertices: np.ndarray,
    prolongation_numerators: np.ndarray,
    prolongation_denominators: np.ndarray,
    original_vertex_working_indices: np.ndarray,
    exact_working_coordinate_digest: str | None = None,
) -> str:
    """Prove an exact rational overlay and its rounded binary64 realization."""

    if refined_to_native_vertices.shape != prolongation_numerators.shape or (
        refined_to_native_vertices.shape != (len(working_vertices), 3)
    ):
        raise ValueError("refinement vertex provenance has the wrong shape")
    if prolongation_denominators.shape != (len(working_vertices),):
        raise ValueError("refinement denominators have the wrong shape")
    if working_face_to_native_face.shape != (len(working_faces),):
        raise ValueError("working face provenance has the wrong shape")
    active = refined_to_native_vertices >= 0
    if np.any(refined_to_native_vertices[active] >= len(native_vertices)) or np.any(
        prolongation_denominators <= 0
    ):
        raise ValueError("refinement provenance references an invalid native vertex")
    if np.any(prolongation_numerators[active] <= 0) or np.any(
        prolongation_numerators[~active] != 0
    ):
        raise ValueError("prolongation support must equal its positive parent support")
    if not np.array_equal(
        np.sum(prolongation_numerators, axis=1),
        prolongation_denominators,
    ):
        raise ValueError("prolongation rows must be exact partitions of one")
    if original_vertex_working_indices.shape != (len(native_vertices),) or len(
        np.unique(original_vertex_working_indices)
    ) != len(native_vertices):
        raise ValueError("native restriction map is not injective")
    if np.any(original_vertex_working_indices < 0) or np.any(
        original_vertex_working_indices >= len(working_vertices)
    ):
        raise ValueError("native restriction map references an invalid working vertex")

    for native_vertex, working_vertex in enumerate(original_vertex_working_indices):
        row_active = np.flatnonzero(active[int(working_vertex)])
        if len(row_active) != 1:
            raise ValueError("restriction and prolongation do not compose to identity")
        slot = int(row_active[0])
        if int(
            refined_to_native_vertices[int(working_vertex), slot]
        ) != native_vertex or int(
            prolongation_numerators[int(working_vertex), slot]
        ) != int(prolongation_denominators[int(working_vertex)]):
            raise ValueError("restriction and prolongation do not compose to identity")

    exact_coordinates = _exact_refined_vertex_coordinates(
        native_vertices,
        refined_to_native_vertices,
        prolongation_numerators,
        prolongation_denominators,
    )
    coordinate_digest = _exact_refined_coordinate_digest(exact_coordinates)
    if exact_working_coordinate_digest is not None and (
        coordinate_digest != exact_working_coordinate_digest
    ):
        raise ValueError("exact rational working-coordinate binding is stale")
    for working_vertex, point in enumerate(exact_coordinates):
        for coordinate, exact in enumerate(point):
            if float(exact) != float(working_vertices[working_vertex, coordinate]):
                raise ValueError("working vertex does not equal its exact prolongation")

    area_by_native_face = [Fraction(0) for _ in native_faces]
    child_count = np.zeros(len(native_faces), dtype=np.int64)
    for working_face_index, working_face in enumerate(working_faces):
        native_face_index = int(working_face_to_native_face[working_face_index])
        if not 0 <= native_face_index < len(native_faces):
            raise ValueError(
                "working face provenance references an invalid native face"
            )
        native_face = native_faces[native_face_index]
        local_points: list[tuple[Fraction, Fraction]] = []
        for working_vertex in working_face:
            barycentric = [Fraction(0), Fraction(0), Fraction(0)]
            row = int(working_vertex)
            denominator = int(prolongation_denominators[row])
            for parent, numerator in zip(
                refined_to_native_vertices[row],
                prolongation_numerators[row],
                strict=True,
            ):
                if parent < 0:
                    continue
                positions = np.flatnonzero(native_face == parent)
                if len(positions) != 1:
                    raise ValueError(
                        "working face contains a vertex outside its native parent"
                    )
                barycentric[int(positions[0])] += Fraction(
                    int(numerator),
                    denominator,
                )
            if sum(barycentric, Fraction(0)) != 1:
                raise ValueError("child-face barycentric coordinate is malformed")
            local_points.append((barycentric[1], barycentric[2]))
        determinant = _orient2(*local_points)
        if determinant <= 0:
            raise ValueError("child face is degenerate or reverses its native parent")
        area_by_native_face[native_face_index] += determinant
        child_count[native_face_index] += 1
    if np.any(child_count == 0) or any(value != 1 for value in area_by_native_face):
        raise ValueError("child faces do not partition every native face exactly")
    return coordinate_digest


def _barycentric_refine_annulus(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
) -> tuple[
    np.ndarray,
    np.ndarray,
    AnnularTopology,
    PhysicalEmbeddingCertificate,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    edges = sorted(
        {
            (min(int(first), int(second)), max(int(first), int(second)))
            for face in faces
            for first, second in (
                (face[0], face[1]),
                (face[1], face[2]),
                (face[2], face[0]),
            )
        }
    )
    edge_vertex = {edge: len(vertices) + index for index, edge in enumerate(edges)}
    face_vertex_start = len(vertices) + len(edges)
    refined_faces = np.empty((6 * len(faces), 3), dtype=np.int64)
    for face_index, (first, second, third) in enumerate(faces):
        a, b, c = int(first), int(second), int(third)
        ab = edge_vertex[(min(a, b), max(a, b))]
        bc = edge_vertex[(min(b, c), max(b, c))]
        ca = edge_vertex[(min(c, a), max(c, a))]
        center = face_vertex_start + face_index
        refined_faces[6 * face_index : 6 * face_index + 6] = (
            (a, ab, center),
            (ab, b, center),
            (b, bc, center),
            (bc, c, center),
            (c, ca, center),
            (ca, a, center),
        )

    def refined_loop(loop: tuple[int, ...]) -> np.ndarray:
        result: list[int] = []
        for first, second in zip(loop, loop[1:] + loop[:1]):
            result.extend(
                (first, edge_vertex[(min(first, second), max(first, second))])
            )
        return np.asarray(result, dtype=np.int64)

    parent_count = len(vertices) + len(edges) + len(faces)
    parents = np.full((parent_count, 3), -1, dtype=np.int64)
    numerators = np.zeros((parent_count, 3), dtype=np.int64)
    denominators = np.ones(parent_count, dtype=np.int64)
    parents[: len(vertices), 0] = np.arange(len(vertices))
    numerators[: len(vertices), 0] = 1
    for edge_index, (first, second) in enumerate(edges):
        vertex = len(vertices) + edge_index
        parents[vertex, :2] = (first, second)
        numerators[vertex, :2] = 1
        denominators[vertex] = 2
    for face_index, face in enumerate(faces):
        vertex = face_vertex_start + face_index
        parents[vertex] = face
        numerators[vertex] = 1
        denominators[vertex] = 3
    refined_vertices = np.empty((parent_count, 3), dtype=np.float64)
    for working_vertex in range(parent_count):
        active = parents[working_vertex] >= 0
        denominator = int(denominators[working_vertex])
        for coordinate in range(3):
            exact = (
                sum(
                    (
                        Fraction.from_float(float(vertices[parent, coordinate]))
                        * int(numerator)
                        for parent, numerator in zip(
                            parents[working_vertex, active],
                            numerators[working_vertex, active],
                            strict=True,
                        )
                    ),
                    Fraction(0),
                )
                / denominator
            )
            refined_vertices[working_vertex, coordinate] = float(exact)
    refined_topology = validate_annular_topology(
        refined_vertices,
        refined_faces,
        start_boundary=refined_loop(topology.start_loop),
        end_boundary=refined_loop(topology.end_loop),
        start_cut_metadata=topology.start_cut_metadata,
        end_cut_metadata=topology.end_cut_metadata,
        annular_wall_geometry_origin=topology.annular_wall_geometry_origin,
        synthetic_preprocessing=topology.synthetic_preprocessing,
    )
    refined_embedding = validate_physical_embedding(
        refined_vertices,
        refined_faces,
        topology=refined_topology,
    )
    restriction = np.arange(len(vertices), dtype=np.int64)
    face_parent = np.repeat(np.arange(len(faces), dtype=np.int64), 6)
    return (
        refined_vertices,
        refined_faces,
        refined_topology,
        refined_embedding,
        parents,
        numerators,
        denominators,
        restriction,
        face_parent,
    )


def _rotated_boundary_corner_order(
    cut: AnnularCutComplex,
) -> tuple[list[int], tuple[int, int, int, int]]:
    cycle = list(map(int, cut.boundary_cycle))
    start_pair = tuple(map(int, cut.seam_pairs[0]))
    end_pair = tuple(map(int, cut.seam_pairs[-1]))
    special = set(start_pair + end_pair)
    for start_column in (0, 1):
        first = start_pair[start_column]
        offset = cycle.index(first)
        rotated = cycle[offset:] + cycle[:offset]
        special_positions = [
            index for index, vertex in enumerate(rotated) if vertex in special
        ]
        if len(special_positions) != 4 or special_positions[0] != 0:
            continue
        ordered = tuple(rotated[index] for index in special_positions)
        other_column = 1 - start_column
        expected = (
            start_pair[start_column],
            start_pair[other_column],
            end_pair[other_column],
            end_pair[start_column],
        )
        if ordered == expected:
            return rotated, tuple(special_positions)
    raise AtlasCertificateError(
        "cut boundary does not have the required start/seam/end cyclic order"
    )


def _rectangle_boundary_coordinates(
    cut: AnnularCutComplex,
) -> tuple[dict[int, tuple[Fraction, Fraction]], Fraction, bool]:
    cycle, corners = _rotated_boundary_corner_order(cut)
    positions = corners + (len(cycle),)
    coordinates: dict[int, tuple[Fraction, Fraction]] = {}
    increments: list[Fraction] = []
    for side in range(4):
        first = positions[side]
        last = positions[side + 1]
        length = last - first
        if length <= 0:
            raise AtlasCertificateError("rectangle side has no boundary edge")
        increments.append(Fraction(1, length))
        for offset in range(length + 1):
            cycle_index = (first + offset) % len(cycle)
            vertex = cycle[cycle_index]
            parameter = Fraction(offset, length)
            if side == 0:
                point = (parameter, Fraction(0))
            elif side == 1:
                point = (Fraction(1), parameter)
            elif side == 2:
                point = (Fraction(1) - parameter, Fraction(1))
            else:
                point = (Fraction(0), Fraction(1) - parameter)
            previous = coordinates.get(vertex)
            if previous is not None and previous != point:
                raise AtlasCertificateError(
                    "rectangle corner assignment is inconsistent"
                )
            coordinates[vertex] = point
    seam_translation = True
    for first, second in cut.seam_pairs:
        first_point = coordinates[int(first)]
        second_point = coordinates[int(second)]
        seam_translation &= first_point[1] == second_point[1]
        seam_translation &= abs(first_point[0] - second_point[0]) == 1
    return coordinates, min(increments), seam_translation


def _cut_adjacency(cut: AnnularCutComplex) -> list[set[int]]:
    adjacency = [set() for _ in range(cut.cut_vertex_count)]
    for face in cut.cut_faces:
        for first, second in (
            (int(face[0]), int(face[1])),
            (int(face[1]), int(face[2])),
            (int(face[2]), int(face[0])),
        ):
            adjacency[first].add(second)
            adjacency[second].add(first)
    return adjacency


def _all_interior_vertices_reach_boundary(
    adjacency: list[set[int]],
    boundary: set[int],
) -> bool:
    reached = set(boundary)
    frontier = list(boundary)
    while frontier:
        vertex = frontier.pop()
        for neighbor in adjacency[vertex]:
            if neighbor not in reached:
                reached.add(neighbor)
                frontier.append(neighbor)
    return len(reached) == len(adjacency)


def _exact_cut_signs(
    cut_faces: np.ndarray,
    coordinates: list[tuple[Fraction, Fraction]],
) -> np.ndarray:
    signs = np.empty(len(cut_faces), dtype=np.int8)
    for face_index, face in enumerate(cut_faces):
        first, second, third = (coordinates[int(vertex)] for vertex in face)
        signs[face_index] = _sign(_orient2(first, second, third))
    return signs


def _float_cut_signs(
    cut_faces: np.ndarray,
    coordinates: np.ndarray,
) -> np.ndarray:
    exact = [(_fraction(point[0]), _fraction(point[1])) for point in coordinates]
    return _exact_cut_signs(cut_faces, exact)


def _floater_float_solve(
    cut: AnnularCutComplex,
    adjacency: list[set[int]],
    boundary_coordinates: dict[int, tuple[Fraction, Fraction]],
) -> tuple[np.ndarray, float, float, float]:
    boundary = set(boundary_coordinates)
    interior = sorted(set(range(cut.cut_vertex_count)) - boundary)
    coordinates = np.empty((cut.cut_vertex_count, 2), dtype=np.float64)
    for vertex, point in boundary_coordinates.items():
        coordinates[vertex] = tuple(map(float, point))
    minimum_weight = 1.0
    maximum_row_error = 0.0
    if not interior:
        return coordinates, 0.0, minimum_weight, maximum_row_error
    row_by_vertex = {vertex: row for row, vertex in enumerate(interior)}
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    right_hand_side = np.zeros((len(interior), 2), dtype=np.float64)
    for row, vertex in enumerate(interior):
        neighbors = sorted(adjacency[vertex])
        if not neighbors:
            raise AtlasCertificateError("interior Floater vertex has no neighbors")
        weight = 1.0 / len(neighbors)
        minimum_weight = min(minimum_weight, weight)
        maximum_row_error = max(
            maximum_row_error,
            abs(math.fsum(weight for _ in neighbors) - 1.0),
        )
        rows.append(row)
        columns.append(row)
        values.append(1.0)
        for neighbor in neighbors:
            if neighbor in row_by_vertex:
                rows.append(row)
                columns.append(row_by_vertex[neighbor])
                values.append(-weight)
            else:
                right_hand_side[row] += weight * coordinates[neighbor]
    matrix = csr_matrix((values, (rows, columns)), shape=(len(interior), len(interior)))
    try:
        solution = np.column_stack(
            [spsolve(matrix, right_hand_side[:, axis]) for axis in range(2)]
        )
    except Exception as error:
        raise AtlasCertificateError("Floater sparse solve failed") from error
    if not np.isfinite(solution).all():
        raise AtlasCertificateError("Floater sparse solve is nonfinite")
    coordinates[interior] = solution
    residual = float(np.max(np.abs(matrix @ solution - right_hand_side)))
    return coordinates, residual, minimum_weight, maximum_row_error


def _floater_rational_jacobi(
    cut: AnnularCutComplex,
    adjacency: list[set[int]],
    boundary_coordinates: dict[int, tuple[Fraction, Fraction]],
    *,
    max_iterations: int | None,
) -> tuple[
    np.ndarray,
    int,
    tuple[float, ...],
    float,
    float,
    np.ndarray,
]:
    boundary = set(boundary_coordinates)
    interior = sorted(set(range(cut.cut_vertex_count)) - boundary)
    coordinates: list[tuple[Fraction, Fraction]] = [
        (Fraction(1, 2), Fraction(1, 2)) for _ in range(cut.cut_vertex_count)
    ]
    for vertex, point in boundary_coordinates.items():
        coordinates[vertex] = point
    minimum_weight = 1.0
    for vertex in interior:
        minimum_weight = min(minimum_weight, 1.0 / len(adjacency[vertex]))
    recorded_residuals: list[float] = []
    previous_record = math.inf
    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        updated = list(coordinates)
        maximum_residual = Fraction(0)
        for vertex in interior:
            neighbors = sorted(adjacency[vertex])
            denominator = len(neighbors)
            point = (
                sum((coordinates[item][0] for item in neighbors), Fraction(0))
                / denominator,
                sum((coordinates[item][1] for item in neighbors), Fraction(0))
                / denominator,
            )
            maximum_residual = max(
                maximum_residual,
                abs(point[0] - coordinates[vertex][0]),
                abs(point[1] - coordinates[vertex][1]),
            )
            updated[vertex] = point
        coordinates = updated
        residual_float = float(maximum_residual)
        if residual_float < previous_record:
            recorded_residuals.append(residual_float)
            previous_record = residual_float
        rational_signs = _exact_cut_signs(cut.cut_faces, coordinates)
        float_coordinates = np.asarray(
            [[float(point[0]), float(point[1])] for point in coordinates],
            dtype=np.float64,
        )
        float_signs = _float_cut_signs(cut.cut_faces, float_coordinates)
        if (
            iteration >= 2
            and len(recorded_residuals) >= 2
            and np.all(rational_signs > 0)
            and np.all(float_signs > 0)
        ):
            return (
                float_coordinates,
                iteration,
                tuple(recorded_residuals),
                minimum_weight,
                0.0,
                float_signs,
            )
    raise AtlasCertificateError(
        "rational Floater proof was interrupted by its explicit iteration limit"
    )


def _candidate_from_cut_coordinates(
    cut: AnnularCutComplex,
    faces: np.ndarray,
    coordinates: np.ndarray,
    *,
    source_binding_digest: str,
) -> PeriodicMapCandidate:
    vertex_count = int(np.max(cut.cut_to_original)) + 1
    canonical_u = np.full(vertex_count, np.nan, dtype=np.float64)
    longitudinal_v = np.full(vertex_count, np.nan, dtype=np.float64)
    for original in range(vertex_count):
        copies = np.flatnonzero(cut.cut_to_original == original)
        values = coordinates[copies]
        if len(copies) == 1:
            canonical_u[original] = values[0, 0] % 1.0
        else:
            if not np.all(values[:, 1] == values[0, 1]):
                raise AtlasCertificateError(
                    "paired seam copies disagree longitudinally"
                )
            if set(values[:, 0]) != {0.0, 1.0}:
                raise AtlasCertificateError(
                    "paired seam copies are not translated by one"
                )
            canonical_u[original] = 0.0
        longitudinal_v[original] = values[0, 1]
    corner_u = coordinates[cut.cut_faces, 0]
    lifts = np.rint(corner_u - canonical_u[faces]).astype(np.int64)
    if not np.array_equal(
        corner_u,
        canonical_u[faces] + lifts,
    ):
        raise AtlasCertificateError("cut coordinates do not define integer face lifts")
    return PeriodicMapCandidate(
        canonical_u=canonical_u,
        longitudinal_v=longitudinal_v,
        face_corner_lifts=lifts,
        chart_kind=AtlasChartKind.FLOATER_RESCUE,
        raw_seam_phase_error_rad=0.0,
        source_binding_digest=source_binding_digest,
    )


def construct_floater_rescue(
    vertices: object,
    faces: object,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    force_rational_fallback: bool = False,
    max_rational_iterations: int | None = None,
) -> FloaterRescueConstruction:
    """Construct the finite Floater carrier directly from a certified annulus."""

    try:
        _require_matching_certificate(
            embedding,
            np.asarray(vertices),
            np.asarray(faces),
            topology,
        )
    except Exception as error:
        raise AtlasCertificateError("Floater prerequisites are stale") from error
    if type(force_rational_fallback) is not bool:
        raise TypeError("force_rational_fallback must be bool")
    if max_rational_iterations is not None and (
        type(max_rational_iterations) is not int or max_rational_iterations <= 0
    ):
        raise ValueError("max_rational_iterations must be positive or absent")
    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    original_vertex_count = len(vertex_array)
    seam = _find_shortest_proper_seam(vertex_array, face_array, topology)
    if seam is None:
        raise AtlasCertificateError("no proper seam exists in the certified annulus")
    cut = _build_cut_complex(face_array, topology, seam)
    initial_dividing_edge_count = len(_dividing_edges(cut))
    if initial_dividing_edge_count:
        (
            working_vertices,
            working_faces,
            working_topology,
            working_embedding,
            refinement_parents,
            prolongation_numerators,
            prolongation_denominators,
            restriction,
            face_parent,
        ) = _barycentric_refine_annulus(vertex_array, face_array, topology)
        seam = _find_shortest_proper_seam(
            working_vertices,
            working_faces,
            working_topology,
        )
        if seam is None:
            raise AtlasCertificateError("refined annulus has no proper seam")
        cut = _build_cut_complex(working_faces, working_topology, seam)
        refinement_applied = True
    else:
        working_vertices = vertex_array
        working_faces = face_array
        working_topology = topology
        working_embedding = embedding
        (
            refinement_parents,
            prolongation_numerators,
            prolongation_denominators,
            restriction,
        ) = _identity_refinement_provenance(len(vertex_array))
        face_parent = np.arange(len(face_array), dtype=np.int64)
        refinement_applied = False
    remaining_dividing_edge_count = len(_dividing_edges(cut))
    if remaining_dividing_edge_count:
        raise AtlasCertificateError(
            "complete barycentric refinement left a dividing edge"
        )
    exact_working_coordinate_digest = _exact_refined_coordinate_digest(
        _exact_refined_vertex_coordinates(
            vertex_array,
            refinement_parents,
            prolongation_numerators,
            prolongation_denominators,
        )
    )
    boundary_coordinates, minimum_increment, seam_translation = (
        _rectangle_boundary_coordinates(cut)
    )
    adjacency = _cut_adjacency(cut)
    boundary = set(boundary_coordinates)
    reaches_boundary = _all_interior_vertices_reach_boundary(adjacency, boundary)
    if not reaches_boundary:
        raise AtlasCertificateError(
            "positive-weight interior graph does not reach Dirichlet boundary"
        )
    sparse_solver_succeeded = False
    float_coordinates: np.ndarray | None = None
    linear_residual: float | None = None
    minimum_weight = 1.0
    row_error = 0.0
    float_signs = np.zeros(len(cut.cut_faces), dtype=np.int8)
    if not force_rational_fallback:
        try:
            (
                float_coordinates,
                linear_residual,
                minimum_weight,
                row_error,
            ) = _floater_float_solve(cut, adjacency, boundary_coordinates)
            float_signs = _float_cut_signs(cut.cut_faces, float_coordinates)
            sparse_solver_succeeded = True
        except (AtlasCertificateError, FloatingPointError, ValueError):
            float_coordinates = None
            linear_residual = None
    rational_iterations = 0
    residuals: tuple[float, ...] = ()
    if sparse_solver_succeeded and np.all(float_signs > 0):
        assert float_coordinates is not None
        coordinates = float_coordinates
        signs = float_signs
        solver_path = FloaterSolverPath.DYADIC_SPARSE
    else:
        (
            coordinates,
            rational_iterations,
            residuals,
            rational_minimum_weight,
            rational_row_error,
            signs,
        ) = _floater_rational_jacobi(
            cut,
            adjacency,
            boundary_coordinates,
            max_iterations=max_rational_iterations,
        )
        minimum_weight = min(minimum_weight, rational_minimum_weight)
        row_error = max(row_error, rational_row_error)
        solver_path = FloaterSolverPath.RATIONAL_JACOBI
    construction_digest = _certificate_digest(
        {
            "coordinates": _canonical_array_digest(
                coordinates,
                tag="floater-cut-coordinates",
            ),
            "cut_faces": _canonical_array_digest(
                cut.cut_faces,
                tag="floater-cut-faces",
            ),
            "cut_to_original": _canonical_array_digest(
                cut.cut_to_original,
                tag="floater-cut-to-original",
            ),
            "face_parent": _canonical_array_digest(
                face_parent,
                tag="floater-working-face-parent",
            ),
            "faces": embedding.faces_digest,
            "exact_working_coordinates": exact_working_coordinate_digest,
            "parents": _canonical_array_digest(
                refinement_parents,
                tag="floater-refinement-parents",
            ),
            "prolongation_denominators": _canonical_array_digest(
                prolongation_denominators,
                tag="floater-prolongation-denominators",
            ),
            "prolongation_numerators": _canonical_array_digest(
                prolongation_numerators,
                tag="floater-prolongation-numerators",
            ),
            "restriction": _canonical_array_digest(
                restriction,
                tag="floater-native-restriction",
            ),
            "seam": _canonical_array_digest(seam, tag="proper-seam"),
            "seam_pairs": _canonical_array_digest(
                cut.seam_pairs,
                tag="floater-seam-pairs",
            ),
            "solver": solver_path.value,
            "sparse_solver_succeeded": sparse_solver_succeeded,
            "rational_iteration_limit": max_rational_iterations,
            "topology": embedding.topology_digest,
            "vertices": embedding.vertices_digest,
            "working_faces": working_embedding.faces_digest,
            "working_vertices": working_embedding.vertices_digest,
        }
    )
    candidate = _candidate_from_cut_coordinates(
        cut,
        working_faces,
        coordinates,
        source_binding_digest=construction_digest,
    )
    return FloaterRescueConstruction(
        native_vertices=vertex_array,
        native_faces=face_array,
        native_topology=topology,
        native_embedding=embedding,
        working_vertices=working_vertices,
        working_faces=working_faces,
        working_topology=working_topology,
        working_embedding=working_embedding,
        candidate=candidate,
        seam_path=cut.seam_path,
        seam_pairs=cut.seam_pairs,
        cut_faces=cut.cut_faces,
        cut_to_original=cut.cut_to_original,
        cut_boundary_cycle=cut.boundary_cycle,
        exact_cut_face_determinant_signs=signs,
        working_face_to_native_face=face_parent,
        refined_to_native_vertices=refinement_parents,
        prolongation_numerators=prolongation_numerators,
        prolongation_denominators=prolongation_denominators,
        original_vertex_working_indices=restriction,
        exact_working_coordinate_digest=exact_working_coordinate_digest,
        initial_dividing_edge_count=initial_dividing_edge_count,
        remaining_dividing_edge_count=remaining_dividing_edge_count,
        refinement_applied=refinement_applied,
        original_vertex_count=original_vertex_count,
        cut_euler_characteristic=cut.euler_characteristic,
        cut_boundary_cycle_count=cut.boundary_cycle_count,
        minimum_weight=minimum_weight,
        maximum_weight_row_sum_error=row_error,
        every_interior_vertex_reaches_boundary=reaches_boundary,
        minimum_boundary_increment=float(minimum_increment),
        seam_translation_exact=seam_translation,
        solver_path=solver_path,
        sparse_solver_succeeded=sparse_solver_succeeded,
        floating_linear_residual=linear_residual,
        rational_iteration_count=rational_iterations,
        rational_iteration_limit=max_rational_iterations,
        strictly_decreasing_fixed_point_residuals=residuals,
        construction_binding_digest=construction_digest,
        _factory_token=_CERTIFICATE_FACTORY_TOKEN,
    )


def require_matching_floater_rescue(
    rescue: FloaterRescueConstruction,
    vertices: object,
    faces: object,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
) -> FloaterRescueConstruction:
    """Verify a stored Floater witness without repeating its numerical solve.

    Replay reconstructs the seam, cut disk, optional barycentric refinement,
    exact boundary map, and every lifted face coordinate.  The solver history
    records how the witness was found; validity follows from the stored map and
    is independent of later sparse-library behavior.
    """

    if not _is_factory_issued_record(rescue, FloaterRescueConstruction):
        raise AtlasCertificateError("rescue must be a sealed factory-issued record")
    try:
        vertex_array = np.asarray(vertices, dtype=np.float64)
        face_array = np.asarray(faces, dtype=np.int64)
        _require_matching_certificate(
            embedding,
            vertex_array,
            face_array,
            topology,
        )
        _require_matching_certificate(
            rescue.native_embedding,
            rescue.native_vertices,
            rescue.native_faces,
            rescue.native_topology,
        )
    except Exception as error:
        raise AtlasCertificateError("Floater rescue source is stale") from error
    if not np.array_equal(rescue.native_vertices, vertex_array) or not np.array_equal(
        rescue.native_faces,
        face_array,
    ):
        raise AtlasCertificateError("Floater native arrays are rebound")
    if (
        rescue.native_embedding.vertices_digest != embedding.vertices_digest
        or rescue.native_embedding.faces_digest != embedding.faces_digest
        or rescue.native_embedding.topology_digest != embedding.topology_digest
    ):
        raise AtlasCertificateError("Floater native evidence is rebound")

    seam = _find_shortest_proper_seam(vertex_array, face_array, topology)
    if seam is None:
        raise AtlasCertificateError("replayed annulus has no proper seam")
    cut = _build_cut_complex(face_array, topology, seam)
    initial_dividing_edges = len(_dividing_edges(cut))
    if initial_dividing_edges:
        (
            working_vertices,
            working_faces,
            working_topology,
            working_embedding,
            parents,
            numerators,
            denominators,
            restriction,
            face_parent,
        ) = _barycentric_refine_annulus(vertex_array, face_array, topology)
        seam = _find_shortest_proper_seam(
            working_vertices,
            working_faces,
            working_topology,
        )
        if seam is None:
            raise AtlasCertificateError("replayed refined annulus has no proper seam")
        cut = _build_cut_complex(working_faces, working_topology, seam)
        refinement_applied = True
    else:
        working_vertices = vertex_array
        working_faces = face_array
        working_topology = topology
        working_embedding = embedding
        parents, numerators, denominators, restriction = (
            _identity_refinement_provenance(len(vertex_array))
        )
        face_parent = np.arange(len(face_array), dtype=np.int64)
        refinement_applied = False
    structural_arrays = (
        (rescue.working_vertices, working_vertices),
        (rescue.working_faces, working_faces),
        (rescue.seam_path, cut.seam_path),
        (rescue.seam_pairs, cut.seam_pairs),
        (rescue.cut_faces, cut.cut_faces),
        (rescue.cut_to_original, cut.cut_to_original),
        (rescue.cut_boundary_cycle, cut.boundary_cycle),
        (rescue.working_face_to_native_face, face_parent),
        (rescue.refined_to_native_vertices, parents),
        (rescue.prolongation_numerators, numerators),
        (rescue.prolongation_denominators, denominators),
        (rescue.original_vertex_working_indices, restriction),
    )
    if any(
        not np.array_equal(stored, expected) for stored, expected in structural_arrays
    ):
        raise AtlasCertificateError("Floater structural witness is stale")
    try:
        exact_working_coordinate_digest = _validate_exact_refinement_diagram(
            native_vertices=vertex_array,
            native_faces=face_array,
            working_vertices=working_vertices,
            working_faces=working_faces,
            working_face_to_native_face=face_parent,
            refined_to_native_vertices=parents,
            prolongation_numerators=numerators,
            prolongation_denominators=denominators,
            original_vertex_working_indices=restriction,
            exact_working_coordinate_digest=(rescue.exact_working_coordinate_digest),
        )
    except ValueError as error:
        raise AtlasCertificateError("Floater exact refinement is stale") from error
    try:
        _require_matching_certificate(
            rescue.working_embedding,
            rescue.working_vertices,
            rescue.working_faces,
            rescue.working_topology,
        )
    except Exception as error:
        raise AtlasCertificateError("Floater working embedding is stale") from error
    if (
        rescue.working_embedding.vertices_digest != working_embedding.vertices_digest
        or rescue.working_embedding.faces_digest != working_embedding.faces_digest
        or rescue.working_embedding.topology_digest != working_embedding.topology_digest
    ):
        raise AtlasCertificateError("Floater working evidence is rebound")

    boundary_coordinates, minimum_increment, seam_translation = (
        _rectangle_boundary_coordinates(cut)
    )
    adjacency = _cut_adjacency(cut)
    boundary = set(boundary_coordinates)
    reaches_boundary = _all_interior_vertices_reach_boundary(adjacency, boundary)
    interior = sorted(set(range(cut.cut_vertex_count)) - boundary)
    minimum_weight = min(
        (1.0 / len(adjacency[vertex]) for vertex in interior),
        default=1.0,
    )
    maximum_row_error = max(
        (
            abs(
                math.fsum(1.0 / len(adjacency[vertex]) for _ in adjacency[vertex]) - 1.0
            )
            for vertex in interior
        ),
        default=0.0,
    )
    scalar_checks = (
        (rescue.initial_dividing_edge_count, initial_dividing_edges),
        (rescue.remaining_dividing_edge_count, len(_dividing_edges(cut))),
        (rescue.refinement_applied, refinement_applied),
        (rescue.original_vertex_count, len(vertex_array)),
        (rescue.cut_euler_characteristic, cut.euler_characteristic),
        (rescue.cut_boundary_cycle_count, cut.boundary_cycle_count),
        (rescue.minimum_weight, minimum_weight),
        (rescue.maximum_weight_row_sum_error, maximum_row_error),
        (rescue.every_interior_vertex_reaches_boundary, reaches_boundary),
        (rescue.minimum_boundary_increment, float(minimum_increment)),
        (rescue.seam_translation_exact, seam_translation),
    )
    if any(stored != expected for stored, expected in scalar_checks):
        raise AtlasCertificateError("Floater structural evidence is stale")

    cut_coordinates = np.full((cut.cut_vertex_count, 2), np.nan, dtype=np.float64)
    assigned = np.zeros(cut.cut_vertex_count, dtype=bool)
    for face_index, face in enumerate(working_faces):
        for corner, original_vertex in enumerate(face):
            cut_vertex = int(cut.cut_faces[face_index, corner])
            if int(cut.cut_to_original[cut_vertex]) != int(original_vertex):
                raise AtlasCertificateError("Floater cut quotient is inconsistent")
            point = np.asarray(
                (
                    rescue.candidate.canonical_u[int(original_vertex)]
                    + rescue.candidate.face_corner_lifts[face_index, corner],
                    rescue.candidate.longitudinal_v[int(original_vertex)],
                ),
                dtype=np.float64,
            )
            if assigned[cut_vertex] and not np.array_equal(
                cut_coordinates[cut_vertex],
                point,
            ):
                raise AtlasCertificateError("Floater lifted coordinates disagree")
            cut_coordinates[cut_vertex] = point
            assigned[cut_vertex] = True
    if not np.all(assigned):
        raise AtlasCertificateError("Floater cut coordinate witness is incomplete")
    for vertex, expected in boundary_coordinates.items():
        if not np.array_equal(
            cut_coordinates[vertex],
            np.asarray(tuple(map(float, expected)), dtype=np.float64),
        ):
            raise AtlasCertificateError("Floater boundary map is stale")
    signs = _float_cut_signs(cut.cut_faces, cut_coordinates)
    if not np.array_equal(signs, rescue.exact_cut_face_determinant_signs) or np.any(
        signs <= 0
    ):
        raise AtlasCertificateError("Floater exact face signs are stale")
    construction_digest = _certificate_digest(
        {
            "coordinates": _canonical_array_digest(
                cut_coordinates,
                tag="floater-cut-coordinates",
            ),
            "cut_faces": _canonical_array_digest(
                cut.cut_faces,
                tag="floater-cut-faces",
            ),
            "cut_to_original": _canonical_array_digest(
                cut.cut_to_original,
                tag="floater-cut-to-original",
            ),
            "face_parent": _canonical_array_digest(
                face_parent,
                tag="floater-working-face-parent",
            ),
            "faces": embedding.faces_digest,
            "exact_working_coordinates": exact_working_coordinate_digest,
            "parents": _canonical_array_digest(
                parents,
                tag="floater-refinement-parents",
            ),
            "prolongation_denominators": _canonical_array_digest(
                denominators,
                tag="floater-prolongation-denominators",
            ),
            "prolongation_numerators": _canonical_array_digest(
                numerators,
                tag="floater-prolongation-numerators",
            ),
            "restriction": _canonical_array_digest(
                restriction,
                tag="floater-native-restriction",
            ),
            "seam": _canonical_array_digest(seam, tag="proper-seam"),
            "seam_pairs": _canonical_array_digest(
                cut.seam_pairs,
                tag="floater-seam-pairs",
            ),
            "solver": rescue.solver_path.value,
            "sparse_solver_succeeded": rescue.sparse_solver_succeeded,
            "rational_iteration_limit": rescue.rational_iteration_limit,
            "topology": embedding.topology_digest,
            "vertices": embedding.vertices_digest,
            "working_faces": working_embedding.faces_digest,
            "working_vertices": working_embedding.vertices_digest,
        }
    )
    if (
        construction_digest != rescue.construction_binding_digest
        or rescue.candidate.source_binding_digest != construction_digest
        or rescue.candidate.chart_kind is not AtlasChartKind.FLOATER_RESCUE
        or rescue.candidate.raw_seam_phase_error_rad != 0.0
    ):
        raise AtlasCertificateError("Floater construction binding is stale")
    return rescue


def certify_floater_rescue_map(
    rescue: FloaterRescueConstruction,
    *,
    reference_choice: ReferenceModulusChoice,
    reference_geometry: ReferenceBandGeometry,
    thresholds: AtlasThresholds = AtlasThresholds(),
) -> PeriodicAtlasMapCertificate:
    """Run the full periodic certificate on the actual stored rescue map."""

    if not _is_factory_issued_record(rescue, FloaterRescueConstruction):
        raise AtlasCertificateError("rescue must be a sealed factory-issued record")
    require_matching_floater_rescue(
        rescue,
        rescue.native_vertices,
        rescue.native_faces,
        topology=rescue.native_topology,
        embedding=rescue.native_embedding,
    )
    return _certify_periodic_atlas_map_impl(
        rescue.working_vertices,
        rescue.working_faces,
        topology=rescue.working_topology,
        embedding=rescue.working_embedding,
        reference_choice=reference_choice,
        reference_geometry=reference_geometry,
        candidate=rescue.candidate,
        thresholds=thresholds,
        chart_witness=rescue,
    )


def certify_uniformization_map(
    vertices: object,
    faces: object,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    solve: AnnularUniformizationSolve,
    reference_choice: ReferenceModulusChoice,
    reference_geometry: ReferenceBandGeometry,
    thresholds: AtlasThresholds = AtlasThresholds(),
) -> PeriodicAtlasMapCertificate:
    """Certify a harmonic chart while replaying its uniformization witness."""

    candidate = periodic_candidate_from_uniformization(
        vertices,
        faces,
        topology=topology,
        embedding=embedding,
        solve=solve,
    )
    return _certify_periodic_atlas_map_impl(
        vertices,
        faces,
        topology=topology,
        embedding=embedding,
        reference_choice=reference_choice,
        reference_geometry=reference_geometry,
        candidate=candidate,
        thresholds=thresholds,
        chart_witness=solve,
    )


def _edge_uses(faces: np.ndarray) -> dict[tuple[int, int], list[_EdgeUse]]:
    result: dict[tuple[int, int], list[_EdgeUse]] = {}
    for face_index, (a, b, c) in enumerate(faces):
        for tail, head in ((a, b), (b, c), (c, a)):
            first, second = int(tail), int(head)
            key = (min(first, second), max(first, second))
            result.setdefault(key, []).append(_EdgeUse(face_index, first, second))
    return result


def _corner(faces: np.ndarray, face: int, vertex: int) -> int:
    positions = np.flatnonzero(faces[face] == vertex)
    if len(positions) != 1:
        raise AtlasCertificateError("face corner lookup is not unique")
    return int(positions[0])


def _exact_face_coordinates(
    faces: np.ndarray,
    candidate: PeriodicMapCandidate,
) -> tuple[list[list[tuple[Fraction, Fraction]]], np.ndarray, list[Fraction]]:
    u = [_fraction(value) for value in candidate.canonical_u]
    v = [_fraction(value) for value in candidate.longitudinal_v]
    coordinates: list[list[tuple[Fraction, Fraction]]] = []
    signs = np.empty(len(faces), dtype=np.int8)
    determinants: list[Fraction] = []
    for face_index, face in enumerate(faces):
        points = [
            (
                u[int(vertex)] + int(candidate.face_corner_lifts[face_index, local]),
                v[int(vertex)],
            )
            for local, vertex in enumerate(face)
        ]
        (u0, v0), (u1, v1), (u2, v2) = points
        determinant = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
        coordinates.append(points)
        determinants.append(determinant)
        signs[face_index] = _sign(determinant)
    return coordinates, signs, determinants


def _edge_transition_consistency(
    faces: np.ndarray,
    lifts: np.ndarray,
    uses: dict[tuple[int, int], list[_EdgeUse]],
) -> bool:
    for edge, incidences in uses.items():
        if len(incidences) != 2:
            continue
        first, second = incidences
        transitions: list[int] = []
        for vertex in edge:
            first_corner = _corner(faces, first.face, vertex)
            second_corner = _corner(faces, second.face, vertex)
            transitions.append(
                int(lifts[first.face, first_corner])
                - int(lifts[second.face, second_corner])
            )
        if transitions[0] != transitions[1]:
            return False
    return True


def _boundary_increments(
    loop: tuple[int, ...],
    faces: np.ndarray,
    exact_coordinates: list[list[tuple[Fraction, Fraction]]],
    uses: dict[tuple[int, int], list[_EdgeUse]],
) -> list[Fraction]:
    increments: list[Fraction] = []
    for tail, head in zip(loop, loop[1:] + loop[:1]):
        key = (min(tail, head), max(tail, head))
        incidences = uses.get(key, ())
        if len(incidences) != 1:
            raise AtlasCertificateError("topology boundary edge incidence is stale")
        face_index = incidences[0].face
        tail_corner = _corner(faces, face_index, tail)
        head_corner = _corner(faces, face_index, head)
        increments.append(
            exact_coordinates[face_index][head_corner][0]
            - exact_coordinates[face_index][tail_corner][0]
        )
    return increments


def _incident_wedges(
    vertex: int,
    faces: np.ndarray,
    exact_coordinates: list[list[tuple[Fraction, Fraction]]],
) -> list[tuple[int, int, tuple[Fraction, Fraction], tuple[Fraction, Fraction]]]:
    wedges = []
    for face_index, face in enumerate(faces):
        positions = np.flatnonzero(face == vertex)
        if len(positions) == 0:
            continue
        local = int(positions[0])
        first_local = (local + 1) % 3
        second_local = (local + 2) % 3
        center_u, center_v = exact_coordinates[face_index][local]
        first_u, first_v = exact_coordinates[face_index][first_local]
        second_u, second_v = exact_coordinates[face_index][second_local]
        wedges.append(
            (
                int(face[first_local]),
                int(face[second_local]),
                (first_u - center_u, first_v - center_v),
                (second_u - center_u, second_v - center_v),
            )
        )
    return wedges


def _cross(
    first: tuple[Fraction, Fraction],
    second: tuple[Fraction, Fraction],
) -> Fraction:
    return first[0] * second[1] - first[1] * second[0]


def _winding_number_of_vectors(
    vectors: list[tuple[Fraction, Fraction]],
) -> int | None:
    if len(vectors) < 3 or any(vector == (0, 0) for vector in vectors):
        return None
    winding = 0
    for first, second in zip(vectors, vectors[1:] + vectors[:1]):
        if _cross(first, second) <= 0:
            return None
        if first[1] <= 0 < second[1] and _cross(first, second) > 0:
            winding += 1
        elif second[1] <= 0 < first[1] and _cross(first, second) < 0:
            winding -= 1
    return winding


def _link_failures(
    faces: np.ndarray,
    topology: AnnularTopology,
    exact_coordinates: list[list[tuple[Fraction, Fraction]]],
) -> tuple[int, int, bool]:
    boundary_vertices = set(topology.start_loop) | set(topology.end_loop)
    interior_failures = 0
    boundary_failures = 0
    all_contractible_cocycles_zero = True
    for vertex in range(topology.vertex_count):
        wedges = _incident_wedges(vertex, faces, exact_coordinates)
        successor: dict[
            int, tuple[int, tuple[Fraction, Fraction], tuple[Fraction, Fraction]]
        ] = {}
        predecessor: dict[int, int] = {}
        malformed = False
        for first, second, first_vector, second_vector in wedges:
            if first in successor or second in predecessor:
                malformed = True
                break
            successor[first] = (second, first_vector, second_vector)
            predecessor[second] = first
        if malformed or not wedges:
            if vertex in boundary_vertices:
                boundary_failures += 1
            else:
                interior_failures += 1
                all_contractible_cocycles_zero = False
            continue
        if vertex not in boundary_vertices:
            if set(successor) != set(predecessor):
                interior_failures += 1
                all_contractible_cocycles_zero = False
                continue
            first_neighbor = min(successor)
            current = first_neighbor
            vectors: list[tuple[Fraction, Fraction]] = []
            visited: set[int] = set()
            while current not in visited:
                visited.add(current)
                following, first_vector, _ = successor[current]
                vectors.append(first_vector)
                current = following
            if current != first_neighbor or len(visited) != len(successor):
                interior_failures += 1
                all_contractible_cocycles_zero = False
                continue
            if _winding_number_of_vectors(vectors) != 1:
                interior_failures += 1
        else:
            starts = sorted(set(successor) - set(predecessor))
            ends = set(predecessor) - set(successor)
            if len(starts) != 1 or len(ends) != 1:
                boundary_failures += 1
                continue
            current = starts[0]
            visited: set[int] = set()
            while current in successor and current not in visited:
                visited.add(current)
                following, first_vector, second_vector = successor[current]
                if _cross(first_vector, second_vector) <= 0:
                    malformed = True
                    break
                current = following
            if malformed or current not in ends or len(visited) != len(successor):
                boundary_failures += 1
    return interior_failures, boundary_failures, all_contractible_cocycles_zero


def _orient2(
    a: tuple[Fraction, Fraction],
    b: tuple[Fraction, Fraction],
    c: tuple[Fraction, Fraction],
) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _relative_degree(
    exact_coordinates: list[list[tuple[Fraction, Fraction]]],
) -> int:
    def exact_floor(value: Fraction) -> int:
        return value.numerator // value.denominator

    def exact_ceil(value: Fraction) -> int:
        return -exact_floor(-value)

    # A finite PL skeleton cannot contain every rational point in the open
    # fundamental rectangle.  This exhaustive enumeration therefore reaches a
    # regular value without a caller-selected probe cap.
    denominator = 2
    while True:
        for u_numerator in range(1, denominator):
            for v_numerator in range(1, denominator):
                base_u = Fraction(u_numerator, denominator)
                probe_v = Fraction(v_numerator, denominator)
                count = 0
                ambiguous = False
                for triangle in exact_coordinates:
                    minimum_u = min(point[0] for point in triangle)
                    maximum_u = max(point[0] for point in triangle)
                    first_shift = exact_ceil(minimum_u - base_u)
                    last_shift = exact_floor(maximum_u - base_u)
                    for shift in range(first_shift, last_shift + 1):
                        point = (base_u + shift, probe_v)
                        orientations = (
                            _orient2(triangle[0], triangle[1], point),
                            _orient2(triangle[1], triangle[2], point),
                            _orient2(triangle[2], triangle[0], point),
                        )
                        if any(value == 0 for value in orientations):
                            ambiguous = True
                            break
                        if all(value > 0 for value in orientations):
                            count += 1
                    if ambiguous:
                        break
                if not ambiguous:
                    return count
        denominator += 1


def _normalize_candidate_face_gauge(
    candidate: PeriodicMapCandidate,
) -> PeriodicMapCandidate:
    """Remove one irrelevant integer lift from every face."""

    raw = candidate.face_corner_lifts.astype(object)
    normalized_object = raw - raw[:, [0]]
    limit = np.iinfo(np.int64)
    if any(value < limit.min or value > limit.max for value in normalized_object.flat):
        raise AtlasCertificateError("normalized face lift exceeds int64 range")
    normalized = np.asarray(normalized_object, dtype=np.int64)
    return PeriodicMapCandidate(
        canonical_u=candidate.canonical_u,
        longitudinal_v=candidate.longitudinal_v,
        face_corner_lifts=normalized,
        chart_kind=candidate.chart_kind,
        raw_seam_phase_error_rad=candidate.raw_seam_phase_error_rad,
        source_binding_digest=candidate.source_binding_digest,
    )


def _replay_reference_records(
    choice: ReferenceModulusChoice,
    geometry: ReferenceBandGeometry,
) -> None:
    try:
        _require_matching_reference_band_geometry(
            geometry,
            reference_choice=choice,
            stage=BandStage.GEOMETRY,
        )
        replayed_choice = select_reference_modulus(
            choice.ordered_provenance,
            objective=choice.objective,
            fold_id=choice.fold_id,
            split_manifest_digest=choice.split_manifest_digest,
        )
        replayed_geometry = build_reference_band_geometry(
            reference_choice=replayed_choice
        )
    except Exception as error:
        raise AtlasCertificateError(
            "reference-band prerequisites are malformed"
        ) from error
    if replayed_choice.binding_digest != choice.binding_digest:
        raise AtlasCertificateError("reference modulus choice is stale or rebound")
    if (
        replayed_geometry.geometry_binding_digest != geometry.geometry_binding_digest
        or replayed_geometry.reference_binding_digest
        != geometry.reference_binding_digest
    ):
        raise AtlasCertificateError("reference band geometry is stale or rebound")


def _quality_and_metric(
    vertices: np.ndarray,
    faces: np.ndarray,
    exact_coordinates: list[list[tuple[Fraction, Fraction]]],
    determinants: list[Fraction],
    reference_geometry: ReferenceBandGeometry,
) -> tuple[NumericalMapQualityEvidence, AtlasMetricEvidence, list[float]]:
    reference_modulus = reference_geometry.reference_modulus
    ratios = np.zeros(len(faces), dtype=np.float64)
    metrics = np.full((len(faces), 2, 2), np.nan, dtype=np.float64)
    spherical_metrics = np.full_like(metrics, np.nan)
    pullback_errors: list[float] = []
    analytic_spherical_errors: list[float] = []
    chordal_errors: list[float] = []
    area_errors: list[float] = []
    spd_failures = 0
    physical_areas: list[float] = []
    metric_areas: list[float] = []
    for face_index, face in enumerate(faces):
        physical_edges = np.column_stack(
            (
                vertices[int(face[1])] - vertices[int(face[0])],
                vertices[int(face[2])] - vertices[int(face[0])],
            )
        )
        physical_gram = physical_edges.T @ physical_edges
        points = exact_coordinates[face_index]
        cylinder = np.asarray(
            [
                [
                    _TWO_PI * float(point[0]),
                    _TWO_PI * reference_modulus * (float(point[1]) - 0.5),
                ]
                for point in points
            ],
            dtype=np.float64,
        )
        target_edges = np.column_stack(
            (cylinder[1] - cylinder[0], cylinder[2] - cylinder[0])
        )
        try:
            physical_cholesky = np.linalg.cholesky(physical_gram)
            inverse_physical_cholesky = np.linalg.inv(physical_cholesky)
            target_gram = target_edges.T @ target_edges
            whitened = (
                inverse_physical_cholesky @ target_gram @ inverse_physical_cholesky.T
            )
            eigenvalues = np.linalg.eigvalsh(whitened)
            if (
                not np.isfinite(eigenvalues).all()
                or eigenvalues[0] <= 0.0
                or eigenvalues[-1] <= 0.0
            ):
                raise np.linalg.LinAlgError("nonpositive generalized eigenvalue")
            ratios[face_index] = math.sqrt(eigenvalues[0] / eigenvalues[-1])
            inverse_target = np.linalg.inv(target_edges)
            metric = inverse_target.T @ physical_gram @ inverse_target
            metrics[face_index] = metric
            metric_eigenvalues = np.linalg.eigvalsh(metric)
            if (
                np.any(metric_eigenvalues <= 0.0)
                or not np.isfinite(metric_eigenvalues).all()
            ):
                spd_failures += 1
            reconstructed_gram = target_edges.T @ metric @ target_edges
            scale = max(float(np.linalg.norm(physical_gram)), np.finfo(float).tiny)
            pullback_errors.append(
                float(np.linalg.norm(reconstructed_gram - physical_gram)) / scale
            )
            physical_area = 0.5 * math.sqrt(float(np.linalg.det(physical_gram)))
            metric_area = (
                0.5
                * abs(float(np.linalg.det(target_edges)))
                * math.sqrt(float(np.linalg.det(metric)))
            )
            physical_areas.append(physical_area)
            metric_areas.append(metric_area)
            area_errors.append(
                abs(metric_area - physical_area)
                / max(physical_area, np.finfo(float).tiny)
            )
            sample_barycentrics = (
                np.asarray((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
                np.asarray((0.2, 0.3, 0.5)),
                np.asarray((0.6, 0.2, 0.2)),
            )
            for sample_index, barycentric in enumerate(sample_barycentrics):
                theta_sample, y_sample = barycentric @ cylinder
                s_sample = y_sample / reference_geometry.a + 0.5
                evaluation = evaluate_reference_band(
                    geometry=reference_geometry,
                    s=float(s_sample),
                    theta=float(theta_sample),
                )
                point = np.asarray(evaluation.unit_vectors).reshape(3)
                e_theta = np.asarray(evaluation.E_theta).reshape(3)
                e_y = np.asarray(evaluation.E_s).reshape(3) / reference_geometry.a
                analytic_derivative = np.column_stack((e_theta, e_y))
                sech = float(np.asarray(evaluation.sech_y))
                round_gram = analytic_derivative.T @ analytic_derivative
                expected_round_gram = (sech * sech) * np.eye(2)
                round_scale = max(sech * sech, np.finfo(float).tiny)
                derivative_error = (
                    float(np.linalg.norm(round_gram - expected_round_gram))
                    / round_scale
                )
                sphere_constraint_error = max(
                    abs(float(point @ point) - 1.0),
                    float(np.linalg.norm(point @ analytic_derivative))
                    / max(
                        sech,
                        np.finfo(float).tiny,
                    ),
                )
                sphere_basis = analytic_derivative / sech
                derivative_components = sphere_basis.T @ analytic_derivative
                inverse_derivative_components = np.linalg.inv(derivative_components)
                spherical_metric = (
                    inverse_derivative_components.T
                    @ metric
                    @ inverse_derivative_components
                )
                reconstructed_cylinder_metric = (
                    derivative_components.T @ spherical_metric @ derivative_components
                )
                analytic_pullback = (
                    target_edges.T @ reconstructed_cylinder_metric @ target_edges
                )
                pullback_error = (
                    float(np.linalg.norm(analytic_pullback - physical_gram)) / scale
                )
                analytic_spherical_errors.extend(
                    (derivative_error, sphere_constraint_error, pullback_error)
                )
                if sample_index == 0:
                    spherical_metrics[face_index] = spherical_metric
            y_centroid = float(np.mean(cylinder[:, 1]))
            sech = 1.0 / math.cosh(y_centroid)
            sphere_points = np.empty((3, 3), dtype=np.float64)
            for point_index, (theta, y_value) in enumerate(cylinder):
                point_sech = 1.0 / math.cosh(float(y_value))
                sphere_points[point_index] = (
                    point_sech * math.cos(float(theta)),
                    point_sech * math.sin(float(theta)),
                    math.tanh(float(y_value)),
                )
            chordal_edges = np.column_stack(
                (
                    sphere_points[1] - sphere_points[0],
                    sphere_points[2] - sphere_points[0],
                )
            )
            chordal_gram = chordal_edges.T @ chordal_edges
            local_round_gram = (sech * sech) * (target_edges.T @ target_edges)
            round_scale = max(
                float(np.linalg.norm(local_round_gram)),
                np.finfo(float).tiny,
            )
            chordal_errors.append(
                float(np.linalg.norm(chordal_gram - local_round_gram)) / round_scale
            )
        except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError):
            spd_failures += 1
            pullback_errors.append(math.inf)
            area_errors.append(math.inf)
            analytic_spherical_errors.append(math.inf)
            chordal_errors.append(math.inf)
            physical_areas.append(math.nan)
            metric_areas.append(math.nan)

    absolute_determinants = [abs(float(value)) for value in determinants]
    quality = NumericalMapQualityEvidence(
        minimum_singular_value_ratio=float(np.min(ratios)) if len(ratios) else 0.0,
        minimum_absolute_face_determinant=(
            float(np.min(absolute_determinants)) if absolute_determinants else 0.0
        ),
        minimum_boundary_increment=math.nan,
        raw_seam_phase_error_rad=math.nan,
        per_face_singular_value_ratio=ratios,
        _factory_token=_CERTIFICATE_FACTORY_TOKEN,
    )
    finite_total = all(math.isfinite(value) for value in physical_areas + metric_areas)
    if finite_total:
        physical_total = math.fsum(physical_areas)
        metric_total = math.fsum(metric_areas)
        total_error = abs(metric_total - physical_total) / max(
            physical_total,
            np.finfo(float).tiny,
        )
    else:
        total_error = math.inf
    metric_evidence = AtlasMetricEvidence(
        cylinder_metric_tensors=metrics,
        centroid_spherical_tangent_metric_tensors=spherical_metrics,
        spherical_metric_formula_id=("orthonormal-round-basis-cosh-squared-v1"),
        spd_failure_count=spd_failures,
        max_pullback_matrix_relative_error=max(pullback_errors, default=math.inf),
        max_analytic_spherical_pullback_error=max(
            analytic_spherical_errors,
            default=math.inf,
        ),
        max_relative_face_area_error=max(area_errors, default=math.inf),
        relative_total_area_error=total_error,
        max_chordal_round_metric_relative_error=max(
            chordal_errors,
            default=math.inf,
        ),
        _factory_token=_CERTIFICATE_FACTORY_TOKEN,
    )
    return quality, metric_evidence, ratios.tolist()


def evaluate_spherical_physical_metric(
    certificate: PeriodicAtlasMapCertificate,
    *,
    face_index: int,
    cylinder_y: float,
) -> np.ndarray:
    """Evaluate the physical metric in an orthonormal round-sphere basis.

    The certified face tensor ``G_f`` is constant in periodic-cylinder
    coordinates ``(theta, y)``.  Stereographic latitude has differential
    ``sech(y) I`` in the orthonormal round-sphere frame, hence the physical
    metric field is ``H_f(y) = cosh(y)^2 G_f``.
    """

    if not _is_factory_issued_record(
        certificate,
        PeriodicAtlasMapCertificate,
    ):
        raise AtlasCertificateError(
            "certificate must be a sealed factory-issued record"
        )
    if type(face_index) is not int or not 0 <= face_index < len(
        certificate.metric_evidence.cylinder_metric_tensors
    ):
        raise IndexError("face_index is outside the certified mesh")
    if isinstance(cylinder_y, bool) or not isinstance(cylinder_y, Real):
        raise TypeError("cylinder_y must be real")
    y_value = float(cylinder_y)
    if not math.isfinite(y_value):
        raise ValueError("cylinder_y must be finite")
    scale = math.cosh(y_value)
    return _bytes_backed(
        (scale * scale)
        * certificate.metric_evidence.cylinder_metric_tensors[face_index],
        np.dtype(np.float64),
    )


def _reconstruction_evidence(
    vertices: np.ndarray,
    faces: np.ndarray,
    exact_coordinates: list[list[tuple[Fraction, Fraction]]],
) -> AtlasReconstructionEvidence:
    if len(vertices) > 1:
        extents = np.ptp(vertices, axis=0)
        diameter = float(np.linalg.norm(extents))
    else:
        diameter = 0.0
    maximum_error = 0.0
    barycentric_samples = np.asarray(
        ((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), (0.2, 0.3, 0.5)),
        dtype=np.float64,
    )
    for face_index, face in enumerate(faces):
        target = np.asarray(
            [
                [float(first), float(second)]
                for first, second in exact_coordinates[face_index]
            ],
            dtype=np.float64,
        )
        matrix = np.column_stack((target[1] - target[0], target[2] - target[0]))
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                inverse = np.linalg.inv(matrix)
            if not np.isfinite(inverse).all():
                raise FloatingPointError("inverse is not finite")
        except (FloatingPointError, np.linalg.LinAlgError):
            maximum_error = math.inf
            break
        physical = vertices[face]
        for barycentric in barycentric_samples:
            target_point = barycentric @ target
            tail = inverse @ (target_point - target[0])
            recovered = np.asarray((1.0 - tail.sum(), tail[0], tail[1]))
            original_point = barycentric @ physical
            recovered_point = recovered @ physical
            maximum_error = max(
                maximum_error,
                float(np.linalg.norm(recovered_point - original_point)),
            )
    return AtlasReconstructionEvidence(
        source_simplex_indices=np.arange(len(faces), dtype=np.int64),
        max_vertex_reconstruction_error=0.0,
        max_barycentric_reconstruction_error=maximum_error,
        surface_diameter=diameter,
        skeleton_tie_policy="lowest-source-simplex-index-v1",
        native_arrays_bit_preserved=False,
        _factory_token=_CERTIFICATE_FACTORY_TOKEN,
    )


def _certificate_digest(payload: dict[str, object]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(
        b"sphere-mapping-pipeline/periodic-atlas-certificate/v1\0" + canonical
    ).hexdigest()


def certify_periodic_atlas_map(
    vertices: object,
    faces: object,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    reference_choice: ReferenceModulusChoice,
    reference_geometry: ReferenceBandGeometry,
    candidate: PeriodicMapCandidate,
    thresholds: AtlasThresholds = AtlasThresholds(),
) -> PeriodicAtlasMapCertificate:
    """Certify an explicitly submitted degree-one periodic PL map.

    Harmonic and Floater chart labels are reserved for their witness-carrying
    constructors.  This public entry point therefore has no provenance bypass.
    """

    if not isinstance(candidate, PeriodicMapCandidate):
        raise TypeError("candidate must be PeriodicMapCandidate")
    if candidate.chart_kind is not AtlasChartKind.SUBMITTED_PERIODIC_PL:
        raise AtlasCertificateError(
            "factory chart provenance requires its sealed construction witness"
        )
    return _certify_periodic_atlas_map_impl(
        vertices,
        faces,
        topology=topology,
        embedding=embedding,
        reference_choice=reference_choice,
        reference_geometry=reference_geometry,
        candidate=candidate,
        thresholds=thresholds,
        chart_witness=None,
    )


def _certify_periodic_atlas_map_impl(
    vertices: object,
    faces: object,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    reference_choice: ReferenceModulusChoice,
    reference_geometry: ReferenceBandGeometry,
    candidate: PeriodicMapCandidate,
    thresholds: AtlasThresholds,
    chart_witness: object | None,
) -> PeriodicAtlasMapCertificate:
    """Internal certifier after chart provenance has been replayed."""

    if not isinstance(thresholds, AtlasThresholds):
        raise TypeError("thresholds must be AtlasThresholds")
    if not isinstance(candidate, PeriodicMapCandidate):
        raise TypeError("candidate must be PeriodicMapCandidate")
    if candidate.chart_kind is AtlasChartKind.SUBMITTED_PERIODIC_PL:
        if chart_witness is not None:
            raise AtlasCertificateError("submitted PL chart has an invalid witness")
    elif candidate.chart_kind is AtlasChartKind.HARMONIC_CERTIFIED:
        if not _is_factory_issued_record(
            chart_witness,
            AnnularUniformizationSolve,
        ):
            raise AtlasCertificateError(
                "harmonic chart requires its sealed uniformization witness"
            )
        try:
            require_matching_uniformization(
                chart_witness,
                np.asarray(vertices),
                np.asarray(faces),
                topology,
                embedding,
            )
            witnessed_candidate = periodic_candidate_from_uniformization(
                vertices,
                faces,
                topology=topology,
                embedding=embedding,
                solve=chart_witness,
            )
        except Exception as error:
            raise AtlasCertificateError(
                "harmonic chart witness replay failed"
            ) from error
        if not _candidate_matches_witness(candidate, witnessed_candidate):
            raise AtlasCertificateError(
                "harmonic candidate does not match its construction witness"
            )
    elif candidate.chart_kind is AtlasChartKind.FLOATER_RESCUE:
        if not _is_factory_issued_record(
            chart_witness,
            FloaterRescueConstruction,
        ):
            raise AtlasCertificateError(
                "Floater chart requires its sealed rescue witness"
            )
        try:
            require_matching_floater_rescue(
                chart_witness,
                chart_witness.native_vertices,
                chart_witness.native_faces,
                topology=chart_witness.native_topology,
                embedding=chart_witness.native_embedding,
            )
        except Exception as error:
            raise AtlasCertificateError(
                "Floater chart witness replay failed"
            ) from error
        if not np.array_equal(
            np.asarray(vertices, dtype=np.float64),
            chart_witness.working_vertices,
        ) or not np.array_equal(
            np.asarray(faces, dtype=np.int64),
            chart_witness.working_faces,
        ):
            raise AtlasCertificateError(
                "Floater chart witness belongs to a different working mesh"
            )
        if not _candidate_matches_witness(candidate, chart_witness.candidate):
            raise AtlasCertificateError(
                "Floater candidate does not match its construction witness"
            )
    else:
        raise TypeError("candidate chart kind is unsupported")
    try:
        _require_factory_issued_record(topology, AnnularTopology)
        _require_matching_certificate(
            embedding, np.asarray(vertices), np.asarray(faces), topology
        )
    except Exception as error:
        raise AtlasCertificateError(
            "topology or physical embedding is stale"
        ) from error
    _replay_reference_records(reference_choice, reference_geometry)

    vertex_array = np.asarray(vertices, dtype=np.float64)
    raw_faces = np.asarray(faces)
    if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise AtlasCertificateError("vertices must have shape (V, 3)")
    if (
        raw_faces.ndim != 2
        or raw_faces.shape[1] != 3
        or not np.issubdtype(
            raw_faces.dtype,
            np.integer,
        )
    ):
        raise AtlasCertificateError("faces must have integer shape (F, 3)")
    face_array = np.asarray(raw_faces, dtype=np.int64)
    if candidate.canonical_u.shape != (len(vertex_array),):
        raise AtlasCertificateError("candidate vertex count does not match the mesh")
    if candidate.face_corner_lifts.shape != face_array.shape:
        raise AtlasCertificateError("candidate face lifts do not match the mesh")
    candidate = _normalize_candidate_face_gauge(candidate)

    uses = _edge_uses(face_array)
    exact_coordinates, determinant_signs, determinants = _exact_face_coordinates(
        face_array,
        candidate,
    )
    transition_consistent = _edge_transition_consistency(
        face_array,
        candidate.face_corner_lifts,
        uses,
    )
    start_increments = _boundary_increments(
        topology.start_loop,
        face_array,
        exact_coordinates,
        uses,
    )
    end_increments = _boundary_increments(
        topology.end_loop,
        face_array,
        exact_coordinates,
        uses,
    )
    start_winding = int(sum(start_increments, Fraction(0)))
    end_winding = int(sum(end_increments, Fraction(0)))
    boundary_cyclic = all(value > 0 for value in start_increments) and all(
        value < 0 for value in end_increments
    )
    boundary_vertices_start = set(topology.start_loop)
    boundary_vertices_end = set(topology.end_loop)
    boundary_strata = True
    for vertex, value in enumerate(candidate.longitudinal_v):
        if vertex in boundary_vertices_start:
            boundary_strata &= value == 0.0
        elif vertex in boundary_vertices_end:
            boundary_strata &= value == 1.0
        else:
            boundary_strata &= 0.0 < value < 1.0

    interior_link_failures, boundary_link_failures, cocycles_zero = _link_failures(
        face_array,
        topology,
        exact_coordinates,
    )
    cocycles_zero = cocycles_zero and transition_consistent
    relative_degree = _relative_degree(exact_coordinates)
    nonpositive_count = int(np.count_nonzero(determinant_signs <= 0))
    generator_period = start_winding

    failures: list[CertificateFailureReason] = []
    if not transition_consistent:
        failures.append(CertificateFailureReason.EDGE_TRANSITION)
    if not cocycles_zero:
        failures.append(CertificateFailureReason.CONTRACTIBLE_COCYCLE)
    if generator_period != 1:
        failures.append(CertificateFailureReason.GENERATOR_PERIOD)
    if not boundary_strata:
        failures.append(CertificateFailureReason.BOUNDARY_STRATUM)
    if nonpositive_count:
        failures.append(CertificateFailureReason.NONPOSITIVE_FACE)
    if not boundary_cyclic:
        failures.append(CertificateFailureReason.BOUNDARY_BACKTRACKING)
    if (start_winding, end_winding) != (1, -1):
        failures.append(CertificateFailureReason.BOUNDARY_WINDING)
    if interior_link_failures or boundary_link_failures:
        failures.append(CertificateFailureReason.LINK_MAP)
    if relative_degree != 1:
        failures.append(CertificateFailureReason.RELATIVE_DEGREE)

    exact_predicates = ExactPeriodicMapPredicates(
        edge_transition_consistent=transition_consistent,
        contractible_cocycle_zero=cocycles_zero,
        generator_period=generator_period,
        boundary_strata_valid=bool(boundary_strata),
        nonpositive_face_count=nonpositive_count,
        boundary_strictly_cyclic=boundary_cyclic,
        boundary_windings=(start_winding, end_winding),
        interior_link_failure_count=interior_link_failures,
        boundary_half_link_failure_count=boundary_link_failures,
        relative_degree=relative_degree,
        exact_face_determinant_signs=determinant_signs,
        predicate_version=_EXACT_PREDICATE_VERSION,
        _factory_token=_CERTIFICATE_FACTORY_TOKEN,
    )

    quality, metric_evidence, _ = _quality_and_metric(
        vertex_array,
        face_array,
        exact_coordinates,
        determinants,
        reference_geometry,
    )
    minimum_boundary_increment = min(
        [float(value) for value in start_increments]
        + [-float(value) for value in end_increments],
        default=0.0,
    )
    quality = NumericalMapQualityEvidence(
        minimum_singular_value_ratio=quality.minimum_singular_value_ratio,
        minimum_absolute_face_determinant=quality.minimum_absolute_face_determinant,
        minimum_boundary_increment=minimum_boundary_increment,
        raw_seam_phase_error_rad=candidate.raw_seam_phase_error_rad,
        per_face_singular_value_ratio=quality.per_face_singular_value_ratio,
        _factory_token=_CERTIFICATE_FACTORY_TOKEN,
    )
    map_state = MapState.CERTIFIED if not failures else MapState.REJECTED
    quality_state = (
        NumericalQualityState.PASS
        if map_state is MapState.CERTIFIED
        and quality.minimum_singular_value_ratio
        > thresholds.min_normalized_signed_face_jacobian
        and quality.minimum_boundary_increment > 0.0
        and candidate.raw_seam_phase_error_rad
        < thresholds.max_paired_seam_phase_error_rad
        else NumericalQualityState.FAIL
    )
    metric_state = (
        MetricState.PASS
        if metric_evidence.spd_failure_count == 0
        and metric_evidence.max_pullback_matrix_relative_error
        < thresholds.max_relative_metric_area_mismatch
        and metric_evidence.max_analytic_spherical_pullback_error
        < thresholds.max_relative_metric_area_mismatch
        and metric_evidence.max_relative_face_area_error
        < thresholds.max_relative_metric_area_mismatch
        and metric_evidence.relative_total_area_error
        < thresholds.max_relative_metric_area_mismatch
        else MetricState.FAIL
    )
    reconstruction = _reconstruction_evidence(
        vertex_array,
        face_array,
        exact_coordinates,
    )
    reconstruction_state = ReconstructionState.NOT_EVALUATED

    lifted_cylinder = np.asarray(
        [
            [
                (
                    _TWO_PI * float(first),
                    _TWO_PI
                    * reference_geometry.reference_modulus
                    * (float(second) - 0.5),
                )
                for first, second in triangle
            ]
            for triangle in exact_coordinates
        ],
        dtype=np.float64,
    )
    physical_embedding_digest = _certificate_digest(
        {
            "faces": embedding.faces_digest,
            "topology": embedding.topology_digest,
            "vertices": embedding.vertices_digest,
        }
    )
    payload = {
        "candidate_source": candidate.source_binding_digest,
        "chart_kind": candidate.chart_kind.value,
        "exact_lifts": _canonical_array_digest(
            candidate.face_corner_lifts,
            tag="face-corner-lifts",
        ),
        "faces": embedding.faces_digest,
        "geometry": reference_geometry.geometry_binding_digest,
        "map_state": map_state.value,
        "reference": reference_choice.binding_digest,
        "thresholds": {
            # The original certificate digest includes this reserved zero.
            "max_failed_field_round_trips": 0,
            "max_paired_seam_phase_error_rad": (
                thresholds.max_paired_seam_phase_error_rad.hex()
            ),
            "max_reconstruction_error_diameter_fraction": (
                thresholds.max_reconstruction_error_diameter_fraction.hex()
            ),
            "max_relative_metric_area_mismatch": (
                thresholds.max_relative_metric_area_mismatch.hex()
            ),
            "max_relative_modulus_change": (
                thresholds.max_relative_modulus_change.hex()
            ),
            "min_normalized_signed_face_jacobian": (
                thresholds.min_normalized_signed_face_jacobian.hex()
            ),
        },
        "topology": embedding.topology_digest,
        "u": _canonical_array_digest(candidate.canonical_u, tag="canonical-u"),
        "v": _canonical_array_digest(candidate.longitudinal_v, tag="longitudinal-v"),
        "vertices": embedding.vertices_digest,
    }
    return PeriodicAtlasMapCertificate(
        map_state=map_state,
        numerical_quality_state=quality_state,
        metric_state=metric_state,
        reconstruction_state=reconstruction_state,
        chart_kind=candidate.chart_kind,
        chart_witness=chart_witness,
        thresholds=thresholds,
        failure_reasons=tuple(failures),
        exact_predicates=exact_predicates,
        numerical_quality=quality,
        metric_evidence=metric_evidence,
        reconstruction_evidence=reconstruction,
        canonical_u=candidate.canonical_u,
        longitudinal_v=candidate.longitudinal_v,
        face_corner_lifts=candidate.face_corner_lifts,
        lifted_cylinder_coordinates=lifted_cylinder,
        source_vertices_digest=embedding.vertices_digest,
        source_faces_digest=embedding.faces_digest,
        topology_digest=embedding.topology_digest,
        physical_embedding_digest=physical_embedding_digest,
        reference_choice_digest=reference_choice.binding_digest,
        reference_geometry_digest=reference_geometry.geometry_binding_digest,
        candidate_source_digest=candidate.source_binding_digest,
        certificate_binding_digest=_certificate_digest(payload),
        schema_version=_CERTIFICATE_SCHEMA_VERSION,
        _factory_token=_CERTIFICATE_FACTORY_TOKEN,
    )


def _records_equal(first: object, second: object) -> bool:
    """Compare nested evidence records without NumPy truth ambiguity."""

    if type(first) is not type(second):
        return False
    for item in first.__dataclass_fields__.values():
        if not item.init or item.name.startswith("_factory_token"):
            continue
        name = item.name
        first_value = getattr(first, name)
        second_value = getattr(second, name)
        if isinstance(first_value, np.ndarray):
            if not np.array_equal(first_value, second_value, equal_nan=True):
                return False
        elif first_value != second_value:
            return False
    return True


def require_matching_periodic_certificate(
    certificate: PeriodicAtlasMapCertificate,
    vertices: object,
    faces: object,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    reference_choice: ReferenceModulusChoice,
    reference_geometry: ReferenceBandGeometry,
) -> PeriodicAtlasMapCertificate:
    """Replay a certificate against its native mesh and immediate prerequisites."""

    if not _is_factory_issued_record(certificate, PeriodicAtlasMapCertificate):
        raise AtlasCertificateError(
            "certificate must be a sealed factory-issued record"
        )
    try:
        _require_matching_certificate(
            embedding,
            np.asarray(vertices),
            np.asarray(faces),
            topology,
        )
        if (
            embedding.vertices_digest != certificate.source_vertices_digest
            or embedding.faces_digest != certificate.source_faces_digest
            or embedding.topology_digest != certificate.topology_digest
        ):
            raise AtlasCertificateError("certificate source mesh binding is stale")
        if certificate.chart_kind is AtlasChartKind.SUBMITTED_PERIODIC_PL:
            candidate = PeriodicMapCandidate(
                canonical_u=certificate.canonical_u,
                longitudinal_v=certificate.longitudinal_v,
                face_corner_lifts=certificate.face_corner_lifts,
                chart_kind=certificate.chart_kind,
                raw_seam_phase_error_rad=(
                    certificate.numerical_quality.raw_seam_phase_error_rad
                ),
                source_binding_digest=certificate.candidate_source_digest,
            )
            replayed = certify_periodic_atlas_map(
                vertices,
                faces,
                topology=topology,
                embedding=embedding,
                reference_choice=reference_choice,
                reference_geometry=reference_geometry,
                candidate=candidate,
                thresholds=certificate.thresholds,
            )
        elif certificate.chart_kind is AtlasChartKind.HARMONIC_CERTIFIED:
            solve = certificate.chart_witness
            if not _is_factory_issued_record(solve, AnnularUniformizationSolve):
                raise AtlasCertificateError(
                    "harmonic certificate has no sealed chart witness"
                )
            replayed = certify_uniformization_map(
                vertices,
                faces,
                topology=topology,
                embedding=embedding,
                solve=solve,
                reference_choice=reference_choice,
                reference_geometry=reference_geometry,
                thresholds=certificate.thresholds,
            )
        elif certificate.chart_kind is AtlasChartKind.FLOATER_RESCUE:
            rescue = certificate.chart_witness
            if not _is_factory_issued_record(rescue, FloaterRescueConstruction):
                raise AtlasCertificateError(
                    "Floater certificate has no sealed chart witness"
                )
            require_matching_floater_rescue(
                rescue,
                rescue.native_vertices,
                rescue.native_faces,
                topology=rescue.native_topology,
                embedding=rescue.native_embedding,
            )
            if not np.array_equal(
                np.asarray(vertices, dtype=np.float64),
                rescue.working_vertices,
            ) or not np.array_equal(
                np.asarray(faces, dtype=np.int64),
                rescue.working_faces,
            ):
                raise AtlasCertificateError(
                    "Floater certificate is rebound to a different working mesh"
                )
            replayed = certify_floater_rescue_map(
                rescue,
                reference_choice=reference_choice,
                reference_geometry=reference_geometry,
                thresholds=certificate.thresholds,
            )
        else:
            raise AtlasCertificateError("certificate chart kind is unsupported")
    except AtlasCertificateError:
        raise
    except Exception as error:
        raise AtlasCertificateError("certificate replay failed") from error
    scalar_fields = (
        "map_state",
        "numerical_quality_state",
        "metric_state",
        "reconstruction_state",
        "chart_kind",
        "thresholds",
        "failure_reasons",
        "source_vertices_digest",
        "source_faces_digest",
        "topology_digest",
        "physical_embedding_digest",
        "reference_choice_digest",
        "reference_geometry_digest",
        "candidate_source_digest",
        "certificate_binding_digest",
        "schema_version",
    )
    if any(
        getattr(certificate, name) != getattr(replayed, name) for name in scalar_fields
    ):
        raise AtlasCertificateError("certificate binding or decision is stale")
    array_fields = (
        "canonical_u",
        "longitudinal_v",
        "face_corner_lifts",
        "lifted_cylinder_coordinates",
    )
    if any(
        not np.array_equal(
            getattr(certificate, name),
            getattr(replayed, name),
            equal_nan=True,
        )
        for name in array_fields
    ):
        raise AtlasCertificateError("certificate map arrays are stale")
    nested_fields = (
        "exact_predicates",
        "numerical_quality",
        "metric_evidence",
        "reconstruction_evidence",
    )
    if any(
        not _records_equal(
            getattr(certificate, name),
            getattr(replayed, name),
        )
        for name in nested_fields
    ):
        raise AtlasCertificateError("certificate evidence was not re-derived")
    return certificate


__all__ = [
    "AtlasCertificateError",
    "AtlasChartKind",
    "AtlasMetricEvidence",
    "CertificateFailureReason",
    "ExactPeriodicMapPredicates",
    "FloaterRescueConstruction",
    "FloaterSolverPath",
    "MapState",
    "MetricState",
    "NumericalMapQualityEvidence",
    "NumericalQualityState",
    "PeriodicAtlasMapCertificate",
    "PeriodicMapCandidate",
    "ReconstructionState",
    "certify_periodic_atlas_map",
    "certify_uniformization_map",
    "certify_floater_rescue_map",
    "construct_floater_rescue",
    "evaluate_spherical_physical_metric",
    "periodic_candidate_from_uniformization",
    "require_matching_periodic_certificate",
    "require_matching_floater_rescue",
]
