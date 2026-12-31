"""Certified discrete harmonic-conjugate coordinates on annular meshes."""

from __future__ import annotations

from dataclasses import InitVar, dataclass
from enum import Enum
from fractions import Fraction
import hashlib
import heapq
import json
import math
from numbers import Integral, Real
import warnings
from typing import Callable, ClassVar, TypeVar

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, MatrixRankWarning, onenormest, splu

from ..geometry.annular_control import harmonic_boundary_coordinate
from ..geometry.fem import assemble_cotangent_fem, p1_face_gradients
from .embedding import (
    ExactVertexDisjointFaceMinimumState,
    PhysicalEmbeddingCertificate,
    PhysicalEmbeddingError,
    VertexDisjointFaceClearanceState,
    _EMBEDDING_FACTORY_TOKEN,
    _canonical_array_digest,
    _require_matching_certificate,
    _topology_digest,
    validate_physical_embedding,
)
from .topology import (
    AnnularTopology,
    DeclaredCutMetadata,
    GeometryOrigin,
    SyntheticPreprocessingMetadata,
    _FactoryIssuedRecord,
    _VALIDATED_TOPOLOGY_FACTORY_TOKEN,
    _is_factory_issued_record,
    _require_factory_issued_record,
    validate_annular_topology,
)


_T = TypeVar("_T")
_TWO_PI = 2.0 * math.pi
_FLOAT_EPS = np.finfo(np.float64).eps
_UNIFORMIZATION_FACTORY_TOKEN = object()
_MAX_KKT_FORWARD_ERROR_ESTIMATE = 1e-3
_UNIFORMIZATION_ALGORITHM_VERSION = "annular-harmonic-conjugate-v1"
_TOPOLOGY_SERIALIZATION_VERSION = "annular-topology-binding-v1"
_PROVENANCE_SERIALIZATION_VERSION = "annular-uniformization-provenance-v2"
_SOLVE_CONTENT_SERIALIZATION_VERSION = "annular-uniformization-content-v1"
_EMBEDDING_SERIALIZATION_VERSION = "physical-embedding-certificate-v1"
_SENSITIVITY_SERIALIZATION_VERSION = "uniformization-sensitivity-v2"
_SENSITIVITY_COMPONENT_SERIALIZATION_VERSION = "uniformization-sensitivity-component-v1"
_TOTAL_BINDING_SERIALIZATION_VERSION = "annular-uniformization-total-v2"
_ALTERNATE_PHASE_FAILURE_PREFIX = "alternate phase comparison failed: "
_REFINED_PHASE_FAILURE_PREFIX = "refined phase comparison failed: "


class UniformizationStage(str, Enum):
    """Numerical stage that originated a uniformization failure."""

    INPUT = "input"
    EMBEDDING = "embedding"
    TOPOLOGY = "topology"
    HARMONIC = "harmonic"
    SEAM = "seam"
    CUT = "cut"
    CONSTRAINTS = "constraints"
    KKT = "kkt"
    ORIENTATION = "orientation"
    WINDING = "winding"
    SENSITIVITY = "sensitivity"
    PROVENANCE = "provenance"
    SOLVE = "solve"


class UniformizationFailureState(str, Enum):
    """Resolution state of a failed uniformization computation."""

    FAILED = "failed"
    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


class UniformizationProvenanceReason(str, Enum):
    """Typed reason that a solve-to-input provenance check failed."""

    INPUT_MISMATCH = "input_mismatch"
    TOPOLOGY_MISMATCH = "topology_mismatch"
    EMBEDDING_MISMATCH = "embedding_mismatch"
    STALE_ALGORITHM_VERSION = "stale_algorithm_version"
    STALE_TOPOLOGY_SCHEMA = "stale_topology_schema"
    MALFORMED_DIGEST = "malformed_digest"
    SOLVE_CONTENT_MISMATCH = "solve_content_mismatch"
    SENSITIVITY_MISMATCH = "sensitivity_mismatch"
    TOTAL_BINDING_MISMATCH = "total_binding_mismatch"
    MALFORMED_RECORD = "malformed_record"


@dataclass(frozen=True, slots=True)
class UniformizationNumericalDiagnostics:
    """Estimated conditioning and error evidence for a numerical failure."""

    condition_estimate: float
    backward_error: float
    forward_error_estimate: float

    def __post_init__(self) -> None:
        values = (
            self.condition_estimate,
            self.backward_error,
            self.forward_error_estimate,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, Real) for value in values
        ):
            raise TypeError("numerical diagnostics must be real numbers")
        condition, backward, forward = map(float, values)
        if not np.isfinite((condition, backward, forward)).all():
            raise ValueError("numerical diagnostics must be finite")
        if condition < 1.0 or backward < 0.0 or forward < backward:
            raise ValueError(
                "numerical diagnostics require condition >= 1 and "
                "forward error >= backward error >= 0"
            )
        expected_forward = condition * max(backward, _FLOAT_EPS)
        if not math.isclose(
            forward,
            expected_forward,
            rel_tol=64.0 * _FLOAT_EPS,
            abs_tol=0.0,
        ):
            raise ValueError(
                "forward_error_estimate must combine condition_estimate "
                "with the backward-error floor"
            )
        object.__setattr__(self, "condition_estimate", condition)
        object.__setattr__(self, "backward_error", backward)
        object.__setattr__(self, "forward_error_estimate", forward)


@dataclass(frozen=True, slots=True)
class UniformizationFailureEvidence:
    """Structured record of one unavailable computational result."""

    stage: UniformizationStage
    state: UniformizationFailureState
    reason: str
    numerical_diagnostics: UniformizationNumericalDiagnostics | None = None
    provenance_reason: UniformizationProvenanceReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, UniformizationStage):
            raise TypeError("stage must be a UniformizationStage")
        if not isinstance(self.state, UniformizationFailureState):
            raise TypeError("state must be a UniformizationFailureState")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("reason must be a nonempty string")
        if self.numerical_diagnostics is not None and not isinstance(
            self.numerical_diagnostics,
            UniformizationNumericalDiagnostics,
        ):
            raise TypeError(
                "numerical_diagnostics must be structured diagnostics or None"
            )
        if (
            self.numerical_diagnostics is not None
            and self.state is not UniformizationFailureState.NUMERICALLY_UNRESOLVED
        ):
            raise ValueError(
                "numerical diagnostics require a numerically unresolved state"
            )
        if self.provenance_reason is not None and not isinstance(
            self.provenance_reason,
            UniformizationProvenanceReason,
        ):
            raise TypeError(
                "provenance_reason must be a UniformizationProvenanceReason or None"
            )
        if self.provenance_reason is not None and (
            self.stage is not UniformizationStage.PROVENANCE
        ):
            raise ValueError("provenance_reason requires the provenance stage")

    @property
    def condition_estimate(self) -> float | None:
        """Return the recorded numerical condition estimate, or None when none was supplied."""
        if self.numerical_diagnostics is None:
            return None
        return self.numerical_diagnostics.condition_estimate

    @property
    def backward_error(self) -> float | None:
        """Return the recorded backward error, or None for absent numerical diagnostics."""
        if self.numerical_diagnostics is None:
            return None
        return self.numerical_diagnostics.backward_error

    @property
    def forward_error_estimate(self) -> float | None:
        """Return the recorded forward-error estimate, or None when unavailable."""
        if self.numerical_diagnostics is None:
            return None
        return self.numerical_diagnostics.forward_error_estimate


class UniformizationError(RuntimeError):
    """Failure with independent computational origin and resolution state."""

    def __init__(
        self,
        stage: UniformizationStage,
        reason: str,
        *,
        state: UniformizationFailureState = UniformizationFailureState.FAILED,
        condition_estimate: Real | None = None,
        backward_error: Real | None = None,
        forward_error_estimate: Real | None = None,
        provenance_reason: UniformizationProvenanceReason | None = None,
    ) -> None:
        diagnostic_values = (
            condition_estimate,
            backward_error,
            forward_error_estimate,
        )
        if any(value is not None for value in diagnostic_values) and any(
            value is None for value in diagnostic_values
        ):
            raise ValueError(
                "condition, backward-error, and forward-error estimates "
                "must be supplied together"
            )
        diagnostics = (
            None
            if condition_estimate is None
            else UniformizationNumericalDiagnostics(
                condition_estimate=condition_estimate,
                backward_error=backward_error,
                forward_error_estimate=forward_error_estimate,
            )
        )
        evidence = UniformizationFailureEvidence(
            stage=stage,
            state=state,
            reason=str(reason),
            numerical_diagnostics=diagnostics,
            provenance_reason=provenance_reason,
        )
        self.evidence = evidence
        self.stage = evidence.stage
        self.state = evidence.state
        self.reason = evidence.reason
        self.numerical_diagnostics = evidence.numerical_diagnostics
        self.provenance_reason = evidence.provenance_reason
        self.condition_estimate = evidence.condition_estimate
        self.backward_error = evidence.backward_error
        self.forward_error_estimate = evidence.forward_error_estimate
        super().__init__(f"{self.stage.value}/{self.state.value}: {self.reason}")


class SensitivityEvidenceState(str, Enum):
    """Completeness of requested numerical sensitivity evidence."""

    OMITTED = "omitted"
    INCOMPLETE = "incomplete"
    COMPLETE = "complete"


class UniformizationSensitivityComponentKind(str, Enum):
    """Role of one retained successful sensitivity solve."""

    ALTERNATE_SEAM = "alternate_seam"
    REFINEMENT = "refinement"


def _validated_sha256_digest(value: str, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase ASCII SHA-256 hexadecimal digest")
    return value


def _canonical_json_digest(version: str, payload: dict[str, object]) -> str:
    if not isinstance(version, str) or not version.isascii() or not version:
        raise ValueError("serialization version must be nonempty ASCII text")
    encoded = json.dumps(
        {"version": version, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    digest = hashlib.sha256()
    digest.update(version.encode("ascii"))
    digest.update(b"\0")
    digest.update(encoded)
    return digest.hexdigest()


def _float_payload(value: Real, *, name: str) -> str:
    return _finite_real(value, name=name).hex()


def _float64_exactly_equal(first: float, second: float) -> bool:
    return first.hex() == second.hex()


def _array_digest_payload(
    values: np.ndarray,
    *,
    dtype: str,
    tag: str,
) -> str:
    if not tag.isascii():
        raise ValueError("array digest tag must be ASCII")
    return _canonical_array_digest(values, dtype, tag.encode("ascii"))


def _fraction_payload(value: Fraction | None) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, Fraction):
        raise TypeError("exact separation evidence must be a Fraction or None")
    return {
        "numerator": str(value.numerator),
        "denominator": str(value.denominator),
    }


def _optional_float_payload(value: Real | None, *, name: str) -> str | None:
    if value is None:
        return None
    return _float_payload(value, name=name)


def _failure_evidence_payload(
    evidence: UniformizationFailureEvidence | None,
) -> dict[str, object] | None:
    if evidence is None:
        return None
    if not isinstance(evidence, UniformizationFailureEvidence):
        raise TypeError("sensitivity failure evidence is malformed")
    diagnostics = evidence.numerical_diagnostics
    diagnostics_payload: dict[str, str] | None = None
    if diagnostics is not None:
        if not isinstance(diagnostics, UniformizationNumericalDiagnostics):
            raise TypeError("sensitivity numerical diagnostics are malformed")
        diagnostics_payload = {
            "condition_estimate": _float_payload(
                diagnostics.condition_estimate,
                name="condition_estimate",
            ),
            "backward_error": _float_payload(
                diagnostics.backward_error,
                name="backward_error",
            ),
            "forward_error_estimate": _float_payload(
                diagnostics.forward_error_estimate,
                name="forward_error_estimate",
            ),
        }
    return {
        "stage": evidence.stage.value,
        "state": evidence.state.value,
        "reason": evidence.reason,
        "numerical_diagnostics": diagnostics_payload,
        "provenance_reason": (
            None
            if evidence.provenance_reason is None
            else evidence.provenance_reason.value
        ),
    }


def _sensitivity_value(record: object, name: str) -> object:
    if isinstance(record, dict):
        return record[name]
    return getattr(record, name)


def _sensitivity_component_binding_digest(record: object) -> str:
    kind = _sensitivity_value(record, "kind")
    if not isinstance(kind, UniformizationSensitivityComponentKind):
        raise TypeError("sensitivity component kind is malformed")
    source_vertices = _sensitivity_value(record, "source_vertices")
    source_faces = _sensitivity_value(record, "source_faces")
    topology = _sensitivity_value(record, "topology")
    embedding = _sensitivity_value(record, "embedding")
    solve = _sensitivity_value(record, "solve")
    topology_serialization_version = _sensitivity_value(
        record,
        "topology_serialization_version",
    )
    if (
        not isinstance(topology_serialization_version, str)
        or not topology_serialization_version.isascii()
        or not topology_serialization_version
    ):
        raise ValueError(
            "component topology serialization version must be nonempty ASCII"
        )
    versioned_topology_digest = _validated_sha256_digest(
        _sensitivity_value(record, "versioned_topology_digest"),
        name="component.versioned_topology_digest",
    )
    component_content_digest = _validated_sha256_digest(
        _sensitivity_value(record, "component_solve_content_digest"),
        name="component_solve_content_digest",
    )
    algorithm_version = _sensitivity_value(
        record,
        "uniformization_algorithm_version",
    )
    if (
        not isinstance(algorithm_version, str)
        or not algorithm_version.isascii()
        or not algorithm_version
    ):
        raise ValueError(
            "component uniformization algorithm version must be nonempty ASCII"
        )
    payload: dict[str, object] = {
        "kind": kind.value,
        "originating_primary_solve_binding_digest": (
            _validated_sha256_digest(
                _sensitivity_value(
                    record,
                    "originating_primary_solve_binding_digest",
                ),
                name="originating_primary_solve_binding_digest",
            )
        ),
        "source_vertices_digest": _array_digest_payload(
            source_vertices,
            dtype="<f8",
            tag="uniformization-sensitivity-component-vertices-v1",
        ),
        "source_faces_digest": _array_digest_payload(
            source_faces,
            dtype="<i8",
            tag="uniformization-sensitivity-component-faces-v1",
        ),
        "topology_digest": _topology_digest(topology),
        "topology_serialization_version": topology_serialization_version,
        "versioned_topology_digest": versioned_topology_digest,
        "physical_embedding_digest": _physical_embedding_digest(embedding),
        "uniformization_algorithm_version": algorithm_version,
        "component_solve_content_digest": component_content_digest,
        "component_solve_primary_binding_digest": (
            _validated_sha256_digest(
                solve.provenance.primary_solve_binding_digest,
                name="component.solve.primary_solve_binding_digest",
            )
        ),
        "component_solve_total_binding_digest": _validated_sha256_digest(
            solve.provenance.total_binding_digest,
            name="component.solve.total_binding_digest",
        ),
    }
    return _canonical_json_digest(
        _SENSITIVITY_COMPONENT_SERIALIZATION_VERSION,
        payload,
    )


def _sensitivity_component_payload(
    component: object | None,
    *,
    name: str,
) -> dict[str, object]:
    if component is None:
        return {
            "record_type": "UniformizationSensitivityComponent",
            "state": "absent",
        }
    digest = _validated_sha256_digest(
        getattr(component, "component_binding_digest"),
        name=f"{name}.component_binding_digest",
    )
    return {
        "record_type": "UniformizationSensitivityComponent",
        "state": "present",
        "kind": getattr(component, "kind").value,
        "binding_digest": digest,
    }


def _sensitivity_binding_digest(record: object) -> str:
    primary_digest = _validated_sha256_digest(
        _sensitivity_value(record, "primary_solve_binding_digest"),
        name="primary_solve_binding_digest",
    )
    state = _sensitivity_value(record, "state")
    if not isinstance(state, SensitivityEvidenceState):
        raise TypeError("sensitivity state is malformed")
    alternate_path = _sensitivity_value(record, "alternate_seam_path")
    alternate_path_payload: dict[str, object]
    if alternate_path is None:
        alternate_path_payload = {
            "record_type": "ndarray[int64]",
            "state": "absent",
        }
    else:
        alternate_path_payload = {
            "record_type": "ndarray[int64]",
            "state": "present",
            "digest": _array_digest_payload(
                alternate_path,
                dtype="<i8",
                tag="uniformization-alternate-seam-path-v1",
            ),
        }
    disjointness = _sensitivity_value(
        record,
        "alternate_seam_is_internally_disjoint",
    )
    if disjointness is not None and not isinstance(disjointness, bool):
        raise TypeError("alternate seam disjointness evidence is malformed")
    modulus_interval = tuple(_sensitivity_value(record, "modulus_interval_estimate"))
    phase_interval = tuple(
        _sensitivity_value(
            record,
            "empirical_phase_sensitivity_interval_estimate",
        )
    )
    if len(modulus_interval) != 2 or len(phase_interval) != 2:
        raise ValueError("sensitivity intervals must contain two endpoints")
    numerical_label = _sensitivity_value(
        record,
        "values_are_numerical_estimates",
    )
    if not isinstance(numerical_label, bool):
        raise TypeError("sensitivity numerical-estimate label is malformed")
    payload: dict[str, object] = {
        "primary_solve_binding_digest": primary_digest,
        "state": state.value,
        "primary_modulus_estimate": _float_payload(
            _sensitivity_value(record, "primary_modulus_estimate"),
            name="primary_modulus_estimate",
        ),
        "alternate_seam_path": alternate_path_payload,
        "alternate_seam_is_internally_disjoint": disjointness,
        "alternate_modulus_estimate": _optional_float_payload(
            _sensitivity_value(record, "alternate_modulus_estimate"),
            name="alternate_modulus_estimate",
        ),
        "seam_phase_discrepancy_estimate": _optional_float_payload(
            _sensitivity_value(record, "seam_phase_discrepancy_estimate"),
            name="seam_phase_discrepancy_estimate",
        ),
        "alternate_seam_failure": _failure_evidence_payload(
            _sensitivity_value(record, "alternate_seam_failure")
        ),
        "alternate_component": _sensitivity_component_payload(
            _sensitivity_value(record, "alternate_component"),
            name="alternate_component",
        ),
        "refined_modulus_estimate": _optional_float_payload(
            _sensitivity_value(record, "refined_modulus_estimate"),
            name="refined_modulus_estimate",
        ),
        "refined_phase_discrepancy_estimate": _optional_float_payload(
            _sensitivity_value(record, "refined_phase_discrepancy_estimate"),
            name="refined_phase_discrepancy_estimate",
        ),
        "refinement_failure": _failure_evidence_payload(
            _sensitivity_value(record, "refinement_failure")
        ),
        "refined_component": _sensitivity_component_payload(
            _sensitivity_value(record, "refined_component"),
            name="refined_component",
        ),
        "modulus_interval_estimate": [
            _float_payload(value, name="modulus_interval_estimate")
            for value in modulus_interval
        ],
        "empirical_phase_sensitivity_interval_estimate": [
            _float_payload(
                value,
                name="empirical_phase_sensitivity_interval_estimate",
            )
            for value in phase_interval
        ],
        "values_are_numerical_estimates": numerical_label,
    }
    return _canonical_json_digest(_SENSITIVITY_SERIALIZATION_VERSION, payload)


def _physical_embedding_digest(
    embedding: PhysicalEmbeddingCertificate,
) -> str:
    if not _is_factory_issued_record(
        embedding,
        PhysicalEmbeddingCertificate,
    ):
        raise TypeError(
            "embedding must be a factory-issued PhysicalEmbeddingCertificate"
        )
    closest_pair = _array_digest_payload(
        embedding.closest_vertex_disjoint_face_pair,
        dtype="<i8",
        tag="uniformization-embedding-closest-pair-v1",
    )
    payload: dict[str, object] = {
        "vertex_count": _positive_int(
            embedding.vertex_count,
            name="embedding.vertex_count",
        ),
        "face_count": _positive_int(
            embedding.face_count,
            name="embedding.face_count",
        ),
        "vertices_digest": _validated_sha256_digest(
            embedding.vertices_digest,
            name="embedding.vertices_digest",
        ),
        "faces_digest": _validated_sha256_digest(
            embedding.faces_digest,
            name="embedding.faces_digest",
        ),
        "topology_digest": _validated_sha256_digest(
            embedding.topology_digest,
            name="embedding.topology_digest",
        ),
        "topology_content_digest": _topology_digest(embedding.topology),
        "triangle_candidate_pair_count": _nonnegative_int(
            embedding.triangle_candidate_pair_count,
            name="embedding.triangle_candidate_pair_count",
        ),
        "boundary_segment_candidate_pair_count": _nonnegative_int(
            embedding.boundary_segment_candidate_pair_count,
            name="embedding.boundary_segment_candidate_pair_count",
        ),
        "vertex_disjoint_face_clearance_candidate_pair_count": (
            _nonnegative_int(
                embedding.vertex_disjoint_face_clearance_candidate_pair_count,
                name=("embedding.vertex_disjoint_face_clearance_candidate_pair_count"),
            )
        ),
        "exact_vertex_disjoint_face_minimum_candidate_pair_count": (
            _nonnegative_int(
                embedding.exact_vertex_disjoint_face_minimum_candidate_pair_count,
                name=(
                    "embedding.exact_vertex_disjoint_face_minimum_candidate_pair_count"
                ),
            )
        ),
        "exact_predicate_fallback_count": _nonnegative_int(
            embedding.exact_predicate_fallback_count,
            name="embedding.exact_predicate_fallback_count",
        ),
        "requested_vertex_disjoint_face_clearance": _float_payload(
            embedding.requested_vertex_disjoint_face_clearance,
            name="embedding.requested_vertex_disjoint_face_clearance",
        ),
        "vertex_disjoint_face_clearance_state": (
            embedding.vertex_disjoint_face_clearance_state.value
        ),
        "certified_vertex_disjoint_face_separation_lower_bound": (
            _float_payload(
                embedding.certified_vertex_disjoint_face_separation_lower_bound,
                name=(
                    "embedding.certified_vertex_disjoint_face_separation_lower_bound"
                ),
            )
        ),
        "exact_vertex_disjoint_face_minimum_state": (
            embedding.exact_vertex_disjoint_face_minimum_state.value
        ),
        "minimum_vertex_disjoint_face_separation_squared_exact": (
            _fraction_payload(
                embedding.minimum_vertex_disjoint_face_separation_squared_exact
            )
        ),
        "closest_vertex_disjoint_face_pair_digest": closest_pair,
    }
    return _canonical_json_digest(_EMBEDDING_SERIALIZATION_VERSION, payload)


def _topology_metadata_payload(
    metadata: DeclaredCutMetadata,
) -> dict[str, object]:
    return {
        "biological_designation": metadata.biological_designation,
        "selection_provenance_method": metadata.selection_provenance_method,
        "location_definition": metadata.location_definition,
        "uncertainty_magnitude": _float_payload(
            metadata.uncertainty_magnitude,
            name="topology.metadata.uncertainty_magnitude",
        ),
        "uncertainty_units": metadata.uncertainty_units,
        "declared_homology_basis": metadata.declared_homology_basis,
        "geometry_origin": metadata.geometry_origin.value,
    }


def _versioned_topology_digest(
    topology: AnnularTopology,
    *,
    serialization_version: str,
) -> str:
    if not _is_factory_issued_record(topology, AnnularTopology):
        raise TypeError("topology must be an AnnularTopology")
    synthetic = topology.synthetic_preprocessing
    payload: dict[str, object] = {
        "vertex_count": _positive_int(
            topology.vertex_count,
            name="topology.vertex_count",
        ),
        "edge_count": _positive_int(
            topology.edge_count,
            name="topology.edge_count",
        ),
        "face_count": _positive_int(
            topology.face_count,
            name="topology.face_count",
        ),
        "euler_characteristic": int(topology.euler_characteristic),
        "boundary_edge_count": _positive_int(
            topology.boundary_edge_count,
            name="topology.boundary_edge_count",
        ),
        "boundary_loop_count": _positive_int(
            topology.boundary_loop_count,
            name="topology.boundary_loop_count",
        ),
        "start_loop": list(topology.start_loop),
        "end_loop": list(topology.end_loop),
        "start_cut_metadata": _topology_metadata_payload(topology.start_cut_metadata),
        "end_cut_metadata": _topology_metadata_payload(topology.end_cut_metadata),
        "annular_wall_geometry_origin": (topology.annular_wall_geometry_origin.value),
        "synthetic_preprocessing": (
            None
            if synthetic is None
            else {
                "face_provenance": synthetic.face_provenance,
                "declared_metric_effect": synthetic.declared_metric_effect,
                "operator_policy": synthetic.operator_policy,
                "sensitivity_analysis_reference": (
                    synthetic.sensitivity_analysis_reference
                ),
            }
        ),
    }
    return _canonical_json_digest(serialization_version, payload)


def _solve_content_digest(solve: object) -> str:
    cut = solve.cut_complex
    array_specs = (
        ("cut_faces", cut.cut_faces, "<i8"),
        ("cut_to_original", cut.cut_to_original, "<i8"),
        ("seam_path", cut.seam_path, "<i8"),
        ("seam_pairs", cut.seam_pairs, "<i8"),
        ("boundary_cycle", cut.boundary_cycle, "<i8"),
        ("harmonic_coordinate", solve.harmonic_coordinate, "<f8"),
        ("face_theta", solve.face_theta, "<f8"),
        ("cut_vertex_theta", solve.cut_vertex_theta, "<f8"),
        ("vertex_phase", solve.vertex_phase, "<c16"),
        ("signed_face_jacobians", solve.signed_face_jacobians, "<f8"),
        (
            "normalized_face_jacobians",
            solve.normalized_face_jacobians,
            "<f8",
        ),
    )
    arrays = {
        name: _array_digest_payload(
            values,
            dtype=dtype,
            tag=f"uniformization-{name}-v1",
        )
        for name, values, dtype in array_specs
    }
    float_names = (
        "modulus",
        "facewise_dirichlet_energy",
        "stiffness_dirichlet_energy",
        "conjugacy_residual",
        "seam_quotient_residual",
        "primal_constraint_residual",
        "kkt_residual",
        "kkt_condition_estimate",
        "kkt_backward_error",
        "kkt_forward_error_estimate",
        "seam_jump",
    )
    floats = {
        name: _float_payload(getattr(solve, name), name=name) for name in float_names
    }
    winding = tuple(solve.boundary_winding)
    if len(winding) != 2:
        raise ValueError("boundary_winding must contain two values")
    if not isinstance(solve.modulus_is_numerical_estimate, bool):
        raise TypeError("modulus_is_numerical_estimate must be boolean")
    payload: dict[str, object] = {
        "arrays": arrays,
        "floats": floats,
        "boundary_winding": [
            _float_payload(value, name="boundary_winding") for value in winding
        ],
        "constraint_rank": _positive_int(
            solve.constraint_rank,
            name="constraint_rank",
        ),
        "constraint_count": _positive_int(
            solve.constraint_count,
            name="constraint_count",
        ),
        "cut_edge_count": _positive_int(
            cut.cut_edge_count,
            name="cut_edge_count",
        ),
        "boundary_edge_count": _positive_int(
            cut.boundary_edge_count,
            name="boundary_edge_count",
        ),
        "boundary_cycle_count": _positive_int(
            cut.boundary_cycle_count,
            name="boundary_cycle_count",
        ),
        "euler_characteristic": _positive_int(
            cut.euler_characteristic,
            name="euler_characteristic",
        ),
        "modulus_is_numerical_estimate": solve.modulus_is_numerical_estimate,
    }
    return _canonical_json_digest(_SOLVE_CONTENT_SERIALIZATION_VERSION, payload)


def _primary_solve_binding_digest(
    *,
    native_vertices_digest: str,
    native_faces_digest: str,
    topology_digest: str,
    topology_serialization_version: str,
    versioned_topology_digest: str,
    physical_embedding_digest: str,
    uniformization_algorithm_version: str,
    solve_content_digest: str,
) -> str:
    payload = {
        "native_vertices_digest": native_vertices_digest,
        "native_faces_digest": native_faces_digest,
        "topology_digest": topology_digest,
        "topology_serialization_version": topology_serialization_version,
        "versioned_topology_digest": versioned_topology_digest,
        "physical_embedding_digest": physical_embedding_digest,
        "uniformization_algorithm_version": uniformization_algorithm_version,
        "solve_content_digest": solve_content_digest,
    }
    return _canonical_json_digest(_PROVENANCE_SERIALIZATION_VERSION, payload)


def _total_solve_binding_digest(
    primary_solve_binding_digest: str,
    topology_serialization_version: str,
    versioned_topology_digest: str,
    sensitivity_state: SensitivityEvidenceState,
    sensitivity_binding_digest: str | None,
) -> str:
    if (
        not isinstance(topology_serialization_version, str)
        or not topology_serialization_version.isascii()
        or not topology_serialization_version
    ):
        raise ValueError("topology_serialization_version must be nonempty ASCII text")
    if sensitivity_state is SensitivityEvidenceState.OMITTED:
        if sensitivity_binding_digest is not None:
            raise ValueError(
                "omitted sensitivity must not have a sensitivity binding digest"
            )
        sensitivity_payload: dict[str, object] = {
            "record_type": "UniformizationSensitivity",
            "state": SensitivityEvidenceState.OMITTED.value,
        }
    else:
        sensitivity_payload = {
            "record_type": "UniformizationSensitivity",
            "state": sensitivity_state.value,
            "binding_digest": _validated_sha256_digest(
                sensitivity_binding_digest,
                name="sensitivity_binding_digest",
            ),
        }
    return _canonical_json_digest(
        _TOTAL_BINDING_SERIALIZATION_VERSION,
        {
            "primary_solve_binding_digest": _validated_sha256_digest(
                primary_solve_binding_digest,
                name="primary_solve_binding_digest",
            ),
            "topology_serialization_version": (topology_serialization_version),
            "versioned_topology_digest": _validated_sha256_digest(
                versioned_topology_digest,
                name="versioned_topology_digest",
            ),
            "sensitivity": sensitivity_payload,
        },
    )


@dataclass(frozen=True, slots=True)
class UniformizationProvenance(_FactoryIssuedRecord):
    """Versioned content binding for one public uniformization solve."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _UNIFORMIZATION_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    native_vertices_digest: str
    native_faces_digest: str
    topology_digest: str
    topology_serialization_version: str
    versioned_topology_digest: str
    physical_embedding_digest: str
    uniformization_algorithm_version: str
    solve_content_digest: str
    primary_solve_binding_digest: str
    sensitivity_evidence_state: SensitivityEvidenceState
    sensitivity_binding_digest: str | None
    total_binding_digest: str
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _UNIFORMIZATION_FACTORY_TOKEN:
            raise TypeError(
                "UniformizationProvenance must be created by the uniformization factory"
            )
        for name in (
            "native_vertices_digest",
            "native_faces_digest",
            "topology_digest",
            "versioned_topology_digest",
            "physical_embedding_digest",
            "solve_content_digest",
            "primary_solve_binding_digest",
            "total_binding_digest",
        ):
            object.__setattr__(
                self,
                name,
                _validated_sha256_digest(getattr(self, name), name=name),
            )
        for name in (
            "topology_serialization_version",
            "uniformization_algorithm_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.isascii() or not value:
                raise ValueError(f"{name} must be nonempty ASCII text")
        if not isinstance(
            self.sensitivity_evidence_state,
            SensitivityEvidenceState,
        ):
            raise TypeError(
                "sensitivity_evidence_state must be a SensitivityEvidenceState"
            )
        sensitivity_digest = self.sensitivity_binding_digest
        if sensitivity_digest is not None:
            sensitivity_digest = _validated_sha256_digest(
                sensitivity_digest,
                name="sensitivity_binding_digest",
            )
            object.__setattr__(
                self,
                "sensitivity_binding_digest",
                sensitivity_digest,
            )
        expected_primary = _primary_solve_binding_digest(
            native_vertices_digest=self.native_vertices_digest,
            native_faces_digest=self.native_faces_digest,
            topology_digest=self.topology_digest,
            topology_serialization_version=(self.topology_serialization_version),
            versioned_topology_digest=self.versioned_topology_digest,
            physical_embedding_digest=self.physical_embedding_digest,
            uniformization_algorithm_version=(self.uniformization_algorithm_version),
            solve_content_digest=self.solve_content_digest,
        )
        if self.primary_solve_binding_digest != expected_primary:
            raise ValueError(
                "primary_solve_binding_digest does not match provenance content"
            )
        expected_total = _total_solve_binding_digest(
            self.primary_solve_binding_digest,
            self.topology_serialization_version,
            self.versioned_topology_digest,
            self.sensitivity_evidence_state,
            sensitivity_digest,
        )
        if self.total_binding_digest != expected_total:
            raise ValueError(
                "total_binding_digest does not match solve and sensitivity content"
            )
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> UniformizationProvenance:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> UniformizationProvenance:
        memo[id(self)] = self
        return self


def _bytes_backed_array(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=dtype)
    frozen = np.frombuffer(
        contiguous.tobytes(order="C"),
        dtype=contiguous.dtype,
    ).reshape(contiguous.shape)
    return frozen


def _readonly_float(values: np.ndarray) -> np.ndarray:
    return _bytes_backed_array(values, np.dtype(np.float64))


def _readonly_int(values: np.ndarray) -> np.ndarray:
    return _bytes_backed_array(values, np.dtype(np.int64))


def _readonly_complex(values: np.ndarray) -> np.ndarray:
    return _bytes_backed_array(values, np.dtype(np.complex128))


def _finite_real(value: Real, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    validated = float(value)
    if not np.isfinite(validated):
        raise ValueError(f"{name} must be finite")
    return validated


def _positive_real(value: Real, *, name: str) -> float:
    validated = _finite_real(value, name=name)
    if validated <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    return validated


def _nonnegative_real(value: Real, *, name: str) -> float:
    validated = _finite_real(value, name=name)
    if validated < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return validated


def _positive_int(value: Integral, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    validated = int(value)
    if validated <= 0:
        raise ValueError(f"{name} must be strictly positive")
    return validated


def _nonnegative_int(value: Integral, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    validated = int(value)
    if validated < 0:
        raise ValueError(f"{name} must be nonnegative")
    return validated


@dataclass(frozen=True, slots=True)
class AnnularCutComplex(_FactoryIssuedRecord):
    """Validated disk complex obtained by opening an annulus along a seam."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _UNIFORMIZATION_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    cut_faces: np.ndarray
    cut_to_original: np.ndarray
    seam_path: np.ndarray
    seam_pairs: np.ndarray
    boundary_cycle: np.ndarray
    cut_edge_count: int
    boundary_edge_count: int
    boundary_cycle_count: int
    euler_characteristic: int
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _UNIFORMIZATION_FACTORY_TOKEN:
            raise TypeError(
                "AnnularCutComplex must be created by the uniformization factory"
            )
        cut_faces = _readonly_int(self.cut_faces)
        cut_to_original = _readonly_int(self.cut_to_original)
        seam_path = _readonly_int(self.seam_path)
        seam_pairs = _readonly_int(self.seam_pairs)
        boundary_cycle = _readonly_int(self.boundary_cycle)
        if cut_faces.ndim != 2 or cut_faces.shape[1] != 3:
            raise ValueError("cut_faces must have shape (F, 3)")
        if cut_to_original.ndim != 1:
            raise ValueError("cut_to_original must be one-dimensional")
        if seam_path.ndim != 1 or len(seam_path) < 2:
            raise ValueError("seam_path must contain at least two vertices")
        if seam_pairs.shape != (len(seam_path), 2):
            raise ValueError("seam_pairs must contain one pair per seam vertex")
        if boundary_cycle.ndim != 1 or len(boundary_cycle) < 3:
            raise ValueError("boundary_cycle must contain at least three vertices")
        if len(cut_faces) == 0 or len(cut_to_original) == 0:
            raise ValueError("cut complex arrays must be nonempty")
        if np.any(cut_faces < 0) or np.any(cut_faces >= len(cut_to_original)):
            raise ValueError("cut_faces contains an invalid cut-vertex index")
        if np.any(cut_to_original < 0) or np.any(seam_path < 0):
            raise ValueError("cut complex indices must be nonnegative")
        if np.any(seam_pairs < 0) or np.any(seam_pairs >= len(cut_to_original)):
            raise ValueError("seam_pairs contains an invalid cut-vertex index")
        if np.any(boundary_cycle < 0) or np.any(boundary_cycle >= len(cut_to_original)):
            raise ValueError("boundary_cycle contains an invalid vertex index")
        if len(np.unique(seam_path)) != len(seam_path):
            raise ValueError("seam_path must be simple")
        if np.any(seam_pairs[:, 0] == seam_pairs[:, 1]) or len(
            np.unique(seam_pairs)
        ) != 2 * len(seam_path):
            raise ValueError("seam_pairs must contain two unique copies")
        if not np.array_equal(
            cut_to_original[seam_pairs],
            np.repeat(seam_path[:, None], 2, axis=1),
        ):
            raise ValueError(
                "seam_pairs must map to the corresponding seam_path vertices"
            )
        if len(np.unique(boundary_cycle)) != len(boundary_cycle):
            raise ValueError("boundary_cycle must be simple")
        if np.any(
            (cut_faces[:, 0] == cut_faces[:, 1])
            | (cut_faces[:, 1] == cut_faces[:, 2])
            | (cut_faces[:, 2] == cut_faces[:, 0])
        ):
            raise ValueError("cut_faces must not contain collapsed triangles")

        cut_edge_count = _positive_int(
            self.cut_edge_count,
            name="cut_edge_count",
        )
        boundary_edge_count = _positive_int(
            self.boundary_edge_count,
            name="boundary_edge_count",
        )
        if boundary_edge_count != len(boundary_cycle):
            raise ValueError("boundary_edge_count must equal the boundary-cycle length")
        if (
            isinstance(self.boundary_cycle_count, bool)
            or not isinstance(self.boundary_cycle_count, Integral)
            or int(self.boundary_cycle_count) != 1
        ):
            raise ValueError("boundary_cycle_count must equal one")
        if (
            isinstance(self.euler_characteristic, bool)
            or not isinstance(self.euler_characteristic, Integral)
            or int(self.euler_characteristic) != 1
        ):
            raise ValueError("euler_characteristic must equal one")
        if len(cut_to_original) - cut_edge_count + len(cut_faces) != 1:
            raise ValueError("cut-complex counts must satisfy V - E + F = 1")
        all_edges = np.sort(
            np.concatenate(
                (
                    cut_faces[:, [0, 1]],
                    cut_faces[:, [1, 2]],
                    cut_faces[:, [2, 0]],
                ),
                axis=0,
            ),
            axis=1,
        )
        unique_edges, edge_counts = np.unique(
            all_edges,
            axis=0,
            return_counts=True,
        )
        if len(unique_edges) != cut_edge_count:
            raise ValueError("cut_edge_count must equal the actual edge count")
        boundary_edges = unique_edges[edge_counts == 1]
        if len(boundary_edges) != boundary_edge_count:
            raise ValueError("boundary_edge_count must equal the actual boundary count")
        cycle_edges = np.sort(
            np.column_stack(
                (
                    boundary_cycle,
                    np.roll(boundary_cycle, -1),
                )
            ),
            axis=1,
        )
        if {tuple(map(int, edge)) for edge in boundary_edges} != {
            tuple(map(int, edge)) for edge in cycle_edges
        }:
            raise ValueError("boundary_cycle must traverse every actual boundary edge")
        object.__setattr__(self, "cut_faces", cut_faces)
        object.__setattr__(self, "cut_to_original", cut_to_original)
        object.__setattr__(self, "seam_path", seam_path)
        object.__setattr__(self, "seam_pairs", seam_pairs)
        object.__setattr__(self, "boundary_cycle", boundary_cycle)
        object.__setattr__(self, "cut_edge_count", cut_edge_count)
        object.__setattr__(self, "boundary_edge_count", boundary_edge_count)
        object.__setattr__(self, "boundary_cycle_count", 1)
        object.__setattr__(self, "euler_characteristic", 1)
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> AnnularCutComplex:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> AnnularCutComplex:
        memo[id(self)] = self
        return self

    @property
    def cut_vertex_count(self) -> int:
        """Return the cut-complex vertex count, including duplicated seam vertices."""
        return int(len(self.cut_to_original))


@dataclass(frozen=True, slots=True)
class UniformizationSensitivityComponent(_FactoryIssuedRecord):
    """Factory-issued provenance for one successful secondary solve."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _UNIFORMIZATION_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    kind: UniformizationSensitivityComponentKind
    originating_primary_solve_binding_digest: str
    source_vertices: np.ndarray
    source_faces: np.ndarray
    topology: AnnularTopology
    embedding: PhysicalEmbeddingCertificate
    topology_serialization_version: str
    versioned_topology_digest: str
    uniformization_algorithm_version: str
    solve: AnnularUniformizationSolve
    component_solve_content_digest: str
    component_binding_digest: str
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _UNIFORMIZATION_FACTORY_TOKEN:
            raise TypeError(
                "UniformizationSensitivityComponent must be created by the "
                "uniformization factory"
            )
        if not isinstance(
            self.kind,
            UniformizationSensitivityComponentKind,
        ):
            raise TypeError("kind must be a UniformizationSensitivityComponentKind")
        primary_binding = _validated_sha256_digest(
            self.originating_primary_solve_binding_digest,
            name="originating_primary_solve_binding_digest",
        )
        source_vertices = _readonly_float(self.source_vertices)
        source_faces = _readonly_int(self.source_faces)
        if source_vertices.ndim != 2 or source_vertices.shape[1] != 3:
            raise ValueError("component source_vertices must have shape (V, 3)")
        if source_faces.ndim != 2 or source_faces.shape[1] != 3:
            raise ValueError("component source_faces must have shape (F, 3)")
        if len(source_vertices) == 0 or len(source_faces) == 0:
            raise ValueError("component source arrays must be nonempty")
        if not np.isfinite(source_vertices).all():
            raise ValueError("component source_vertices must be finite")
        if np.any(source_faces < 0) or np.any(source_faces >= len(source_vertices)):
            raise ValueError("component source_faces contains an invalid index")
        _require_factory_issued_record(self.topology, AnnularTopology)
        _require_factory_issued_record(
            self.embedding,
            PhysicalEmbeddingCertificate,
        )
        _require_factory_issued_record(
            self.embedding.topology,
            AnnularTopology,
        )
        _require_factory_issued_record(
            self.solve,
            AnnularUniformizationSolve,
        )
        if self.solve.sensitivity is not None:
            raise ValueError("component solves must omit sensitivity evidence")
        for name in (
            "topology_serialization_version",
            "uniformization_algorithm_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.isascii() or not value:
                raise ValueError(f"{name} must be nonempty ASCII text")
        source_vertices_digest = _canonical_array_digest(
            source_vertices,
            "<f8",
            b"physical-embedding-vertices-v1",
        )
        source_faces_digest = _canonical_array_digest(
            source_faces,
            "<i8",
            b"physical-embedding-faces-v1",
        )
        topology_digest = _topology_digest(self.topology)
        versioned_topology_digest = _validated_sha256_digest(
            self.versioned_topology_digest,
            name="versioned_topology_digest",
        )
        if versioned_topology_digest != _versioned_topology_digest(
            self.topology,
            serialization_version=self.topology_serialization_version,
        ):
            raise ValueError(
                "component versioned topology digest does not match topology"
            )
        if (
            self.embedding.vertices_digest != source_vertices_digest
            or self.embedding.faces_digest != source_faces_digest
            or self.embedding.topology_digest != topology_digest
            or _topology_digest(self.embedding.topology) != topology_digest
        ):
            raise ValueError(
                "component embedding does not match its source arrays and topology"
            )
        provenance = self.solve.provenance
        content_digest = _validated_sha256_digest(
            self.component_solve_content_digest,
            name="component_solve_content_digest",
        )
        if content_digest != _solve_content_digest(self.solve) or (
            content_digest != provenance.solve_content_digest
        ):
            raise ValueError("component solve-content digest does not match the solve")
        if (
            provenance.native_vertices_digest != source_vertices_digest
            or provenance.native_faces_digest != source_faces_digest
            or provenance.topology_digest != topology_digest
            or provenance.topology_serialization_version
            != self.topology_serialization_version
            or provenance.versioned_topology_digest != versioned_topology_digest
            or provenance.physical_embedding_digest
            != _physical_embedding_digest(self.embedding)
            or provenance.uniformization_algorithm_version
            != self.uniformization_algorithm_version
        ):
            raise ValueError(
                "component solve provenance does not match its certified inputs"
            )
        component_binding = _validated_sha256_digest(
            self.component_binding_digest,
            name="component_binding_digest",
        )
        object.__setattr__(self, "source_vertices", source_vertices)
        object.__setattr__(self, "source_faces", source_faces)
        object.__setattr__(
            self,
            "originating_primary_solve_binding_digest",
            primary_binding,
        )
        object.__setattr__(
            self,
            "component_solve_content_digest",
            content_digest,
        )
        object.__setattr__(
            self,
            "versioned_topology_digest",
            versioned_topology_digest,
        )
        object.__setattr__(
            self,
            "component_binding_digest",
            component_binding,
        )
        if component_binding != _sensitivity_component_binding_digest(self):
            raise ValueError(
                "component_binding_digest does not match component content"
            )
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> UniformizationSensitivityComponent:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> UniformizationSensitivityComponent:
        memo[id(self)] = self
        return self


def _require_preserved_component_phase_failure(
    component: UniformizationSensitivityComponent | None,
    phase_discrepancy: float | None,
    failure: UniformizationFailureEvidence | None,
    *,
    label: str,
    prefix: str,
) -> None:
    if component is None:
        if failure is not None and failure.reason.startswith(prefix):
            raise ValueError(
                f"{label} phase comparison failure requires a successful component"
            )
        return
    if phase_discrepancy is not None:
        return
    if (
        type(failure) is not UniformizationFailureEvidence
        or failure.stage is not UniformizationStage.SENSITIVITY
        or failure.state is not UniformizationFailureState.FAILED
        or failure.numerical_diagnostics is not None
        or failure.provenance_reason is not None
        or not failure.reason.startswith(prefix)
        or len(failure.reason) == len(prefix)
    ):
        raise ValueError(
            f"successful {label} component requires precise {label} phase "
            "comparison failure evidence"
        )


@dataclass(frozen=True, slots=True)
class UniformizationSensitivity(_FactoryIssuedRecord):
    """Empirical seam and one-to-four discretization sensitivity estimates."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _UNIFORMIZATION_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    primary_solve_binding_digest: str
    state: SensitivityEvidenceState
    primary_modulus_estimate: float
    alternate_seam_path: np.ndarray | None
    alternate_seam_is_internally_disjoint: bool | None
    alternate_modulus_estimate: float | None
    seam_phase_discrepancy_estimate: float | None
    alternate_seam_failure: UniformizationFailureEvidence | None
    alternate_component: UniformizationSensitivityComponent | None
    refined_modulus_estimate: float | None
    refined_phase_discrepancy_estimate: float | None
    refinement_failure: UniformizationFailureEvidence | None
    refined_component: UniformizationSensitivityComponent | None
    modulus_interval_estimate: tuple[float, float]
    empirical_phase_sensitivity_interval_estimate: tuple[float, float]
    sensitivity_binding_digest: str
    _factory_token: InitVar[object]
    values_are_numerical_estimates: bool = True

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _UNIFORMIZATION_FACTORY_TOKEN:
            raise TypeError(
                "UniformizationSensitivity must be created by the "
                "uniformization factory"
            )
        if not isinstance(self.state, SensitivityEvidenceState):
            raise TypeError("state must be a SensitivityEvidenceState")
        if self.state is SensitivityEvidenceState.OMITTED:
            raise ValueError(
                "OMITTED sensitivity is represented by an absent sensitivity record"
            )
        primary_modulus = _positive_real(
            self.primary_modulus_estimate,
            name="primary_modulus_estimate",
        )
        alternate_path: np.ndarray | None = None
        if self.alternate_seam_path is not None:
            alternate_path = _readonly_int(self.alternate_seam_path)
            if (
                alternate_path.ndim != 1
                or len(alternate_path) < 2
                or len(np.unique(alternate_path)) != len(alternate_path)
                or np.any(alternate_path < 0)
            ):
                raise ValueError(
                    "alternate_seam_path must be a simple nonnegative path"
                )
            object.__setattr__(
                self,
                "alternate_seam_path",
                alternate_path,
            )
        if alternate_path is None and (
            self.alternate_seam_is_internally_disjoint is not None
        ):
            raise ValueError("alternate-seam disjointness requires an alternate path")
        if alternate_path is not None and not isinstance(
            self.alternate_seam_is_internally_disjoint,
            bool,
        ):
            raise TypeError("an alternate path requires boolean disjointness evidence")
        if self.alternate_seam_failure is not None and not isinstance(
            self.alternate_seam_failure,
            UniformizationFailureEvidence,
        ):
            raise TypeError(
                "alternate_seam_failure must be structured failure evidence"
            )
        if self.refinement_failure is not None and not isinstance(
            self.refinement_failure,
            UniformizationFailureEvidence,
        ):
            raise TypeError("refinement_failure must be structured failure evidence")
        alternate_component = self.alternate_component
        if alternate_component is not None:
            _require_factory_issued_record(
                alternate_component,
                UniformizationSensitivityComponent,
            )
        refined_component = self.refined_component
        if refined_component is not None:
            _require_factory_issued_record(
                refined_component,
                UniformizationSensitivityComponent,
            )
        alternate_modulus = (
            None
            if self.alternate_modulus_estimate is None
            else _positive_real(
                self.alternate_modulus_estimate,
                name="alternate_modulus_estimate",
            )
        )
        seam_phase = (
            None
            if self.seam_phase_discrepancy_estimate is None
            else _nonnegative_real(
                self.seam_phase_discrepancy_estimate,
                name="seam_phase_discrepancy_estimate",
            )
        )
        refined_modulus = (
            None
            if self.refined_modulus_estimate is None
            else _positive_real(
                self.refined_modulus_estimate,
                name="refined_modulus_estimate",
            )
        )
        refined_phase = (
            None
            if self.refined_phase_discrepancy_estimate is None
            else _nonnegative_real(
                self.refined_phase_discrepancy_estimate,
                name="refined_phase_discrepancy_estimate",
            )
        )
        if alternate_path is None and (
            alternate_modulus is not None or seam_phase is not None
        ):
            raise ValueError("alternate estimates require an alternate seam path")
        if seam_phase is not None and alternate_component is None:
            raise ValueError(
                "alternate phase discrepancy requires a successful component"
            )
        if refined_phase is not None and refined_component is None:
            raise ValueError(
                "refined phase discrepancy requires a successful component"
            )
        if (alternate_modulus is None) != (alternate_component is None):
            raise ValueError(
                "alternate evidence must retain a component exactly when its "
                "solve succeeds"
            )
        if (refined_modulus is None) != (refined_component is None):
            raise ValueError(
                "refinement evidence must retain a component exactly when its "
                "solve succeeds"
            )
        if alternate_component is not None:
            if (
                alternate_component.kind
                is not UniformizationSensitivityComponentKind.ALTERNATE_SEAM
            ):
                raise ValueError("alternate_component must have ALTERNATE_SEAM kind")
            if alternate_path is None or not np.array_equal(
                alternate_component.solve.seam_path,
                alternate_path,
            ):
                raise ValueError(
                    "alternate_component solve must use the alternate seam"
                )
            if not _float64_exactly_equal(
                alternate_component.solve.modulus,
                alternate_modulus,
            ):
                raise ValueError("alternate component modulus must match its estimate")
        if refined_component is not None:
            if (
                refined_component.kind
                is not UniformizationSensitivityComponentKind.REFINEMENT
            ):
                raise ValueError("refined_component must have REFINEMENT kind")
            if not _float64_exactly_equal(
                refined_component.solve.modulus,
                refined_modulus,
            ):
                raise ValueError("refined component modulus must match its estimate")
        _require_preserved_component_phase_failure(
            alternate_component,
            seam_phase,
            self.alternate_seam_failure,
            label="alternate",
            prefix=_ALTERNATE_PHASE_FAILURE_PREFIX,
        )
        _require_preserved_component_phase_failure(
            refined_component,
            refined_phase,
            self.refinement_failure,
            label="refined",
            prefix=_REFINED_PHASE_FAILURE_PREFIX,
        )
        alternate_complete = (
            alternate_modulus is not None
            and seam_phase is not None
            and alternate_component is not None
            and self.alternate_seam_failure is None
        )
        refinement_complete = (
            refined_modulus is not None
            and refined_phase is not None
            and refined_component is not None
            and self.refinement_failure is None
        )
        if self.alternate_seam_failure is None and not alternate_complete:
            raise ValueError(
                "incomplete alternate evidence requires structured failure evidence"
            )
        if self.alternate_seam_failure is not None and (
            alternate_modulus is not None and seam_phase is not None
        ):
            raise ValueError("complete alternate evidence cannot also report failure")
        if self.refinement_failure is None and not refinement_complete:
            raise ValueError(
                "incomplete refinement evidence requires structured failure evidence"
            )
        if self.refinement_failure is not None and (
            refined_modulus is not None and refined_phase is not None
        ):
            raise ValueError("complete refinement evidence cannot also report failure")
        expected_state = (
            SensitivityEvidenceState.COMPLETE
            if alternate_complete and refinement_complete
            else SensitivityEvidenceState.INCOMPLETE
        )
        if self.state is not expected_state:
            raise ValueError(
                f"sensitivity state must be {expected_state.value} for the "
                "available component evidence"
            )
        if not isinstance(self.values_are_numerical_estimates, bool) or not (
            self.values_are_numerical_estimates
        ):
            raise ValueError(
                "sensitivity values must be labeled as numerical estimates"
            )
        modulus_interval = tuple(map(float, self.modulus_interval_estimate))
        phase_interval = tuple(
            map(float, self.empirical_phase_sensitivity_interval_estimate)
        )
        if len(modulus_interval) != 2 or len(phase_interval) != 2:
            raise ValueError("sensitivity intervals must contain two endpoints")
        if (
            not np.isfinite(modulus_interval).all()
            or modulus_interval[0] <= 0.0
            or modulus_interval[0] > modulus_interval[1]
        ):
            raise ValueError(
                "modulus_interval_estimate must be finite, positive, and ordered"
            )
        if (
            not np.isfinite(phase_interval).all()
            or phase_interval[0] != 0.0
            or phase_interval[1] < phase_interval[0]
        ):
            raise ValueError(
                "empirical phase sensitivity interval must be finite and "
                "ordered from zero"
            )
        modulus_values = [primary_modulus]
        modulus_values.extend(
            value for value in (alternate_modulus, refined_modulus) if value is not None
        )
        expected_modulus_interval = (
            min(modulus_values),
            max(modulus_values),
        )
        if not np.allclose(
            modulus_interval,
            expected_modulus_interval,
            rtol=32.0 * _FLOAT_EPS,
            atol=0.0,
        ):
            raise ValueError(
                "modulus_interval_estimate must be the envelope of the "
                "primary and every available secondary estimate"
            )
        phase_values = [
            value for value in (seam_phase, refined_phase) if value is not None
        ]
        expected_phase_bound = max(phase_values, default=0.0)
        if not math.isclose(
            phase_interval[1],
            expected_phase_bound,
            rel_tol=32.0 * _FLOAT_EPS,
            abs_tol=32.0 * _FLOAT_EPS,
        ):
            raise ValueError(
                "empirical phase interval must bound exactly the available "
                "phase sensitivity estimates"
            )
        object.__setattr__(
            self,
            "primary_modulus_estimate",
            primary_modulus,
        )
        object.__setattr__(
            self,
            "alternate_modulus_estimate",
            alternate_modulus,
        )
        object.__setattr__(
            self,
            "seam_phase_discrepancy_estimate",
            seam_phase,
        )
        object.__setattr__(self, "refined_modulus_estimate", refined_modulus)
        object.__setattr__(
            self,
            "refined_phase_discrepancy_estimate",
            refined_phase,
        )
        object.__setattr__(
            self,
            "modulus_interval_estimate",
            modulus_interval,
        )
        object.__setattr__(
            self,
            "empirical_phase_sensitivity_interval_estimate",
            phase_interval,
        )
        primary_binding = _validated_sha256_digest(
            self.primary_solve_binding_digest,
            name="primary_solve_binding_digest",
        )
        sensitivity_binding = _validated_sha256_digest(
            self.sensitivity_binding_digest,
            name="sensitivity_binding_digest",
        )
        object.__setattr__(
            self,
            "primary_solve_binding_digest",
            primary_binding,
        )
        for name, component in (
            ("alternate_component", alternate_component),
            ("refined_component", refined_component),
        ):
            if component is not None and (
                component.originating_primary_solve_binding_digest != primary_binding
            ):
                raise ValueError(f"{name} does not originate from the primary solve")
        object.__setattr__(
            self,
            "sensitivity_binding_digest",
            sensitivity_binding,
        )
        if sensitivity_binding != _sensitivity_binding_digest(self):
            raise ValueError(
                "sensitivity_binding_digest does not match sensitivity content"
            )
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> UniformizationSensitivity:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> UniformizationSensitivity:
        memo[id(self)] = self
        return self

    @property
    def empirical_phase_sensitivity_bound_estimate(self) -> float:
        """Return the upper endpoint of the empirical phase-sensitivity interval.

        This is a finite comparison estimate, not a proved continuum error bound.
        """
        return self.empirical_phase_sensitivity_interval_estimate[1]


@dataclass(frozen=True, slots=True)
class AnnularUniformizationSolve(_FactoryIssuedRecord):
    """One certified numerical native-annulus solve."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _UNIFORMIZATION_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    topology: AnnularTopology
    cut_complex: AnnularCutComplex
    harmonic_coordinate: np.ndarray
    modulus: float
    facewise_dirichlet_energy: float
    stiffness_dirichlet_energy: float
    face_theta: np.ndarray
    cut_vertex_theta: np.ndarray
    vertex_phase: np.ndarray
    signed_face_jacobians: np.ndarray
    normalized_face_jacobians: np.ndarray
    boundary_winding: tuple[float, float]
    conjugacy_residual: float
    seam_quotient_residual: float
    constraint_rank: int
    constraint_count: int
    primal_constraint_residual: float
    kkt_residual: float
    kkt_condition_estimate: float
    kkt_backward_error: float
    kkt_forward_error_estimate: float
    seam_jump: float
    provenance: UniformizationProvenance
    _factory_token: InitVar[object]
    modulus_is_numerical_estimate: bool = True
    sensitivity: UniformizationSensitivity | None = None

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _UNIFORMIZATION_FACTORY_TOKEN:
            raise TypeError(
                "AnnularUniformizationSolve must be created by the "
                "uniformization factory"
            )
        _require_factory_issued_record(self.topology, AnnularTopology)
        _require_factory_issued_record(self.cut_complex, AnnularCutComplex)
        _require_factory_issued_record(
            self.provenance,
            UniformizationProvenance,
        )
        if len(self.cut_complex.cut_faces) != self.topology.face_count:
            raise ValueError("cut_complex must retain every topology face")
        if np.max(self.cut_complex.cut_to_original) >= self.topology.vertex_count:
            raise ValueError("cut_complex references an invalid original vertex")

        harmonic_coordinate = _readonly_float(self.harmonic_coordinate)
        face_theta = _readonly_float(self.face_theta)
        cut_vertex_theta = _readonly_float(self.cut_vertex_theta)
        vertex_phase = _readonly_complex(self.vertex_phase)
        signed_jacobians = _readonly_float(self.signed_face_jacobians)
        normalized_jacobians = _readonly_float(self.normalized_face_jacobians)
        expected_vertex_shape = (self.topology.vertex_count,)
        expected_face_shape = (self.topology.face_count,)
        if harmonic_coordinate.shape != expected_vertex_shape:
            raise ValueError("harmonic_coordinate has the wrong shape")
        if face_theta.shape != self.cut_complex.cut_faces.shape:
            raise ValueError("face_theta must match the cut-face corners")
        if cut_vertex_theta.shape != (self.cut_complex.cut_vertex_count,):
            raise ValueError("cut_vertex_theta has the wrong shape")
        if vertex_phase.shape != expected_vertex_shape:
            raise ValueError("vertex_phase has the wrong shape")
        if signed_jacobians.shape != expected_face_shape or (
            normalized_jacobians.shape != expected_face_shape
        ):
            raise ValueError("face Jacobian arrays have the wrong shape")
        for name, array in (
            ("harmonic_coordinate", harmonic_coordinate),
            ("face_theta", face_theta),
            ("cut_vertex_theta", cut_vertex_theta),
            ("vertex_phase", vertex_phase),
            ("signed_face_jacobians", signed_jacobians),
            ("normalized_face_jacobians", normalized_jacobians),
        ):
            if not np.isfinite(array).all():
                raise ValueError(f"{name} must contain only finite values")
        expected_face_theta = cut_vertex_theta[self.cut_complex.cut_faces]
        if not np.array_equal(face_theta, expected_face_theta):
            raise ValueError(
                "face_theta must equal cut_vertex_theta indexed by cut_faces"
            )
        seam_differences = (
            cut_vertex_theta[self.cut_complex.seam_pairs[:, 0]]
            - cut_vertex_theta[self.cut_complex.seam_pairs[:, 1]]
        )
        phase_by_cut = np.exp(1j * cut_vertex_theta)
        accumulated_phase = np.zeros(
            self.topology.vertex_count,
            dtype=np.complex128,
        )
        np.add.at(
            accumulated_phase,
            self.cut_complex.cut_to_original,
            phase_by_cut,
        )
        accumulated_magnitudes = np.abs(accumulated_phase)
        if np.any(accumulated_magnitudes <= 0.0):
            raise ValueError("vertex_phase quotient is undefined")
        expected_vertex_phase = accumulated_phase / accumulated_magnitudes
        phase_discrepancy = np.max(
            np.abs(np.angle(vertex_phase * np.conjugate(expected_vertex_phase)))
        )
        if phase_discrepancy > 1e-10:
            raise ValueError("vertex_phase must equal the quotient of cut_vertex_theta")
        range_tolerance = 1024.0 * _FLOAT_EPS
        if (
            np.min(harmonic_coordinate) < -range_tolerance
            or np.max(harmonic_coordinate) > 1.0 + range_tolerance
        ):
            raise ValueError("harmonic_coordinate must lie in [0, 1]")
        if not np.allclose(
            np.abs(vertex_phase),
            1.0,
            rtol=0.0,
            atol=2048.0 * _FLOAT_EPS,
        ):
            raise ValueError("vertex_phase must lie on the unit circle")
        if np.any(signed_jacobians <= 0.0):
            raise ValueError("signed_face_jacobians must be strictly positive")
        if np.any(normalized_jacobians <= 0.0) or np.any(
            normalized_jacobians > 1.0 + 4096.0 * _FLOAT_EPS
        ):
            raise ValueError("normalized_face_jacobians must lie in (0, 1]")

        modulus = _positive_real(self.modulus, name="modulus")
        facewise_energy = _positive_real(
            self.facewise_dirichlet_energy,
            name="facewise_dirichlet_energy",
        )
        stiffness_energy = _positive_real(
            self.stiffness_dirichlet_energy,
            name="stiffness_dirichlet_energy",
        )
        if not math.isclose(
            modulus * facewise_energy,
            1.0,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("modulus must be reciprocal facewise energy")
        if not math.isclose(
            facewise_energy,
            stiffness_energy,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("Dirichlet energy estimates must agree")
        winding = tuple(map(float, self.boundary_winding))
        if (
            len(winding) != 2
            or not np.isfinite(winding).all()
            or not np.allclose(
                winding,
                (1.0, -1.0),
                rtol=0.0,
                atol=2e-8,
            )
        ):
            raise ValueError("boundary_winding must be (+1, -1)")
        residual_names = (
            "conjugacy_residual",
            "seam_quotient_residual",
            "primal_constraint_residual",
            "kkt_residual",
            "kkt_backward_error",
            "kkt_forward_error_estimate",
        )
        residuals = {
            name: _nonnegative_real(getattr(self, name), name=name)
            for name in residual_names
        }
        condition_estimate = _positive_real(
            self.kkt_condition_estimate,
            name="kkt_condition_estimate",
        )
        if condition_estimate < 1.0 - 64.0 * _FLOAT_EPS:
            raise ValueError("kkt_condition_estimate must be at least one")
        if not math.isclose(
            residuals["kkt_residual"],
            residuals["kkt_backward_error"],
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError("kkt_residual must equal kkt_backward_error")
        if residuals["kkt_forward_error_estimate"] < residuals["kkt_backward_error"]:
            raise ValueError(
                "kkt_forward_error_estimate cannot be smaller than the backward error"
            )
        if residuals["kkt_forward_error_estimate"] >= _MAX_KKT_FORWARD_ERROR_ESTIMATE:
            raise ValueError(
                "kkt_forward_error_estimate exceeds the resolved-solve threshold"
            )
        constraint_rank = _positive_int(
            self.constraint_rank,
            name="constraint_rank",
        )
        constraint_count = _positive_int(
            self.constraint_count,
            name="constraint_count",
        )
        expected_constraint_count = len(self.cut_complex.seam_path) + 1
        if constraint_rank != constraint_count or (
            constraint_count != expected_constraint_count
        ):
            raise ValueError("constraint rank and count must equal n_seam + 1")
        seam_jump = _finite_real(self.seam_jump, name="seam_jump")
        if not math.isclose(
            abs(seam_jump),
            _TWO_PI,
            rel_tol=0.0,
            abs_tol=1e-10,
        ):
            raise ValueError("seam_jump must have magnitude 2*pi")
        if not np.allclose(
            seam_differences,
            seam_jump,
            rtol=0.0,
            atol=1e-10,
        ):
            raise ValueError("cut_vertex_theta must satisfy the declared seam_jump")
        expected_forward_error = condition_estimate * max(
            residuals["kkt_backward_error"],
            _FLOAT_EPS,
        )
        if not math.isclose(
            residuals["kkt_forward_error_estimate"],
            expected_forward_error,
            rel_tol=64.0 * _FLOAT_EPS,
            abs_tol=0.0,
        ):
            raise ValueError(
                "kkt_forward_error_estimate must combine the condition "
                "estimate with the backward-error floor"
            )
        if not isinstance(self.modulus_is_numerical_estimate, bool) or not (
            self.modulus_is_numerical_estimate
        ):
            raise ValueError("modulus must be labeled as a numerical estimate")
        if self.sensitivity is not None:
            _require_factory_issued_record(
                self.sensitivity,
                UniformizationSensitivity,
            )
        if self.sensitivity is not None:
            lower, upper = self.sensitivity.modulus_interval_estimate
            if not math.isclose(
                self.sensitivity.primary_modulus_estimate,
                modulus,
                rel_tol=64.0 * _FLOAT_EPS,
                abs_tol=0.0,
            ):
                raise ValueError(
                    "sensitivity primary modulus must equal the native estimate"
                )
            if not lower <= modulus <= upper:
                raise ValueError(
                    "sensitivity modulus interval must contain the native estimate"
                )
            alternate_path = self.sensitivity.alternate_seam_path
            if alternate_path is not None:
                if np.any(
                    alternate_path >= self.topology.vertex_count
                ) or np.array_equal(
                    alternate_path,
                    self.cut_complex.seam_path,
                ):
                    raise ValueError(
                        "sensitivity requires a distinct valid alternate seam"
                    )
        object.__setattr__(
            self,
            "harmonic_coordinate",
            harmonic_coordinate,
        )
        object.__setattr__(self, "face_theta", face_theta)
        object.__setattr__(
            self,
            "cut_vertex_theta",
            cut_vertex_theta,
        )
        object.__setattr__(
            self,
            "vertex_phase",
            vertex_phase,
        )
        object.__setattr__(
            self,
            "signed_face_jacobians",
            signed_jacobians,
        )
        object.__setattr__(
            self,
            "normalized_face_jacobians",
            normalized_jacobians,
        )
        object.__setattr__(self, "modulus", modulus)
        object.__setattr__(
            self,
            "facewise_dirichlet_energy",
            facewise_energy,
        )
        object.__setattr__(
            self,
            "stiffness_dirichlet_energy",
            stiffness_energy,
        )
        object.__setattr__(self, "boundary_winding", winding)
        for name, value in residuals.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "kkt_condition_estimate",
            condition_estimate,
        )
        object.__setattr__(self, "constraint_rank", constraint_rank)
        object.__setattr__(self, "constraint_count", constraint_count)
        object.__setattr__(self, "seam_jump", seam_jump)
        if self.provenance.topology_digest != _topology_digest(self.topology):
            raise ValueError("provenance topology_digest does not match solve topology")
        if self.provenance.versioned_topology_digest != (
            _versioned_topology_digest(
                self.topology,
                serialization_version=(self.provenance.topology_serialization_version),
            )
        ):
            raise ValueError("versioned topology binding does not match solve topology")
        if self.provenance.solve_content_digest != _solve_content_digest(self):
            raise ValueError(
                "provenance solve_content_digest does not match solve content"
            )
        if self.sensitivity is None and (
            self.provenance.sensitivity_evidence_state
            is not SensitivityEvidenceState.OMITTED
        ):
            raise ValueError("absent sensitivity requires omitted provenance state")
        if self.sensitivity is None and (
            self.provenance.sensitivity_binding_digest is not None
        ):
            raise ValueError("absent sensitivity must not have a sensitivity binding")
        if self.sensitivity is not None:
            if (
                self.sensitivity.primary_solve_binding_digest
                != self.provenance.primary_solve_binding_digest
            ):
                raise ValueError(
                    "sensitivity does not belong to the primary solve binding"
                )
            if (
                self.sensitivity.sensitivity_binding_digest
                != _sensitivity_binding_digest(self.sensitivity)
            ):
                raise ValueError("sensitivity content binding is invalid")
            if (
                self.provenance.sensitivity_evidence_state is not self.sensitivity.state
                or self.provenance.sensitivity_binding_digest
                != self.sensitivity.sensitivity_binding_digest
            ):
                raise ValueError(
                    "solve provenance does not bind the attached sensitivity"
                )
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> AnnularUniformizationSolve:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> AnnularUniformizationSolve:
        memo[id(self)] = self
        return self

    @property
    def modulus_estimate(self) -> float:
        """Return the numerical annular modulus under this solve's normalization."""
        return self.modulus

    @property
    def s(self) -> np.ndarray:
        """Return the stored dimensionless harmonic coordinate in native vertex order."""
        return self.harmonic_coordinate

    @property
    def seam_path(self) -> np.ndarray:
        """Return the ordered native vertex IDs defining the cut-complex seam."""
        return self.cut_complex.seam_path

    @property
    def seam_pairs(self) -> np.ndarray:
        """Return the stored pairs of cut-vertex IDs identifying opposite seam copies."""
        return self.cut_complex.seam_pairs

    @property
    def boundary_winding_start(self) -> float:
        """Return the computed phase winding on the labelled start boundary."""
        return self.boundary_winding[0]

    @property
    def boundary_winding_end(self) -> float:
        """Return the computed phase winding on the labelled end boundary."""
        return self.boundary_winding[1]

    @property
    def sensitivity_evidence_state(self) -> SensitivityEvidenceState:
        """Return the sensitivity state, using OMITTED when no record was attached."""
        if self.sensitivity is None:
            return SensitivityEvidenceState.OMITTED
        return self.sensitivity.state

    @property
    def has_complete_sensitivity_evidence(self) -> bool:
        """Return whether all declared sensitivity components reached the COMPLETE state.

        Completeness records the prescribed empirical checks; it supplies no
        population or continuum accuracy guarantee.
        """
        return self.sensitivity_evidence_state is SensitivityEvidenceState.COMPLETE


@dataclass(frozen=True, slots=True)
class _UniformizationSolveContent:
    topology: AnnularTopology
    cut_complex: AnnularCutComplex
    harmonic_coordinate: np.ndarray
    modulus: float
    facewise_dirichlet_energy: float
    stiffness_dirichlet_energy: float
    face_theta: np.ndarray
    cut_vertex_theta: np.ndarray
    vertex_phase: np.ndarray
    signed_face_jacobians: np.ndarray
    normalized_face_jacobians: np.ndarray
    boundary_winding: tuple[float, float]
    conjugacy_residual: float
    seam_quotient_residual: float
    constraint_rank: int
    constraint_count: int
    primal_constraint_residual: float
    kkt_residual: float
    kkt_condition_estimate: float
    kkt_backward_error: float
    kkt_forward_error_estimate: float
    seam_jump: float
    modulus_is_numerical_estimate: bool = True

    @property
    def seam_path(self) -> np.ndarray:
        return self.cut_complex.seam_path


_SOLVE_CONTENT_FIELD_NAMES = (
    "topology",
    "cut_complex",
    "harmonic_coordinate",
    "modulus",
    "facewise_dirichlet_energy",
    "stiffness_dirichlet_energy",
    "face_theta",
    "cut_vertex_theta",
    "vertex_phase",
    "signed_face_jacobians",
    "normalized_face_jacobians",
    "boundary_winding",
    "conjugacy_residual",
    "seam_quotient_residual",
    "constraint_rank",
    "constraint_count",
    "primal_constraint_residual",
    "kkt_residual",
    "kkt_condition_estimate",
    "kkt_backward_error",
    "kkt_forward_error_estimate",
    "seam_jump",
    "modulus_is_numerical_estimate",
)


def _solve_content_values(solve: object) -> dict[str, object]:
    return {name: getattr(solve, name) for name in _SOLVE_CONTENT_FIELD_NAMES}


def _make_uniformization_provenance(
    solve: object,
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    *,
    sensitivity_state: SensitivityEvidenceState = (SensitivityEvidenceState.OMITTED),
    sensitivity_binding_digest: str | None = None,
    topology_serialization_version: str = _TOPOLOGY_SERIALIZATION_VERSION,
    uniformization_algorithm_version: str = (_UNIFORMIZATION_ALGORITHM_VERSION),
) -> UniformizationProvenance:
    native_vertices_digest = _canonical_array_digest(
        vertices,
        "<f8",
        b"physical-embedding-vertices-v1",
    )
    native_faces_digest = _canonical_array_digest(
        faces,
        "<i8",
        b"physical-embedding-faces-v1",
    )
    topology_digest = _topology_digest(topology)
    versioned_topology_digest = _versioned_topology_digest(
        topology,
        serialization_version=topology_serialization_version,
    )
    if (
        native_vertices_digest != embedding.vertices_digest
        or native_faces_digest != embedding.faces_digest
        or topology_digest != embedding.topology_digest
    ):
        raise ValueError(
            "embedding source digests do not match revalidated native inputs"
        )
    embedding_digest = _physical_embedding_digest(embedding)
    content_digest = _solve_content_digest(solve)
    primary_digest = _primary_solve_binding_digest(
        native_vertices_digest=native_vertices_digest,
        native_faces_digest=native_faces_digest,
        topology_digest=topology_digest,
        topology_serialization_version=topology_serialization_version,
        versioned_topology_digest=versioned_topology_digest,
        physical_embedding_digest=embedding_digest,
        uniformization_algorithm_version=uniformization_algorithm_version,
        solve_content_digest=content_digest,
    )
    total_digest = _total_solve_binding_digest(
        primary_digest,
        topology_serialization_version,
        versioned_topology_digest,
        sensitivity_state,
        sensitivity_binding_digest,
    )
    return UniformizationProvenance(
        native_vertices_digest=native_vertices_digest,
        native_faces_digest=native_faces_digest,
        topology_digest=topology_digest,
        topology_serialization_version=topology_serialization_version,
        versioned_topology_digest=versioned_topology_digest,
        physical_embedding_digest=embedding_digest,
        uniformization_algorithm_version=uniformization_algorithm_version,
        solve_content_digest=content_digest,
        primary_solve_binding_digest=primary_digest,
        sensitivity_evidence_state=sensitivity_state,
        sensitivity_binding_digest=sensitivity_binding_digest,
        total_binding_digest=total_digest,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _provenance_with_sensitivity(
    provenance: UniformizationProvenance,
    sensitivity: UniformizationSensitivity,
) -> UniformizationProvenance:
    if not isinstance(provenance, UniformizationProvenance):
        raise TypeError("primary provenance record is malformed")
    if not isinstance(sensitivity, UniformizationSensitivity):
        raise TypeError("sensitivity record is malformed")
    if (
        provenance.sensitivity_evidence_state is not SensitivityEvidenceState.OMITTED
        or provenance.sensitivity_binding_digest is not None
    ):
        raise ValueError("primary solve already has sensitivity evidence")
    if (
        sensitivity.primary_solve_binding_digest
        != provenance.primary_solve_binding_digest
    ):
        raise ValueError(
            "sensitivity does not originate from this primary solve binding"
        )
    if sensitivity.sensitivity_binding_digest != _sensitivity_binding_digest(
        sensitivity
    ):
        raise ValueError("sensitivity content binding is invalid")
    total_digest = _total_solve_binding_digest(
        provenance.primary_solve_binding_digest,
        provenance.topology_serialization_version,
        provenance.versioned_topology_digest,
        sensitivity.state,
        sensitivity.sensitivity_binding_digest,
    )
    return UniformizationProvenance(
        native_vertices_digest=provenance.native_vertices_digest,
        native_faces_digest=provenance.native_faces_digest,
        topology_digest=provenance.topology_digest,
        topology_serialization_version=(provenance.topology_serialization_version),
        versioned_topology_digest=provenance.versioned_topology_digest,
        physical_embedding_digest=provenance.physical_embedding_digest,
        uniformization_algorithm_version=(provenance.uniformization_algorithm_version),
        solve_content_digest=provenance.solve_content_digest,
        primary_solve_binding_digest=(provenance.primary_solve_binding_digest),
        sensitivity_evidence_state=sensitivity.state,
        sensitivity_binding_digest=sensitivity.sensitivity_binding_digest,
        total_binding_digest=total_digest,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _finalize_primary_solve(
    solve: _UniformizationSolveContent,
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    *,
    topology_serialization_version: str = _TOPOLOGY_SERIALIZATION_VERSION,
    uniformization_algorithm_version: str = (_UNIFORMIZATION_ALGORITHM_VERSION),
) -> AnnularUniformizationSolve:
    provenance = _make_uniformization_provenance(
        solve,
        vertices,
        faces,
        topology,
        embedding,
        topology_serialization_version=topology_serialization_version,
        uniformization_algorithm_version=uniformization_algorithm_version,
    )
    return _make_uniformization_solve(
        **_solve_content_values(solve),
        provenance=provenance,
    )


def _make_cut_complex(**values: object) -> AnnularCutComplex:
    return AnnularCutComplex(
        **values,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _make_uniformization_sensitivity(
    **values: object,
) -> UniformizationSensitivity:
    if "values_are_numerical_estimates" not in values:
        values = dict(values)
        values["values_are_numerical_estimates"] = True
    if "sensitivity_binding_digest" not in values:
        values = dict(values)
        values["sensitivity_binding_digest"] = _sensitivity_binding_digest(values)
    return UniformizationSensitivity(
        **values,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _make_sensitivity_component(
    **values: object,
) -> UniformizationSensitivityComponent:
    if "component_binding_digest" not in values:
        values = dict(values)
        values["component_binding_digest"] = _sensitivity_component_binding_digest(
            values
        )
    return UniformizationSensitivityComponent(
        **values,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _finalize_sensitivity_component(
    solve: _UniformizationSolveContent,
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    *,
    kind: UniformizationSensitivityComponentKind,
    originating_primary_solve_binding_digest: str,
    topology_serialization_version: str = _TOPOLOGY_SERIALIZATION_VERSION,
    uniformization_algorithm_version: str = (_UNIFORMIZATION_ALGORITHM_VERSION),
) -> UniformizationSensitivityComponent:
    finalized = _finalize_primary_solve(
        solve,
        vertices,
        faces,
        topology,
        embedding,
        topology_serialization_version=topology_serialization_version,
        uniformization_algorithm_version=uniformization_algorithm_version,
    )
    return _make_sensitivity_component(
        kind=kind,
        originating_primary_solve_binding_digest=(
            originating_primary_solve_binding_digest
        ),
        source_vertices=vertices,
        source_faces=faces,
        topology=topology,
        embedding=embedding,
        topology_serialization_version=(
            finalized.provenance.topology_serialization_version
        ),
        versioned_topology_digest=(finalized.provenance.versioned_topology_digest),
        uniformization_algorithm_version=(
            finalized.provenance.uniformization_algorithm_version
        ),
        solve=finalized,
        component_solve_content_digest=(finalized.provenance.solve_content_digest),
    )


def _make_uniformization_solve(
    **values: object,
) -> AnnularUniformizationSolve:
    return AnnularUniformizationSolve(
        **values,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _with_sensitivity(
    solve: AnnularUniformizationSolve,
    sensitivity: UniformizationSensitivity,
) -> AnnularUniformizationSolve:
    provenance = _provenance_with_sensitivity(
        solve.provenance,
        sensitivity,
    )
    return _make_uniformization_solve(
        **_solve_content_values(solve),
        provenance=provenance,
        sensitivity=sensitivity,
    )


@dataclass(frozen=True, slots=True)
class _EdgeUse:
    face: int
    tail: int
    head: int


@dataclass(frozen=True, slots=True)
class _LinearSolve:
    theta: np.ndarray
    primal_constraint_residual: float
    kkt_residual: float
    kkt_condition_estimate: float
    kkt_backward_error: float
    kkt_forward_error_estimate: float


@dataclass(frozen=True, slots=True)
class _Candidate:
    jump: float
    theta: np.ndarray
    face_theta: np.ndarray
    vertex_phase: np.ndarray
    signed_jacobians: np.ndarray
    normalized_jacobians: np.ndarray
    winding: tuple[float, float]
    conjugacy_residual: float
    seam_quotient_residual: float
    primal_constraint_residual: float
    kkt_residual: float
    kkt_condition_estimate: float = 1.0
    kkt_backward_error: float = 0.0
    kkt_forward_error_estimate: float = 0.0


def _run_stage(
    stage: UniformizationStage,
    operation: Callable[[], _T],
) -> _T:
    if not isinstance(stage, UniformizationStage):
        raise TypeError("stage must be a UniformizationStage")
    try:
        return operation()
    except UniformizationError:
        raise
    except (
        FloatingPointError,
        np.linalg.LinAlgError,
        RuntimeError,
        ValueError,
    ) as error:
        raise UniformizationError(stage, str(error)) from error


def _edge_uses(faces: np.ndarray) -> dict[tuple[int, int], list[_EdgeUse]]:
    uses: dict[tuple[int, int], list[_EdgeUse]] = {}
    for face_index, face in enumerate(faces):
        for local_index in range(3):
            tail = int(face[local_index])
            head = int(face[(local_index + 1) % 3])
            key = (tail, head) if tail < head else (head, tail)
            uses.setdefault(key, []).append(
                _EdgeUse(face=face_index, tail=tail, head=head)
            )
    return uses


def _revalidate_topology(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(topology, AnnularTopology):
        raise UniformizationError(
            UniformizationStage.TOPOLOGY,
            "topology revalidation failed: topology must be a factory-issued "
            "AnnularTopology",
        )
    try:
        validated = validate_annular_topology(
            vertices,
            faces,
            start_boundary=np.asarray(topology.start_loop, dtype=np.int64),
            end_boundary=np.asarray(topology.end_loop, dtype=np.int64),
            start_cut_metadata=topology.start_cut_metadata,
            end_cut_metadata=topology.end_cut_metadata,
            annular_wall_geometry_origin=topology.annular_wall_geometry_origin,
            synthetic_preprocessing=topology.synthetic_preprocessing,
        )
    except (RuntimeError, TypeError, ValueError) as error:
        raise UniformizationError(
            UniformizationStage.TOPOLOGY, f"topology revalidation failed: {error}"
        ) from error
    if validated != topology:
        raise UniformizationError(
            UniformizationStage.TOPOLOGY,
            "topology revalidation failed: certificate counts or oriented "
            "boundary loops do not match the supplied mesh",
        )
    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
    )


def _face_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    oriented_twice_areas = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    twice_areas = np.linalg.norm(oriented_twice_areas, axis=1)
    if not np.isfinite(twice_areas).all() or np.any(twice_areas <= 0.0):
        raise UniformizationError(
            UniformizationStage.HARMONIC,
            "harmonic energy failed: mesh contains a degenerate face",
        )
    return 0.5 * twice_areas, oriented_twice_areas / twice_areas[:, None]


def _solve_harmonic_data(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
) -> tuple[
    np.ndarray,
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            warnings.simplefilter("error", RuntimeWarning)
            harmonic = harmonic_boundary_coordinate(
                vertices,
                faces,
                start_boundary=np.asarray(topology.start_loop),
                end_boundary=np.asarray(topology.end_loop),
            )
    except (
        MatrixRankWarning,
        np.linalg.LinAlgError,
        RuntimeWarning,
        RuntimeError,
    ) as error:
        raise UniformizationError(
            UniformizationStage.HARMONIC,
            f"harmonic coordinate solve is numerically unresolved: {error}",
            state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
        ) from error
    except (TypeError, ValueError) as error:
        raise UniformizationError(
            UniformizationStage.HARMONIC, f"harmonic coordinate solve failed: {error}"
        ) from error

    values = np.asarray(harmonic.values, dtype=np.float64)
    value_scale = max(1.0, float(np.max(np.abs(values))))
    range_tolerance = 1024.0 * _FLOAT_EPS * value_scale
    if (
        not np.isfinite(values).all()
        or float(np.min(values)) < -range_tolerance
        or float(np.max(values)) > 1.0 + range_tolerance
    ):
        raise UniformizationError(
            UniformizationStage.HARMONIC,
            "harmonic coordinate range failed: s lies outside [0, 1] beyond "
            "the scale-aware roundoff tolerance",
        )

    areas, normals = _face_geometry(vertices, faces)
    gradients = p1_face_gradients(vertices, faces, values)
    energy_terms = areas * np.einsum("ij,ij->i", gradients, gradients)
    facewise_energy = float(math.fsum(map(float, energy_terms)))
    matrix_energy = float(harmonic.energy)
    if not np.isfinite(facewise_energy) or facewise_energy <= 0.0:
        raise UniformizationError(
            UniformizationStage.HARMONIC,
            "harmonic energy failed: facewise Dirichlet energy must be finite "
            "and strictly positive",
        )
    if not np.isfinite(matrix_energy) or matrix_energy <= 0.0:
        raise UniformizationError(
            UniformizationStage.HARMONIC,
            "harmonic energy failed: stiffness quadratic energy must be "
            "finite and strictly positive",
        )
    energy_scale = max(facewise_energy, matrix_energy, np.finfo(float).tiny)
    energy_tolerance = max(8192.0, 64.0 * len(faces)) * _FLOAT_EPS * energy_scale
    if abs(facewise_energy - matrix_energy) > energy_tolerance:
        raise UniformizationError(
            UniformizationStage.HARMONIC,
            "harmonic energy failed: facewise and stiffness energies disagree",
        )
    modulus = 1.0 / facewise_energy
    if not np.isfinite(modulus) or modulus <= 0.0:
        raise UniformizationError(
            UniformizationStage.HARMONIC,
            "harmonic energy failed: reciprocal modulus is not finite and positive",
        )
    eta = -_TWO_PI * modulus * np.cross(normals, gradients)
    if not np.isfinite(eta).all():
        raise UniformizationError(
            UniformizationStage.HARMONIC,
            "conjugate field failed: oriented face field is non-finite",
        )
    return (
        values,
        facewise_energy,
        matrix_energy,
        modulus,
        areas,
        normals,
        gradients,
        eta,
    )


def _validate_proper_seam(
    seam_path: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    *,
    uses: dict[tuple[int, int], list[_EdgeUse]] | None = None,
) -> np.ndarray:
    raw = np.asarray(seam_path)
    if raw.ndim != 1 or len(raw) < 2 or not np.issubdtype(raw.dtype, np.integer):
        raise UniformizationError(
            UniformizationStage.SEAM,
            "proper seam failed: seam must be a one-dimensional integer path",
        )
    path = np.asarray(raw, dtype=np.int64)
    if len(np.unique(path)) != len(path):
        raise UniformizationError(
            UniformizationStage.SEAM,
            "proper seam failed: seam contains a repeated vertex",
        )
    if path.min() < 0 or path.max() >= topology.vertex_count:
        raise UniformizationError(
            UniformizationStage.SEAM,
            "proper seam failed: seam contains an invalid vertex index",
        )
    start = set(topology.start_loop)
    end = set(topology.end_loop)
    boundary = start | end
    if int(path[0]) not in start or int(path[-1]) not in end:
        raise UniformizationError(
            UniformizationStage.SEAM,
            "proper seam failed: seam must be directed from start to end",
        )
    if any(int(vertex) in boundary for vertex in path[1:-1]):
        raise UniformizationError(
            UniformizationStage.SEAM,
            "proper seam failed: every intermediate seam vertex must be interior",
        )
    edge_uses = _edge_uses(faces) if uses is None else uses
    for first, second in zip(path[:-1], path[1:]):
        u = int(first)
        v = int(second)
        key = (u, v) if u < v else (v, u)
        incidences = edge_uses.get(key)
        if incidences is None:
            raise UniformizationError(
                UniformizationStage.SEAM,
                "proper seam failed: consecutive vertices do not form a primal edge",
            )
        if len(incidences) != 2:
            raise UniformizationError(
                UniformizationStage.SEAM,
                "proper seam failed: seam contains a boundary edge",
            )
    return path


def _find_shortest_proper_seam(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    *,
    forbidden_internal_vertices: frozenset[int] = frozenset(),
    forbidden_edges: frozenset[tuple[int, int]] = frozenset(),
    uses: dict[tuple[int, int], list[_EdgeUse]] | None = None,
) -> np.ndarray | None:
    edge_uses = _edge_uses(faces) if uses is None else uses
    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(len(vertices))]
    for key, incidences in edge_uses.items():
        if len(incidences) != 2 or key in forbidden_edges:
            continue
        first, second = key
        if (
            first in forbidden_internal_vertices
            or second in forbidden_internal_vertices
        ):
            continue
        length = float(np.linalg.norm(vertices[first] - vertices[second]))
        if not np.isfinite(length) or length <= 0.0:
            raise UniformizationError(
                UniformizationStage.SEAM,
                "proper seam search failed: primal edge length must be finite "
                "and positive",
            )
        adjacency[first].append((second, length))
        adjacency[second].append((first, length))
    for neighbors in adjacency:
        neighbors.sort(key=lambda item: item[0])

    start = frozenset(int(vertex) for vertex in topology.start_loop)
    end = frozenset(int(vertex) for vertex in topology.end_loop)
    boundary = start | end
    distances = np.full(len(vertices), np.inf, dtype=np.float64)
    predecessor = np.full(len(vertices), -1, dtype=np.int64)
    settled = np.zeros(len(vertices), dtype=bool)
    queue: list[tuple[float, int]] = []
    for vertex in sorted(start):
        distances[vertex] = 0.0
        heapq.heappush(queue, (0.0, vertex))

    terminal: int | None = None
    while queue:
        distance, vertex = heapq.heappop(queue)
        if settled[vertex] or distance != distances[vertex]:
            continue
        settled[vertex] = True
        if vertex in end:
            terminal = vertex
            break
        for neighbor, weight in adjacency[vertex]:
            if neighbor in start:
                continue
            if neighbor in boundary and neighbor not in end:
                continue
            candidate = distance + weight
            if candidate < distances[neighbor]:
                distances[neighbor] = candidate
                predecessor[neighbor] = vertex
                heapq.heappush(queue, (candidate, neighbor))

    if terminal is None:
        return None
    reversed_path = [terminal]
    while predecessor[reversed_path[-1]] >= 0:
        reversed_path.append(int(predecessor[reversed_path[-1]]))
    path = np.asarray(reversed_path[::-1], dtype=np.int64)
    return _validate_proper_seam(path, faces, topology, uses=edge_uses)


class _DisjointSets:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, value: int) -> int:
        root = value
        while int(self.parent[root]) != root:
            root = int(self.parent[root])
        while value != root:
            following = int(self.parent[value])
            self.parent[value] = root
            value = following
        return root

    def union(self, first: int, second: int) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            return
        if self.rank[root_first] < self.rank[root_second]:
            root_first, root_second = root_second, root_first
        self.parent[root_second] = root_first
        if self.rank[root_first] == self.rank[root_second]:
            self.rank[root_first] += 1


def _face_corner(faces: np.ndarray, face: int, vertex: int) -> int:
    local = np.flatnonzero(faces[face] == vertex)
    if len(local) != 1:
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex failed: face corner lookup is not unique",
        )
    return 3 * face + int(local[0])


def _ordered_cut_boundary(
    cut_uses: dict[tuple[int, int], list[_EdgeUse]],
) -> tuple[np.ndarray, int]:
    boundary_uses = [
        incidences[0] for incidences in cut_uses.values() if len(incidences) == 1
    ]
    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    for use in boundary_uses:
        if use.tail in successor or use.head in predecessor:
            raise UniformizationError(
                UniformizationStage.CUT,
                "cut complex failed: cut boundary is not a union of simple "
                "oriented cycles",
            )
        successor[use.tail] = use.head
        predecessor[use.head] = use.tail
    if not successor or set(successor) != set(predecessor):
        raise UniformizationError(
            UniformizationStage.CUT, "cut complex failed: cut boundary is not closed"
        )

    remaining = set(successor)
    cycles: list[list[int]] = []
    while remaining:
        first = min(remaining)
        current = first
        cycle: list[int] = []
        while current not in cycle:
            if current not in remaining:
                raise UniformizationError(
                    UniformizationStage.CUT,
                    "cut complex failed: cut boundary cycles intersect",
                )
            cycle.append(current)
            current = successor[current]
        if current != first:
            raise UniformizationError(
                UniformizationStage.CUT,
                "cut complex failed: cut boundary is not a simple cycle",
            )
        remaining.difference_update(cycle)
        cycles.append(cycle)
    if len(cycles) != 1:
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex failed: expected exactly one boundary cycle",
        )
    return np.asarray(cycles[0], dtype=np.int64), len(boundary_uses)


def _build_cut_complex(
    faces: np.ndarray,
    topology: AnnularTopology,
    seam_path: np.ndarray,
    *,
    uses: dict[tuple[int, int], list[_EdgeUse]] | None = None,
) -> AnnularCutComplex:
    edge_uses = _edge_uses(faces) if uses is None else uses
    path = _validate_proper_seam(
        seam_path,
        faces,
        topology,
        uses=edge_uses,
    )
    seam_edges = {
        (min(int(first), int(second)), max(int(first), int(second)))
        for first, second in zip(path[:-1], path[1:])
    }
    sets = _DisjointSets(3 * len(faces))
    for key, incidences in edge_uses.items():
        if len(incidences) != 2 or key in seam_edges:
            continue
        for vertex in key:
            sets.union(
                _face_corner(faces, incidences[0].face, vertex),
                _face_corner(faces, incidences[1].face, vertex),
            )

    corner_roots = np.fromiter(
        (sets.find(corner) for corner in range(3 * len(faces))),
        dtype=np.int64,
        count=3 * len(faces),
    )
    unique_roots, inverse = np.unique(corner_roots, return_inverse=True)
    cut_faces = inverse.reshape((-1, 3)).astype(np.int64, copy=False)
    original_by_corner = faces.ravel()
    cut_to_original = original_by_corner[unique_roots]
    if not np.array_equal(cut_to_original[inverse], original_by_corner):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex failed: a cut vertex merges distinct originals",
        )

    left_copies: dict[int, set[int]] = {int(vertex): set() for vertex in path}
    right_copies: dict[int, set[int]] = {int(vertex): set() for vertex in path}
    for first, second in zip(path[:-1], path[1:]):
        u = int(first)
        v = int(second)
        key = (min(u, v), max(u, v))
        incidences = edge_uses[key]
        left = [use for use in incidences if use.tail == u and use.head == v]
        right = [use for use in incidences if use.tail == v and use.head == u]
        if len(left) != 1 or len(right) != 1:
            raise UniformizationError(
                UniformizationStage.CUT,
                "cut complex failed: face orientation does not define one "
                "consistent left and right side",
            )
        for vertex in (u, v):
            left_corner = _face_corner(faces, left[0].face, vertex)
            right_corner = _face_corner(faces, right[0].face, vertex)
            left_copies[vertex].add(int(inverse[left_corner]))
            right_copies[vertex].add(int(inverse[right_corner]))

    seam_pairs = np.empty((len(path), 2), dtype=np.int64)
    for index, vertex_value in enumerate(path):
        vertex = int(vertex_value)
        if len(left_copies[vertex]) != 1 or len(right_copies[vertex]) != 1:
            raise UniformizationError(
                UniformizationStage.CUT,
                "cut complex failed: seam copy ordering is not globally consistent",
            )
        left = next(iter(left_copies[vertex]))
        right = next(iter(right_copies[vertex]))
        if left == right:
            raise UniformizationError(
                UniformizationStage.CUT,
                "cut complex failed: seam vertex was not duplicated",
            )
        seam_pairs[index] = (left, right)

    cut_uses = _edge_uses(cut_faces)
    if any(len(incidences) not in {1, 2} for incidences in cut_uses.values()):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex failed: cut contains a non-manifold edge",
        )
    boundary_cycle, boundary_edge_count = _ordered_cut_boundary(cut_uses)
    cut_edge_count = len(cut_uses)
    euler_characteristic = len(cut_to_original) - cut_edge_count + len(cut_faces)

    cut = _make_cut_complex(
        cut_faces=cut_faces,
        cut_to_original=cut_to_original,
        seam_path=path,
        seam_pairs=seam_pairs,
        boundary_cycle=boundary_cycle,
        cut_edge_count=cut_edge_count,
        boundary_edge_count=boundary_edge_count,
        boundary_cycle_count=1,
        euler_characteristic=euler_characteristic,
    )
    _validate_cut_complex_record(cut, faces, topology)
    return cut


def _validate_cut_complex_record(
    cut: AnnularCutComplex,
    faces: np.ndarray,
    topology: AnnularTopology,
) -> None:
    if not isinstance(cut, AnnularCutComplex):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: record has the wrong type",
        )
    original_faces = np.asarray(faces, dtype=np.int64)
    if len(cut.cut_faces) != len(original_faces):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: cut must retain every face",
        )
    if (
        cut.cut_faces.min() < 0
        or cut.cut_faces.max() >= cut.cut_vertex_count
        or cut.cut_to_original.min() < 0
        or cut.cut_to_original.max() >= topology.vertex_count
    ):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: record contains invalid indices",
        )
    if not np.array_equal(
        cut.cut_to_original[cut.cut_faces],
        original_faces,
    ):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: face-corner quotient does not "
            "preserve original face order",
        )

    uses = _edge_uses(original_faces)
    path = _validate_proper_seam(
        cut.seam_path,
        original_faces,
        topology,
        uses=uses,
    )
    if not np.array_equal(
        cut.cut_to_original[cut.seam_pairs],
        np.repeat(path[:, None], 2, axis=1),
    ):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: seam pairs do not map to their "
            "original seam vertices",
        )
    if np.any(cut.seam_pairs[:, 0] == cut.seam_pairs[:, 1]) or len(
        np.unique(cut.seam_pairs)
    ) != 2 * len(path):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: every seam vertex must have two "
            "distinct copies",
        )

    for index, (first_value, second_value) in enumerate(zip(path[:-1], path[1:])):
        first = int(first_value)
        second = int(second_value)
        edge = (min(first, second), max(first, second))
        incidences = uses[edge]
        left = [use for use in incidences if use.tail == first and use.head == second]
        right = [use for use in incidences if use.tail == second and use.head == first]
        if len(left) != 1 or len(right) != 1:
            raise UniformizationError(
                UniformizationStage.CUT,
                "cut complex validation failed: seam orientation has no "
                "consistent left and right side",
            )
        for path_offset, vertex in enumerate((first, second)):
            pair = cut.seam_pairs[index + path_offset]
            left_local = int(np.flatnonzero(original_faces[left[0].face] == vertex)[0])
            right_local = int(
                np.flatnonzero(original_faces[right[0].face] == vertex)[0]
            )
            if int(cut.cut_faces[left[0].face, left_local]) != int(pair[0]) or int(
                cut.cut_faces[right[0].face, right_local]
            ) != int(pair[1]):
                raise UniformizationError(
                    UniformizationStage.CUT,
                    "cut complex validation failed: seam pair left/right "
                    "ordering is inconsistent",
                )

    copy_counts = np.bincount(
        cut.cut_to_original,
        minlength=topology.vertex_count,
    )
    seam_vertices = set(map(int, path))
    for vertex, count in enumerate(copy_counts):
        expected = 2 if vertex in seam_vertices else 1
        if int(count) != expected:
            raise UniformizationError(
                UniformizationStage.CUT,
                "cut complex validation failed: seam vertices, including "
                "endpoints, require two copies and all others one",
            )

    cut_uses = _edge_uses(cut.cut_faces)
    if any(len(incidences) not in {1, 2} for incidences in cut_uses.values()):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: cut contains a non-manifold edge",
        )
    rows: list[int] = []
    columns: list[int] = []
    for first, second in cut_uses:
        rows.extend((first, second))
        columns.extend((second, first))
    graph = coo_matrix(
        (np.ones(len(rows)), (rows, columns)),
        shape=(cut.cut_vertex_count, cut.cut_vertex_count),
    ).tocsr()
    if (
        connected_components(
            graph,
            directed=False,
            return_labels=False,
        )
        != 1
    ):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: cut complex is disconnected",
        )
    boundary_cycle, boundary_edge_count = _ordered_cut_boundary(cut_uses)
    if cut.boundary_cycle_count != 1 or not np.array_equal(
        cut.boundary_cycle,
        boundary_cycle,
    ):
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: expected one actual boundary cycle",
        )
    if cut.boundary_edge_count != boundary_edge_count:
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: boundary edge count is incorrect",
        )
    actual_edge_count = len(cut_uses)
    if cut.cut_edge_count != actual_edge_count:
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: cut edge count is incorrect",
        )
    actual_euler = cut.cut_vertex_count - actual_edge_count + len(cut.cut_faces)
    if actual_euler != 1 or cut.euler_characteristic != actual_euler:
        raise UniformizationError(
            UniformizationStage.CUT,
            "cut complex validation failed: Euler characteristic must equal one",
        )

    boundary_original_edges: dict[tuple[int, int], int] = {}
    for edge, incidences in cut_uses.items():
        if len(incidences) != 1:
            continue
        original = np.sort(cut.cut_to_original[np.asarray(edge)])
        original_edge = (int(original[0]), int(original[1]))
        boundary_original_edges[original_edge] = (
            boundary_original_edges.get(original_edge, 0) + 1
        )
    for first, second in zip(path[:-1], path[1:]):
        seam_edge = (
            min(int(first), int(second)),
            max(int(first), int(second)),
        )
        if boundary_original_edges.get(seam_edge, 0) != 2:
            raise UniformizationError(
                UniformizationStage.CUT,
                "cut complex validation failed: every seam edge requires two "
                "boundary copies",
            )


def _face_basis_gradients(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    triangles = vertices[faces]
    first_edges = triangles[:, 1] - triangles[:, 0]
    second_edges = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(first_edges, second_edges)
    squared_norms = np.einsum("ij,ij->i", normals, normals)
    gradient_one = np.cross(second_edges, normals) / squared_norms[:, None]
    gradient_two = np.cross(normals, first_edges) / squared_norms[:, None]
    gradient_zero = -gradient_one - gradient_two
    return np.stack((gradient_zero, gradient_one, gradient_two), axis=1)


def _assemble_gradient_load(
    vertices: np.ndarray,
    faces: np.ndarray,
    areas: np.ndarray,
    eta: np.ndarray,
) -> np.ndarray:
    basis_gradients = _face_basis_gradients(vertices, faces)
    local_load = areas[:, None] * np.einsum(
        "fij,fj->fi",
        basis_gradients,
        eta,
    )
    load = np.zeros(len(vertices), dtype=np.float64)
    np.add.at(load, faces.ravel(), local_load.ravel())
    return load


def _constraint_row_key(
    constraints: csr_matrix,
    row: int,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    start = int(constraints.indptr[row])
    end = int(constraints.indptr[row + 1])
    indices = constraints.indices[start:end]
    values = constraints.data[start:end]
    if len(values) == 0:
        return (), ()
    normalized = values / values[0]
    return tuple(map(int, indices)), tuple(map(float, normalized))


def _combinatorial_constraint_rank(matrix: csr_matrix) -> tuple[int, int]:
    """Certify independence for pair-difference rows plus point pins."""

    if matrix.shape[0] > matrix.shape[1]:
        raise UniformizationError(
            UniformizationStage.CONSTRAINTS,
            "constraint validation failed: matrix has more rows than columns",
        )
    pair_edges: list[tuple[int, int]] = []
    pins: list[int] = []
    for row in range(matrix.shape[0]):
        start = int(matrix.indptr[row])
        end = int(matrix.indptr[row + 1])
        indices = matrix.indices[start:end]
        values = matrix.data[start:end]
        if len(values) == 1 and values[0] != 0.0:
            pins.append(int(indices[0]))
            continue
        if (
            len(values) == 2
            and values[0] != 0.0
            and values[1] != 0.0
            and math.isclose(
                float(values[0]),
                -float(values[1]),
                rel_tol=64.0 * _FLOAT_EPS,
                abs_tol=0.0,
            )
        ):
            pair_edges.append((int(indices[0]), int(indices[1])))
            continue
        raise UniformizationError(
            UniformizationStage.CONSTRAINTS,
            "constraint validation failed: rows must be pair differences or point pins",
        )

    sets = _DisjointSets(matrix.shape[1])
    for first, second in pair_edges:
        if sets.find(first) == sets.find(second):
            raise UniformizationError(
                UniformizationStage.CONSTRAINTS,
                "constraint validation failed: matrix is rank-deficient "
                "because pair constraints contain a cycle",
            )
        sets.union(first, second)
    pinned_components: set[int] = set()
    for pin in pins:
        root = sets.find(pin)
        if root in pinned_components:
            raise UniformizationError(
                UniformizationStage.CONSTRAINTS,
                "constraint validation failed: matrix is rank-deficient "
                "because one constraint component has multiple pins",
            )
        pinned_components.add(root)
    return matrix.shape[0], len(pins)


def _validate_constraint_system(
    stiffness: csr_matrix,
    constraints: csr_matrix,
) -> int:
    matrix = constraints.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    if matrix.shape[1] != stiffness.shape[0] or matrix.shape[0] == 0:
        raise UniformizationError(
            UniformizationStage.CONSTRAINTS,
            "constraint validation failed: incompatible matrix shape",
        )
    if not np.isfinite(matrix.data).all():
        raise UniformizationError(
            UniformizationStage.CONSTRAINTS,
            "constraint validation failed: constraints contain non-finite entries",
        )
    keys: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    for row in range(matrix.shape[0]):
        key = _constraint_row_key(matrix, row)
        if not key[0]:
            raise UniformizationError(
                UniformizationStage.CONSTRAINTS,
                "constraint validation failed: constraint row is empty",
            )
        if key in keys:
            raise UniformizationError(
                UniformizationStage.CONSTRAINTS,
                "constraint validation failed: duplicate constraint rows",
            )
        keys.add(key)
    rank, pin_count = _combinatorial_constraint_rank(matrix)

    finite_stiffness = stiffness.tocsr(copy=True)
    finite_stiffness.sum_duplicates()
    finite_stiffness.eliminate_zeros()
    if (
        finite_stiffness.shape[0] != finite_stiffness.shape[1]
        or finite_stiffness.shape[0] != matrix.shape[1]
        or not np.isfinite(finite_stiffness.data).all()
    ):
        raise UniformizationError(
            UniformizationStage.CONSTRAINTS,
            "constraint validation failed: stiffness matrix is invalid",
        )
    asymmetry = finite_stiffness - finite_stiffness.T
    stiffness_scale = max(
        1.0,
        float(np.max(np.abs(finite_stiffness.data))) if finite_stiffness.nnz else 0.0,
    )
    if asymmetry.nnz and float(np.max(np.abs(asymmetry.data))) > (
        4096.0 * _FLOAT_EPS * stiffness_scale
    ):
        raise UniformizationError(
            UniformizationStage.CONSTRAINTS,
            "constraint validation failed: stiffness matrix is not symmetric",
        )
    graph = finite_stiffness.copy()
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    if graph.nnz:
        graph.data = np.ones_like(graph.data)
    component_count = connected_components(
        graph,
        directed=False,
        return_labels=False,
    )
    row_sum_error = np.asarray(
        finite_stiffness @ np.ones(finite_stiffness.shape[0])
    ).ravel()
    row_sum_scale = max(
        1.0,
        float(np.max(np.asarray(np.abs(finite_stiffness).sum(axis=1)).ravel())),
    )
    if (
        component_count != 1
        or pin_count == 0
        or np.max(np.abs(row_sum_error)) > 4096.0 * _FLOAT_EPS * row_sum_scale
    ):
        raise UniformizationError(
            UniformizationStage.CONSTRAINTS,
            "constraint validation failed: ker(K) intersect ker(C) is not "
            "trivial under the connected FEM and pin constraints",
        )
    return rank


def _build_constraints(
    cut: AnnularCutComplex,
) -> tuple[csr_matrix, int]:
    count = len(cut.seam_pairs)
    rows = np.repeat(np.arange(count, dtype=np.int64), 2)
    columns = cut.seam_pairs.ravel()
    data = np.tile(np.asarray([1.0, -1.0]), count)
    pin = int(cut.seam_pairs[0, 1])
    rows = np.concatenate((rows, np.asarray([count], dtype=np.int64)))
    columns = np.concatenate((columns, np.asarray([pin], dtype=np.int64)))
    data = np.concatenate((data, np.asarray([1.0])))
    constraints = coo_matrix(
        (data, (rows, columns)),
        shape=(count + 1, cut.cut_vertex_count),
    ).tocsr()
    return constraints, pin


def _symmetric_equilibrate_kkt(
    system: csr_matrix,
    *,
    iterations: int = 6,
) -> tuple[csr_matrix, np.ndarray]:
    equilibrated = system.tocsc(copy=True)
    scaling = np.ones(system.shape[0], dtype=np.float64)
    for _ in range(iterations):
        row_max = np.asarray(np.abs(equilibrated).max(axis=1).toarray()).ravel()
        if not np.isfinite(row_max).all() or np.any(row_max <= 0.0):
            raise UniformizationError(
                UniformizationStage.KKT,
                "sparse KKT solve is numerically unresolved: singular or "
                "unstable system; symmetric equilibration found an empty or "
                "non-finite row",
                state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
            )
        step = 1.0 / np.sqrt(row_max)
        diagonal = diags(step, format="csc")
        equilibrated = (diagonal @ equilibrated @ diagonal).tocsc()
        equilibrated.sum_duplicates()
        scaling *= step
        if not np.isfinite(scaling).all():
            raise UniformizationError(
                UniformizationStage.KKT,
                "sparse KKT solve is numerically unresolved: symmetric "
                "equilibration overflowed",
                state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
            )
    return equilibrated, scaling


def _kkt_condition_estimate(
    system: csr_matrix,
    factor: object,
    scaling: np.ndarray,
) -> float:
    matrix_norm = float(np.max(np.asarray(np.abs(system).sum(axis=0)).ravel()))

    def apply_scaling(values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        return scaling * array if array.ndim == 1 else scaling[:, None] * array

    def solve(values: np.ndarray) -> np.ndarray:
        right_hand_side = apply_scaling(values)
        return apply_scaling(np.asarray(factor.solve(right_hand_side)))

    def solve_transpose(values: np.ndarray) -> np.ndarray:
        right_hand_side = apply_scaling(values)
        return apply_scaling(np.asarray(factor.solve(right_hand_side, trans="T")))

    inverse = LinearOperator(
        system.shape,
        matvec=solve,
        rmatvec=solve_transpose,
        matmat=solve,
        rmatmat=solve_transpose,
        dtype=np.float64,
    )
    try:
        inverse_norm_estimate = float(onenormest(inverse, t=2, itmax=5))
    except (RuntimeError, ValueError, FloatingPointError) as error:
        raise UniformizationError(
            UniformizationStage.KKT,
            "sparse KKT solve is numerically unresolved: inverse one-norm "
            f"estimation failed ({error})",
            state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
        ) from error
    condition_estimate = matrix_norm * inverse_norm_estimate
    if not np.isfinite(condition_estimate) or condition_estimate <= 0.0:
        raise UniformizationError(
            UniformizationStage.KKT,
            "sparse KKT solve is numerically unresolved: condition estimate is invalid",
            state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
        )
    return max(1.0, condition_estimate)


def _solve_kkt_batch(
    stiffness: csr_matrix,
    constraints: csr_matrix,
    load: np.ndarray,
    prescribed: np.ndarray,
) -> tuple[_LinearSolve, ...]:
    if load.shape != (stiffness.shape[0],) or (
        prescribed.ndim != 2
        or prescribed.shape[0] != constraints.shape[0]
        or prescribed.shape[1] == 0
    ):
        raise UniformizationError(
            UniformizationStage.KKT,
            "sparse KKT solve failed: incompatible right-hand side shape",
        )
    zero = csr_matrix((constraints.shape[0], constraints.shape[0]))
    system = bmat(
        [[stiffness, constraints.T], [constraints, zero]],
        format="csc",
    )
    right_hand_sides = np.vstack(
        (
            np.repeat(load[:, None], prescribed.shape[1], axis=1),
            prescribed,
        )
    )
    equilibrated, scaling = _symmetric_equilibrate_kkt(system)
    equilibrated_right_hand_sides = scaling[:, None] * right_hand_sides
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            warnings.simplefilter("error", RuntimeWarning)
            factor = splu(equilibrated)
            equilibrated_solution = factor.solve(equilibrated_right_hand_sides)
    except (RuntimeError, MatrixRankWarning, RuntimeWarning) as error:
        raise UniformizationError(
            UniformizationStage.KKT,
            "sparse KKT solve is numerically unresolved: singular or "
            f"unstable system ({error})",
            state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
        ) from error
    if not np.isfinite(equilibrated_solution).all():
        raise UniformizationError(
            UniformizationStage.KKT,
            "sparse KKT solve is numerically unresolved: solution contains "
            "non-finite values",
            state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
        )
    solutions = scaling[:, None] * equilibrated_solution
    condition_estimate = _kkt_condition_estimate(
        system,
        factor,
        scaling,
    )
    system_one_norm = float(np.max(np.asarray(np.abs(system).sum(axis=0)).ravel()))
    outputs: list[_LinearSolve] = []
    for column in range(prescribed.shape[1]):
        solution = solutions[:, column]
        right_hand_side = right_hand_sides[:, column]
        theta = solution[: stiffness.shape[0]]
        multiplier = solution[stiffness.shape[0] :]
        constraint_error = np.asarray(
            constraints @ theta - prescribed[:, column]
        ).ravel()
        stationarity_error = np.asarray(
            stiffness @ theta + constraints.T @ multiplier - load
        ).ravel()
        primal_scale = max(
            1.0,
            float(np.max(np.abs(prescribed[:, column]))),
        )
        primal_residual = float(np.max(np.abs(constraint_error))) / primal_scale
        residual = np.concatenate((stationarity_error, constraint_error))
        residual_one_norm = float(np.sum(np.abs(residual)))
        denominator = system_one_norm * float(np.sum(np.abs(solution))) + float(
            np.sum(np.abs(right_hand_side))
        )
        backward_error = (
            residual_one_norm / denominator if denominator > 0.0 else math.inf
        )
        forward_error_estimate = condition_estimate * max(
            backward_error,
            _FLOAT_EPS,
        )
        if not (
            np.isfinite(primal_residual)
            and np.isfinite(backward_error)
            and np.isfinite(forward_error_estimate)
        ):
            raise UniformizationError(
                UniformizationStage.KKT,
                "sparse KKT solve is numerically unresolved: residual or "
                "error estimate is non-finite",
                state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
            )
        if (
            primal_residual > 5e-10
            or forward_error_estimate >= _MAX_KKT_FORWARD_ERROR_ESTIMATE
        ):
            raise UniformizationError(
                UniformizationStage.KKT,
                "sparse KKT solve is numerically unresolved: conditioning "
                "and backward error do not support the requested coordinate "
                f"accuracy (condition estimate={condition_estimate:.6g}, "
                f"backward error={backward_error:.6g}, forward-error "
                f"estimate={forward_error_estimate:.6g})",
                state=UniformizationFailureState.NUMERICALLY_UNRESOLVED,
                condition_estimate=condition_estimate,
                backward_error=backward_error,
                forward_error_estimate=forward_error_estimate,
            )
        outputs.append(
            _LinearSolve(
                theta=theta,
                primal_constraint_residual=primal_residual,
                kkt_residual=backward_error,
                kkt_condition_estimate=condition_estimate,
                kkt_backward_error=backward_error,
                kkt_forward_error_estimate=forward_error_estimate,
            )
        )
    return tuple(outputs)


def _local_face_gradients(
    vertices: np.ndarray,
    faces: np.ndarray,
    local_values: np.ndarray,
) -> np.ndarray:
    basis = _face_basis_gradients(vertices, faces)
    return np.einsum("fi,fij->fj", local_values, basis)


def _original_vertex_phase(
    theta: np.ndarray,
    cut: AnnularCutComplex,
    n_vertices: int,
) -> tuple[np.ndarray, float]:
    seam_differences = theta[cut.seam_pairs[:, 0]] - theta[cut.seam_pairs[:, 1]]
    seam_residual = float(np.max(np.abs(np.angle(np.exp(1j * seam_differences)))))
    phase_by_cut = np.exp(1j * theta)
    accumulated = np.zeros(n_vertices, dtype=np.complex128)
    np.add.at(accumulated, cut.cut_to_original, phase_by_cut)
    magnitudes = np.abs(accumulated)
    if np.any(magnitudes <= 0.0) or not np.isfinite(magnitudes).all():
        raise UniformizationError(
            UniformizationStage.ORIENTATION,
            "seam quotient failed: original-vertex circle phase is undefined",
        )
    phase = accumulated / magnitudes
    tolerance = 5e-10
    if seam_residual > tolerance:
        raise UniformizationError(
            UniformizationStage.ORIENTATION,
            "seam quotient failed: paired seam phases do not agree",
        )
    return phase, seam_residual


def _boundary_winding_from_lift(
    loop: tuple[int, ...],
    faces: np.ndarray,
    cut_faces: np.ndarray,
    face_theta: np.ndarray,
    uses: dict[tuple[int, int], list[_EdgeUse]],
) -> float:
    increments: list[float] = []
    for index, first_value in enumerate(loop):
        second_value = loop[(index + 1) % len(loop)]
        first = int(first_value)
        second = int(second_value)
        key = (min(first, second), max(first, second))
        incidences = uses.get(key, [])
        if len(incidences) != 1:
            raise UniformizationError(
                UniformizationStage.WINDING,
                "winding validation failed: labeled trace is not a mesh boundary",
            )
        use = incidences[0]
        if use.tail != first or use.head != second:
            raise UniformizationError(
                UniformizationStage.WINDING,
                "winding validation failed: labeled trace orientation does "
                "not match the mesh",
            )
        local_first = int(np.flatnonzero(faces[use.face] == first)[0])
        local_second = int(np.flatnonzero(faces[use.face] == second)[0])
        if cut_faces[use.face, local_first] == cut_faces[use.face, local_second]:
            raise UniformizationError(
                UniformizationStage.WINDING,
                "winding validation failed: boundary edge collapsed on cut",
            )
        increments.append(
            float(
                face_theta[use.face, local_second] - face_theta[use.face, local_first]
            )
        )
    return float(math.fsum(increments) / _TWO_PI)


def _evaluate_candidate(
    *,
    jump: float,
    linear_solve: _LinearSolve,
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    cut: AnnularCutComplex,
    areas: np.ndarray,
    normals: np.ndarray,
    s_gradients: np.ndarray,
    eta: np.ndarray,
    modulus: float,
    uses: dict[tuple[int, int], list[_EdgeUse]],
) -> _Candidate:
    theta = linear_solve.theta
    face_theta = theta[cut.cut_faces]
    theta_gradients = _local_face_gradients(vertices, faces, face_theta)
    phase, seam_residual = _original_vertex_phase(
        theta,
        cut,
        len(vertices),
    )
    winding = (
        _boundary_winding_from_lift(
            topology.start_loop,
            faces,
            cut.cut_faces,
            face_theta,
            uses,
        ),
        _boundary_winding_from_lift(
            topology.end_loop,
            faces,
            cut.cut_faces,
            face_theta,
            uses,
        ),
    )
    scaled_s_gradient = _TWO_PI * modulus * s_gradients
    signed_jacobians = np.einsum(
        "ij,ij->i",
        normals,
        np.cross(theta_gradients, scaled_s_gradient),
    )
    normalization = np.linalg.norm(theta_gradients, axis=1) * np.linalg.norm(
        scaled_s_gradient,
        axis=1,
    )
    normalized_jacobians = np.divide(
        signed_jacobians,
        normalization,
        out=np.full_like(signed_jacobians, np.nan),
        where=normalization > 0.0,
    )
    numerator = float(
        math.fsum(
            map(
                float,
                areas
                * np.einsum(
                    "ij,ij->i",
                    theta_gradients - eta,
                    theta_gradients - eta,
                ),
            )
        )
    )
    denominator = float(math.fsum(map(float, areas * np.einsum("ij,ij->i", eta, eta))))
    conjugacy_residual = (
        math.sqrt(max(0.0, numerator) / denominator)
        if np.isfinite(numerator) and np.isfinite(denominator) and denominator > 0.0
        else math.nan
    )
    return _Candidate(
        jump=jump,
        theta=theta,
        face_theta=face_theta,
        vertex_phase=phase,
        signed_jacobians=signed_jacobians,
        normalized_jacobians=normalized_jacobians,
        winding=winding,
        conjugacy_residual=conjugacy_residual,
        seam_quotient_residual=seam_residual,
        primal_constraint_residual=linear_solve.primal_constraint_residual,
        kkt_residual=linear_solve.kkt_residual,
        kkt_condition_estimate=linear_solve.kkt_condition_estimate,
        kkt_backward_error=linear_solve.kkt_backward_error,
        kkt_forward_error_estimate=linear_solve.kkt_forward_error_estimate,
    )


def _candidate_rejection_reason(candidate: _Candidate) -> str | None:
    winding_tolerance = 2e-8
    if (
        not np.isfinite(candidate.winding).all()
        or abs(candidate.winding[0] - 1.0) > winding_tolerance
        or abs(candidate.winding[1] + 1.0) > winding_tolerance
    ):
        return "signed boundary winding is not (+1, -1)"
    if not np.isfinite(candidate.conjugacy_residual):
        return "conjugacy residual is not finite"
    if not np.isfinite(candidate.normalized_jacobians).all() or np.any(
        candidate.normalized_jacobians <= 0.0
    ):
        return "normalized face Jacobian is nonpositive"
    return None


def _select_unique_candidate(candidates: list[_Candidate]) -> _Candidate:
    accepted = [
        candidate
        for candidate in candidates
        if _candidate_rejection_reason(candidate) is None
    ]
    if len(accepted) != 1:
        details = "; ".join(
            f"jump {candidate.jump:+.12g}: "
            f"{_candidate_rejection_reason(candidate) or 'accepted'}"
            for candidate in candidates
        )
        outcome = (
            "both candidates passed"
            if len(accepted) > 1
            else "neither candidate passed"
        )
        reasons = [_candidate_rejection_reason(candidate) for candidate in candidates]
        stage = UniformizationStage.SOLVE
        if reasons and all(
            reason is not None and "signed boundary winding" in reason
            for reason in reasons
        ):
            stage = UniformizationStage.WINDING
        elif reasons and all(
            reason is not None and "Jacobian" in reason for reason in reasons
        ):
            stage = UniformizationStage.ORIENTATION
        raise UniformizationError(
            stage, f"oriented candidate selection failed: {outcome}; {details}"
        )
    return accepted[0]


def _uniformize_once(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    *,
    seam_path: np.ndarray | None = None,
    edge_uses: dict[tuple[int, int], list[_EdgeUse]] | None = None,
) -> _UniformizationSolveContent:
    uses = _edge_uses(faces) if edge_uses is None else edge_uses
    (
        s,
        facewise_energy,
        matrix_energy,
        modulus,
        areas,
        normals,
        s_gradients,
        eta,
    ) = _solve_harmonic_data(vertices, faces, topology)
    if seam_path is None:
        seam_path = _find_shortest_proper_seam(
            vertices,
            faces,
            topology,
            uses=uses,
        )
        if seam_path is None:
            raise UniformizationError(
                UniformizationStage.SEAM,
                "proper seam search failed: no start-to-end proper primal arc exists",
            )
    cut = _build_cut_complex(faces, topology, seam_path, uses=uses)
    cut_vertices = vertices[cut.cut_to_original]
    try:
        cut_fem = assemble_cotangent_fem(cut_vertices, cut.cut_faces)
    except (
        FloatingPointError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise UniformizationError(
            UniformizationStage.KKT, f"cut stiffness assembly failed: {error}"
        ) from error
    load = _assemble_gradient_load(
        cut_vertices,
        cut.cut_faces,
        areas,
        eta,
    )
    constraints, _ = _build_constraints(cut)
    rank = _validate_constraint_system(cut_fem.stiffness, constraints)
    if rank != len(cut.seam_path) + 1:
        raise UniformizationError(
            UniformizationStage.CONSTRAINTS,
            "constraint validation failed: rank(C) must equal n_seam + 1",
        )

    jumps = (_TWO_PI, -_TWO_PI)
    prescribed = np.zeros((constraints.shape[0], len(jumps)), dtype=np.float64)
    prescribed[:-1, 0] = jumps[0]
    prescribed[:-1, 1] = jumps[1]
    linear_solves = _solve_kkt_batch(
        cut_fem.stiffness,
        constraints,
        load,
        prescribed,
    )
    candidates: list[_Candidate] = []
    for jump, linear_solve in zip(jumps, linear_solves):
        candidates.append(
            _evaluate_candidate(
                jump=jump,
                linear_solve=linear_solve,
                vertices=vertices,
                faces=faces,
                topology=topology,
                cut=cut,
                areas=areas,
                normals=normals,
                s_gradients=s_gradients,
                eta=eta,
                modulus=modulus,
                uses=uses,
            )
        )
    selected = _select_unique_candidate(candidates)
    return _UniformizationSolveContent(
        topology=topology,
        cut_complex=cut,
        harmonic_coordinate=s,
        modulus=modulus,
        facewise_dirichlet_energy=facewise_energy,
        stiffness_dirichlet_energy=matrix_energy,
        face_theta=selected.face_theta,
        cut_vertex_theta=selected.theta,
        vertex_phase=selected.vertex_phase,
        signed_face_jacobians=selected.signed_jacobians,
        normalized_face_jacobians=selected.normalized_jacobians,
        boundary_winding=selected.winding,
        conjugacy_residual=selected.conjugacy_residual,
        seam_quotient_residual=selected.seam_quotient_residual,
        constraint_rank=rank,
        constraint_count=constraints.shape[0],
        primal_constraint_residual=selected.primal_constraint_residual,
        kkt_residual=selected.kkt_residual,
        kkt_condition_estimate=selected.kkt_condition_estimate,
        kkt_backward_error=selected.kkt_backward_error,
        kkt_forward_error_estimate=selected.kkt_forward_error_estimate,
        seam_jump=selected.jump,
    )


def _aligned_phase_discrepancy(
    reference: np.ndarray,
    comparison: np.ndarray,
) -> float:
    if reference.shape != comparison.shape or reference.ndim != 1:
        raise UniformizationError(
            UniformizationStage.SENSITIVITY,
            "phase comparison failed: circle phases have incompatible shapes",
        )
    correlation = np.sum(reference * np.conjugate(comparison))
    correlation_scale = max(1.0, float(len(reference)))
    if (
        not np.isfinite(correlation.real)
        or not np.isfinite(correlation.imag)
        or abs(correlation) <= 256.0 * _FLOAT_EPS * correlation_scale
    ):
        raise UniformizationError(
            UniformizationStage.SENSITIVITY,
            "phase comparison failed: optimal global phase is undefined",
        )
    aligned = comparison * (correlation / abs(correlation))
    discrepancies = np.abs(np.angle(aligned * np.conjugate(reference)))
    if not np.isfinite(discrepancies).all():
        raise UniformizationError(
            UniformizationStage.SENSITIVITY,
            "phase comparison failed: circular discrepancy is non-finite",
        )
    return float(np.max(discrepancies))


def _subdivide_one_to_four(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
) -> tuple[np.ndarray, np.ndarray, AnnularTopology]:
    edges = sorted(_edge_uses(faces))
    midpoint_indices = {edge: len(vertices) + index for index, edge in enumerate(edges)}
    midpoints = np.asarray(
        [0.5 * (vertices[first] + vertices[second]) for first, second in edges],
        dtype=np.float64,
    )
    refined_vertices = np.vstack((vertices, midpoints))
    refined_faces = np.empty((4 * len(faces), 3), dtype=np.int64)
    for face_index, face in enumerate(faces):
        first, second, third = map(int, face)
        first_second = midpoint_indices[(min(first, second), max(first, second))]
        second_third = midpoint_indices[(min(second, third), max(second, third))]
        third_first = midpoint_indices[(min(third, first), max(third, first))]
        refined_faces[4 * face_index : 4 * face_index + 4] = (
            (first, first_second, third_first),
            (first_second, second, second_third),
            (third_first, second_third, third),
            (first_second, second_third, third_first),
        )

    def refined_loop(loop: tuple[int, ...]) -> np.ndarray:
        values: list[int] = []
        for index, first_value in enumerate(loop):
            first = int(first_value)
            second = int(loop[(index + 1) % len(loop)])
            values.extend(
                (
                    first,
                    midpoint_indices[(min(first, second), max(first, second))],
                )
            )
        return np.asarray(values, dtype=np.int64)

    try:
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
    except (RuntimeError, TypeError, ValueError) as error:
        raise UniformizationError(
            UniformizationStage.TOPOLOGY,
            f"one-to-four refinement topology failed: {error}",
        ) from error
    return refined_vertices, refined_faces, refined_topology


def _attempt_sensitivity_component(
    stage: UniformizationStage,
    operation: Callable[[], _T],
) -> tuple[_T | None, UniformizationFailureEvidence | None]:
    try:
        return _run_stage(stage, operation), None
    except UniformizationError as error:
        return None, error.evidence


def _phase_comparison_failure(
    failure: UniformizationFailureEvidence,
    *,
    prefix: str,
) -> UniformizationFailureEvidence:
    return UniformizationFailureEvidence(
        stage=UniformizationStage.SENSITIVITY,
        state=UniformizationFailureState.FAILED,
        reason=f"{prefix}{failure.reason}",
    )


def _compute_numerical_sensitivity(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    primary: AnnularUniformizationSolve,
) -> UniformizationSensitivity:
    uses = _edge_uses(faces)
    primary_edges = frozenset(
        (min(int(first), int(second)), max(int(first), int(second)))
        for first, second in zip(primary.seam_path[:-1], primary.seam_path[1:])
    )
    alternate_path, strong_search_failure = _attempt_sensitivity_component(
        UniformizationStage.SEAM,
        lambda: _find_shortest_proper_seam(
            vertices,
            faces,
            topology,
            forbidden_internal_vertices=frozenset(
                int(vertex) for vertex in primary.seam_path[1:-1]
            ),
            forbidden_edges=primary_edges,
            uses=uses,
        ),
    )
    if alternate_path is None:
        alternate_path, fallback_search_failure = _attempt_sensitivity_component(
            UniformizationStage.SEAM,
            lambda: _find_shortest_proper_seam(
                vertices,
                faces,
                topology,
                forbidden_edges=primary_edges,
                uses=uses,
            ),
        )
    else:
        fallback_search_failure = None
    alternate_modulus: float | None = None
    seam_discrepancy: float | None = None
    alternate_is_internally_disjoint: bool | None = None
    alternate_failure: UniformizationFailureEvidence | None = None
    alternate_component: UniformizationSensitivityComponent | None = None
    if alternate_path is not None:
        alternate_is_internally_disjoint = set(
            map(int, alternate_path[1:-1])
        ).isdisjoint(map(int, primary.seam_path[1:-1]))
        alternate_component, alternate_failure = _attempt_sensitivity_component(
            UniformizationStage.SENSITIVITY,
            lambda: _finalize_sensitivity_component(
                _uniformize_once(
                    vertices,
                    faces,
                    topology,
                    seam_path=alternate_path,
                    edge_uses=uses,
                ),
                vertices,
                faces,
                topology,
                embedding,
                kind=(UniformizationSensitivityComponentKind.ALTERNATE_SEAM),
                originating_primary_solve_binding_digest=(
                    primary.provenance.primary_solve_binding_digest
                ),
            ),
        )
        if alternate_component is not None:
            alternate_modulus = alternate_component.solve.modulus
            seam_discrepancy, phase_failure = _attempt_sensitivity_component(
                UniformizationStage.SENSITIVITY,
                lambda: _aligned_phase_discrepancy(
                    primary.vertex_phase,
                    alternate_component.solve.vertex_phase,
                ),
            )
            if phase_failure is not None:
                alternate_failure = _phase_comparison_failure(
                    phase_failure,
                    prefix=_ALTERNATE_PHASE_FAILURE_PREFIX,
                )
    else:
        alternate_failure = (
            fallback_search_failure
            or strong_search_failure
            or UniformizationFailureEvidence(
                stage=UniformizationStage.SEAM,
                state=UniformizationFailureState.FAILED,
                reason="no edge-distinct alternate proper seam exists",
            )
        )

    refined_modulus: float | None = None
    refined_discrepancy: float | None = None
    refined_component: UniformizationSensitivityComponent | None = None
    refined_data, refinement_failure = _attempt_sensitivity_component(
        UniformizationStage.TOPOLOGY,
        lambda: _subdivide_one_to_four(
            vertices,
            faces,
            topology,
        ),
    )
    if refined_data is not None:
        refined_vertices, refined_faces, refined_topology = refined_data

        def compute_refined_component() -> UniformizationSensitivityComponent:
            refined_embedding = validate_physical_embedding(
                refined_vertices,
                refined_faces,
                topology=refined_topology,
                minimum_vertex_disjoint_face_clearance=(
                    embedding.requested_vertex_disjoint_face_clearance
                ),
                compute_exact_vertex_disjoint_face_minimum=(
                    embedding.exact_vertex_disjoint_face_minimum_state
                    is not ExactVertexDisjointFaceMinimumState.NOT_COMPUTED
                ),
            )
            return _finalize_sensitivity_component(
                _uniformize_once(
                    refined_vertices,
                    refined_faces,
                    refined_topology,
                ),
                refined_vertices,
                refined_faces,
                refined_topology,
                refined_embedding,
                kind=UniformizationSensitivityComponentKind.REFINEMENT,
                originating_primary_solve_binding_digest=(
                    primary.provenance.primary_solve_binding_digest
                ),
            )

        refined_component, refinement_failure = _attempt_sensitivity_component(
            UniformizationStage.SENSITIVITY,
            compute_refined_component,
        )
        if refined_component is not None:
            refined_modulus = refined_component.solve.modulus
            refined_discrepancy, phase_failure = _attempt_sensitivity_component(
                UniformizationStage.SENSITIVITY,
                lambda: _aligned_phase_discrepancy(
                    primary.vertex_phase,
                    refined_component.solve.vertex_phase[: len(vertices)],
                ),
            )
            if phase_failure is not None:
                refinement_failure = _phase_comparison_failure(
                    phase_failure,
                    prefix=_REFINED_PHASE_FAILURE_PREFIX,
                )

    modulus_values = [primary.modulus]
    if alternate_modulus is not None:
        modulus_values.append(alternate_modulus)
    if refined_modulus is not None:
        modulus_values.append(refined_modulus)
    phase_components: list[float] = []
    if seam_discrepancy is not None:
        phase_components.append(seam_discrepancy)
    if refined_discrepancy is not None:
        phase_components.append(refined_discrepancy)
    complete = alternate_failure is None and refinement_failure is None
    return _make_uniformization_sensitivity(
        primary_solve_binding_digest=(primary.provenance.primary_solve_binding_digest),
        state=(
            SensitivityEvidenceState.COMPLETE
            if complete
            else SensitivityEvidenceState.INCOMPLETE
        ),
        primary_modulus_estimate=primary.modulus,
        alternate_seam_path=alternate_path,
        alternate_seam_is_internally_disjoint=(alternate_is_internally_disjoint),
        alternate_modulus_estimate=alternate_modulus,
        seam_phase_discrepancy_estimate=seam_discrepancy,
        alternate_seam_failure=alternate_failure,
        alternate_component=alternate_component,
        refined_modulus_estimate=refined_modulus,
        refined_phase_discrepancy_estimate=refined_discrepancy,
        refinement_failure=refinement_failure,
        refined_component=refined_component,
        modulus_interval_estimate=(min(modulus_values), max(modulus_values)),
        empirical_phase_sensitivity_interval_estimate=(
            0.0,
            max(phase_components, default=0.0),
        ),
    )


def _provenance_error(
    reason: UniformizationProvenanceReason,
    message: str,
) -> UniformizationError:
    return UniformizationError(
        UniformizationStage.PROVENANCE,
        message,
        provenance_reason=reason,
    )


class _MalformedUniformizationRecord(TypeError):
    """Internal marker for a structurally forged retained record."""


def _require_exact_type(value: object, expected: type, *, name: str) -> None:
    if type(value) is not expected:
        raise _MalformedUniformizationRecord(
            f"{name} must have concrete type {expected.__name__}"
        )
    if issubclass(expected, _FactoryIssuedRecord) and not (
        _is_factory_issued_record(value, expected)
    ):
        raise _MalformedUniformizationRecord(
            f"{name} must be a sealed factory-issued {expected.__name__}"
        )


def _require_exact_optional_type(
    value: object,
    expected: type,
    *,
    name: str,
) -> None:
    if value is not None:
        _require_exact_type(value, expected, name=name)


def _require_exact_tuple(
    value: object,
    item_type: type,
    *,
    name: str,
    length: int | None = None,
) -> None:
    _require_exact_type(value, tuple, name=name)
    if length is not None and len(value) != length:
        raise _MalformedUniformizationRecord(
            f"{name} must contain exactly {length} items"
        )
    for index, item in enumerate(value):
        _require_exact_type(item, item_type, name=f"{name}[{index}]")


def _require_topology_record_shell(topology: object, *, name: str) -> None:
    _require_exact_type(topology, AnnularTopology, name=name)
    for field_name in (
        "vertex_count",
        "edge_count",
        "face_count",
        "euler_characteristic",
        "boundary_edge_count",
        "boundary_loop_count",
    ):
        _require_exact_type(
            getattr(topology, field_name),
            int,
            name=f"{name}.{field_name}",
        )
    _require_exact_tuple(topology.start_loop, int, name=f"{name}.start_loop")
    _require_exact_tuple(topology.end_loop, int, name=f"{name}.end_loop")
    for field_name in ("start_cut_metadata", "end_cut_metadata"):
        metadata = getattr(topology, field_name)
        _require_exact_type(
            metadata,
            DeclaredCutMetadata,
            name=f"{name}.{field_name}",
        )
        for text_name in (
            "biological_designation",
            "selection_provenance_method",
            "location_definition",
            "uncertainty_units",
            "declared_homology_basis",
        ):
            _require_exact_type(
                getattr(metadata, text_name),
                str,
                name=f"{name}.{field_name}.{text_name}",
            )
        _require_exact_type(
            metadata.uncertainty_magnitude,
            float,
            name=f"{name}.{field_name}.uncertainty_magnitude",
        )
        _require_exact_type(
            metadata.geometry_origin,
            GeometryOrigin,
            name=f"{name}.{field_name}.geometry_origin",
        )
    _require_exact_type(
        topology.annular_wall_geometry_origin,
        GeometryOrigin,
        name=f"{name}.annular_wall_geometry_origin",
    )
    synthetic = topology.synthetic_preprocessing
    if synthetic is not None:
        _require_exact_type(
            synthetic,
            SyntheticPreprocessingMetadata,
            name=f"{name}.synthetic_preprocessing",
        )
        for field_name in (
            "face_provenance",
            "declared_metric_effect",
            "operator_policy",
            "sensitivity_analysis_reference",
        ):
            _require_exact_type(
                getattr(synthetic, field_name),
                str,
                name=f"{name}.synthetic_preprocessing.{field_name}",
            )


def _require_embedding_record_shell(embedding: object, *, name: str) -> None:
    _require_exact_type(
        embedding,
        PhysicalEmbeddingCertificate,
        name=name,
    )
    _require_topology_record_shell(
        embedding.topology,
        name=f"{name}.topology",
    )
    for field_name in (
        "vertex_count",
        "face_count",
        "triangle_candidate_pair_count",
        "boundary_segment_candidate_pair_count",
        "vertex_disjoint_face_clearance_candidate_pair_count",
        "exact_vertex_disjoint_face_minimum_candidate_pair_count",
        "exact_predicate_fallback_count",
    ):
        _require_exact_type(
            getattr(embedding, field_name),
            int,
            name=f"{name}.{field_name}",
        )
    for field_name in ("vertices_digest", "faces_digest", "topology_digest"):
        _require_exact_type(
            getattr(embedding, field_name),
            str,
            name=f"{name}.{field_name}",
        )
    for field_name in (
        "requested_vertex_disjoint_face_clearance",
        "certified_vertex_disjoint_face_separation_lower_bound",
    ):
        _require_exact_type(
            getattr(embedding, field_name),
            float,
            name=f"{name}.{field_name}",
        )
    _require_exact_type(
        embedding.vertex_disjoint_face_clearance_state,
        VertexDisjointFaceClearanceState,
        name=f"{name}.vertex_disjoint_face_clearance_state",
    )
    _require_exact_type(
        embedding.exact_vertex_disjoint_face_minimum_state,
        ExactVertexDisjointFaceMinimumState,
        name=f"{name}.exact_vertex_disjoint_face_minimum_state",
    )
    _require_exact_optional_type(
        embedding.minimum_vertex_disjoint_face_separation_squared_exact,
        Fraction,
        name=f"{name}.minimum_vertex_disjoint_face_separation_squared_exact",
    )
    _require_exact_type(
        embedding.closest_vertex_disjoint_face_pair,
        np.ndarray,
        name=f"{name}.closest_vertex_disjoint_face_pair",
    )


def _require_cut_record_shell(cut: object, *, name: str) -> None:
    _require_exact_type(cut, AnnularCutComplex, name=name)
    for field_name in (
        "cut_faces",
        "cut_to_original",
        "seam_path",
        "seam_pairs",
        "boundary_cycle",
    ):
        _require_exact_type(
            getattr(cut, field_name),
            np.ndarray,
            name=f"{name}.{field_name}",
        )
    for field_name in (
        "cut_edge_count",
        "boundary_edge_count",
        "boundary_cycle_count",
        "euler_characteristic",
    ):
        _require_exact_type(
            getattr(cut, field_name),
            int,
            name=f"{name}.{field_name}",
        )


def _require_solve_record_shell(solve: object, *, name: str) -> None:
    _require_exact_type(solve, AnnularUniformizationSolve, name=name)
    _require_topology_record_shell(solve.topology, name=f"{name}.topology")
    _require_cut_record_shell(solve.cut_complex, name=f"{name}.cut_complex")
    _require_provenance_record_structure(
        solve.provenance,
        name=f"{name}.provenance",
    )
    for field_name in (
        "harmonic_coordinate",
        "face_theta",
        "cut_vertex_theta",
        "vertex_phase",
        "signed_face_jacobians",
        "normalized_face_jacobians",
    ):
        _require_exact_type(
            getattr(solve, field_name),
            np.ndarray,
            name=f"{name}.{field_name}",
        )
    for field_name in (
        "modulus",
        "facewise_dirichlet_energy",
        "stiffness_dirichlet_energy",
        "conjugacy_residual",
        "seam_quotient_residual",
        "primal_constraint_residual",
        "kkt_residual",
        "kkt_condition_estimate",
        "kkt_backward_error",
        "kkt_forward_error_estimate",
        "seam_jump",
    ):
        _require_exact_type(
            getattr(solve, field_name),
            float,
            name=f"{name}.{field_name}",
        )
    for field_name in ("constraint_rank", "constraint_count"):
        _require_exact_type(
            getattr(solve, field_name),
            int,
            name=f"{name}.{field_name}",
        )
    _require_exact_tuple(
        solve.boundary_winding,
        float,
        name=f"{name}.boundary_winding",
        length=2,
    )
    _require_exact_type(
        solve.modulus_is_numerical_estimate,
        bool,
        name=f"{name}.modulus_is_numerical_estimate",
    )
    if solve.sensitivity is not None:
        _require_sensitivity_record_shell(
            solve.sensitivity,
            name=f"{name}.sensitivity",
        )


def _require_component_record_shell(component: object, *, name: str) -> None:
    _require_exact_type(
        component,
        UniformizationSensitivityComponent,
        name=name,
    )
    _require_exact_type(
        component.kind,
        UniformizationSensitivityComponentKind,
        name=f"{name}.kind",
    )
    for field_name in (
        "originating_primary_solve_binding_digest",
        "topology_serialization_version",
        "versioned_topology_digest",
        "uniformization_algorithm_version",
        "component_solve_content_digest",
        "component_binding_digest",
    ):
        _require_exact_type(
            getattr(component, field_name),
            str,
            name=f"{name}.{field_name}",
        )
    _require_exact_type(
        component.source_vertices,
        np.ndarray,
        name=f"{name}.source_vertices",
    )
    _require_exact_type(
        component.source_faces,
        np.ndarray,
        name=f"{name}.source_faces",
    )
    _require_topology_record_shell(
        component.topology,
        name=f"{name}.topology",
    )
    _require_embedding_record_shell(
        component.embedding,
        name=f"{name}.embedding",
    )
    _require_solve_record_shell(component.solve, name=f"{name}.solve")
    if component.solve.sensitivity is not None:
        raise _MalformedUniformizationRecord(
            f"{name}.solve must omit sensitivity evidence"
        )


def _require_sensitivity_record_shell(
    sensitivity: object,
    *,
    name: str,
) -> None:
    _require_exact_type(
        sensitivity,
        UniformizationSensitivity,
        name=name,
    )
    _require_exact_type(
        sensitivity.primary_solve_binding_digest,
        str,
        name=f"{name}.primary_solve_binding_digest",
    )
    _require_exact_type(
        sensitivity.sensitivity_binding_digest,
        str,
        name=f"{name}.sensitivity_binding_digest",
    )
    _require_exact_type(
        sensitivity.state,
        SensitivityEvidenceState,
        name=f"{name}.state",
    )
    for field_name in (
        "primary_modulus_estimate",
        "alternate_modulus_estimate",
        "seam_phase_discrepancy_estimate",
        "refined_modulus_estimate",
        "refined_phase_discrepancy_estimate",
    ):
        _require_exact_optional_type(
            getattr(sensitivity, field_name),
            float,
            name=f"{name}.{field_name}",
        )
    _require_exact_optional_type(
        sensitivity.alternate_seam_path,
        np.ndarray,
        name=f"{name}.alternate_seam_path",
    )
    _require_exact_optional_type(
        sensitivity.alternate_seam_is_internally_disjoint,
        bool,
        name=f"{name}.alternate_seam_is_internally_disjoint",
    )
    for field_name in ("alternate_seam_failure", "refinement_failure"):
        failure = getattr(sensitivity, field_name)
        if failure is not None:
            _require_exact_type(
                failure,
                UniformizationFailureEvidence,
                name=f"{name}.{field_name}",
            )
            _require_exact_type(
                failure.stage,
                UniformizationStage,
                name=f"{name}.{field_name}.stage",
            )
            _require_exact_type(
                failure.state,
                UniformizationFailureState,
                name=f"{name}.{field_name}.state",
            )
            _require_exact_type(
                failure.reason,
                str,
                name=f"{name}.{field_name}.reason",
            )
            diagnostics = failure.numerical_diagnostics
            if diagnostics is not None:
                _require_exact_type(
                    diagnostics,
                    UniformizationNumericalDiagnostics,
                    name=f"{name}.{field_name}.numerical_diagnostics",
                )
                for diagnostic_name in (
                    "condition_estimate",
                    "backward_error",
                    "forward_error_estimate",
                ):
                    _require_exact_type(
                        getattr(diagnostics, diagnostic_name),
                        float,
                        name=(
                            f"{name}.{field_name}.numerical_diagnostics."
                            f"{diagnostic_name}"
                        ),
                    )
            _require_exact_optional_type(
                failure.provenance_reason,
                UniformizationProvenanceReason,
                name=f"{name}.{field_name}.provenance_reason",
            )
    for field_name in ("alternate_component", "refined_component"):
        component = getattr(sensitivity, field_name)
        if component is not None:
            _require_component_record_shell(
                component,
                name=f"{name}.{field_name}",
            )
    _require_exact_tuple(
        sensitivity.modulus_interval_estimate,
        float,
        name=f"{name}.modulus_interval_estimate",
        length=2,
    )
    _require_exact_tuple(
        sensitivity.empirical_phase_sensitivity_interval_estimate,
        float,
        name=f"{name}.empirical_phase_sensitivity_interval_estimate",
        length=2,
    )
    _require_exact_type(
        sensitivity.values_are_numerical_estimates,
        bool,
        name=f"{name}.values_are_numerical_estimates",
    )


def _require_verifier_record_shells(
    solve: object,
    topology: object,
    embedding: object,
) -> None:
    _require_topology_record_shell(topology, name="topology")
    _require_embedding_record_shell(embedding, name="embedding")
    _require_solve_record_shell(solve, name="solve")


def _require_bytes_backed_ndarray(
    value: object,
    dtype: np.dtype,
    *,
    name: str,
) -> None:
    _require_exact_type(value, np.ndarray, name=name)
    if value.dtype != dtype:
        raise _MalformedUniformizationRecord(f"{name} must have dtype {dtype}")
    if value.flags.writeable:
        raise _MalformedUniformizationRecord(f"{name} must be read-only")
    if not value.flags.c_contiguous:
        raise _MalformedUniformizationRecord(f"{name} must be C-contiguous")
    owner: object = value
    seen: set[int] = set()
    while type(owner) is np.ndarray:
        if id(owner) in seen:
            raise _MalformedUniformizationRecord(
                f"{name} has a cyclic ndarray base chain"
            )
        seen.add(id(owner))
        if owner.flags.writeable:
            raise _MalformedUniformizationRecord(
                f"{name} has mutable ndarray backing storage"
            )
        owner = owner.base
    if type(owner) is not bytes:
        raise _MalformedUniformizationRecord(
            f"{name} must terminate in immutable bytes backing storage"
        )


def _require_declared_cut_metadata_record(
    metadata: object,
    *,
    name: str,
) -> None:
    _require_exact_type(metadata, DeclaredCutMetadata, name=name)
    for field_name in (
        "biological_designation",
        "selection_provenance_method",
        "location_definition",
        "uncertainty_units",
        "declared_homology_basis",
    ):
        _require_exact_type(
            getattr(metadata, field_name),
            str,
            name=f"{name}.{field_name}",
        )
    _require_exact_type(
        metadata.uncertainty_magnitude,
        float,
        name=f"{name}.uncertainty_magnitude",
    )
    _require_exact_type(
        metadata.geometry_origin,
        GeometryOrigin,
        name=f"{name}.geometry_origin",
    )
    DeclaredCutMetadata(
        biological_designation=metadata.biological_designation,
        selection_provenance_method=metadata.selection_provenance_method,
        location_definition=metadata.location_definition,
        uncertainty_magnitude=metadata.uncertainty_magnitude,
        uncertainty_units=metadata.uncertainty_units,
        declared_homology_basis=metadata.declared_homology_basis,
        geometry_origin=metadata.geometry_origin,
    )


def _require_synthetic_preprocessing_record(
    metadata: object,
    *,
    name: str,
) -> None:
    _require_exact_type(metadata, SyntheticPreprocessingMetadata, name=name)
    for field_name in (
        "face_provenance",
        "declared_metric_effect",
        "operator_policy",
        "sensitivity_analysis_reference",
    ):
        _require_exact_type(
            getattr(metadata, field_name),
            str,
            name=f"{name}.{field_name}",
        )
    SyntheticPreprocessingMetadata(
        face_provenance=metadata.face_provenance,
        declared_metric_effect=metadata.declared_metric_effect,
        operator_policy=metadata.operator_policy,
        sensitivity_analysis_reference=(metadata.sensitivity_analysis_reference),
    )


def _require_topology_record(topology: object, *, name: str) -> None:
    _require_exact_type(topology, AnnularTopology, name=name)
    for field_name in (
        "vertex_count",
        "edge_count",
        "face_count",
        "euler_characteristic",
        "boundary_edge_count",
        "boundary_loop_count",
    ):
        _require_exact_type(
            getattr(topology, field_name),
            int,
            name=f"{name}.{field_name}",
        )
    _require_exact_tuple(
        topology.start_loop,
        int,
        name=f"{name}.start_loop",
    )
    _require_exact_tuple(
        topology.end_loop,
        int,
        name=f"{name}.end_loop",
    )
    _require_declared_cut_metadata_record(
        topology.start_cut_metadata,
        name=f"{name}.start_cut_metadata",
    )
    _require_declared_cut_metadata_record(
        topology.end_cut_metadata,
        name=f"{name}.end_cut_metadata",
    )
    _require_exact_type(
        topology.annular_wall_geometry_origin,
        GeometryOrigin,
        name=f"{name}.annular_wall_geometry_origin",
    )
    if topology.synthetic_preprocessing is not None:
        _require_synthetic_preprocessing_record(
            topology.synthetic_preprocessing,
            name=f"{name}.synthetic_preprocessing",
        )
    AnnularTopology(
        vertex_count=topology.vertex_count,
        edge_count=topology.edge_count,
        face_count=topology.face_count,
        euler_characteristic=topology.euler_characteristic,
        boundary_edge_count=topology.boundary_edge_count,
        boundary_loop_count=topology.boundary_loop_count,
        start_loop=topology.start_loop,
        end_loop=topology.end_loop,
        start_cut_metadata=topology.start_cut_metadata,
        end_cut_metadata=topology.end_cut_metadata,
        annular_wall_geometry_origin=(topology.annular_wall_geometry_origin),
        synthetic_preprocessing=topology.synthetic_preprocessing,
        _validated_factory_token=_VALIDATED_TOPOLOGY_FACTORY_TOKEN,
    )


def _require_embedding_record(
    embedding: object,
    *,
    name: str,
) -> None:
    _require_exact_type(embedding, PhysicalEmbeddingCertificate, name=name)
    _require_topology_record(embedding.topology, name=f"{name}.topology")
    for field_name in (
        "vertex_count",
        "face_count",
        "triangle_candidate_pair_count",
        "boundary_segment_candidate_pair_count",
        "vertex_disjoint_face_clearance_candidate_pair_count",
        "exact_vertex_disjoint_face_minimum_candidate_pair_count",
        "exact_predicate_fallback_count",
    ):
        _require_exact_type(
            getattr(embedding, field_name),
            int,
            name=f"{name}.{field_name}",
        )
    for field_name in (
        "vertices_digest",
        "faces_digest",
        "topology_digest",
    ):
        _require_exact_type(
            getattr(embedding, field_name),
            str,
            name=f"{name}.{field_name}",
        )
    for field_name in (
        "requested_vertex_disjoint_face_clearance",
        "certified_vertex_disjoint_face_separation_lower_bound",
    ):
        _require_exact_type(
            getattr(embedding, field_name),
            float,
            name=f"{name}.{field_name}",
        )
    _require_exact_type(
        embedding.vertex_disjoint_face_clearance_state,
        VertexDisjointFaceClearanceState,
        name=f"{name}.vertex_disjoint_face_clearance_state",
    )
    _require_exact_type(
        embedding.exact_vertex_disjoint_face_minimum_state,
        ExactVertexDisjointFaceMinimumState,
        name=f"{name}.exact_vertex_disjoint_face_minimum_state",
    )
    _require_exact_optional_type(
        embedding.minimum_vertex_disjoint_face_separation_squared_exact,
        Fraction,
        name=(f"{name}.minimum_vertex_disjoint_face_separation_squared_exact"),
    )
    _require_bytes_backed_ndarray(
        embedding.closest_vertex_disjoint_face_pair,
        np.dtype(np.int64),
        name=f"{name}.closest_vertex_disjoint_face_pair",
    )
    PhysicalEmbeddingCertificate(
        topology=embedding.topology,
        vertex_count=embedding.vertex_count,
        face_count=embedding.face_count,
        vertices_digest=embedding.vertices_digest,
        faces_digest=embedding.faces_digest,
        topology_digest=embedding.topology_digest,
        triangle_candidate_pair_count=embedding.triangle_candidate_pair_count,
        boundary_segment_candidate_pair_count=(
            embedding.boundary_segment_candidate_pair_count
        ),
        vertex_disjoint_face_clearance_candidate_pair_count=(
            embedding.vertex_disjoint_face_clearance_candidate_pair_count
        ),
        exact_vertex_disjoint_face_minimum_candidate_pair_count=(
            embedding.exact_vertex_disjoint_face_minimum_candidate_pair_count
        ),
        exact_predicate_fallback_count=embedding.exact_predicate_fallback_count,
        requested_vertex_disjoint_face_clearance=(
            embedding.requested_vertex_disjoint_face_clearance
        ),
        vertex_disjoint_face_clearance_state=(
            embedding.vertex_disjoint_face_clearance_state
        ),
        certified_vertex_disjoint_face_separation_lower_bound=(
            embedding.certified_vertex_disjoint_face_separation_lower_bound
        ),
        exact_vertex_disjoint_face_minimum_state=(
            embedding.exact_vertex_disjoint_face_minimum_state
        ),
        minimum_vertex_disjoint_face_separation_squared_exact=(
            embedding.minimum_vertex_disjoint_face_separation_squared_exact
        ),
        closest_vertex_disjoint_face_pair=(embedding.closest_vertex_disjoint_face_pair),
        _factory_token=_EMBEDDING_FACTORY_TOKEN,
    )


def _require_cut_complex_record(cut: object, *, name: str) -> None:
    _require_exact_type(cut, AnnularCutComplex, name=name)
    for field_name in (
        "cut_faces",
        "cut_to_original",
        "seam_path",
        "seam_pairs",
        "boundary_cycle",
    ):
        _require_bytes_backed_ndarray(
            getattr(cut, field_name),
            np.dtype(np.int64),
            name=f"{name}.{field_name}",
        )
    for field_name in (
        "cut_edge_count",
        "boundary_edge_count",
        "boundary_cycle_count",
        "euler_characteristic",
    ):
        _require_exact_type(
            getattr(cut, field_name),
            int,
            name=f"{name}.{field_name}",
        )
    AnnularCutComplex(
        cut_faces=cut.cut_faces,
        cut_to_original=cut.cut_to_original,
        seam_path=cut.seam_path,
        seam_pairs=cut.seam_pairs,
        boundary_cycle=cut.boundary_cycle,
        cut_edge_count=cut.cut_edge_count,
        boundary_edge_count=cut.boundary_edge_count,
        boundary_cycle_count=cut.boundary_cycle_count,
        euler_characteristic=cut.euler_characteristic,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _require_numerical_diagnostics_record(
    diagnostics: object,
    *,
    name: str,
) -> None:
    _require_exact_type(
        diagnostics,
        UniformizationNumericalDiagnostics,
        name=name,
    )
    for field_name in (
        "condition_estimate",
        "backward_error",
        "forward_error_estimate",
    ):
        _require_exact_type(
            getattr(diagnostics, field_name),
            float,
            name=f"{name}.{field_name}",
        )
    UniformizationNumericalDiagnostics(
        condition_estimate=diagnostics.condition_estimate,
        backward_error=diagnostics.backward_error,
        forward_error_estimate=diagnostics.forward_error_estimate,
    )


def _require_failure_evidence_record(
    evidence: object,
    *,
    name: str,
) -> None:
    _require_exact_type(evidence, UniformizationFailureEvidence, name=name)
    _require_exact_type(
        evidence.stage,
        UniformizationStage,
        name=f"{name}.stage",
    )
    _require_exact_type(
        evidence.state,
        UniformizationFailureState,
        name=f"{name}.state",
    )
    _require_exact_type(evidence.reason, str, name=f"{name}.reason")
    if evidence.numerical_diagnostics is not None:
        _require_numerical_diagnostics_record(
            evidence.numerical_diagnostics,
            name=f"{name}.numerical_diagnostics",
        )
    _require_exact_optional_type(
        evidence.provenance_reason,
        UniformizationProvenanceReason,
        name=f"{name}.provenance_reason",
    )
    UniformizationFailureEvidence(
        stage=evidence.stage,
        state=evidence.state,
        reason=evidence.reason,
        numerical_diagnostics=evidence.numerical_diagnostics,
        provenance_reason=evidence.provenance_reason,
    )


def _require_provenance_record_structure(
    provenance: object,
    *,
    name: str,
) -> None:
    _require_exact_type(provenance, UniformizationProvenance, name=name)
    for field_name in (
        "native_vertices_digest",
        "native_faces_digest",
        "topology_digest",
        "topology_serialization_version",
        "versioned_topology_digest",
        "physical_embedding_digest",
        "uniformization_algorithm_version",
        "solve_content_digest",
        "primary_solve_binding_digest",
        "total_binding_digest",
    ):
        _require_exact_type(
            getattr(provenance, field_name),
            str,
            name=f"{name}.{field_name}",
        )
    _require_exact_type(
        provenance.sensitivity_evidence_state,
        SensitivityEvidenceState,
        name=f"{name}.sensitivity_evidence_state",
    )
    _require_exact_optional_type(
        provenance.sensitivity_binding_digest,
        str,
        name=f"{name}.sensitivity_binding_digest",
    )


def _require_sensitivity_component_record(
    component: object,
    *,
    expected_kind: UniformizationSensitivityComponentKind,
    name: str,
) -> None:
    _require_exact_type(
        component,
        UniformizationSensitivityComponent,
        name=name,
    )
    _require_exact_type(
        component.kind,
        UniformizationSensitivityComponentKind,
        name=f"{name}.kind",
    )
    if component.kind is not expected_kind:
        raise _MalformedUniformizationRecord(
            f"{name}.kind does not match its sensitivity field"
        )
    for field_name in (
        "originating_primary_solve_binding_digest",
        "topology_serialization_version",
        "versioned_topology_digest",
        "uniformization_algorithm_version",
        "component_solve_content_digest",
        "component_binding_digest",
    ):
        _require_exact_type(
            getattr(component, field_name),
            str,
            name=f"{name}.{field_name}",
        )
    _require_bytes_backed_ndarray(
        component.source_vertices,
        np.dtype(np.float64),
        name=f"{name}.source_vertices",
    )
    _require_bytes_backed_ndarray(
        component.source_faces,
        np.dtype(np.int64),
        name=f"{name}.source_faces",
    )
    _require_topology_record(component.topology, name=f"{name}.topology")
    _require_embedding_record(component.embedding, name=f"{name}.embedding")
    _require_exact_type(
        component.solve,
        AnnularUniformizationSolve,
        name=f"{name}.solve",
    )
    UniformizationSensitivityComponent(
        kind=component.kind,
        originating_primary_solve_binding_digest=(
            component.originating_primary_solve_binding_digest
        ),
        source_vertices=component.source_vertices,
        source_faces=component.source_faces,
        topology=component.topology,
        embedding=component.embedding,
        topology_serialization_version=(component.topology_serialization_version),
        versioned_topology_digest=component.versioned_topology_digest,
        uniformization_algorithm_version=(component.uniformization_algorithm_version),
        solve=component.solve,
        component_solve_content_digest=(component.component_solve_content_digest),
        component_binding_digest=component.component_binding_digest,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )
    if component.component_binding_digest != (
        _sensitivity_component_binding_digest(component)
    ):
        raise ValueError(f"{name}.component_binding_digest does not match its content")
    require_matching_uniformization(
        component.solve,
        component.source_vertices,
        component.source_faces,
        component.topology,
        component.embedding,
    )


def _require_sensitivity_record_structure(
    sensitivity: object,
    *,
    name: str,
) -> None:
    _require_exact_type(sensitivity, UniformizationSensitivity, name=name)
    _require_exact_type(
        sensitivity.primary_solve_binding_digest,
        str,
        name=f"{name}.primary_solve_binding_digest",
    )
    _require_exact_type(
        sensitivity.sensitivity_binding_digest,
        str,
        name=f"{name}.sensitivity_binding_digest",
    )
    _require_exact_type(
        sensitivity.state,
        SensitivityEvidenceState,
        name=f"{name}.state",
    )
    for field_name in (
        "primary_modulus_estimate",
        "alternate_modulus_estimate",
        "seam_phase_discrepancy_estimate",
        "refined_modulus_estimate",
        "refined_phase_discrepancy_estimate",
    ):
        _require_exact_optional_type(
            getattr(sensitivity, field_name),
            float,
            name=f"{name}.{field_name}",
        )
    if sensitivity.alternate_seam_path is not None:
        _require_bytes_backed_ndarray(
            sensitivity.alternate_seam_path,
            np.dtype(np.int64),
            name=f"{name}.alternate_seam_path",
        )
    _require_exact_optional_type(
        sensitivity.alternate_seam_is_internally_disjoint,
        bool,
        name=f"{name}.alternate_seam_is_internally_disjoint",
    )
    for field_name in (
        "alternate_seam_failure",
        "refinement_failure",
    ):
        evidence = getattr(sensitivity, field_name)
        if evidence is not None:
            _require_failure_evidence_record(
                evidence,
                name=f"{name}.{field_name}",
            )
    for field_name, expected_kind in (
        (
            "alternate_component",
            UniformizationSensitivityComponentKind.ALTERNATE_SEAM,
        ),
        (
            "refined_component",
            UniformizationSensitivityComponentKind.REFINEMENT,
        ),
    ):
        component = getattr(sensitivity, field_name)
        if component is not None:
            _require_sensitivity_component_record(
                component,
                expected_kind=expected_kind,
                name=f"{name}.{field_name}",
            )
    _require_exact_tuple(
        sensitivity.modulus_interval_estimate,
        float,
        name=f"{name}.modulus_interval_estimate",
        length=2,
    )
    _require_exact_tuple(
        sensitivity.empirical_phase_sensitivity_interval_estimate,
        float,
        name=f"{name}.empirical_phase_sensitivity_interval_estimate",
        length=2,
    )
    _require_exact_type(
        sensitivity.values_are_numerical_estimates,
        bool,
        name=f"{name}.values_are_numerical_estimates",
    )


def _replay_sensitivity_constructor(
    sensitivity: UniformizationSensitivity,
) -> None:
    UniformizationSensitivity(
        primary_solve_binding_digest=(sensitivity.primary_solve_binding_digest),
        state=sensitivity.state,
        primary_modulus_estimate=sensitivity.primary_modulus_estimate,
        alternate_seam_path=sensitivity.alternate_seam_path,
        alternate_seam_is_internally_disjoint=(
            sensitivity.alternate_seam_is_internally_disjoint
        ),
        alternate_modulus_estimate=sensitivity.alternate_modulus_estimate,
        seam_phase_discrepancy_estimate=(sensitivity.seam_phase_discrepancy_estimate),
        alternate_seam_failure=sensitivity.alternate_seam_failure,
        alternate_component=sensitivity.alternate_component,
        refined_modulus_estimate=sensitivity.refined_modulus_estimate,
        refined_phase_discrepancy_estimate=(
            sensitivity.refined_phase_discrepancy_estimate
        ),
        refinement_failure=sensitivity.refinement_failure,
        refined_component=sensitivity.refined_component,
        modulus_interval_estimate=sensitivity.modulus_interval_estimate,
        empirical_phase_sensitivity_interval_estimate=(
            sensitivity.empirical_phase_sensitivity_interval_estimate
        ),
        sensitivity_binding_digest=sensitivity.sensitivity_binding_digest,
        values_are_numerical_estimates=(sensitivity.values_are_numerical_estimates),
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _require_sensitivity_components_match_primary(
    primary: AnnularUniformizationSolve,
    sensitivity: UniformizationSensitivity,
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
) -> None:
    alternate_path = sensitivity.alternate_seam_path
    if alternate_path is not None:
        expected_disjointness = set(map(int, alternate_path[1:-1])).isdisjoint(
            map(int, primary.seam_path[1:-1])
        )
        if (
            sensitivity.alternate_seam_is_internally_disjoint
            is not expected_disjointness
        ):
            raise _provenance_error(
                UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                "alternate seam disjointness does not match the retained paths",
            )
    alternate = sensitivity.alternate_component
    if alternate is not None:
        if (
            not np.array_equal(alternate.source_vertices, vertices)
            or not np.array_equal(alternate.source_faces, faces)
            or _topology_digest(alternate.topology) != _topology_digest(topology)
            or _physical_embedding_digest(alternate.embedding)
            != _physical_embedding_digest(embedding)
        ):
            raise _provenance_error(
                UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                "alternate sensitivity component does not use the primary "
                "certified inputs",
            )
        stored_phase = sensitivity.seam_phase_discrepancy_estimate
        if stored_phase is not None:
            try:
                expected_phase = _aligned_phase_discrepancy(
                    primary.vertex_phase,
                    alternate.solve.vertex_phase,
                )
            except UniformizationError as error:
                raise _provenance_error(
                    UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                    "alternate phase discrepancy cannot be re-derived",
                ) from error
            if not _float64_exactly_equal(
                stored_phase,
                expected_phase,
            ):
                raise _provenance_error(
                    UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                    "alternate phase discrepancy does not match component content",
                )
    refined = sensitivity.refined_component
    if refined is not None:
        expected_vertices, expected_faces, expected_topology = _subdivide_one_to_four(
            vertices, faces, topology
        )
        if (
            not np.array_equal(refined.source_vertices, expected_vertices)
            or not np.array_equal(refined.source_faces, expected_faces)
            or _topology_digest(refined.topology) != _topology_digest(expected_topology)
        ):
            raise _provenance_error(
                UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                "refined sensitivity component does not match the certified "
                "one-to-four refinement",
            )
        stored_phase = sensitivity.refined_phase_discrepancy_estimate
        if stored_phase is not None:
            try:
                expected_phase = _aligned_phase_discrepancy(
                    primary.vertex_phase,
                    refined.solve.vertex_phase[: len(vertices)],
                )
            except UniformizationError as error:
                raise _provenance_error(
                    UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                    "refined phase discrepancy cannot be re-derived",
                ) from error
            if not _float64_exactly_equal(
                stored_phase,
                expected_phase,
            ):
                raise _provenance_error(
                    UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                    "refined phase discrepancy does not match component content",
                )


def _replay_provenance_constructor(
    provenance: UniformizationProvenance,
) -> None:
    UniformizationProvenance(
        native_vertices_digest=provenance.native_vertices_digest,
        native_faces_digest=provenance.native_faces_digest,
        topology_digest=provenance.topology_digest,
        topology_serialization_version=(provenance.topology_serialization_version),
        versioned_topology_digest=provenance.versioned_topology_digest,
        physical_embedding_digest=provenance.physical_embedding_digest,
        uniformization_algorithm_version=(provenance.uniformization_algorithm_version),
        solve_content_digest=provenance.solve_content_digest,
        primary_solve_binding_digest=(provenance.primary_solve_binding_digest),
        sensitivity_evidence_state=provenance.sensitivity_evidence_state,
        sensitivity_binding_digest=provenance.sensitivity_binding_digest,
        total_binding_digest=provenance.total_binding_digest,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def _require_solve_record_structure(
    solve: object,
    embedding: object,
    supplied_topology: object,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> None:
    _require_exact_type(solve, AnnularUniformizationSolve, name="solve")
    _require_topology_record(supplied_topology, name="topology")
    _require_topology_record(solve.topology, name="solve.topology")
    _require_embedding_record(embedding, name="embedding")
    _require_cut_complex_record(solve.cut_complex, name="solve.cut_complex")
    _require_provenance_record_structure(
        solve.provenance,
        name="solve.provenance",
    )
    array_dtypes = {
        "harmonic_coordinate": np.dtype(np.float64),
        "face_theta": np.dtype(np.float64),
        "cut_vertex_theta": np.dtype(np.float64),
        "vertex_phase": np.dtype(np.complex128),
        "signed_face_jacobians": np.dtype(np.float64),
        "normalized_face_jacobians": np.dtype(np.float64),
    }
    for field_name, dtype in array_dtypes.items():
        _require_bytes_backed_ndarray(
            getattr(solve, field_name),
            dtype,
            name=f"solve.{field_name}",
        )
    for field_name in (
        "modulus",
        "facewise_dirichlet_energy",
        "stiffness_dirichlet_energy",
        "conjugacy_residual",
        "seam_quotient_residual",
        "primal_constraint_residual",
        "kkt_residual",
        "kkt_condition_estimate",
        "kkt_backward_error",
        "kkt_forward_error_estimate",
        "seam_jump",
    ):
        _require_exact_type(
            getattr(solve, field_name),
            float,
            name=f"solve.{field_name}",
        )
    for field_name in ("constraint_rank", "constraint_count"):
        _require_exact_type(
            getattr(solve, field_name),
            int,
            name=f"solve.{field_name}",
        )
    _require_exact_tuple(
        solve.boundary_winding,
        float,
        name="solve.boundary_winding",
        length=2,
    )
    _require_exact_type(
        solve.modulus_is_numerical_estimate,
        bool,
        name="solve.modulus_is_numerical_estimate",
    )
    if solve.sensitivity is not None:
        _require_sensitivity_record_structure(
            solve.sensitivity,
            name="solve.sensitivity",
        )
        _replay_sensitivity_constructor(solve.sensitivity)
        _require_sensitivity_components_match_primary(
            solve,
            solve.sensitivity,
            vertices,
            faces,
            supplied_topology,
            embedding,
        )
    _replay_provenance_constructor(solve.provenance)
    AnnularUniformizationSolve(
        **_solve_content_values(solve),
        provenance=solve.provenance,
        sensitivity=solve.sensitivity,
        _factory_token=_UNIFORMIZATION_FACTORY_TOKEN,
    )


def require_matching_uniformization(
    solve: AnnularUniformizationSolve,
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
) -> AnnularUniformizationSolve:
    """Return ``solve`` only when every certified input and byte binding matches."""

    try:
        _require_verifier_record_shells(solve, topology, embedding)
        if type(solve) is not AnnularUniformizationSolve:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_RECORD,
                "a factory-issued AnnularUniformizationSolve is required",
            )
        if type(topology) is not AnnularTopology:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_RECORD,
                "a factory-issued AnnularTopology is required",
            )
        if type(embedding) is not PhysicalEmbeddingCertificate:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_RECORD,
                "a factory-issued PhysicalEmbeddingCertificate is required",
            )
        if type(embedding.topology) is not AnnularTopology:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_RECORD,
                "embedding topology record is malformed",
            )
        if type(solve.provenance) is not UniformizationProvenance:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_RECORD,
                "solve provenance record is malformed",
            )
        try:
            validated_vertices, validated_faces = _revalidate_topology(
                vertices,
                faces,
                topology,
            )
        except UniformizationError as error:
            raise _provenance_error(
                UniformizationProvenanceReason.INPUT_MISMATCH,
                f"native input or topology revalidation failed: {error.reason}",
            ) from error

        topology_digest = _topology_digest(topology)
        try:
            if not isinstance(embedding, PhysicalEmbeddingCertificate):
                raise TypeError(
                    "a factory-issued PhysicalEmbeddingCertificate is required"
                )
            embedding_topology_digest = _topology_digest(embedding.topology)
            if embedding_topology_digest != topology_digest:
                raise ValueError(
                    "embedding topology content differs from supplied topology"
                )
            _require_matching_certificate(
                embedding,
                validated_vertices,
                validated_faces,
                embedding.topology,
            )
        except PhysicalEmbeddingError as error:
            raise _provenance_error(
                UniformizationProvenanceReason.INPUT_MISMATCH,
                "physical embedding source binding does not match native "
                f"inputs: {error.reason.value}: {error.evidence.message}",
            ) from error
        except (AttributeError, TypeError, ValueError) as error:
            raise _provenance_error(
                UniformizationProvenanceReason.EMBEDDING_MISMATCH,
                f"physical embedding record is incompatible: {error}",
            ) from error

        provenance = solve.provenance
        digest_fields = (
            "native_vertices_digest",
            "native_faces_digest",
            "topology_digest",
            "versioned_topology_digest",
            "physical_embedding_digest",
            "solve_content_digest",
            "primary_solve_binding_digest",
            "total_binding_digest",
        )
        try:
            for name in digest_fields:
                _validated_sha256_digest(getattr(provenance, name), name=name)
            if provenance.sensitivity_binding_digest is not None:
                _validated_sha256_digest(
                    provenance.sensitivity_binding_digest,
                    name="sensitivity_binding_digest",
                )
            if solve.sensitivity is not None:
                _validated_sha256_digest(
                    solve.sensitivity.primary_solve_binding_digest,
                    name="sensitivity.primary_solve_binding_digest",
                )
                _validated_sha256_digest(
                    solve.sensitivity.sensitivity_binding_digest,
                    name="sensitivity.sensitivity_binding_digest",
                )
        except (AttributeError, TypeError, ValueError) as error:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_DIGEST,
                f"uniformization digest field is malformed: {error}",
            ) from error

        native_vertices_digest = _canonical_array_digest(
            validated_vertices,
            "<f8",
            b"physical-embedding-vertices-v1",
        )
        native_faces_digest = _canonical_array_digest(
            validated_faces,
            "<i8",
            b"physical-embedding-faces-v1",
        )
        if (
            provenance.native_vertices_digest != native_vertices_digest
            or provenance.native_faces_digest != native_faces_digest
        ):
            raise _provenance_error(
                UniformizationProvenanceReason.INPUT_MISMATCH,
                "solve was issued for different native vertex or face content",
            )
        try:
            solve_topology_digest = _topology_digest(solve.topology)
        except (AttributeError, TypeError, ValueError) as error:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_RECORD,
                f"solve topology record is malformed: {error}",
            ) from error
        if (
            provenance.topology_digest != topology_digest
            or solve_topology_digest != topology_digest
        ):
            raise _provenance_error(
                UniformizationProvenanceReason.TOPOLOGY_MISMATCH,
                "solve was issued for different topology content",
            )
        if provenance.topology_serialization_version != _TOPOLOGY_SERIALIZATION_VERSION:
            raise _provenance_error(
                UniformizationProvenanceReason.STALE_TOPOLOGY_SCHEMA,
                "solve uses a stale topology serialization schema",
            )
        versioned_topology_digest = _versioned_topology_digest(
            topology,
            serialization_version=_TOPOLOGY_SERIALIZATION_VERSION,
        )
        if provenance.versioned_topology_digest != versioned_topology_digest:
            raise _provenance_error(
                UniformizationProvenanceReason.TOPOLOGY_MISMATCH,
                "versioned solve topology binding does not match topology content",
            )
        try:
            embedding_digest = _physical_embedding_digest(embedding)
        except (AttributeError, OverflowError, TypeError, ValueError) as error:
            raise _provenance_error(
                UniformizationProvenanceReason.EMBEDDING_MISMATCH,
                f"physical embedding evidence is malformed: {error}",
            ) from error
        if provenance.physical_embedding_digest != embedding_digest:
            raise _provenance_error(
                UniformizationProvenanceReason.EMBEDDING_MISMATCH,
                "solve was issued for different physical embedding evidence",
            )
        if (
            provenance.uniformization_algorithm_version
            != _UNIFORMIZATION_ALGORITHM_VERSION
        ):
            raise _provenance_error(
                UniformizationProvenanceReason.STALE_ALGORITHM_VERSION,
                "solve uses a stale uniformization algorithm version",
            )
        try:
            content_digest = _solve_content_digest(solve)
        except (
            AttributeError,
            FloatingPointError,
            OverflowError,
            TypeError,
            ValueError,
        ) as error:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_RECORD,
                f"uniformization solve content is malformed: {error}",
            ) from error
        if provenance.solve_content_digest != content_digest:
            raise _provenance_error(
                UniformizationProvenanceReason.SOLVE_CONTENT_MISMATCH,
                "solve arrays or scalar content do not match their binding",
            )
        primary_digest = _primary_solve_binding_digest(
            native_vertices_digest=native_vertices_digest,
            native_faces_digest=native_faces_digest,
            topology_digest=topology_digest,
            topology_serialization_version=(_TOPOLOGY_SERIALIZATION_VERSION),
            versioned_topology_digest=versioned_topology_digest,
            physical_embedding_digest=embedding_digest,
            uniformization_algorithm_version=(_UNIFORMIZATION_ALGORITHM_VERSION),
            solve_content_digest=content_digest,
        )
        if provenance.primary_solve_binding_digest != primary_digest:
            raise _provenance_error(
                UniformizationProvenanceReason.SOLVE_CONTENT_MISMATCH,
                "primary solve binding does not match current content",
            )

        sensitivity_state = SensitivityEvidenceState.OMITTED
        sensitivity_digest: str | None = None
        if solve.sensitivity is not None:
            if type(solve.sensitivity) is not UniformizationSensitivity:
                raise _provenance_error(
                    UniformizationProvenanceReason.MALFORMED_RECORD,
                    "attached sensitivity record is malformed",
                )
            try:
                sensitivity_digest = _sensitivity_binding_digest(solve.sensitivity)
            except (
                AttributeError,
                FloatingPointError,
                OverflowError,
                TypeError,
                ValueError,
            ) as error:
                raise _provenance_error(
                    UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                    f"attached sensitivity evidence is malformed: {error}",
                ) from error
            sensitivity_state = solve.sensitivity.state
            if (
                solve.sensitivity.primary_solve_binding_digest != primary_digest
                or solve.sensitivity.sensitivity_binding_digest != sensitivity_digest
            ):
                raise _provenance_error(
                    UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                    "attached sensitivity does not belong to this primary solve",
                )
        total_digest = _total_solve_binding_digest(
            primary_digest,
            _TOPOLOGY_SERIALIZATION_VERSION,
            versioned_topology_digest,
            sensitivity_state,
            sensitivity_digest,
        )
        if (
            provenance.sensitivity_evidence_state is not sensitivity_state
            or provenance.sensitivity_binding_digest != sensitivity_digest
        ):
            raise _provenance_error(
                UniformizationProvenanceReason.SENSITIVITY_MISMATCH,
                "solve provenance does not match attached sensitivity evidence",
            )
        if provenance.total_binding_digest != total_digest:
            raise _provenance_error(
                UniformizationProvenanceReason.TOTAL_BINDING_MISMATCH,
                "total solve binding does not match current content",
            )
        try:
            _require_solve_record_structure(
                solve,
                embedding,
                topology,
                validated_vertices,
                validated_faces,
            )
        except (
            AttributeError,
            FloatingPointError,
            OverflowError,
            TypeError,
            ValueError,
        ) as error:
            raise _provenance_error(
                UniformizationProvenanceReason.MALFORMED_RECORD,
                f"uniformization record violates construction invariants: {error}",
            ) from error
        return solve
    except UniformizationError:
        raise
    except Exception as error:
        raise _provenance_error(
            UniformizationProvenanceReason.MALFORMED_RECORD,
            f"uniformization provenance record is malformed: {error}",
        ) from error


def uniformize_annulus(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    topology: AnnularTopology,
    embedding: PhysicalEmbeddingCertificate,
    compute_sensitivity: bool = True,
) -> AnnularUniformizationSolve:
    """Compute a certified numerical annular harmonic-conjugate coordinate.

    Positive local Jacobians are numerical orientation evidence only. This
    stage does not claim that the resulting PL map is globally injective.
    """

    if not isinstance(compute_sensitivity, bool):
        raise UniformizationError(
            UniformizationStage.INPUT,
            "input validation failed: compute_sensitivity must be boolean",
        )
    try:
        _require_matching_certificate(embedding, vertices, faces, topology)
    except PhysicalEmbeddingError as error:
        raise UniformizationError(
            UniformizationStage.EMBEDDING,
            "physical embedding prerequisite failed: "
            f"{error.reason.value}: {error.evidence.message}",
        ) from error
    validated_vertices, validated_faces = _revalidate_topology(
        vertices,
        faces,
        topology,
    )
    solve_content = _run_stage(
        UniformizationStage.SOLVE,
        lambda: _uniformize_once(
            validated_vertices,
            validated_faces,
            topology,
        ),
    )
    result = _run_stage(
        UniformizationStage.PROVENANCE,
        lambda: _finalize_primary_solve(
            solve_content,
            validated_vertices,
            validated_faces,
            topology,
            embedding,
        ),
    )
    if compute_sensitivity:
        sensitivity = _run_stage(
            UniformizationStage.SENSITIVITY,
            lambda: _compute_numerical_sensitivity(
                validated_vertices,
                validated_faces,
                topology,
                embedding,
                result,
            ),
        )
        result = _with_sensitivity(result, sensitivity)
    return result
