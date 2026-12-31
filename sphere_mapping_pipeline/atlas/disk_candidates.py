"""Positive-weight planar candidates for certified disk charts.

The construction is deliberately modest.  It produces a theorem-backed
piecewise-linear embedding candidate; an independent map certificate decides
whether the stored floating-point realization is admissible.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import warnings
from dataclasses import InitVar, dataclass, replace
from enum import Enum
from fractions import Fraction
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

try:
    from scipy import sparse
    from scipy.sparse import linalg as sparse_linalg
except ImportError:  # BFF must still retain an uncertified fallback candidate.
    sparse = None
    sparse_linalg = None

from .disk_topology import (
    DiskTopologyCertificate,
    require_matching_disk_topology,
)

if TYPE_CHECKING:
    from .disk_certificate import DiskMapCertificate

_FACTORY_TOKEN = object()
_OBJECTIVE_EVIDENCE_ULPS = 256.0


def _validate_sha256(value: object, *, name: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _finite_evidence_float(value: object, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _objective_evidence_tolerance(*values: float) -> float:
    scale = max(1.0, *(abs(value) for value in values))
    return _OBJECTIVE_EVIDENCE_ULPS * np.finfo(np.float64).eps * scale


class DiskCandidateError(RuntimeError):
    """The certified baseline hypotheses or numerical solve failed."""


class DiskProposalState(str, Enum):
    """State supplied by an optional candidate backend."""

    CANDIDATE = "candidate"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    BACKEND_FAILED = "backend_failed"
    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


class DiskCandidateDisposition(str, Enum):
    """Outcome after applying the common certification and objective gate."""

    SELECTED = "selected"
    CERTIFIED_IMPROVING_NOT_SELECTED = "certified_improving_not_selected"
    CERTIFIED_NOT_IMPROVED = "certified_not_improved"
    CERTIFICATION_FAILED = "certification_failed"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    BACKEND_FAILED = "backend_failed"
    NUMERICALLY_UNRESOLVED = "numerically_unresolved"


@dataclass(frozen=True, slots=True)
class DiskCandidateProposal:
    """One native-indexed backend proposal before independent certification."""

    backend: str
    state: DiskProposalState
    uv: np.ndarray | None
    failure: str | None
    provenance: str
    backend_version: str | None = None
    uv_sha256: str | None = None

    def __post_init__(self) -> None:
        if type(self.backend) is not str or not self.backend.strip():
            raise ValueError("proposal backend must be a nonempty string")
        if type(self.provenance) is not str or not self.provenance.strip():
            raise ValueError("proposal provenance must be a nonempty string")
        if self.backend_version is not None and (
            type(self.backend_version) is not str or not self.backend_version.strip()
        ):
            raise ValueError("proposal backend version must be nonempty when supplied")
        if self.state is DiskProposalState.CANDIDATE:
            if self.uv is None or self.failure is not None:
                raise ValueError("candidate proposal requires UV and no failure")
            raw = np.asarray(self.uv)
            if (
                raw.ndim != 2
                or raw.shape[1] != 2
                or np.iscomplexobj(raw)
                or raw.dtype.kind not in {"f", "i", "u"}
            ):
                raise ValueError("proposal UV must be a real vertex-by-two array")
            copied = _readonly_copy(raw)
            if not np.isfinite(copied).all():
                raise ValueError("proposal UV must be finite")
            digest = disk_uv_digest(copied)
            if self.uv_sha256 is not None and self.uv_sha256 != digest:
                raise ValueError("proposal UV digest does not match its array")
            object.__setattr__(self, "uv", copied)
            object.__setattr__(self, "uv_sha256", digest)
        elif self.uv is not None or self.uv_sha256 is not None or not self.failure:
            raise ValueError(
                "failed proposal requires failure evidence and no UV evidence"
            )

    @classmethod
    def candidate(
        cls,
        *,
        backend: str,
        uv: np.ndarray,
        provenance: str,
        backend_version: str | None = None,
    ) -> DiskCandidateProposal:
        """Record native-indexed (N, 2) disk coordinates from a named backend.

        The proposal constructor applies its data checks. Independent topology,
        orientation and embedding certification must still decide admissibility;
        recording a candidate is not a certificate.
        """
        return cls(
            backend=backend,
            state=DiskProposalState.CANDIDATE,
            uv=uv,
            failure=None,
            provenance=provenance,
            backend_version=backend_version,
        )

    @classmethod
    def failed(
        cls,
        *,
        backend: str,
        state: DiskProposalState,
        failure: str,
        provenance: str,
        backend_version: str | None = None,
    ) -> DiskCandidateProposal:
        """Record a backend failure without supplying substitute coordinates.

        Use a non-candidate state and retain the failure/provenance text. Passing
        CANDIDATE as the failure state raises ValueError.
        """
        if state is DiskProposalState.CANDIDATE:
            raise ValueError("failed proposal cannot use candidate state")
        return cls(
            backend=backend,
            state=state,
            uv=None,
            failure=failure,
            provenance=provenance,
            backend_version=backend_version,
        )


@dataclass(frozen=True, slots=True)
class DiskCandidateAttempt:
    """Retained evidence from one candidate under the common gate.

    Objective copies and derived improvements use a deterministic absolute
    consistency tolerance of 256 binary64 epsilons times their finite scale.
    Selection itself still uses the factory-issued certificate objectives.
    """

    backend: str
    proposal_state: DiskProposalState
    disposition: DiskCandidateDisposition
    certificate: DiskMapCertificate | None
    selection_topology_sha256: str
    baseline_objective_value: float
    selection_objective_tolerance: float
    objective_value: float | None
    improvement_from_baseline: float | None
    failure_kind: str | None
    failure: str | None
    provenance: str
    backend_version: str | None
    proposal_uv: np.ndarray | None
    proposal_uv_sha256: str | None

    def __post_init__(self) -> None:
        from .disk_certificate import DiskMapCertificate, DiskMapFailureKind

        if type(self.backend) is not str or not self.backend.strip():
            raise ValueError("attempt backend must be a nonempty string")
        if not isinstance(self.proposal_state, DiskProposalState):
            raise TypeError("proposal_state must be a DiskProposalState")
        if not isinstance(self.disposition, DiskCandidateDisposition):
            raise TypeError("disposition must be a DiskCandidateDisposition")
        if type(self.provenance) is not str or not self.provenance.strip():
            raise ValueError("attempt provenance must be a nonempty string")
        if self.backend_version is not None and (
            type(self.backend_version) is not str or not self.backend_version.strip()
        ):
            raise ValueError("attempt backend version must be nonempty when supplied")
        _validate_sha256(
            self.selection_topology_sha256,
            name="selection_topology_sha256",
        )
        baseline_objective = _finite_evidence_float(
            self.baseline_objective_value,
            name="baseline_objective_value",
        )
        if baseline_objective < 1.0:
            raise ValueError("baseline objective must be at least one")
        decision_tolerance = _finite_evidence_float(
            self.selection_objective_tolerance,
            name="selection_objective_tolerance",
        )
        if decision_tolerance < 0.0:
            raise ValueError("selection objective tolerance must be nonnegative")
        object.__setattr__(self, "baseline_objective_value", baseline_objective)
        object.__setattr__(
            self,
            "selection_objective_tolerance",
            decision_tolerance,
        )
        if self.proposal_state is DiskProposalState.CANDIDATE:
            if self.proposal_uv is None or self.proposal_uv_sha256 is None:
                raise ValueError("candidate attempt requires replayable UV evidence")
            raw = np.asarray(self.proposal_uv)
            if (
                raw.ndim != 2
                or raw.shape[1] != 2
                or np.iscomplexobj(raw)
                or raw.dtype.kind not in {"f", "i", "u"}
            ):
                raise ValueError("attempt UV must be a real vertex-by-two array")
            copied = _readonly_copy(raw)
            if not np.isfinite(copied).all():
                raise ValueError("attempt UV must be finite")
            _validate_sha256(self.proposal_uv_sha256, name="proposal_uv_sha256")
            if disk_uv_digest(copied) != self.proposal_uv_sha256:
                raise ValueError("attempt UV digest does not match its array")
            object.__setattr__(self, "proposal_uv", copied)
        elif self.proposal_uv is not None or self.proposal_uv_sha256 is not None:
            raise ValueError("failed backend attempt cannot carry proposal UV")

        if self.proposal_state is not DiskProposalState.CANDIDATE:
            expected_disposition = {
                DiskProposalState.BACKEND_UNAVAILABLE: (
                    DiskCandidateDisposition.BACKEND_UNAVAILABLE
                ),
                DiskProposalState.BACKEND_FAILED: (
                    DiskCandidateDisposition.BACKEND_FAILED
                ),
                DiskProposalState.NUMERICALLY_UNRESOLVED: (
                    DiskCandidateDisposition.NUMERICALLY_UNRESOLVED
                ),
            }[self.proposal_state]
            if self.disposition is not expected_disposition:
                raise ValueError("backend attempt disposition disagrees with its state")
            if self.certificate is not None:
                raise ValueError("failed backend attempt cannot carry a certificate")
            if (
                self.objective_value is not None
                or self.improvement_from_baseline is not None
            ):
                raise ValueError(
                    "failed backend attempt cannot carry objective evidence"
                )
            if self.failure_kind != self.proposal_state.value:
                raise ValueError(
                    "backend attempt failure kind disagrees with its state"
                )
            if type(self.failure) is not str or not self.failure:
                raise ValueError("failed backend attempt requires failure evidence")
            return

        if self.disposition is DiskCandidateDisposition.CERTIFICATION_FAILED:
            if self.certificate is not None:
                raise ValueError(
                    "certification-failed disposition cannot carry a certificate"
                )
            if (
                self.objective_value is not None
                or self.improvement_from_baseline is not None
            ):
                raise ValueError(
                    "certification-failed attempt cannot carry objective evidence"
                )
            valid_failure_kinds = {kind.value for kind in DiskMapFailureKind}
            if self.failure_kind not in valid_failure_kinds:
                raise ValueError(
                    "certification-failed attempt requires a map failure kind"
                )
            if type(self.failure) is not str or not self.failure:
                raise ValueError(
                    "certification-failed attempt requires failure evidence"
                )
            return

        certified_dispositions = {
            DiskCandidateDisposition.SELECTED,
            DiskCandidateDisposition.CERTIFIED_IMPROVING_NOT_SELECTED,
            DiskCandidateDisposition.CERTIFIED_NOT_IMPROVED,
        }
        if self.disposition not in certified_dispositions:
            raise ValueError("candidate attempt disposition is inconsistent")
        if self.certificate is None:
            raise ValueError("certified disposition requires a certificate")
        if type(self.certificate) is not DiskMapCertificate:
            raise TypeError("attempt certificate must be a DiskMapCertificate")
        self.certificate.validate_integrity()
        if self.failure_kind is not None or self.failure is not None:
            raise ValueError("certified attempt cannot carry failure evidence")
        if self.certificate.topology_sha256 != self.selection_topology_sha256:
            raise ValueError("attempt certificate does not match selection topology")
        if self.certificate.backend != self.backend:
            raise ValueError("attempt certificate does not match proposal backend")
        if self.certificate.uv_sha256 != self.proposal_uv_sha256:
            raise ValueError("attempt certificate does not match proposal UV")
        if self.objective_value is None or self.improvement_from_baseline is None:
            raise ValueError("certified attempt requires objective and improvement")
        objective = _finite_evidence_float(
            self.objective_value,
            name="objective_value",
        )
        improvement = _finite_evidence_float(
            self.improvement_from_baseline,
            name="improvement_from_baseline",
        )
        certified_objective = self.certificate.symmetric_dirichlet_mean
        objective_tolerance = _objective_evidence_tolerance(
            objective,
            certified_objective,
        )
        if not math.isclose(
            objective,
            certified_objective,
            rel_tol=0.0,
            abs_tol=objective_tolerance,
        ):
            raise ValueError("attempt objective does not match its certificate")
        expected_improvement = baseline_objective - objective
        improvement_tolerance = _objective_evidence_tolerance(
            baseline_objective,
            objective,
            improvement,
            expected_improvement,
        )
        if not math.isclose(
            improvement,
            expected_improvement,
            rel_tol=0.0,
            abs_tol=improvement_tolerance,
        ):
            raise ValueError("attempt improvement is inconsistent with its objectives")
        object.__setattr__(self, "objective_value", objective)
        object.__setattr__(self, "improvement_from_baseline", improvement)
        improving_dispositions = {
            DiskCandidateDisposition.SELECTED,
            DiskCandidateDisposition.CERTIFIED_IMPROVING_NOT_SELECTED,
        }
        is_improving = improvement > decision_tolerance
        if (self.disposition in improving_dispositions) is not is_improving:
            raise ValueError("certified attempt disposition disagrees with improvement")


@dataclass(frozen=True, slots=True)
class CertifiedDiskCandidateSelection:
    """A certified baseline plus the best strictly improving candidate."""

    selected_backend: str
    selected_uv: np.ndarray
    selected_certificate: DiskMapCertificate
    baseline_certificate: DiskMapCertificate
    attempts: tuple[DiskCandidateAttempt, ...]
    objective_name: str
    objective_tolerance: float

    def __post_init__(self) -> None:
        from .disk_certificate import DiskMapCertificate

        if type(self.selected_certificate) is not DiskMapCertificate:
            raise TypeError("selected_certificate must be a DiskMapCertificate")
        if type(self.baseline_certificate) is not DiskMapCertificate:
            raise TypeError("baseline_certificate must be a DiskMapCertificate")
        self.selected_certificate.validate_integrity()
        self.baseline_certificate.validate_integrity()
        selected = _readonly_copy(self.selected_uv)
        if disk_uv_digest(selected) != self.selected_certificate.uv_sha256:
            raise ValueError("selected UV does not match its map certificate")
        if (
            self.selected_certificate.topology_sha256
            != self.baseline_certificate.topology_sha256
        ):
            raise ValueError("selected and baseline certificates disagree on topology")
        if self.baseline_certificate.backend != "positive_weight_baseline":
            raise ValueError("baseline certificate has an unexpected backend")
        if self.selected_backend != self.selected_certificate.backend:
            raise ValueError("selected backend does not match its map certificate")
        if self.objective_name != "symmetric_dirichlet_mean":
            raise ValueError("candidate selection objective is invalid")
        objective_tolerance = _finite_evidence_float(
            self.objective_tolerance,
            name="objective_tolerance",
        )
        if objective_tolerance < 0.0:
            raise ValueError(
                "candidate objective tolerance must be finite and nonnegative"
            )
        if type(self.attempts) is not tuple or any(
            type(attempt) is not DiskCandidateAttempt for attempt in self.attempts
        ):
            raise TypeError("attempts must be a tuple of DiskCandidateAttempt records")
        baseline_objective = self.baseline_certificate.symmetric_dirichlet_mean
        for attempt in self.attempts:
            if (
                attempt.selection_topology_sha256
                != self.baseline_certificate.topology_sha256
            ):
                raise ValueError("attempt does not match selection topology")
            if attempt.selection_objective_tolerance != objective_tolerance:
                raise ValueError("attempt objective tolerance disagrees with selection")
            baseline_tolerance = _objective_evidence_tolerance(
                attempt.baseline_objective_value,
                baseline_objective,
            )
            if not math.isclose(
                attempt.baseline_objective_value,
                baseline_objective,
                rel_tol=0.0,
                abs_tol=baseline_tolerance,
            ):
                raise ValueError("attempt baseline objective disagrees with selection")
        selected_indices = tuple(
            index
            for index, attempt in enumerate(self.attempts)
            if attempt.disposition is DiskCandidateDisposition.SELECTED
        )
        improving_dispositions = {
            DiskCandidateDisposition.SELECTED,
            DiskCandidateDisposition.CERTIFIED_IMPROVING_NOT_SELECTED,
        }
        improving_indices_list: list[int] = []
        for index, attempt in enumerate(self.attempts):
            if attempt.certificate is None:
                continue
            certificate_improvement = (
                baseline_objective - attempt.certificate.symmetric_dirichlet_mean
            )
            certificate_is_improving = certificate_improvement > objective_tolerance
            if (
                attempt.disposition in improving_dispositions
            ) is not certificate_is_improving:
                raise ValueError(
                    "attempt disposition disagrees with its certificate objective"
                )
            if certificate_is_improving:
                improving_indices_list.append(index)
        improving_indices = tuple(improving_indices_list)
        baseline_selected = (
            self.selected_certificate.certificate_sha256
            == self.baseline_certificate.certificate_sha256
        )
        if baseline_selected:
            if improving_indices:
                raise ValueError(
                    "baseline selection cannot retain a certified improving attempt"
                )
        else:
            if not improving_indices:
                raise ValueError(
                    "candidate selection requires a deterministic best selected attempt"
                )

            def candidate_key(index: int) -> tuple[float, str, int]:
                attempt = self.attempts[index]
                assert attempt.certificate is not None
                return (
                    attempt.certificate.symmetric_dirichlet_mean,
                    attempt.backend,
                    index,
                )

            expected_selected_index = min(improving_indices, key=candidate_key)
            if selected_indices != (expected_selected_index,):
                raise ValueError(
                    "candidate selection must mark the deterministic best attempt "
                    "as the selected attempt"
                )
            selected_attempt = self.attempts[expected_selected_index]
            if (
                selected_attempt.proposal_state is not DiskProposalState.CANDIDATE
                or selected_attempt.backend != self.selected_backend
                or selected_attempt.certificate != self.selected_certificate
                or selected_attempt.proposal_uv_sha256
                != self.selected_certificate.uv_sha256
            ):
                raise ValueError(
                    "selected attempt does not match the selected candidate evidence"
                )
        object.__setattr__(self, "selected_uv", selected)
        object.__setattr__(self, "objective_tolerance", objective_tolerance)


def _digest_array(values: np.ndarray, *, tag: bytes) -> str:
    canonical = np.ascontiguousarray(values, dtype=np.dtype("<f8"))
    digest = hashlib.sha256()
    digest.update(tag)
    digest.update(struct.pack("<Q", canonical.ndim))
    digest.update(struct.pack(f"<{canonical.ndim}Q", *canonical.shape))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def disk_uv_digest(values: np.ndarray) -> str:
    """Return the canonical digest used to bind native-indexed disk UV arrays."""

    return _digest_array(values, tag=b"disk-candidate/uv/f64le/v1\0")


def _readonly_copy(values: np.ndarray) -> np.ndarray:
    copied = np.array(values, dtype=np.float64, order="C", copy=True)
    copied.setflags(write=False)
    return copied


@dataclass(frozen=True, slots=True)
class PositiveWeightDiskCandidate:
    """Native-indexed positive-weight disk candidate.

    Boundary phase is a deterministic geometric parameterization.  It carries
    no anatomical correspondence claim.
    """

    uv: np.ndarray
    boundary_loop: tuple[int, ...]
    boundary_phases: tuple[float, ...]
    boundary_parameterization: str
    boundary_phase_origin: str
    boundary_phase_has_anatomical_meaning: bool
    weight_scheme: str
    minimum_barycentric_weight: float
    dividing_edge_count: int
    dividing_edges_mapped_to_boundary: int
    interior_vertex_count: int
    interior_component_count: int
    all_interior_components_reach_boundary: bool
    solver_residual_max: float
    topology_sha256: str
    uv_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise TypeError(
                "PositiveWeightDiskCandidate must be created by "
                "build_positive_weight_disk_candidate"
            )
        uv = _readonly_copy(self.uv)
        if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
            raise ValueError("uv must be a finite vertex-by-two array")
        if len(self.boundary_loop) != len(self.boundary_phases):
            raise ValueError("boundary loop and phase arrays must have equal length")
        if self.boundary_parameterization not in {
            "physical_chord_length",
            "uniform_fallback",
        }:
            raise ValueError("unknown boundary parameterization")
        if self.boundary_phase_origin != "minimum_vertex_index":
            raise ValueError("boundary phase origin must preserve topology convention")
        if self.boundary_phase_has_anatomical_meaning is not False:
            raise ValueError("geometry-derived boundary phase is nonanatomical")
        if self.weight_scheme != "uniform_positive_graph":
            raise ValueError("unsupported positive-weight scheme")
        if type(self.dividing_edge_count) is not int or self.dividing_edge_count < 0:
            raise ValueError("dividing_edge_count must be a nonnegative integer")
        if self.dividing_edges_mapped_to_boundary != 0:
            raise ValueError("no dividing edge may map into the target boundary")
        if not (math.isfinite(self.minimum_barycentric_weight)):
            raise ValueError("minimum barycentric weight must be finite")
        if self.interior_vertex_count and self.minimum_barycentric_weight <= 0.0:
            raise ValueError("interior barycentric weights must be positive")
        if not math.isfinite(self.solver_residual_max) or self.solver_residual_max < 0:
            raise ValueError("solver residual must be finite and nonnegative")
        if disk_uv_digest(uv) != self.uv_sha256:
            raise ValueError("uv digest does not match the stored candidate")
        object.__setattr__(self, "uv", uv)


def _stable_edge_length(
    first: np.ndarray,
    second: np.ndarray,
    *,
    coordinate_scale: float,
) -> float:
    """Return a relative chord weight using one shared boundary scale."""

    if not math.isfinite(coordinate_scale) or coordinate_scale < 0.0:
        raise DiskCandidateError("boundary coordinate scale is not finite")
    if coordinate_scale == 0.0:
        return 0.0
    normalized_first = np.asarray(first, dtype=np.float64) / coordinate_scale
    normalized_second = np.asarray(second, dtype=np.float64) / coordinate_scale
    delta = normalized_second - normalized_first
    length = float(np.linalg.norm(delta))
    if not math.isfinite(length) or length < 0.0:
        raise DiskCandidateError("boundary chord weight is not finite")
    return length


def _boundary_phases(
    vertices: np.ndarray,
    loop: tuple[int, ...],
) -> tuple[tuple[float, ...], str]:
    boundary_vertices = np.asarray(vertices, dtype=np.float64)[
        np.asarray(loop, dtype=np.int64)
    ]
    coordinate_scale = float(np.max(np.abs(boundary_vertices)))
    lengths = np.asarray(
        [
            _stable_edge_length(
                vertices[loop[index]],
                vertices[loop[(index + 1) % len(loop)]],
                coordinate_scale=coordinate_scale,
            )
            for index in range(len(loop))
        ],
        dtype=np.float64,
    )
    maximum = float(np.max(lengths))
    method = "physical_chord_length"
    if not math.isfinite(maximum) or maximum <= 0.0:
        scaled = np.ones(len(loop), dtype=np.float64)
        total = float(len(loop))
        method = "uniform_fallback"
    else:
        scaled = lengths / maximum
        total = math.fsum(float(value) for value in scaled)
        if not math.isfinite(total) or total <= 0.0:
            scaled = np.ones(len(loop), dtype=np.float64)
            total = float(len(loop))
            method = "uniform_fallback"

    phases = [0.0]
    cumulative = 0.0
    for value in scaled[:-1]:
        cumulative = math.fsum((cumulative, float(value)))
        phases.append((2.0 * math.pi) * cumulative / total)
    if any(
        not math.isfinite(value) or value <= previous
        for previous, value in zip(phases[:-1], phases[1:], strict=True)
    ):
        phases = [2.0 * math.pi * index / len(loop) for index in range(len(loop))]
        method = "uniform_fallback"
    return tuple(phases), method


def _edges(faces: np.ndarray) -> set[tuple[int, int]]:
    result: set[tuple[int, int]] = set()
    for face in faces:
        for local in range(3):
            first = int(face[local])
            second = int(face[(local + 1) % 3])
            result.add((min(first, second), max(first, second)))
    return result


def _adjacency(faces: np.ndarray, vertex_count: int) -> list[set[int]]:
    adjacency = [set() for _ in range(vertex_count)]
    for face in faces:
        for local in range(3):
            first = int(face[local])
            second = int(face[(local + 1) % 3])
            adjacency[first].add(second)
            adjacency[second].add(first)
    return adjacency


def _dividing_edges(
    faces: np.ndarray,
    loop: tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    boundary_edges = {
        tuple(sorted((loop[index], loop[(index + 1) % len(loop)])))
        for index in range(len(loop))
    }
    boundary = set(loop)
    return tuple(
        sorted(
            edge
            for edge in _edges(faces)
            if edge[0] in boundary
            and edge[1] in boundary
            and edge not in boundary_edges
        )
    )


def _interior_components(
    adjacency: list[set[int]],
    boundary: set[int],
) -> tuple[int, bool]:
    unseen = set(range(len(adjacency))) - boundary
    count = 0
    all_reach = True
    while unseen:
        count += 1
        stack = [unseen.pop()]
        reaches = False
        while stack:
            vertex = stack.pop()
            for neighbor in adjacency[vertex]:
                if neighbor in boundary:
                    reaches = True
                elif neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        all_reach &= reaches
    return count, all_reach


def _exact_orient2d(first: np.ndarray, second: np.ndarray, third: np.ndarray) -> int:
    ax, ay = (Fraction.from_float(float(value)) for value in first)
    bx, by = (Fraction.from_float(float(value)) for value in second)
    cx, cy = (Fraction.from_float(float(value)) for value in third)
    determinant = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return 1 if determinant > 0 else -1 if determinant < 0 else 0


def _require_strict_convex_boundary(uv: np.ndarray, loop: tuple[int, ...]) -> None:
    for index in range(len(loop)):
        first = uv[loop[index - 1]]
        second = uv[loop[index]]
        third = uv[loop[(index + 1) % len(loop)]]
        if _exact_orient2d(first, second, third) <= 0:
            raise DiskCandidateError(
                "stored boundary polygon is not strictly dyadically convex"
            )


def _solve_interior(
    uv: np.ndarray,
    adjacency: list[set[int]],
    boundary: set[int],
) -> tuple[float, float]:
    interior = sorted(set(range(len(adjacency))) - boundary)
    if not interior:
        return 0.0, 1.0
    position = {vertex: index for index, vertex in enumerate(interior)}
    rows: list[int] = []
    columns: list[int] = []
    data: list[float] = []
    rhs = np.zeros((len(interior), 2), dtype=np.float64)
    minimum_weight = math.inf
    for row, vertex in enumerate(interior):
        neighbors = sorted(adjacency[vertex])
        if not neighbors:
            raise DiskCandidateError("interior vertex has no graph neighbors")
        weight = 1.0 / len(neighbors)
        minimum_weight = min(minimum_weight, weight)
        rows.append(row)
        columns.append(row)
        data.append(1.0)
        for neighbor in neighbors:
            if neighbor in position:
                rows.append(row)
                columns.append(position[neighbor])
                data.append(-weight)
            else:
                rhs[row] += weight * uv[neighbor]
    if sparse is None or sparse_linalg is None:
        matrix = np.zeros((len(interior), len(interior)), dtype=np.float64)
        np.add.at(
            matrix,
            (np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)),
            np.asarray(data, dtype=np.float64),
        )
        try:
            solution = np.linalg.solve(matrix, rhs)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise DiskCandidateError("positive-weight sparse solve failed") from exc
    else:
        matrix = sparse.csr_matrix(
            (data, (rows, columns)), shape=(len(interior), len(interior))
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", sparse_linalg.MatrixRankWarning)
            try:
                solution = sparse_linalg.spsolve(matrix, rhs)
            except (
                ArithmeticError,
                RuntimeError,
                sparse_linalg.MatrixRankWarning,
            ) as exc:
                raise DiskCandidateError("positive-weight sparse solve failed") from exc
    solution = np.asarray(solution, dtype=np.float64).reshape(len(interior), 2)
    if not np.isfinite(solution).all():
        raise DiskCandidateError(
            "positive-weight sparse solve returned nonfinite values"
        )
    uv[np.asarray(interior, dtype=np.int64)] = solution
    residual = matrix @ solution - rhs
    residual_max = float(np.max(np.abs(residual), initial=0.0))
    scale = max(1.0, float(np.max(np.abs(rhs), initial=0.0)))
    if residual_max > 512.0 * np.finfo(np.float64).eps * scale:
        raise DiskCandidateError("positive-weight sparse solve residual is too large")
    return residual_max, minimum_weight


def build_positive_weight_disk_candidate(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
) -> PositiveWeightDiskCandidate:
    """Construct the deterministic positive-weight planar baseline candidate."""

    require_matching_disk_topology(topology, vertices, faces)
    native_vertices = np.asarray(vertices, dtype=np.float64)
    native_faces = np.asarray(faces, dtype=np.int64)
    loop = topology.boundary_loop
    dividing = _dividing_edges(native_faces, loop)
    adjacency = _adjacency(native_faces, len(native_vertices))
    boundary = set(loop)
    component_count, all_reach = _interior_components(adjacency, boundary)
    if not all_reach:
        raise DiskCandidateError("an interior component does not reach the boundary")

    phases, phase_method = _boundary_phases(native_vertices, loop)
    uv = np.zeros((len(native_vertices), 2), dtype=np.float64)
    uv[np.asarray(loop, dtype=np.int64)] = np.column_stack(
        (np.cos(phases), np.sin(phases))
    )
    _require_strict_convex_boundary(uv, loop)
    residual, minimum_weight = _solve_interior(uv, adjacency, boundary)
    if not np.isfinite(uv).all():
        raise DiskCandidateError("candidate contains nonfinite coordinates")

    uv_digest = disk_uv_digest(uv)
    interior_count = len(native_vertices) - len(loop)
    return PositiveWeightDiskCandidate(
        uv=uv,
        boundary_loop=loop,
        boundary_phases=phases,
        boundary_parameterization=phase_method,
        boundary_phase_origin=topology.boundary_phase_origin,
        boundary_phase_has_anatomical_meaning=False,
        weight_scheme="uniform_positive_graph",
        minimum_barycentric_weight=(minimum_weight if interior_count else 1.0),
        dividing_edge_count=len(dividing),
        dividing_edges_mapped_to_boundary=0,
        interior_vertex_count=interior_count,
        interior_component_count=component_count,
        all_interior_components_reach_boundary=all_reach,
        solver_residual_max=residual,
        topology_sha256=topology.certificate_sha256,
        uv_sha256=uv_digest,
        _factory_token=_FACTORY_TOKEN,
    )


def _certify_disk_candidate(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    uv: np.ndarray,
    *,
    backend: str,
    maximum_candidate_pairs: int,
) -> DiskMapCertificate:
    from .disk_certificate import certify_disk_map

    return certify_disk_map(
        vertices,
        faces,
        topology,
        uv,
        backend=backend,
        maximum_candidate_pairs=maximum_candidate_pairs,
    )


def select_certified_disk_candidate(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    baseline: PositiveWeightDiskCandidate,
    proposals: tuple[DiskCandidateProposal, ...],
    *,
    maximum_candidate_pairs: int = 10_000_000,
    objective_absolute_tolerance: float = 0.0,
) -> CertifiedDiskCandidateSelection:
    """Apply one map certificate and one objective to every proposal."""

    from .disk_certificate import DiskMapCertificationError

    if type(baseline) is not PositiveWeightDiskCandidate:
        raise TypeError("baseline must have exact type PositiveWeightDiskCandidate")
    if baseline.topology_sha256 != topology.certificate_sha256:
        raise ValueError("baseline does not match the supplied topology")
    if type(proposals) is not tuple or any(
        type(proposal) is not DiskCandidateProposal for proposal in proposals
    ):
        raise TypeError("proposals must be a tuple of DiskCandidateProposal records")
    if (
        type(objective_absolute_tolerance) not in {int, float}
        or not math.isfinite(float(objective_absolute_tolerance))
        or float(objective_absolute_tolerance) < 0.0
    ):
        raise ValueError("objective_absolute_tolerance must be finite and nonnegative")

    baseline_certificate = _certify_disk_candidate(
        vertices,
        faces,
        topology,
        baseline.uv,
        backend="positive_weight_baseline",
        maximum_candidate_pairs=maximum_candidate_pairs,
    )
    baseline_objective = baseline_certificate.symmetric_dirichlet_mean
    objective_tolerance = max(
        float(objective_absolute_tolerance),
        256.0 * np.finfo(np.float64).eps * max(1.0, abs(baseline_objective)),
    )

    attempts: list[DiskCandidateAttempt] = []
    certified_candidates: list[tuple[int, np.ndarray, DiskMapCertificate]] = []
    unavailable_disposition = {
        DiskProposalState.BACKEND_UNAVAILABLE: (
            DiskCandidateDisposition.BACKEND_UNAVAILABLE
        ),
        DiskProposalState.BACKEND_FAILED: DiskCandidateDisposition.BACKEND_FAILED,
        DiskProposalState.NUMERICALLY_UNRESOLVED: (
            DiskCandidateDisposition.NUMERICALLY_UNRESOLVED
        ),
    }
    for proposal in proposals:
        if proposal.state is not DiskProposalState.CANDIDATE:
            attempts.append(
                DiskCandidateAttempt(
                    backend=proposal.backend,
                    proposal_state=proposal.state,
                    disposition=unavailable_disposition[proposal.state],
                    certificate=None,
                    selection_topology_sha256=topology.certificate_sha256,
                    baseline_objective_value=baseline_objective,
                    selection_objective_tolerance=objective_tolerance,
                    objective_value=None,
                    improvement_from_baseline=None,
                    failure_kind=proposal.state.value,
                    failure=proposal.failure,
                    provenance=proposal.provenance,
                    backend_version=proposal.backend_version,
                    proposal_uv=None,
                    proposal_uv_sha256=None,
                )
            )
            continue
        assert proposal.uv is not None
        try:
            certificate = _certify_disk_candidate(
                vertices,
                faces,
                topology,
                proposal.uv,
                backend=proposal.backend,
                maximum_candidate_pairs=maximum_candidate_pairs,
            )
        except DiskMapCertificationError as error:
            attempts.append(
                DiskCandidateAttempt(
                    backend=proposal.backend,
                    proposal_state=proposal.state,
                    disposition=DiskCandidateDisposition.CERTIFICATION_FAILED,
                    certificate=None,
                    selection_topology_sha256=topology.certificate_sha256,
                    baseline_objective_value=baseline_objective,
                    selection_objective_tolerance=objective_tolerance,
                    objective_value=None,
                    improvement_from_baseline=None,
                    failure_kind=error.kind.value,
                    failure=str(error),
                    provenance=proposal.provenance,
                    backend_version=proposal.backend_version,
                    proposal_uv=proposal.uv,
                    proposal_uv_sha256=proposal.uv_sha256,
                )
            )
            continue
        objective = certificate.symmetric_dirichlet_mean
        improvement = baseline_objective - objective
        attempts.append(
            DiskCandidateAttempt(
                backend=proposal.backend,
                proposal_state=proposal.state,
                disposition=(
                    DiskCandidateDisposition.CERTIFIED_IMPROVING_NOT_SELECTED
                    if improvement > objective_tolerance
                    else DiskCandidateDisposition.CERTIFIED_NOT_IMPROVED
                ),
                certificate=certificate,
                selection_topology_sha256=topology.certificate_sha256,
                baseline_objective_value=baseline_objective,
                selection_objective_tolerance=objective_tolerance,
                objective_value=objective,
                improvement_from_baseline=improvement,
                failure_kind=None,
                failure=None,
                provenance=proposal.provenance,
                backend_version=proposal.backend_version,
                proposal_uv=proposal.uv,
                proposal_uv_sha256=proposal.uv_sha256,
            )
        )
        if improvement > objective_tolerance:
            certified_candidates.append((len(attempts) - 1, proposal.uv, certificate))

    selected_backend = "positive_weight_baseline"
    selected_uv = baseline.uv
    selected_certificate = baseline_certificate
    if certified_candidates:
        selected_index, selected_uv, selected_certificate = min(
            certified_candidates,
            key=lambda candidate: (
                candidate[2].symmetric_dirichlet_mean,
                attempts[candidate[0]].backend,
            ),
        )
        selected_backend = attempts[selected_index].backend
        attempts[selected_index] = replace(
            attempts[selected_index],
            disposition=DiskCandidateDisposition.SELECTED,
        )

    return CertifiedDiskCandidateSelection(
        selected_backend=selected_backend,
        selected_uv=selected_uv,
        selected_certificate=selected_certificate,
        baseline_certificate=baseline_certificate,
        attempts=tuple(attempts),
        objective_name="symmetric_dirichlet_mean",
        objective_tolerance=objective_tolerance,
    )


def _proposal_provenance(**values: object) -> str:
    return json.dumps(values, sort_keys=True, separators=(",", ":"))


def _unexpected_backend_failure(
    *,
    backend: str,
    call: str,
    error: Exception,
    backend_version: str | None = None,
    **provenance: object,
) -> DiskCandidateProposal:
    exception_type = type(error).__name__
    exception_message = str(error)
    return DiskCandidateProposal.failed(
        backend=backend,
        state=DiskProposalState.BACKEND_FAILED,
        failure=f"{exception_type}: {exception_message}",
        provenance=_proposal_provenance(
            state=DiskProposalState.BACKEND_FAILED.value,
            stage="unexpected_exception",
            call=call,
            exception_type=exception_type,
            exception_message=exception_message,
            **provenance,
        ),
        backend_version=backend_version,
    )


def build_certified_conformal_disk_candidates(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    *,
    include_bff: bool = True,
    include_double_cover: bool = True,
    include_slim: bool = True,
    maximum_candidate_pairs: int = 10_000_000,
    objective_absolute_tolerance: float = 0.0,
) -> CertifiedDiskCandidateSelection:
    """Run optional conformal proposals under one certificate and objective gate."""

    from sphere_mapping_pipeline.backends.bff_disk import (
        BFFDiskState,
        build_bff_disk_candidate,
    )
    from sphere_mapping_pipeline.backends.double_cover_disk import (
        DoubleCoverDiskCandidate,
        DoubleCoverDiskState,
        build_double_cover_disk_candidate,
    )
    from sphere_mapping_pipeline.backends.libigl_slim import (
        LibiglSlimState,
        build_libigl_slim_candidate,
    )

    switches = {
        "include_bff": include_bff,
        "include_double_cover": include_double_cover,
        "include_slim": include_slim,
    }
    if any(type(value) is not bool for value in switches.values()):
        raise TypeError("candidate inclusion switches must be boolean")
    baseline = build_positive_weight_disk_candidate(vertices, faces, topology)
    proposals: list[DiskCandidateProposal] = []

    if include_bff:
        try:
            result = build_bff_disk_candidate(vertices, faces, topology)
        except Exception as error:
            proposals.append(
                _unexpected_backend_failure(
                    backend="bff_disk_clean_room",
                    call="build_bff_disk_candidate",
                    error=error,
                    backend_version="clean-room-bff-disk-v2-direct-fixed-point",
                )
            )
        else:
            if result.state is BFFDiskState.CANDIDATE:
                assert result.candidate is not None
                evidence = result.candidate.evidence
                proposals.append(
                    DiskCandidateProposal.candidate(
                        backend=result.candidate.backend,
                        uv=result.candidate.uv,
                        provenance=_proposal_provenance(
                            algorithm=evidence.algorithm,
                            algorithm_version=evidence.algorithm_version,
                            iteration_count=evidence.iteration_count,
                            maximum_iterations=evidence.maximum_iterations,
                            convergence_tolerance=evidence.convergence_tolerance,
                            final_scale_factor_change=(
                                evidence.final_scale_factor_change
                            ),
                            converged=evidence.converged,
                            baseline_conformal_objective=(
                                evidence.baseline_conformal_objective
                            ),
                            candidate_conformal_objective=(
                                evidence.candidate_conformal_objective
                            ),
                            conformal_objective_improvement=(
                                evidence.conformal_objective_improvement
                            ),
                            candidate_uv_sha256=evidence.candidate_uv_sha256,
                        ),
                        backend_version=evidence.algorithm_version,
                    )
                )
            else:
                assert result.failure is not None
                proposals.append(
                    DiskCandidateProposal.failed(
                        backend="bff_disk_clean_room",
                        state=(
                            DiskProposalState.BACKEND_UNAVAILABLE
                            if result.state is BFFDiskState.BACKEND_UNAVAILABLE
                            else DiskProposalState.NUMERICALLY_UNRESOLVED
                        ),
                        failure=result.failure.reason,
                        provenance=_proposal_provenance(
                            state=result.failure.state.value,
                            stage=result.failure.stage.value,
                            topology_sha256=result.failure.topology_sha256,
                            fallback_uv_sha256=result.failure.fallback_uv_sha256,
                        ),
                        backend_version=("clean-room-bff-disk-v2-direct-fixed-point"),
                    )
                )

    if include_double_cover:
        try:
            result = build_double_cover_disk_candidate(vertices, faces, topology)
        except Exception as error:
            proposals.append(
                _unexpected_backend_failure(
                    backend="schottky_double_lapy",
                    call="build_double_cover_disk_candidate",
                    error=error,
                )
            )
        else:
            if isinstance(result, DoubleCoverDiskCandidate):
                provenance = result.backend_provenance
                proposals.append(
                    DiskCandidateProposal.candidate(
                        backend="schottky_double_lapy",
                        uv=result.uv,
                        provenance=_proposal_provenance(
                            method_reference=provenance.disk_method_reference_doi,
                            package=provenance.package_name,
                            required_version=provenance.required_version,
                            installed_version=provenance.installed_version,
                            seam_equator_residual=result.seam_equator_residual,
                            involution_residual=result.involution_residual,
                            boundary_normalization=result.boundary_normalization,
                            second_sheet_role=result.second_sheet_role,
                            candidate_uv_sha256=result.uv_sha256,
                        ),
                        backend_version=provenance.installed_version,
                    )
                )
            else:
                provenance = result.backend_provenance
                proposals.append(
                    DiskCandidateProposal.failed(
                        backend="schottky_double_lapy",
                        state=(
                            DiskProposalState.BACKEND_UNAVAILABLE
                            if result.state is DoubleCoverDiskState.BACKEND_UNAVAILABLE
                            else DiskProposalState.NUMERICALLY_UNRESOLVED
                        ),
                        failure=result.reason,
                        provenance=_proposal_provenance(
                            state=result.state.value,
                            stage=result.stage.value,
                            exception_type=result.exception_type,
                            package=provenance.package_name,
                            required_version=provenance.required_version,
                            installed_version=provenance.installed_version,
                            seam_equator_residual=result.seam_equator_residual,
                            involution_residual=result.involution_residual,
                            initial_involution_residual=(
                                result.initial_involution_residual
                            ),
                            alignment_condition_number=(
                                "infinity"
                                if result.alignment_condition_number is not None
                                and math.isinf(result.alignment_condition_number)
                                else result.alignment_condition_number
                            ),
                        ),
                        backend_version=provenance.installed_version,
                    )
                )

    preliminary = select_certified_disk_candidate(
        vertices,
        faces,
        topology,
        baseline,
        tuple(proposals),
        maximum_candidate_pairs=maximum_candidate_pairs,
        objective_absolute_tolerance=objective_absolute_tolerance,
    )
    if not include_slim:
        return preliminary

    try:
        slim = build_libigl_slim_candidate(
            vertices,
            faces,
            topology,
            preliminary.selected_uv,
            preliminary.selected_certificate,
        )
    except Exception as error:
        proposals.append(
            _unexpected_backend_failure(
                backend="libigl_slim",
                call="build_libigl_slim_candidate",
                error=error,
                seed_backend=preliminary.selected_backend,
                seed_uv_sha256=preliminary.selected_certificate.uv_sha256,
            )
        )
    else:
        if slim.state is LibiglSlimState.CANDIDATE:
            assert slim.candidate is not None
            candidate = slim.candidate
            proposals.append(
                DiskCandidateProposal.candidate(
                    backend=candidate.backend,
                    uv=candidate.uv,
                    provenance=_proposal_provenance(
                        objective=candidate.objective,
                        iterations=candidate.iterations,
                        soft_constraint_weight=candidate.soft_constraint_weight,
                        boundary_constraint_count=(candidate.boundary_constraint_count),
                        maximum_boundary_displacement=(
                            candidate.maximum_boundary_displacement
                        ),
                        seed_uv_sha256=candidate.seed_uv_sha256,
                        candidate_uv_sha256=candidate.uv_sha256,
                    ),
                    backend_version=candidate.backend_version,
                )
            )
        else:
            proposals.append(
                DiskCandidateProposal.failed(
                    backend="libigl_slim",
                    state=(
                        DiskProposalState.BACKEND_UNAVAILABLE
                        if slim.state
                        is LibiglSlimState.BASELINE_ONLY_BACKEND_UNAVAILABLE
                        else (
                            DiskProposalState.NUMERICALLY_UNRESOLVED
                            if slim.state
                            is LibiglSlimState.BASELINE_ONLY_NUMERICALLY_UNRESOLVED
                            else DiskProposalState.BACKEND_FAILED
                        )
                    ),
                    failure=str(slim.failure),
                    provenance=_proposal_provenance(
                        state=slim.state.value,
                        seed_backend=preliminary.selected_backend,
                        seed_uv_sha256=(preliminary.selected_certificate.uv_sha256),
                    ),
                )
            )
    return select_certified_disk_candidate(
        vertices,
        faces,
        topology,
        baseline,
        tuple(proposals),
        maximum_candidate_pairs=maximum_candidate_pairs,
        objective_absolute_tolerance=objective_absolute_tolerance,
    )


__all__ = [
    "CertifiedDiskCandidateSelection",
    "DiskCandidateAttempt",
    "DiskCandidateDisposition",
    "DiskCandidateError",
    "DiskCandidateProposal",
    "DiskProposalState",
    "PositiveWeightDiskCandidate",
    "build_positive_weight_disk_candidate",
    "build_certified_conformal_disk_candidates",
    "disk_uv_digest",
    "select_certified_disk_candidate",
]
