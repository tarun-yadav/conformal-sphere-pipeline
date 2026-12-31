"""Optional libigl SLIM proposal from an independently certified disk seed."""

from __future__ import annotations

import importlib
import importlib.metadata
import math
from dataclasses import dataclass
from enum import Enum
from types import ModuleType

import numpy as np

from sphere_mapping_pipeline.atlas.disk_candidates import disk_uv_digest
from sphere_mapping_pipeline.atlas.disk_certificate import DiskMapCertificate
from sphere_mapping_pipeline.atlas.disk_topology import (
    DiskTopologyCertificate,
    capture_disk_topology_source,
    require_disk_topology_source_binding,
)

_REQUIRED_LIBIGL_VERSION = "2.6.2"


class LibiglSlimState(str, Enum):
    """Terminal state of one optional SLIM proposal."""

    CANDIDATE = "candidate"
    BASELINE_ONLY_BACKEND_UNAVAILABLE = "baseline_only_backend_unavailable"
    BASELINE_ONLY_BACKEND_FAILURE = "baseline_only_backend_failure"
    BASELINE_ONLY_NUMERICALLY_UNRESOLVED = "baseline_only_numerically_unresolved"


def _readonly_uv(values: np.ndarray) -> np.ndarray:
    copied = np.array(values, dtype=np.float64, order="C", copy=True)
    copied.setflags(write=False)
    return copied


@dataclass(frozen=True, slots=True)
class LibiglSlimCandidate:
    """Native-indexed SLIM proposal that still requires map certification."""

    uv: np.ndarray
    backend: str
    backend_version: str
    objective: str
    iterations: int
    soft_constraint_weight: float
    boundary_constraint_count: int
    maximum_boundary_displacement: float
    seed_uv_sha256: str
    topology_sha256: str
    uv_sha256: str

    def __post_init__(self) -> None:
        uv = _readonly_uv(self.uv)
        if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
            raise ValueError("SLIM candidate UV must be a finite vertex-by-two array")
        if self.backend != "libigl_slim":
            raise ValueError("SLIM backend provenance is invalid")
        if type(self.backend_version) is not str or not self.backend_version:
            raise ValueError("SLIM backend version must be recorded")
        if self.objective != "symmetric_dirichlet":
            raise ValueError("SLIM objective must be symmetric Dirichlet")
        if type(self.iterations) is not int or self.iterations <= 0:
            raise ValueError("SLIM iteration count must be positive")
        if (
            not math.isfinite(self.soft_constraint_weight)
            or self.soft_constraint_weight <= 0.0
        ):
            raise ValueError("SLIM soft-constraint weight must be positive and finite")
        if (
            type(self.boundary_constraint_count) is not int
            or self.boundary_constraint_count < 3
        ):
            raise ValueError("SLIM must constrain the full disk boundary")
        if (
            not math.isfinite(self.maximum_boundary_displacement)
            or self.maximum_boundary_displacement < 0.0
        ):
            raise ValueError(
                "SLIM boundary displacement must be finite and nonnegative"
            )
        if disk_uv_digest(uv) != self.uv_sha256:
            raise ValueError("SLIM candidate digest does not match its UV array")
        object.__setattr__(self, "uv", uv)


@dataclass(frozen=True, slots=True)
class LibiglSlimResult:
    """A candidate proposal or an explicit baseline-only disposition."""

    state: LibiglSlimState
    candidate: LibiglSlimCandidate | None
    failure: str | None

    def __post_init__(self) -> None:
        if self.state is LibiglSlimState.CANDIDATE:
            if self.candidate is None or self.failure is not None:
                raise ValueError(
                    "candidate state requires one candidate and no failure"
                )
        elif self.candidate is not None or not self.failure:
            raise ValueError("baseline-only state requires failure evidence")


def _load_libigl() -> ModuleType:
    return importlib.import_module("igl")


def _libigl_version() -> str:
    return importlib.metadata.version("libigl")


def _validated_seed_uv(values: np.ndarray, vertex_count: int) -> np.ndarray:
    raw = np.asarray(values)
    if raw.shape != (vertex_count, 2):
        raise ValueError(f"seed UV must have shape ({vertex_count}, 2)")
    if np.iscomplexobj(raw) or raw.dtype.kind not in {"f", "i", "u"}:
        raise ValueError("seed UV must use a real numeric source dtype")
    source = np.array(raw, order="C", copy=True)
    if not np.isfinite(source).all():
        raise ValueError("seed UV must contain only finite coordinates")
    with np.errstate(all="ignore"):
        canonical = np.array(source, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(canonical).all():
        raise ValueError("seed UV must be representable as float64")
    if source.dtype.kind == "f":
        with np.errstate(all="ignore"):
            round_trip = canonical.astype(source.dtype)
        if not np.array_equal(round_trip, source):
            raise ValueError("seed UV must be losslessly representable as float64")
    else:
        exact_limit = 1 << 53
        if source.dtype.kind == "u":
            requires_check = source > exact_limit
        else:
            requires_check = (source < -exact_limit) | (source > exact_limit)
        for value in source[requires_check]:
            integer = int(value)
            if int(float(integer)) != integer:
                raise ValueError("seed UV must be losslessly representable as float64")
    return canonical


def _require_certified_seed(
    topology: DiskTopologyCertificate,
    seed_uv: np.ndarray,
    certificate: DiskMapCertificate,
) -> None:
    if type(certificate) is not DiskMapCertificate:
        raise TypeError("seed certificate must have exact type DiskMapCertificate")
    certificate.validate_integrity()
    if certificate.topology_sha256 != topology.certificate_sha256:
        raise ValueError("seed certificate topology digest is stale")
    if certificate.uv_sha256 != disk_uv_digest(seed_uv):
        raise ValueError("seed UV digest does not match its certificate")
    if certificate.vertex_count != topology.vertex_count:
        raise ValueError("seed certificate vertex count is stale")


def _baseline_only(
    state: LibiglSlimState,
    error: BaseException,
) -> LibiglSlimResult:
    return LibiglSlimResult(
        state=state,
        candidate=None,
        failure=f"{type(error).__name__}: {error}",
    )


def build_libigl_slim_candidate(
    vertices: np.ndarray,
    faces: np.ndarray,
    topology: DiskTopologyCertificate,
    seed_uv: np.ndarray,
    seed_certificate: DiskMapCertificate,
    *,
    iterations: int = 10,
    soft_constraint_weight: float = 1.0e8,
) -> LibiglSlimResult:
    """Optimize a certified seed without treating backend output as certified."""

    if type(iterations) is not int or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    if (
        type(soft_constraint_weight) not in {int, float}
        or not math.isfinite(float(soft_constraint_weight))
        or float(soft_constraint_weight) <= 0.0
    ):
        raise ValueError("soft_constraint_weight must be positive and finite")

    native_vertices, native_faces = capture_disk_topology_source(vertices, faces)
    require_disk_topology_source_binding(
        topology,
        native_vertices,
        native_faces,
    )
    seed = _validated_seed_uv(seed_uv, topology.vertex_count)
    _require_certified_seed(topology, seed, seed_certificate)
    if topology.vertex_count > np.iinfo(np.int32).max:
        raise ValueError("libigl backend requires int32-compatible native indices")

    try:
        backend = _load_libigl()
    except ImportError as error:
        return _baseline_only(
            LibiglSlimState.BASELINE_ONLY_BACKEND_UNAVAILABLE,
            error,
        )

    try:
        version = _libigl_version()
    except Exception as error:
        return _baseline_only(
            LibiglSlimState.BASELINE_ONLY_BACKEND_UNAVAILABLE,
            error,
        )
    if version != _REQUIRED_LIBIGL_VERSION:
        return _baseline_only(
            LibiglSlimState.BASELINE_ONLY_BACKEND_UNAVAILABLE,
            RuntimeError(
                "libigl SLIM requires "
                f"libigl=={_REQUIRED_LIBIGL_VERSION}; found {version}"
            ),
        )
    api_is_available = (
        callable(getattr(backend, "slim_precompute", None))
        and callable(getattr(backend, "slim_solve", None))
        and hasattr(getattr(backend, "MappingEnergyType", None), "SYMMETRIC_DIRICHLET")
    )
    if not api_is_available:
        return _baseline_only(
            LibiglSlimState.BASELINE_ONLY_BACKEND_FAILURE,
            RuntimeError("pinned libigl runtime does not expose the required SLIM API"),
        )

    try:
        source_vertices = np.asfortranarray(native_vertices, dtype=np.float64)
        source_faces = np.asfortranarray(native_faces, dtype=np.int32)
        initial = np.asfortranarray(seed, dtype=np.float64)
        boundary = np.ascontiguousarray(topology.boundary_loop, dtype=np.int32)
        boundary_values = np.asfortranarray(initial[boundary], dtype=np.float64)
        data = backend.slim_precompute(
            source_vertices,
            source_faces,
            initial,
            backend.MappingEnergyType.SYMMETRIC_DIRICHLET,
            boundary,
            boundary_values,
            float(soft_constraint_weight),
        )
        output = np.asarray(backend.slim_solve(data, iterations))
        if output.shape != seed.shape or not np.isfinite(output).all():
            raise ValueError("libigl returned a malformed or nonfinite UV array")
        refined = np.array(output, dtype=np.float64, order="C", copy=True)
        displacement = np.linalg.norm(refined[boundary] - seed[boundary], axis=1)
        maximum_boundary_displacement = float(np.max(displacement, initial=0.0))
        candidate = LibiglSlimCandidate(
            uv=refined,
            backend="libigl_slim",
            backend_version=version,
            objective="symmetric_dirichlet",
            iterations=iterations,
            soft_constraint_weight=float(soft_constraint_weight),
            boundary_constraint_count=len(boundary),
            maximum_boundary_displacement=maximum_boundary_displacement,
            seed_uv_sha256=seed_certificate.uv_sha256,
            topology_sha256=topology.certificate_sha256,
            uv_sha256=disk_uv_digest(refined),
        )
    except Exception as error:
        return _baseline_only(
            LibiglSlimState.BASELINE_ONLY_NUMERICALLY_UNRESOLVED,
            error,
        )
    return LibiglSlimResult(
        state=LibiglSlimState.CANDIDATE,
        candidate=candidate,
        failure=None,
    )


__all__ = [
    "LibiglSlimCandidate",
    "LibiglSlimResult",
    "LibiglSlimState",
    "build_libigl_slim_candidate",
]
