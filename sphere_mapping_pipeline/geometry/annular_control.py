"""Boundary-conditioned coordinates for an open annular surface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import spsolve

from .fem import assemble_cotangent_fem


def _readonly(values: np.ndarray) -> np.ndarray:
    array = np.array(values, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class HarmonicBoundaryCoordinate:
    """Vertex-indexed harmonic coordinate and its solve diagnostics.

    Values are dimensionless, with declared start/end boundaries fixed to
    zero/one. Extrema, boundary error, scaled interior residual and Dirichlet
    energy describe the computed solution; the record itself performs no solve.
    """

    values: np.ndarray
    minimum: float
    maximum: float
    dirichlet_residual: float
    harmonic_residual: float
    energy: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _readonly(self.values))


def harmonic_boundary_coordinate(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    start_boundary: np.ndarray,
    end_boundary: np.ndarray,
) -> HarmonicBoundaryCoordinate:
    """Solve the intrinsic Dirichlet problem ``s=0`` and ``s=1`` at the cuts."""

    fem = assemble_cotangent_fem(vertices, faces)
    count = fem.stiffness.shape[0]
    start = np.unique(np.asarray(start_boundary, dtype=np.int64))
    end = np.unique(np.asarray(end_boundary, dtype=np.int64))
    if len(start) < 3 or len(end) < 3:
        raise ValueError("each boundary loop must contain at least three vertices")
    if np.intersect1d(start, end).size:
        raise ValueError("the two labelled boundary loops must be disjoint")
    if (
        np.any(start < 0)
        or np.any(end < 0)
        or np.any(start >= count)
        or np.any(end >= count)
    ):
        raise ValueError("boundary loops contain invalid vertex indices")
    declared = np.zeros(count, dtype=bool)
    declared[start] = True
    declared[end] = True
    if np.any(declared & ~fem.boundary_mask):
        raise ValueError("declared cut vertices must lie on the mesh boundary")
    if not np.array_equal(declared, fem.boundary_mask):
        raise ValueError("the two labelled cuts must cover the full mesh boundary")

    values = np.zeros(count, dtype=np.float64)
    values[end] = 1.0
    interior = ~declared
    stiffness = fem.stiffness
    rhs = -(stiffness[interior][:, declared] @ values[declared])
    values[interior] = spsolve(stiffness[interior][:, interior], rhs)
    residual = np.asarray(stiffness @ values).ravel()
    boundary_residual = max(
        float(np.max(np.abs(values[start]))),
        float(np.max(np.abs(values[end] - 1.0))),
    )
    scale = max(1.0, float(np.max(np.abs(stiffness.data))))
    harmonic_residual = (
        float(np.max(np.abs(residual[interior]))) / scale if np.any(interior) else 0.0
    )
    return HarmonicBoundaryCoordinate(
        values=values,
        minimum=float(np.min(values)),
        maximum=float(np.max(values)),
        dirichlet_residual=boundary_residual,
        harmonic_residual=harmonic_residual,
        energy=float(values @ (stiffness @ values)),
    )
