"""Cotangent stiffness, lumped mass and linear face gradients."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.sparse import csr_matrix

from .mesh import (
    _boundary_vertex_mask_from_validated,
    _cotangent_stiffness_from_validated,
    _lumped_vertex_areas_from_validated,
    validate_fem_mesh,
)


@dataclass(frozen=True)
class MarkovSignDiagnostic:
    """Entrywise sign check required by a positive discrete heat kernel."""

    tolerance: float
    tested_off_diagonal_count: int
    positive_off_diagonal_count: int
    positive_off_diagonal_fraction: float
    max_positive_off_diagonal: float

    @property
    def satisfies_markov_sign(self) -> bool:
        """Return whether every tested off-diagonal entry satisfies the sign tolerance.

        This checks the recorded stiffness sign condition only; it does not prove
        all assumptions needed for a particular heat discretization.
        """
        return self.positive_off_diagonal_count == 0


@dataclass(frozen=True)
class CotangentFEM:
    """Lumped P1 finite-element operators on a connected triangle mesh."""

    stiffness: csr_matrix
    lumped_areas: np.ndarray
    boundary_mask: np.ndarray
    total_area: float
    markov_sign: MarkovSignDiagnostic = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.stiffness, csr_matrix):
            raise ValueError("stiffness must be a CSR matrix")
        stiffness = self.stiffness.astype(np.float64, copy=True)
        stiffness.sum_duplicates()
        stiffness.sort_indices()
        if stiffness.ndim != 2 or stiffness.shape[0] != stiffness.shape[1]:
            raise ValueError("stiffness must be square")
        if not np.isfinite(stiffness.data).all():
            raise ValueError("stiffness must contain only finite values")

        n_vertices = stiffness.shape[0]
        areas = np.array(self.lumped_areas, dtype=np.float64, copy=True)
        if areas.shape != (n_vertices,):
            raise ValueError("lumped_areas must contain one value per vertex")
        if not np.isfinite(areas).all() or np.any(areas <= 0.0):
            raise ValueError("lumped_areas must be finite and strictly positive")

        boundary = np.array(self.boundary_mask, dtype=bool, copy=True)
        if boundary.shape != (n_vertices,):
            raise ValueError("boundary_mask must contain one value per vertex")

        total_area = float(self.total_area)
        if not np.isfinite(total_area) or total_area <= 0.0:
            raise ValueError("total_area must be finite and strictly positive")
        lumped_area_total = float(math.fsum(map(float, areas)))
        area_scale = max(
            total_area,
            lumped_area_total,
            np.finfo(float).tiny,
        )
        if not np.isclose(
            total_area,
            lumped_area_total,
            rtol=1e-13,
            atol=64.0 * np.finfo(float).eps * area_scale,
        ):
            raise ValueError("total_area must equal the sum of lumped_areas")

        matrix_scale = max(
            1.0,
            float(np.max(np.abs(stiffness.data))) if stiffness.nnz else 0.0,
        )
        tolerance = 128.0 * np.finfo(float).eps * matrix_scale
        asymmetry = stiffness - stiffness.T
        if asymmetry.nnz and float(np.max(np.abs(asymmetry.data))) > tolerance:
            raise ValueError("stiffness must be symmetric")
        if np.max(np.abs(np.asarray(stiffness.sum(axis=1)).ravel())) > tolerance:
            raise ValueError("stiffness rows must sum to zero")

        areas.setflags(write=False)
        boundary.setflags(write=False)
        stiffness.data.setflags(write=False)
        stiffness.indices.setflags(write=False)
        stiffness.indptr.setflags(write=False)
        object.__setattr__(self, "stiffness", stiffness)
        object.__setattr__(self, "lumped_areas", areas)
        object.__setattr__(self, "boundary_mask", boundary)
        object.__setattr__(self, "total_area", total_area)
        object.__setattr__(
            self,
            "markov_sign",
            _markov_sign_diagnostic(stiffness),
        )


def _markov_sign_diagnostic(
    stiffness: csr_matrix,
) -> MarkovSignDiagnostic:
    coo = stiffness.tocoo()
    off_diagonal = coo.data[coo.row != coo.col]
    matrix_scale = max(
        1.0,
        float(np.max(np.abs(stiffness.data))) if stiffness.nnz else 0.0,
    )
    tolerance = float(64.0 * np.finfo(np.float64).eps * matrix_scale)
    tested = off_diagonal[np.abs(off_diagonal) > tolerance]
    positive = tested[tested > tolerance]
    tested_count = int(len(tested))
    positive_count = int(len(positive))
    return MarkovSignDiagnostic(
        tolerance=tolerance,
        tested_off_diagonal_count=tested_count,
        positive_off_diagonal_count=positive_count,
        positive_off_diagonal_fraction=(
            positive_count / tested_count if tested_count else 0.0
        ),
        max_positive_off_diagonal=(float(np.max(positive)) if positive_count else 0.0),
    )


def assemble_cotangent_fem(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> CotangentFEM:
    """Assemble the positive cotangent operator with lumped vertex areas."""

    vertices, faces = validate_fem_mesh(vertices, faces)
    return _assemble_cotangent_fem_from_validated(vertices, faces)


def _assemble_cotangent_fem_from_validated(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    boundary_mask: np.ndarray | None = None,
) -> CotangentFEM:
    stiffness = _cotangent_stiffness_from_validated(vertices, faces)
    areas = _lumped_vertex_areas_from_validated(vertices, faces)
    boundary = (
        _boundary_vertex_mask_from_validated(
            faces,
            n_vertices=len(vertices),
        )
        if boundary_mask is None
        else boundary_mask
    )
    return CotangentFEM(
        stiffness=stiffness,
        lumped_areas=areas,
        boundary_mask=boundary,
        total_area=float(math.fsum(map(float, areas))),
    )


def _validated_real_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        raw_vertices = np.asarray(vertices)
    except (TypeError, ValueError) as error:
        raise ValueError("vertices must be a rectangular real numeric array") from error
    if np.iscomplexobj(raw_vertices):
        raise ValueError("vertices must contain real coordinates")
    if raw_vertices.dtype == np.dtype(bool) or not np.issubdtype(
        raw_vertices.dtype,
        np.number,
    ):
        raise ValueError("vertices must contain real numeric coordinates")
    return validate_fem_mesh(raw_vertices, faces)


def _validated_vertex_values(
    vertex_values: np.ndarray,
    *,
    n_vertices: int,
) -> np.ndarray:
    try:
        raw_values = np.asarray(vertex_values)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "vertex_values must be a rectangular real numeric array"
        ) from error
    if raw_values.shape != (n_vertices,):
        raise ValueError("vertex_values must contain one value per vertex")
    if np.iscomplexobj(raw_values):
        raise ValueError("vertex_values must be real-valued")
    if raw_values.dtype == np.dtype(bool) or not np.issubdtype(
        raw_values.dtype,
        np.number,
    ):
        raise ValueError("vertex_values must contain real numeric values")
    try:
        values = np.asarray(raw_values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("vertex_values must contain real numeric values") from error
    if not np.isfinite(values).all():
        raise ValueError("vertex_values must contain only finite values")
    return values


def p1_face_gradients(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_values: np.ndarray,
) -> np.ndarray:
    """Return the constant ambient tangent gradient on every P1 triangle.

    The result has shape ``(F, 3)`` and follows the input face order. It is
    invariant to translation, covariant under rigid rotation, and scales as
    inverse length when the geometry is uniformly dilated while nodal values
    are held fixed.
    """

    vertices, faces = _validated_real_mesh(vertices, faces)
    values = _validated_vertex_values(
        vertex_values,
        n_vertices=len(vertices),
    )
    return _p1_face_gradients_from_validated(vertices, faces, values)


def _p1_face_gradients_from_validated(
    vertices: np.ndarray,
    faces: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    triangles = vertices[faces]
    first_edges = triangles[:, 1] - triangles[:, 0]
    second_edges = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(first_edges, second_edges)
    squared_norms = np.einsum("ij,ij->i", normals, normals)
    difference_basis_gradients = np.stack(
        [
            np.cross(second_edges, normals),
            np.cross(normals, first_edges),
        ],
        axis=1,
    )
    difference_basis_gradients /= squared_norms[:, None, None]
    face_values = values[faces]
    nodal_differences = face_values[:, 1:] - face_values[:, :1]
    gradients = np.einsum(
        "fi,fij->fj",
        nodal_differences,
        difference_basis_gradients,
    )
    return gradients
