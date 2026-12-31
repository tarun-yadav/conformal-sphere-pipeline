"""Angular deficits used to orient a disk on the sphere."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .mesh import boundary_vertex_mask, validate_fem_mesh

BoundaryPolicy = Literal["closed", "boundary_trimmed"]


def _incident_angle_sums(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    face_angles = _face_corner_angles_from_validated(vertices, faces)
    angle_sums = np.zeros(len(vertices), dtype=np.float64)
    for corner in range(3):
        np.add.at(angle_sums, faces[:, corner], face_angles[:, corner])
    return angle_sums


def _face_corner_angles_from_validated(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    triangles = vertices[faces]
    face_angles = np.empty((len(faces), 3), dtype=np.float64)
    for corner in range(3):
        edge_a = triangles[:, (corner + 1) % 3] - triangles[:, corner]
        edge_b = triangles[:, (corner + 2) % 3] - triangles[:, corner]
        face_angles[:, corner] = np.arctan2(
            np.linalg.norm(np.cross(edge_a, edge_b), axis=1),
            np.einsum("ij,ij->i", edge_a, edge_b),
        )
    return face_angles


def angular_deficit_curvature_masses(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    boundary_policy: BoundaryPolicy,
) -> np.ndarray:
    """Return signed vertex Gaussian-curvature masses from angular deficits.

    ``closed`` requires a boundary-free mesh. ``boundary_trimmed`` retains
    ``2*pi - angle_sum`` at interior vertices and assigns exactly zero mass to
    boundary vertices. It is a boundary-vertex-exclusion convention, not an
    exact finite-resolution quadrature of all smooth ``K dA`` adjacent to the
    cut.
    """

    if boundary_policy not in {"closed", "boundary_trimmed"}:
        raise ValueError(
            "boundary_policy must be either 'closed' or 'boundary_trimmed'"
        )

    vertices, faces = validate_fem_mesh(vertices, faces)
    boundary = boundary_vertex_mask(faces, n_vertices=len(vertices))
    if boundary_policy == "closed" and np.any(boundary):
        raise ValueError("boundary_policy='closed' requires a closed mesh")
    return _angular_deficit_curvature_masses_from_validated(
        vertices,
        faces,
        boundary=boundary,
        boundary_policy=boundary_policy,
    )


def _angular_deficit_curvature_masses_from_validated(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    boundary: np.ndarray,
    boundary_policy: BoundaryPolicy,
) -> np.ndarray:
    angle_sums = _incident_angle_sums(vertices, faces)
    masses = 2.0 * np.pi - angle_sums
    if boundary_policy == "boundary_trimmed":
        masses[boundary] = 0.0
    return masses
