"""Oriented boundary geometry for consistently wound triangle meshes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import validate_fem_mesh


@dataclass(frozen=True)
class OrientedBoundaryEdges:
    """Directed boundary edges and their outward unit conormals."""

    edges: np.ndarray
    incident_faces: np.ndarray
    lengths: np.ndarray
    outward_conormals: np.ndarray
    vertex_mask: np.ndarray


def oriented_boundary_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> OrientedBoundaryEdges:
    """Return boundary edges directed by face winding.

    Adjacent faces must traverse every shared edge in opposite directions. For
    a boundary edge, the outward conormal is ``unit_tangent x unit_face_normal``.
    """

    vertices, faces = validate_fem_mesh(vertices, faces)
    return _oriented_boundary_edges_from_validated(vertices, faces)


def _oriented_boundary_edges_from_validated(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> OrientedBoundaryEdges:
    edge_incidence: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for face_index, (a, b, c) in enumerate(faces):
        for start, end in ((a, b), (b, c), (c, a)):
            start = int(start)
            end = int(end)
            key = (min(start, end), max(start, end))
            edge_incidence.setdefault(key, []).append((face_index, start, end))

    boundary_records: list[tuple[int, int, int]] = []
    for edge_key in sorted(edge_incidence):
        records = edge_incidence[edge_key]
        if len(records) == 2:
            _, first_start, first_end = records[0]
            _, second_start, second_end = records[1]
            if first_start != second_end or first_end != second_start:
                raise ValueError(
                    "adjacent faces have inconsistent winding across a shared edge"
                )
        else:
            boundary_records.append(records[0])

    if not boundary_records:
        return OrientedBoundaryEdges(
            edges=np.empty((0, 2), dtype=np.int64),
            incident_faces=np.empty(0, dtype=np.int64),
            lengths=np.empty(0, dtype=np.float64),
            outward_conormals=np.empty((0, 3), dtype=np.float64),
            vertex_mask=np.zeros(len(vertices), dtype=bool),
        )

    incident_faces = np.fromiter(
        (record[0] for record in boundary_records),
        dtype=np.int64,
    )
    edges = np.asarray(
        [(record[1], record[2]) for record in boundary_records],
        dtype=np.int64,
    )
    edge_vectors = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    lengths = np.linalg.norm(edge_vectors, axis=1)
    tangents = edge_vectors / lengths[:, None]

    triangles = vertices[faces[incident_faces]]
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    face_normals /= np.linalg.norm(face_normals, axis=1)[:, None]
    outward_conormals = np.cross(tangents, face_normals)
    outward_conormals /= np.linalg.norm(
        outward_conormals,
        axis=1,
    )[:, None]

    vertex_mask = np.zeros(len(vertices), dtype=bool)
    vertex_mask[edges.ravel()] = True
    return OrientedBoundaryEdges(
        edges=edges,
        incident_faces=incident_faces,
        lengths=lengths,
        outward_conormals=outward_conormals,
        vertex_mask=vertex_mask,
    )
