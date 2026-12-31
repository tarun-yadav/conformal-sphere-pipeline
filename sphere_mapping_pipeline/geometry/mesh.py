"""Validation, mass, boundary, and stiffness primitives for triangle meshes."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def _validated_faces(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    raw_faces = np.asarray(faces)
    if raw_faces.ndim != 2 or raw_faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if len(raw_faces) == 0:
        raise ValueError("faces must be nonempty")
    if not np.issubdtype(raw_faces.dtype, np.integer):
        raise ValueError("faces must contain integer vertex indices")
    if n_vertices <= 0:
        raise ValueError("n_vertices must be positive")

    validated = np.asarray(raw_faces, dtype=np.int64)
    if validated.min() < 0 or validated.max() >= n_vertices:
        raise ValueError("faces contain vertex indices outside the vertex array")
    if np.any(
        (validated[:, 0] == validated[:, 1])
        | (validated[:, 1] == validated[:, 2])
        | (validated[:, 2] == validated[:, 0])
    ):
        raise ValueError("faces contain duplicate vertex indices")
    return validated


def _edge_counts(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.concatenate(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ],
        axis=0,
    )
    edges.sort(axis=1)
    return np.unique(edges, axis=0, return_counts=True)


def _reject_duplicate_faces(faces: np.ndarray) -> None:
    canonical = np.sort(faces, axis=1)
    if len(np.unique(canonical, axis=0)) != len(faces):
        raise ValueError("faces contain duplicate triangles")


def _face_twice_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
    return np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        ),
        axis=1,
    )


def _validate_vertex_links(faces: np.ndarray, n_vertices: int) -> None:
    link_edges: list[list[tuple[int, int]]] = [[] for _ in range(n_vertices)]
    for a, b, c in faces:
        link_edges[int(a)].append((int(b), int(c)))
        link_edges[int(b)].append((int(c), int(a)))
        link_edges[int(c)].append((int(a), int(b)))

    for vertex, edges in enumerate(link_edges):
        adjacency: dict[int, set[int]] = {}
        for a, b in edges:
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)

        degrees = [len(neighbors) for neighbors in adjacency.values()]
        if any(degree not in {1, 2} for degree in degrees):
            raise ValueError(f"mesh has a non-manifold vertex link at vertex {vertex}")

        start = next(iter(adjacency))
        seen = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        if len(seen) != len(adjacency):
            raise ValueError(f"mesh has a disconnected vertex link at vertex {vertex}")

        endpoint_count = sum(degree == 1 for degree in degrees)
        if endpoint_count not in {0, 2}:
            raise ValueError(
                f"mesh has an invalid boundary vertex link at vertex {vertex}"
            )


def _require_connected_vertices(faces: np.ndarray, n_vertices: int) -> None:
    parent = np.arange(n_vertices, dtype=np.int64)

    def find(vertex: int) -> int:
        root = vertex
        while int(parent[root]) != root:
            root = int(parent[root])
        while vertex != root:
            next_vertex = int(parent[vertex])
            parent[vertex] = root
            vertex = next_vertex
        return root

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for a, b, c in faces:
        union(int(a), int(b))
        union(int(b), int(c))

    root = find(0)
    if any(find(vertex) != root for vertex in range(1, n_vertices)):
        raise ValueError("FEM mesh must be connected")


def validate_fem_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a connected, finite, nondegenerate 2-manifold FEM mesh.

    The returned arrays have ``float64`` and ``int64`` dtypes. Open boundaries
    are permitted. Non-manifold edges, non-manifold vertex links, and
    unreferenced vertices are rejected because the operators in this package
    require manifold vertex neighborhoods.
    """

    raw_vertices = np.asarray(vertices)
    if raw_vertices.ndim != 2 or raw_vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if len(raw_vertices) == 0:
        raise ValueError("vertices must be nonempty")

    validated_vertices = np.asarray(raw_vertices, dtype=np.float64)
    if not np.isfinite(validated_vertices).all():
        raise ValueError("vertices must contain only finite coordinates")

    validated_faces = _validated_faces(faces, len(validated_vertices))
    _reject_duplicate_faces(validated_faces)
    if len(np.unique(validated_faces)) != len(validated_vertices):
        raise ValueError("mesh contains unreferenced vertices")

    twice_areas = _face_twice_areas(validated_vertices, validated_faces)
    if not np.isfinite(twice_areas).all() or np.any(twice_areas <= 0.0):
        raise ValueError("mesh contains degenerate or non-finite faces")

    _, counts = _edge_counts(validated_faces)
    if np.any(counts > 2):
        raise ValueError("mesh contains non-manifold edges")
    _validate_vertex_links(validated_faces, len(validated_vertices))
    _require_connected_vertices(validated_faces, len(validated_vertices))
    return validated_vertices, validated_faces


def _lumped_vertex_areas_from_validated(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    face_areas = 0.5 * _face_twice_areas(vertices, faces)
    areas = np.zeros(len(vertices), dtype=np.float64)
    for corner in range(3):
        np.add.at(areas, faces[:, corner], face_areas / 3.0)
    return areas


def boundary_vertex_mask(
    faces: np.ndarray,
    *,
    n_vertices: int | None = None,
) -> np.ndarray:
    """Return a mask of vertices incident to exactly one face across an edge."""

    raw_faces = np.asarray(faces)
    if n_vertices is None:
        if raw_faces.ndim != 2 or raw_faces.shape[1] != 3 or len(raw_faces) == 0:
            raise ValueError("faces must be a nonempty array with shape (F, 3)")
        if not np.issubdtype(raw_faces.dtype, np.integer):
            raise ValueError("faces must contain integer vertex indices")
        n_vertices = int(raw_faces.max()) + 1
    elif not isinstance(n_vertices, (int, np.integer)):
        raise ValueError("n_vertices must be an integer")

    validated_faces = _validated_faces(raw_faces, int(n_vertices))
    _reject_duplicate_faces(validated_faces)
    edges, counts = _edge_counts(validated_faces)
    if np.any(counts > 2):
        raise ValueError("mesh contains non-manifold edges")
    return _boundary_vertex_mask_from_validated(
        validated_faces,
        n_vertices=int(n_vertices),
    )


def _boundary_vertex_mask_from_validated(
    faces: np.ndarray,
    *,
    n_vertices: int,
) -> np.ndarray:
    edges, counts = _edge_counts(faces)
    mask = np.zeros(int(n_vertices), dtype=bool)
    boundary_edges = edges[counts == 1]
    if len(boundary_edges):
        mask[boundary_edges.ravel()] = True
    return mask


def _cotangent_stiffness_from_validated(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> csr_matrix:
    triangles = vertices[faces]
    twice_areas = _face_twice_areas(vertices, faces)

    cotangents = []
    for corner in range(3):
        edge_a = triangles[:, (corner + 1) % 3] - triangles[:, corner]
        edge_b = triangles[:, (corner + 2) % 3] - triangles[:, corner]
        cotangents.append(np.einsum("ij,ij->i", edge_a, edge_b) / twice_areas)

    edge_u = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    edge_v = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    weights = 0.5 * np.concatenate(cotangents)

    rows = np.concatenate([edge_u, edge_v, edge_u, edge_v])
    columns = np.concatenate([edge_u, edge_v, edge_v, edge_u])
    data = np.concatenate([weights, weights, -weights, -weights])
    stiffness = coo_matrix(
        (data, (rows, columns)),
        shape=(len(vertices), len(vertices)),
        dtype=np.float64,
    ).tocsr()
    stiffness.sum_duplicates()
    return stiffness
