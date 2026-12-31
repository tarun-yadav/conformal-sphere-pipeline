"""Mesh IO helpers for preprocessing triangle surfaces."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def _coerce_trimesh(obj) -> trimesh.Trimesh:
    if isinstance(obj, trimesh.Scene):
        # Each scene node places an instance of a possibly shared mesh.
        meshes = [mesh for mesh in obj.dump() if isinstance(mesh, trimesh.Trimesh)]
        if not meshes:
            raise ValueError("scene contains no triangle meshes")
        return trimesh.util.concatenate(meshes)
    if not isinstance(obj, trimesh.Trimesh):
        raise ValueError(f"unsupported mesh object {type(obj)!r}")
    return obj


def load_triangle_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load all triangle instances as world-space float64 vertices and int64 faces."""

    path = Path(path)
    mesh = _coerce_trimesh(trimesh.load(path, process=True))
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    finite_faces = np.isfinite(vertices[faces]).all(axis=(1, 2))
    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
    )
    area = 0.5 * np.linalg.norm(
        np.cross(
            vertices[faces[:, 1]] - vertices[faces[:, 0]],
            vertices[faces[:, 2]] - vertices[faces[:, 0]],
        ),
        axis=1,
    )
    keep = finite_faces & distinct & (area > 1e-15)
    faces = faces[keep]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(
        mesh.faces, dtype=np.int64
    )
