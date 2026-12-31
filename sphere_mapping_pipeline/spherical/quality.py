"""Geometry utilities and quality metrics on Euclidean and spherical meshes."""

from __future__ import annotations

import numpy as np


def normalize_rows(x: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Normalize each row of ``x`` to unit length."""

    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms > eps, norms, 1.0)


def face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return Euclidean triangle areas."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
