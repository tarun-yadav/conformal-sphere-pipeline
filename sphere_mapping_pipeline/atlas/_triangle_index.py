"""Locate physical or disk points in the triangles that carry a field."""

import numpy as np
from scipy.spatial import cKDTree


def _norm(a):
    return np.linalg.norm(a, axis=-1)


class TriangleIndex:
    """Point containment in 2D or 3D, with roundoff tolerance in source units."""

    def __init__(self, vertices, faces):
        self.origin = vertices[0]
        local = vertices - self.origin
        extent = float(np.max(np.ptp(local, axis=0)))
        if np.max(abs(vertices)) > 128 * extent:
            raise ValueError(
                "recenter the wall before point location at this precision"
            )
        self.tri = local[faces]
        centers = self.tri.mean(axis=1)
        radii = _norm(self.tri - centers[:, None]).max(axis=1)
        # Bucket by size so one large UV triangle cannot make every query global.
        sizes = np.frexp(radii)[1]
        self.groups = []
        for e in np.unique(sizes):
            ids = np.flatnonzero(sizes == e)
            self.groups.append((ids, cKDTree(centers[ids]), radii[ids].max()))
        self.tol = 256 * np.finfo(float).eps * extent

    def locate(self, points, target):
        """Interpolate only on containing triangles. Reject inconsistent sheets."""
        values = np.full((len(points), target.shape[-1]), np.nan)
        eps = 5e-11
        scale = float(np.max(np.ptp(target.reshape(-1, target.shape[-1]), axis=0)))
        for start in range(0, len(points), 4096):
            block = points[start : start + 4096] - self.origin
            for ids, tree, r in self.groups:
                candidates = tree.query_ball_point(
                    block, r + self.tol, return_sorted=True
                )
                n = np.fromiter(map(len, candidates), dtype=int, count=len(block))
                if not n.any():
                    continue
                row = np.repeat(np.arange(len(block)), n)
                idx = ids[np.concatenate(candidates).astype(np.intp)]
                tri = self.tri[idx]
                a = tri[:, 0]
                e = tri[:, 1:] - a[:, None]
                y = block[row] - a
                # Solve in the dominant coordinate plane, then check all coordinates.
                if a.shape[1] == 3:
                    drop = np.argmax(abs(np.cross(e[:, 0], e[:, 1])), axis=1)
                    cols = (drop[:, None] + [1, 2]) % 3
                    e = np.take_along_axis(e, cols[:, None, :], axis=2)
                    y = np.take_along_axis(y, cols, axis=1)
                b = np.linalg.solve(e.swapaxes(1, 2), y[..., None])[..., 0]
                bary = np.c_[1 - b.sum(1), b]
                weights = bary.clip(0, 1)
                weights /= weights.sum(1)[:, None]
                disp = np.einsum("ij,ijk->ik", weights, tri) - block[row]
                inside = (bary.min(1) >= -eps) & (_norm(disp) <= self.tol)
                if not inside.any():
                    continue
                rows = row[inside] + start
                coords = np.einsum("ij,ijk->ik", weights[inside], target[idx[inside]])
                old = values[rows]
                values[rows] = coords
                if (_norm(old - coords) > eps * scale).any() or (
                    _norm(values[rows] - coords) > eps * scale
                ).any():
                    raise ValueError("ambiguous point on distinct sheets")
        return values
