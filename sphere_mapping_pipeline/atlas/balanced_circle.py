"""Fit a circular disk on the supplied triangles and orient its analytic lift."""

from __future__ import annotations

from dataclasses import InitVar, dataclass

import numpy as np

from ..geometry.curvature import angular_deficit_curvature_masses
from ._triangle_index import TriangleIndex
from .analytic_disk_carrier import AnalyticDiskSubdomainCarrier
from .circle_targeted import (
    CircleTargetedDiskAtlas,
    _in_closed_unit_disk,
    build_circle_targeted_disk_atlas,
)
from .curvature_meridian import (
    CurvatureMeridian,
    CurvatureMeridianError,
    _fit_from_area_batches,
    _weighted_mean,
)
from .disk_topology import capture_disk_topology_source
from .hemisphere import disk_to_hemisphere, hemisphere_to_disk

BALANCED_CIRCLE_VERSION = "balanced-circle-v1"
BALANCED_CIRCLE_NAMES = ("balanced-circle", BALANCED_CIRCLE_VERSION)


def _norm(a):
    return np.linalg.norm(a, axis=-1)


def _rule(uv, faces, area, order):
    # Tensor Gauss rule under (s,t) -> (s,(1-s)t). The Jacobian is 1-s.
    u, w = np.polynomial.legendre.leggauss(order)
    u = (u + 1) / 2
    s, t = np.meshgrid(u, u, indexing="ij")
    s, t = s.ravel(), t.ravel()
    b = np.c_[s, (1 - s) * t, (1 - s) * (1 - t)]
    weights = np.outer(w, w).ravel() * (1 - s) / 2
    chunk = max(1, 131072 // len(b))
    for start in range(0, len(area), chunk):
        sl = slice(start, start + chunk)
        pos = (b @ uv[faces[sl]]).reshape(-1, 2)
        yield disk_to_hemisphere(pos), np.outer(area[sl], weights).ravel()


def _balance(disk):
    carrier = disk.carrier
    x, f = carrier.source_vertices, carrier.source_faces
    edges = x[f[:, 1:]] - x[f[:, :1]]
    area = 0.5 * _norm(np.cross(edges[:, 0], edges[:, 1]))
    masses = angular_deficit_curvature_masses(x, f, boundary_policy="boundary_trimmed")
    vertices = disk.sphere_vertices
    axis = np.array([0.0, 0.0, 1.0])
    previous = None
    prior_order = 0
    initial = None
    for order in (3, 5, 8, 12, 16):
        samples = tuple(_rule(disk.uv, f, area, order))

        def batches(samples=samples):
            yield from samples

        if previous is None:
            # Clustered images need a start near the wall. The mean direction
            # and RMS chord length only initialize the same balance equation.
            mean = _weighted_mean(batches, np.zeros(3))
            r = float(_norm(mean))
            radius = max(0.0, 1 - np.sqrt(max(0.0, 2 * (1 - r))))
            if 0 < radius < 1:
                initial = (mean / r) * radius / np.sqrt(1 - radius**2)
        else:
            check = float(_norm(_weighted_mean(batches, np.array(previous.boost))))
        fit = _fit_from_area_batches(
            batches, vertices, masses, axis, initial_vector=initial
        )
        if previous is not None:
            shift = float(
                _norm(fit.forward(vertices) - previous.forward(vertices)).max()
            )
            if check <= 1e-9 and shift <= 1e-7:
                return previous, prior_order, order, check, shift
        previous = fit
        prior_order = order
        center = np.array(fit.boost)
        initial = center / np.sqrt(1 - center @ center)
        del samples
    raise CurvatureMeridianError("area balance unresolved under quadrature refinement")


def _points(values):
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != 3 or np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError("expected finite real points of shape (n, 3)")
    return np.asarray(a, dtype=float)


_TOKEN = object()


@dataclass(frozen=True, slots=True)
class BalancedCircle:
    """Continuous chart on the lifted polygon. Uncovered queries return NaN rows."""

    disk: CircleTargetedDiskAtlas
    placement: CurvatureMeridian
    order: int
    check_order: int
    check_mean: float
    max_vertex_shift: float

    _owner: InitVar[object]

    def __post_init__(self, _owner):
        if _owner is not _TOKEN:
            raise TypeError("use fit_balanced_circle to bind the frame to its disk")

    @property
    def native(self) -> AnalyticDiskSubdomainCarrier:
        """The certified disk uses the original vertex and face indices."""
        return self.disk.carrier

    def at_xyz(self, points: np.ndarray) -> np.ndarray:
        """Return sphere directions at physical points on this exact wall in its stored pose."""
        p = _points(points)
        c = self.native
        uv = TriangleIndex(c.source_vertices, c.source_faces).locate(
            p, c.uv[c.source_faces]
        )
        ok = np.isfinite(uv).all(1)
        result = np.full_like(p, np.nan)
        if ok.any():
            # Convex interpolation at a rim vertex can round out of the disk.
            # Only repair a few ulps after containment in a physical triangle.
            for i in np.flatnonzero(ok & (_norm(uv) >= 1 - 8 * np.finfo(float).eps)):
                for _ in range(8):
                    if _in_closed_unit_disk(uv[i]):
                        break
                    uv[i] = np.nextafter(uv[i], 0.0)
                else:
                    raise ArithmeticError("interpolation escaped the certified disk")
            result[ok] = self.placement.forward(disk_to_hemisphere(uv[ok]))
        return result

    def xyz_at(self, directions: np.ndarray) -> np.ndarray:
        """Return wall positions only inside the original chordal UV support."""
        q = _points(directions)
        if np.any(abs(_norm(q) - 1) > 1e-10):
            raise ValueError("expected unit directions")
        q = q / _norm(q)[:, None]
        result = np.full_like(q, np.nan)
        keep = q[:, 2] >= self.placement.rim_height - 1e-12
        if keep.any():
            raw = self.placement.inverse(q[keep])
            raw[:, 2] = np.maximum(0.0, raw[:, 2])
            uv = hemisphere_to_disk(raw, tolerance=1e-9)
            c = self.native
            result[keep] = TriangleIndex(c.uv, c.source_faces).locate(
                uv, c.source_vertices[c.source_faces]
            )
        return result


def fit_balanced_circle(
    vertices: np.ndarray, faces: np.ndarray, *, as_sampled: bool = True
) -> BalancedCircle:
    """Fit and orient a one-rim wall using all supplied triangles.

    The fixed ten boundary updates precede the harmonic disk solve. The
    disk must pass certification, the area balance must survive a finer
    quadrature, and curvature must identify a longitude. Any failure stops
    the fit. Refitting after remeshing can change the coordinates.

    Existing calls with as_sampled=True remain valid. Explicit requests
    for the retired facet reconstruction raise an error.
    """
    if type(as_sampled) is not bool:
        raise TypeError("as_sampled must be a boolean")
    if not as_sampled:
        raise ValueError("facet reconstruction has been retired")
    x, f = capture_disk_topology_source(vertices, faces)
    disk = build_circle_targeted_disk_atlas(x, f, maximum_bff_iterations=10)
    return BalancedCircle(disk, *_balance(disk), _TOKEN)
