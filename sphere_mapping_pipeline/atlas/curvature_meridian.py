"""Physical-area centering and curvature longitude on a circular sphere cap."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import root

from .hemisphere import _validated_points, hemisphere_to_disk


_MINIMUM_CUE = 1e-8
_CENTER_TOLERANCE = 1e-10
_CAP_ROUNDING_TOLERANCE = 1e-12

_AreaBatches = Callable[[], Iterable[tuple[np.ndarray, np.ndarray]]]


class CurvatureMeridianError(ValueError):
    """The supplied wall or quadrature could not determine a usable orientation."""


def _sphere_points(values: np.ndarray, *, name: str) -> np.ndarray:
    points = _validated_points(values, coordinate_count=3, name=name)
    norms_squared = np.einsum("...i,...i->...", points, points)
    if np.any(np.abs(norms_squared - 1.0) > 1e-10):
        raise ValueError(f"{name} must lie on the unit sphere")
    return points


def _boost(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    difference = points - center
    scale = (1.0 - center @ center) / np.einsum(
        "...i,...i->...", difference, difference
    )
    return scale[..., None] * difference - center


@dataclass(frozen=True, slots=True)
class CurvatureMeridian:
    """Möbius placement of a spherical cap in a frame with north on +z.

    Apply the boost to the source sphere point, then right-multiply by
    the proper rotation `frame`. The enclosing cap has z >= `rim_height`.
    For a polygonal disk, also check the original triangle support.
    Strength is the length of the transverse curvature moment divided
    by the sum of absolute native curvature masses.
    """

    boost: tuple[float, ...]
    frame: tuple[tuple[float, ...], ...]
    source_rim_normal: tuple[float, ...]
    source_rim_height: float
    rim_height: float
    strength: float
    absolute_curvature_mass: float
    center_residual: float

    def forward(self, points: np.ndarray) -> np.ndarray:
        """Place source unit sphere points of shape (..., 3) in this frame."""
        source = _sphere_points(points, name="source sphere points")
        return _boost(source, np.asarray(self.boost)) @ np.asarray(self.frame)

    def inverse(self, points: np.ndarray) -> np.ndarray:
        """Undo the placement on unit sphere points of shape (..., 3)."""
        oriented = _sphere_points(points, name="oriented sphere points")
        return _boost(oriented @ np.asarray(self.frame).T, -np.asarray(self.boost))

    def to_disk(self, points: np.ndarray) -> np.ndarray:
        """Invert a northern-hemisphere carrier from its placed spherical cap.

        Use with a source whose rim is the equator and whose wall is north
        of it. Allow a 1e-12 unit-sphere rounding band at the rim. Reject
        queries outside the cap beyond that band.
        """
        if self.source_rim_normal != (0.0, 0.0, 1.0) or self.source_rim_height != 0.0:
            raise ValueError("disk inversion requires a northern hemisphere source")
        oriented = _sphere_points(points, name="oriented sphere points")
        if np.any(oriented[..., 2] < self.rim_height - _CAP_ROUNDING_TOLERANCE):
            raise ValueError("query lies outside the oriented wall cap")
        source = self.inverse(oriented)
        source[..., 2] = np.maximum(source[..., 2], 0.0)
        return hemisphere_to_disk(source)


def fit_curvature_meridian(
    area_points: np.ndarray,
    area_weights: np.ndarray,
    curvature_points: np.ndarray,
    curvature_masses: np.ndarray,
    rim_normal: np.ndarray,
    *,
    rim_height: float = 0.0,
    centering_mask: np.ndarray | None = None,
) -> CurvatureMeridian:
    """Fit the curvature meridian of a wall mapped to a round spherical cap.

    Inputs are (N, 3) unit sphere area samples and positive physical area
    weights, plus (M, 3) native vertex addresses with signed angle deficits
    in radians. Use zero mass on rim vertices. The directed input plane is
    rim_normal dot q = rim_height, with the wall on the greater side.
    An optional Boolean mask over the area samples restricts the centering
    solve. The first curvature moment always uses the full-wall area mean.

    Raises CurvatureMeridianError if the center is unresolved or the native
    mass or transverse moment is too weak to select a longitude. The result
    is defined for this carrier and support. It assigns no anatomical labels.
    """
    area = _sphere_points(area_points, name="area points")
    curvature = _sphere_points(curvature_points, name="curvature points")
    axis = _sphere_points(rim_normal, name="rim normal")
    if np.iscomplexobj(area_weights) or np.iscomplexobj(curvature_masses):
        raise ValueError("area weights and curvature masses must be real")
    weights = np.asarray(area_weights, dtype=np.float64)
    masses = np.asarray(curvature_masses, dtype=np.float64)
    if area.ndim != 2 or weights.shape != (len(area),) or len(area) == 0:
        raise ValueError("area samples and weights must have shapes (N, 3) and (N,)")
    if curvature.ndim != 2 or masses.shape != (len(curvature),):
        raise ValueError(
            "curvature samples and masses must have shapes (M, 3) and (M,)"
        )
    if axis.shape != (3,) or not -1.0 < rim_height < 1.0:
        raise ValueError("rim normal and height must define a directed circle")
    if (
        not np.isfinite(weights).all()
        or np.any(weights <= 0.0)
        or not np.isfinite(masses).all()
    ):
        raise ValueError(
            "physical area weights must be positive and all weights finite"
        )
    if np.any(area @ axis < rim_height - 1e-10) or np.any(
        curvature @ axis < rim_height - 1e-10
    ):
        raise ValueError("wall samples cross the directed rim plane")

    weights = weights / weights.max()

    def area_batches():
        yield area, weights

    centering = None
    if centering_mask is not None:
        mask = np.asarray(centering_mask)
        if mask.dtype != np.bool_ or mask.shape != (len(area),) or not mask.any():
            raise ValueError(
                "centering mask must select area samples with a Boolean mask"
            )
        support, fit_weights = area[mask], weights[mask]
        if not np.any(fit_weights):
            raise ValueError("centering weights underflow relative to whole-wall area")

        def centering():
            yield support, fit_weights

    return _fit_from_area_batches(
        area_batches, curvature, masses, axis, rim_height, centering
    )


def _weighted_mean(batches: _AreaBatches, center: np.ndarray) -> np.ndarray:
    total = 0.0
    moment = np.zeros(3)
    for points, weights in batches():
        total += float(weights.sum())
        moment += weights @ _boost(points, center)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("quadrature must have finite positive total area")
    return moment / total


def _fit_from_area_batches(
    area_batches: _AreaBatches,
    curvature: np.ndarray,
    masses: np.ndarray,
    axis: np.ndarray,
    rim_height: float = 0.0,
    centering_batches: _AreaBatches | None = None,
    *,
    initial_vector: np.ndarray | None = None,
) -> CurvatureMeridian:
    absolute_mass = float(np.sum(np.abs(masses)))
    if not math.isfinite(absolute_mass):
        raise ValueError("total absolute curvature mass must be finite")
    if absolute_mass <= _MINIMUM_CUE:
        raise CurvatureMeridianError(
            "ambiguous curvature meridian: too little native curvature"
        )

    def ball(vector: np.ndarray) -> np.ndarray:
        return vector / math.hypot(1.0, *vector)

    fitting = area_batches if centering_batches is None else centering_batches

    def residual(vector: np.ndarray) -> np.ndarray:
        return _weighted_mean(fitting, ball(vector))

    initial = np.zeros(3) if initial_vector is None else initial_vector
    solved = root(residual, initial, tol=1e-11, options={"maxfev": 100})
    center = ball(solved.x)
    center_residual = float(np.linalg.norm(solved.fun))
    squared_radius = float(center @ center)
    if (
        not math.isfinite(center_residual)
        or center_residual > _CENTER_TOLERANCE
        or not squared_radius < 1.0 - 1e-10
    ):
        raise CurvatureMeridianError(
            "spherical physical-area centering did not converge"
        )

    axis_dot_center = float(axis @ center)
    normal = (1.0 - squared_radius) * axis + 2.0 * (
        axis_dot_center - rim_height
    ) * center
    normal_length = np.linalg.norm(normal)
    north = normal / normal_length
    height = (
        (1.0 + squared_radius) * rim_height - 2.0 * axis_dot_center
    ) / normal_length

    mean = solved.fun
    if centering_batches is not None:
        mean = _weighted_mean(area_batches, center)
    scaled_masses = masses / absolute_mass
    cue = scaled_masses @ _boost(curvature, center) - scaled_masses.sum() * mean
    east = np.cross(north, cue)
    strength = float(np.linalg.norm(east))
    if strength <= _MINIMUM_CUE:
        raise CurvatureMeridianError(
            "ambiguous curvature meridian: transverse moment is too small"
        )
    east /= strength
    meridian = np.cross(east, north)
    frame = np.column_stack((meridian, east, north))

    return CurvatureMeridian(
        boost=tuple(map(float, center)),
        frame=tuple(tuple(map(float, row)) for row in frame),
        source_rim_normal=tuple(map(float, axis)),
        source_rim_height=float(rim_height),
        rim_height=float(height),
        strength=strength,
        absolute_curvature_mass=absolute_mass,
        center_residual=center_residual,
    )
