"""Analytic map between the closed unit disk and northern hemisphere."""

from __future__ import annotations

from fractions import Fraction
from numbers import Real

import numpy as np


DEFAULT_DOMAIN_TOLERANCE = 1e-12
MAX_DOMAIN_TOLERANCE = 1e-8


def _validated_tolerance(tolerance: float) -> float:
    if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
        raise TypeError("tolerance must be a finite nonnegative real number")
    if tolerance < 0 or tolerance > MAX_DOMAIN_TOLERANCE:
        raise ValueError(
            f"tolerance must be finite and between zero and {MAX_DOMAIN_TOLERANCE}"
        )
    validated = float(tolerance)
    if not np.isfinite(validated):
        raise ValueError(
            f"tolerance must be finite and between zero and {MAX_DOMAIN_TOLERANCE}"
        )
    return validated


def _validated_points(
    values: np.ndarray,
    *,
    coordinate_count: int,
    name: str,
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim < 1 or raw.shape[-1] != coordinate_count:
        raise ValueError(f"{name} must have shape (..., {coordinate_count})")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real coordinates")
    if raw.dtype.kind not in {"f", "i", "u"}:
        raise ValueError(
            f"{name} source dtype must be a real floating or integer dtype"
        )
    if not np.isfinite(raw).all():
        raise ValueError(f"{name} must contain only finite coordinates")

    with np.errstate(all="ignore"):
        points = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError(f"{name} must be losslessly representable as float64")

    if raw.dtype.kind == "f":
        with np.errstate(all="ignore"):
            round_trip = points.astype(raw.dtype)
        if not np.array_equal(round_trip, raw):
            raise ValueError(f"{name} must be losslessly representable as float64")
        return points

    exact_integer_limit = 1 << 53
    if raw.dtype.kind == "u":
        requires_check = raw > exact_integer_limit
    else:
        requires_check = (raw < -exact_integer_limit) | (raw > exact_integer_limit)
    for value in raw[requires_check]:
        integer = int(value)
        if int(float(integer)) != integer:
            raise ValueError(f"{name} must be losslessly representable as float64")
    return points


def _validated_disk_points(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points = _validated_points(values, coordinate_count=2, name="disk points")
    with np.errstate(over="ignore", invalid="ignore"):
        radius_squared = np.einsum("...i,...i->...", points, points)
        radius = np.hypot(points[..., 0], points[..., 1])
    if not np.isfinite(radius_squared).all() or not np.isfinite(radius).all():
        raise ValueError("disk points must lie in the closed unit disk")
    boundary_band = _radius_is_numerically_uncertain(radius_squared)
    outside = (radius_squared > 1.0) | (radius > 1.0)
    if np.any(outside & ~boundary_band):
        raise ValueError("disk points must lie in the closed unit disk")
    boundary_points = points.reshape(-1, 2)[np.asarray(boundary_band).reshape(-1)]
    for point in boundary_points:
        if not _point_is_in_closed_disk(point):
            raise ValueError("disk points must lie in the closed unit disk")
    return points, radius_squared


def _radius_is_numerically_uncertain(radius_squared: np.ndarray) -> np.ndarray:
    return np.abs(radius_squared - 1.0) <= (8.0 * np.finfo(np.float64).eps)


def _exact_radius_squared(point: np.ndarray) -> Fraction:
    u = Fraction.from_float(float(point[0]))
    v = Fraction.from_float(float(point[1]))
    return u * u + v * v


def _point_is_in_closed_disk(point: np.ndarray) -> bool:
    return _exact_radius_squared(point) <= 1


def _canonicalize_inverse_boundary(
    points: np.ndarray,
    *,
    equator: np.ndarray,
) -> np.ndarray:
    radius_squared = np.einsum("...i,...i->...", points, points)
    uncertain = _radius_is_numerically_uncertain(radius_squared)
    if not np.any(uncertain):
        return points

    canonical = points.copy()
    flat_points = canonical.reshape(-1, 2)
    flat_equator = np.asarray(equator, dtype=bool).reshape(-1)
    for index in np.flatnonzero(np.asarray(uncertain).reshape(-1)):
        point = flat_points[index]
        if flat_equator[index] or not _point_is_in_closed_disk(point):
            radius = np.hypot(point[0], point[1])
            point /= radius
        while not _point_is_in_closed_disk(point):
            axis = int(np.argmax(np.abs(point)))
            inward = np.nextafter(point[axis], 0.0)
            if inward == point[axis]:
                raise ArithmeticError("hemisphere_to_disk could not enter the disk")
            point[axis] = inward
    return canonical


def _require_finite_output(values: np.ndarray, *, name: str) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ArithmeticError(f"{name} produced non-finite coordinates")
    return values


def disk_to_hemisphere(
    points: np.ndarray,
    *,
    tolerance: float = DEFAULT_DOMAIN_TOLERANCE,
) -> np.ndarray:
    """Map strict closed-disk coordinates to the northern unit hemisphere.

    Tolerance is validated for API consistency. Disk membership is exact.
    """

    _validated_tolerance(tolerance)
    disk, radius_squared = _validated_disk_points(points)
    denominator = 1.0 + radius_squared
    hemisphere = np.stack(
        (
            2.0 * disk[..., 0] / denominator,
            2.0 * disk[..., 1] / denominator,
            (1.0 - radius_squared) / denominator,
        ),
        axis=-1,
    )
    uncertain = _radius_is_numerically_uncertain(radius_squared)
    flat_disk = disk.reshape(-1, 2)
    flat_hemisphere = hemisphere.reshape(-1, 3)
    for index in np.flatnonzero(np.asarray(uncertain).reshape(-1)):
        u = Fraction.from_float(float(flat_disk[index, 0]))
        v = Fraction.from_float(float(flat_disk[index, 1]))
        exact_radius_squared = u * u + v * v
        exact_denominator = 1 + exact_radius_squared
        flat_hemisphere[index] = (
            float(2 * u / exact_denominator),
            float(2 * v / exact_denominator),
            float((1 - exact_radius_squared) / exact_denominator),
        )
    _require_finite_output(hemisphere, name="disk_to_hemisphere")
    if np.any(hemisphere[..., 2] < 0.0):
        raise ArithmeticError("disk_to_hemisphere crossed the equator")
    return hemisphere


def hemisphere_to_disk(
    points: np.ndarray,
    *,
    tolerance: float = DEFAULT_DOMAIN_TOLERANCE,
) -> np.ndarray:
    """Map northern near-unit coordinates to the closed unit disk.

    Inputs within the bounded norm tolerance are radially normalized. The
    northern-side condition remains strict at every tolerance.
    """

    validated_tolerance = _validated_tolerance(tolerance)
    hemisphere = _validated_points(
        points,
        coordinate_count=3,
        name="hemisphere points",
    )
    if np.any(hemisphere[..., 2] < 0.0):
        raise ValueError("hemisphere points must lie on the northern hemisphere")
    norm = np.hypot(
        np.hypot(hemisphere[..., 0], hemisphere[..., 1]),
        hemisphere[..., 2],
    )
    if (
        not np.isfinite(norm).all()
        or np.any(norm == 0.0)
        or np.any(np.abs(norm - 1.0) > validated_tolerance)
    ):
        raise ValueError("hemisphere points must lie on the unit sphere")
    normalized = hemisphere / norm[..., None]
    denominator = 1.0 + normalized[..., 2]
    disk = normalized[..., :2] / denominator[..., None]
    _require_finite_output(disk, name="hemisphere_to_disk")
    radius = np.hypot(disk[..., 0], disk[..., 1])
    rounding_limit = 32.0 * np.finfo(np.float64).eps
    if np.any(radius > 1.0 + rounding_limit):
        raise ArithmeticError("hemisphere_to_disk left the closed unit disk")
    return _canonicalize_inverse_boundary(
        disk,
        equator=normalized[..., 2] == 0.0,
    )


def disk_to_hemisphere_jacobian(
    points: np.ndarray,
    *,
    tolerance: float = DEFAULT_DOMAIN_TOLERANCE,
) -> np.ndarray:
    """Return the analytic 3 x 2 Jacobian on the strict closed disk."""

    _validated_tolerance(tolerance)
    disk, radius_squared = _validated_disk_points(points)
    u = disk[..., 0]
    v = disk[..., 1]
    denominator_squared = (1.0 + radius_squared) ** 2
    jacobian = np.empty(disk.shape[:-1] + (3, 2), dtype=np.float64)
    jacobian[..., 0, 0] = 2.0 * (1.0 - u * u + v * v) / denominator_squared
    jacobian[..., 0, 1] = -4.0 * u * v / denominator_squared
    jacobian[..., 1, 0] = -4.0 * u * v / denominator_squared
    jacobian[..., 1, 1] = 2.0 * (1.0 + u * u - v * v) / denominator_squared
    jacobian[..., 2, 0] = -4.0 * u / denominator_squared
    jacobian[..., 2, 1] = -4.0 * v / denominator_squared
    return _require_finite_output(
        jacobian,
        name="disk_to_hemisphere_jacobian",
    )


def hemisphere_conformal_scale(
    points: np.ndarray,
    *,
    tolerance: float = DEFAULT_DOMAIN_TOLERANCE,
) -> np.ndarray:
    """Return conformal scale 2 / (1 + ||q||^2) on the strict disk."""

    _validated_tolerance(tolerance)
    _, radius_squared = _validated_disk_points(points)
    scale = 2.0 / (1.0 + radius_squared)
    return _require_finite_output(scale, name="hemisphere_conformal_scale")


__all__ = [
    "DEFAULT_DOMAIN_TOLERANCE",
    "MAX_DOMAIN_TOLERANCE",
    "disk_to_hemisphere",
    "disk_to_hemisphere_jacobian",
    "hemisphere_conformal_scale",
    "hemisphere_to_disk",
]
