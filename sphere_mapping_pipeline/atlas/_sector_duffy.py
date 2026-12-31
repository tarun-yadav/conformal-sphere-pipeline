"""Small shared numerical primitives for sector-resolved Duffy rules."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss


def cross_2d(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the trailing-coordinate two-dimensional cross product."""

    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def sector_duffy_rule(
    order: int,
    *,
    boundary_mode: int,
    boundary_power: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positive barycentric nodes and normalized Duffy weights."""

    nodes, weights = leggauss(order)
    interval_nodes = 0.5 * (nodes + 1.0)
    interval_weights = 0.5 * weights
    first, second = np.meshgrid(interval_nodes, interval_nodes, indexing="ij")
    first_weights, second_weights = np.meshgrid(
        interval_weights,
        interval_weights,
        indexing="ij",
    )
    first = first.ravel()
    second = second.ravel()
    square_weights = (first_weights * second_weights).ravel()
    if boundary_mode == 0:
        radius = first
        barycentric = np.column_stack(
            (1.0 - radius, radius * (1.0 - second), radius * second)
        )
        normalized = 2.0 * radius * square_weights
    elif boundary_mode == 1:
        boundary_distance = first**boundary_power
        boundary_mass = 1.0 - boundary_distance
        barycentric = np.column_stack(
            (
                boundary_distance,
                boundary_mass * (1.0 - second),
                boundary_mass * second,
            )
        )
        normalized = (
            2.0
            * boundary_mass
            * boundary_power
            * first ** (boundary_power - 1)
            * square_weights
        )
    elif boundary_mode == 2:
        radius = first**boundary_power
        barycentric = np.column_stack(
            (1.0 - radius, radius * (1.0 - second), radius * second)
        )
        normalized = (
            2.0 * boundary_power * first ** (2 * boundary_power - 1) * square_weights
        )
    else:
        raise ValueError("unknown sector-Duffy boundary mode")
    normalized /= math.fsum(map(float, normalized))
    if (
        not np.isfinite(barycentric).all()
        or not np.isfinite(normalized).all()
        or np.any(barycentric <= 0.0)
        or np.any(normalized <= 0.0)
    ):
        raise ArithmeticError("sector-Duffy rule is numerically unresolved")
    return barycentric, normalized


__all__: list[str] = []
