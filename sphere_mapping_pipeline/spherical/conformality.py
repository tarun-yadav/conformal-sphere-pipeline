"""Local conformality diagnostics for a spherical mesh map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quality import face_areas, normalize_rows


@dataclass(frozen=True)
class DifferentialSamples:
    """Local two-dimensional differentials and their area weights."""

    matrices: np.ndarray
    weights: np.ndarray


def differential_conformality(
    matrices: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict:
    """Summarize the anisotropy of local two-dimensional differentials."""

    mats = np.asarray(matrices, dtype=np.float64)
    if mats.size == 0:
        mats = np.empty((0, 2, 2), dtype=np.float64)
    if mats.ndim == 2 and mats.shape == (2, 2):
        mats = mats.reshape(1, 2, 2)
    if mats.ndim != 3 or mats.shape[1:] != (2, 2):
        raise ValueError("matrices must have shape (N, 2, 2) or (2, 2)")

    if weights is None:
        sample_weights = np.ones(len(mats), dtype=np.float64)
    else:
        sample_weights = np.asarray(weights, dtype=np.float64)
        if sample_weights.shape != (len(mats),):
            raise ValueError("weights must have shape (N,)")

    singular = np.linalg.svd(mats, compute_uv=False)
    sigma_max = singular[:, 0]
    sigma_min = singular[:, 1]
    determinants = np.linalg.det(mats)
    valid = (
        np.isfinite(sigma_max)
        & np.isfinite(sigma_min)
        & np.isfinite(determinants)
        & np.isfinite(sample_weights)
        & (sample_weights > 0.0)
        & (sigma_min > 1e-15)
    )
    if not np.any(valid):
        return _empty_summary(len(mats))

    sigma_max = sigma_max[valid]
    sigma_min = sigma_min[valid]
    determinants = determinants[valid]
    sample_weights = sample_weights[valid]
    normalized_weights = sample_weights / float(np.sum(sample_weights))
    condition = sigma_max / sigma_min
    beltrami = (condition - 1.0) / (condition + 1.0)
    area_scale = np.abs(determinants)

    residual = np.empty(len(sigma_max), dtype=np.float64)
    for index, matrix in enumerate(mats[valid]):
        metric = matrix.T @ matrix
        scale_squared = max(float(np.sqrt(max(np.linalg.det(metric), 0.0))), 1e-300)
        denominator = max(float(np.linalg.norm(scale_squared * np.eye(2))), 1e-300)
        residual[index] = float(
            np.linalg.norm(metric - scale_squared * np.eye(2)) / denominator
        )

    return {
        "sample_count": int(len(mats)),
        "valid_sample_count": int(np.sum(valid)),
        "invalid_sample_count": int(len(mats) - np.sum(valid)),
        "orientation_positive_fraction": float(np.mean(determinants > 0.0)),
        "min_singular_value": float(np.min(sigma_min)),
        "max_singular_value": float(np.max(sigma_max)),
        "min_area_scale": float(np.min(area_scale)),
        "max_area_scale": float(np.max(area_scale)),
        "area_scale_weighted_mean": _weighted_mean(area_scale, normalized_weights),
        "condition_number_weighted_mean": _weighted_mean(condition, normalized_weights),
        "condition_number_p95": _weighted_quantile(condition, sample_weights, 0.95),
        "condition_number_p99": _weighted_quantile(condition, sample_weights, 0.99),
        "condition_number_max": float(np.max(condition)),
        "beltrami_abs_weighted_mean": _weighted_mean(beltrami, normalized_weights),
        "beltrami_abs_p95": _weighted_quantile(beltrami, sample_weights, 0.95),
        "beltrami_abs_p99": _weighted_quantile(beltrami, sample_weights, 0.99),
        "beltrami_abs_max": float(np.max(beltrami)),
        "conformal_metric_residual_weighted_mean": _weighted_mean(
            residual, normalized_weights
        ),
        "conformal_metric_residual_p95": _weighted_quantile(
            residual, sample_weights, 0.95
        ),
        "conformal_metric_residual_p99": _weighted_quantile(
            residual, sample_weights, 0.99
        ),
        "conformal_metric_residual_max": float(np.max(residual)),
    }


def piecewise_linear_sphere_differentials(
    vertices: np.ndarray,
    faces: np.ndarray,
    sphere: np.ndarray,
    face_mask: np.ndarray | None = None,
) -> DifferentialSamples:
    """Estimate one tangent-plane differential per active triangle."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    sphere = normalize_rows(np.asarray(sphere, dtype=np.float64))
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if sphere.shape != vertices.shape:
        raise ValueError("sphere must have the same shape as vertices")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if face_mask is None:
        active = np.ones(len(faces), dtype=bool)
    else:
        active = np.asarray(face_mask, dtype=bool)
        if active.shape != (len(faces),):
            raise ValueError("face_mask must have shape (F,)")

    matrices: list[np.ndarray] = []
    weights: list[float] = []
    areas = face_areas(vertices, faces)
    for face_index, triangle in enumerate(faces):
        if not active[face_index]:
            continue
        source = _source_triangle_coordinates(vertices, triangle)
        target = _target_tangent_coordinates(sphere, triangle)
        if source is None or target is None:
            matrices.append(np.full((2, 2), np.nan, dtype=np.float64))
            weights.append(0.0)
            continue
        source_edges = np.column_stack([source[1] - source[0], source[2] - source[0]])
        target_edges = np.column_stack([target[1] - target[0], target[2] - target[0]])
        try:
            matrices.append(target_edges @ np.linalg.inv(source_edges))
            weights.append(float(areas[face_index]))
        except np.linalg.LinAlgError:
            matrices.append(np.full((2, 2), np.nan, dtype=np.float64))
            weights.append(0.0)

    return DifferentialSamples(
        matrices=np.asarray(matrices, dtype=np.float64),
        weights=np.asarray(weights, dtype=np.float64),
    )


def piecewise_linear_conformality_certificate(
    vertices: np.ndarray,
    faces: np.ndarray,
    sphere: np.ndarray,
    face_mask: np.ndarray | None = None,
) -> dict:
    """Measure first-order angular distortion on the mapped triangles."""

    samples = piecewise_linear_sphere_differentials(vertices, faces, sphere, face_mask)
    return {
        "certificate_type": "piecewise_linear_tangent_projection",
        **differential_conformality(samples.matrices, samples.weights),
    }


def _empty_summary(sample_count: int) -> dict:
    return {
        "sample_count": int(sample_count),
        "valid_sample_count": 0,
        "invalid_sample_count": int(sample_count),
        "orientation_positive_fraction": 0.0,
        "min_singular_value": float("inf"),
        "max_singular_value": float("inf"),
        "min_area_scale": float("inf"),
        "max_area_scale": float("inf"),
        "area_scale_weighted_mean": float("inf"),
        "condition_number_weighted_mean": float("inf"),
        "condition_number_p95": float("inf"),
        "condition_number_p99": float("inf"),
        "condition_number_max": float("inf"),
        "beltrami_abs_weighted_mean": float("inf"),
        "beltrami_abs_p95": float("inf"),
        "beltrami_abs_p99": float("inf"),
        "beltrami_abs_max": float("inf"),
        "conformal_metric_residual_weighted_mean": float("inf"),
        "conformal_metric_residual_p95": float("inf"),
        "conformal_metric_residual_p99": float("inf"),
        "conformal_metric_residual_max": float("inf"),
    }


def _weighted_mean(values: np.ndarray, normalized_weights: np.ndarray) -> float:
    return float(np.sum(normalized_weights * values))


def _weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    quantile: float,
) -> float:
    order = np.argsort(values)
    sorted_values = np.asarray(values, dtype=np.float64)[order]
    sorted_weights = np.asarray(weights, dtype=np.float64)[order]
    cumulative = np.cumsum(sorted_weights)
    cutoff = float(quantile) * float(cumulative[-1])
    index = min(
        int(np.searchsorted(cumulative, cutoff, side="left")),
        len(sorted_values) - 1,
    )
    return float(sorted_values[index])


def _source_triangle_coordinates(
    vertices: np.ndarray,
    face: np.ndarray,
) -> np.ndarray | None:
    x0, x1, x2 = vertices[np.asarray(face, dtype=np.int64)]
    edge = x1 - x0
    length = float(np.linalg.norm(edge))
    if length <= 1e-15:
        return None
    first_axis = edge / length
    remaining = x2 - x0
    x_coordinate = float(np.dot(remaining, first_axis))
    y_squared = max(
        float(np.dot(remaining, remaining) - x_coordinate * x_coordinate),
        0.0,
    )
    y_coordinate = float(np.sqrt(y_squared))
    if y_coordinate <= 1e-15:
        return None
    return np.array(
        [[0.0, 0.0], [length, 0.0], [x_coordinate, y_coordinate]],
        dtype=np.float64,
    )


def _target_tangent_coordinates(
    sphere: np.ndarray,
    face: np.ndarray,
) -> np.ndarray | None:
    triangle = normalize_rows(sphere[np.asarray(face, dtype=np.int64)])
    center = normalize_rows(triangle.mean(axis=0).reshape(1, 3))[0]
    if not np.isfinite(center).all() or np.linalg.norm(center) <= 1e-15:
        return None

    first_axis = triangle[1] - triangle[0]
    first_axis -= float(np.dot(first_axis, center)) * center
    norm = float(np.linalg.norm(first_axis))
    if norm <= 1e-15:
        first_axis = triangle[2] - triangle[0]
        first_axis -= float(np.dot(first_axis, center)) * center
        norm = float(np.linalg.norm(first_axis))
    if norm <= 1e-15:
        return None
    first_axis /= norm
    second_axis = np.cross(center, first_axis)
    return np.column_stack([triangle @ first_axis, triangle @ second_axis])
