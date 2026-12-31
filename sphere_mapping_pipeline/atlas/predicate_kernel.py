"""Topology-neutral exact predicates shared by finite map certificates.

This module is the supported internal import surface.  It keeps disk and
annular certification code independent of each other's orchestration logic.
"""

from .embedding import (
    _orient3d_sign as orient3d_sign,
    AABBCandidateFrontierLimitError,
    IntersectionGeometry,
    PredicateCounter,
    exact_point3,
    exact_segment_intersection_3d,
    expected_intersection,
    iter_aabb_candidates,
    orient2d_sign,
    outward_boxes,
    triangle_intersection,
)

__all__ = [
    "AABBCandidateFrontierLimitError",
    "IntersectionGeometry",
    "PredicateCounter",
    "exact_point3",
    "exact_segment_intersection_3d",
    "expected_intersection",
    "iter_aabb_candidates",
    "orient2d_sign",
    "orient3d_sign",
    "outward_boxes",
    "triangle_intersection",
]
