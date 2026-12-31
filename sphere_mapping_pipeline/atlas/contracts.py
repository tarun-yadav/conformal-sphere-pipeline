"""Solver settings and numerical acceptance criteria for annular maps."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real


@dataclass(frozen=True, slots=True)
class AtlasThresholds:
    """Acceptance limits for an annular map."""

    min_normalized_signed_face_jacobian: float = 1e-10
    max_paired_seam_phase_error_rad: float = 1e-6
    max_relative_metric_area_mismatch: float = 1e-8
    max_reconstruction_error_diameter_fraction: float = 1e-10
    max_relative_modulus_change: float = 0.01

    def __post_init__(self) -> None:
        float_thresholds = (
            "min_normalized_signed_face_jacobian",
            "max_paired_seam_phase_error_rad",
            "max_relative_metric_area_mismatch",
            "max_reconstruction_error_diameter_fraction",
            "max_relative_modulus_change",
        )
        for name in float_thresholds:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")
            validated = float(value)
            if not isfinite(validated) or validated <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive")
            object.__setattr__(self, name, validated)


@dataclass(frozen=True, slots=True)
class AnnularAtlasConfig:
    """Numerical choices used by the current annular route."""

    compute_uniformization_sensitivity: bool = True
    minimum_vertex_disjoint_face_clearance: float = 0.0
    compute_exact_vertex_disjoint_face_minimum: bool = False
    force_rational_floater_fallback: bool = False
    max_rational_floater_iterations: int | None = None
    thresholds: AtlasThresholds = field(default_factory=AtlasThresholds)

    def __post_init__(self) -> None:
        if not isinstance(self.compute_uniformization_sensitivity, bool):
            raise TypeError("compute_uniformization_sensitivity must be boolean")
        clearance = float(self.minimum_vertex_disjoint_face_clearance)
        if not isfinite(clearance) or clearance < 0.0:
            raise ValueError(
                "minimum_vertex_disjoint_face_clearance must be finite and nonnegative"
            )
        object.__setattr__(self, "minimum_vertex_disjoint_face_clearance", clearance)
        if not isinstance(self.compute_exact_vertex_disjoint_face_minimum, bool):
            raise TypeError(
                "compute_exact_vertex_disjoint_face_minimum must be boolean"
            )
        if not isinstance(self.force_rational_floater_fallback, bool):
            raise TypeError("force_rational_floater_fallback must be boolean")
        if self.max_rational_floater_iterations is not None:
            limit = self.max_rational_floater_iterations
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError(
                    "max_rational_floater_iterations must be a positive integer"
                )
        if not isinstance(self.thresholds, AtlasThresholds):
            raise TypeError("thresholds must be AtlasThresholds")


__all__ = ["AnnularAtlasConfig", "AtlasThresholds"]
