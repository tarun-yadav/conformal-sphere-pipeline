"""Conformal gauge operations for disk-valued surface charts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable
from dataclasses import InitVar, dataclass, field
from enum import Enum
from fractions import Fraction
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np
from scipy import optimize

if TYPE_CHECKING:
    from .disk_pipeline import PhysicalAreaCenteringQuadratureEvidence


_DISK_TOLERANCE = 4096.0 * np.finfo(np.float64).eps
_POINT_CIRCLE_FACTORY_TOKEN = object()


def _readonly(values: np.ndarray) -> np.ndarray:
    copied = np.array(values, dtype=np.float64, order="C", copy=True)
    copied.setflags(write=False)
    return copied


def _disk_points(values: np.ndarray, *, name: str, allow_boundary: bool) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[1] != 2 or np.iscomplexobj(raw):
        raise ValueError(f"{name} must be a real point-by-two array")
    points = np.array(raw, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(points).all():
        raise ValueError(f"{name} must be finite")
    squared_norm = np.einsum("ij,ij->i", points, points)
    limit = 1.0 + _DISK_TOLERANCE if allow_boundary else 1.0
    if np.any(squared_norm > limit) or (
        not allow_boundary and np.any(squared_norm >= 1.0)
    ):
        location = "closed" if allow_boundary else "open"
        raise ValueError(f"{name} must lie in the {location} unit disk")
    return points


def _center(value: np.ndarray) -> np.ndarray:
    center = np.asarray(value, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("disk automorphism center must be a finite two-vector")
    if float(np.dot(center, center)) >= 1.0:
        raise ValueError("disk automorphism center must lie in the open unit disk")
    return center


def _phase(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("disk phase must be a real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("disk phase must be finite")
    return result


def _as_complex(points: np.ndarray) -> np.ndarray:
    return points[:, 0] + 1j * points[:, 1]


def _from_complex(values: np.ndarray) -> np.ndarray:
    return np.column_stack((values.real, values.imag))


def _exactly_inside_closed_disk(point: np.ndarray) -> bool:
    first = Fraction.from_float(float(point[0]))
    second = Fraction.from_float(float(point[1]))
    return first * first + second * second <= 1


def canonicalize_disk_boundary_image(
    points: np.ndarray,
    boundary_mask: np.ndarray,
) -> np.ndarray:
    """Place points known combinatorially to be boundary points inside the disk."""

    image = np.asarray(points, dtype=np.float64)
    mask = np.asarray(boundary_mask)
    if image.ndim != 2 or image.shape[1] != 2 or not np.isfinite(image).all():
        raise ValueError("points must be one finite point-by-two array")
    if mask.shape != (len(image),) or mask.dtype != np.dtype(bool):
        raise ValueError("boundary_mask must be one boolean per point")
    if not np.any(mask):
        return np.array(image, dtype=np.float64, order="C", copy=True)

    canonical = image.copy()
    for index in np.flatnonzero(mask):
        point = canonical[index]
        radius = np.hypot(point[0], point[1])
        if not math.isfinite(float(radius)) or radius == 0.0:
            raise ArithmeticError("disk automorphism boundary image is unresolved")
        point /= radius
        while not _exactly_inside_closed_disk(point):
            axis = int(np.argmax(np.abs(point)))
            inward = np.nextafter(point[axis], 0.0)
            if inward == point[axis]:
                raise ArithmeticError(
                    "disk automorphism could not canonicalize its boundary image"
                )
            point[axis] = inward
    return canonical


def apply_disk_automorphism(
    points: np.ndarray,
    *,
    center: np.ndarray,
    phase: float = 0.0,
) -> np.ndarray:
    """Apply ``exp(i phase) (z-a)/(1-conj(a)z)`` to disk points."""

    native = _disk_points(points, name="points", allow_boundary=True)
    a = _center(center)
    theta = _phase(phase)
    z = _as_complex(native)
    a_complex = complex(a[0], a[1])
    denominator = 1.0 - np.conjugate(a_complex) * z
    if np.any(np.abs(denominator) <= np.finfo(np.float64).tiny):
        raise ArithmeticError("disk automorphism denominator is unresolved")
    mapped = np.exp(1j * theta) * (z - a_complex) / denominator
    result = _from_complex(mapped)
    if not np.isfinite(result).all():
        raise ArithmeticError("disk automorphism produced nonfinite coordinates")
    return result


def disk_automorphism_jacobian(
    points: np.ndarray,
    *,
    center: np.ndarray,
    phase: float = 0.0,
) -> np.ndarray:
    """Return the exact real Jacobian of the point--circle disk gauge.

    The gauge is holomorphic, so its real differential is the two-by-two
    matrix representing multiplication by its complex derivative.
    """

    native = _disk_points(points, name="points", allow_boundary=True)
    a = _center(center)
    theta = _phase(phase)
    z = _as_complex(native)
    a_complex = complex(a[0], a[1])
    denominator = 1.0 - np.conjugate(a_complex) * z
    if np.any(np.abs(denominator) <= np.finfo(np.float64).tiny):
        raise ArithmeticError("disk automorphism derivative is unresolved")
    derivative = (
        np.exp(1j * theta) * (1.0 - abs(a_complex) ** 2) / np.square(denominator)
    )
    jacobian = np.empty(native.shape[:-1] + (2, 2), dtype=np.float64)
    jacobian[..., 0, 0] = derivative.real
    jacobian[..., 0, 1] = -derivative.imag
    jacobian[..., 1, 0] = derivative.imag
    jacobian[..., 1, 1] = derivative.real
    if not np.isfinite(jacobian).all():
        raise ArithmeticError("disk automorphism derivative is nonfinite")
    return jacobian


def inverse_disk_automorphism(
    points: np.ndarray,
    *,
    center: np.ndarray,
    phase: float = 0.0,
) -> np.ndarray:
    """Invert :func:`apply_disk_automorphism` on the closed disk."""

    mapped = _disk_points(points, name="points", allow_boundary=True)
    a = _center(center)
    theta = _phase(phase)
    w = np.exp(-1j * theta) * _as_complex(mapped)
    a_complex = complex(a[0], a[1])
    denominator = 1.0 + np.conjugate(a_complex) * w
    if np.any(np.abs(denominator) <= np.finfo(np.float64).tiny):
        raise ArithmeticError("inverse disk automorphism denominator is unresolved")
    restored = (w + a_complex) / denominator
    return _from_complex(restored)


def _mobius_add(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_squared = float(np.dot(first, first))
    second_squared = float(np.dot(second, second))
    inner = float(np.dot(first, second))
    denominator = 1.0 + 2.0 * inner + first_squared * second_squared
    if denominator <= np.finfo(np.float64).tiny:
        raise ArithmeticError("hyperbolic addition denominator is unresolved")
    return (
        (1.0 + 2.0 * inner + second_squared) * first + (1.0 - first_squared) * second
    ) / denominator


def _log_map(base: np.ndarray, target: np.ndarray) -> np.ndarray:
    delta = _mobius_add(-base, target)
    norm = float(np.linalg.norm(delta))
    if norm <= np.finfo(np.float64).eps:
        return np.zeros(2, dtype=np.float64)
    norm = min(norm, 1.0 - 8.0 * np.finfo(np.float64).eps)
    conformal_factor = 2.0 / (1.0 - float(np.dot(base, base)))
    return (2.0 / conformal_factor) * np.arctanh(norm) * delta / norm


def _frechet_objective(
    center: np.ndarray, points: np.ndarray, weights: np.ndarray
) -> float:
    distances: list[float] = []
    for point in points:
        delta = _mobius_add(-center, point)
        norm = min(
            float(np.linalg.norm(delta)),
            1.0 - 8.0 * np.finfo(np.float64).eps,
        )
        distances.append(2.0 * float(np.arctanh(norm)))
    return 0.5 * float(np.dot(weights, np.square(distances)))


@dataclass(frozen=True, slots=True)
class HyperbolicAreaCentering:
    """Physical-area Karcher center and its residual rotational gauge."""

    barycenter: np.ndarray = field(repr=False, compare=False)
    centered_points: np.ndarray = field(repr=False, compare=False)
    normalized_weights: np.ndarray = field(repr=False, compare=False)
    iteration_count: int
    converged: bool
    hyperbolic_gradient_residual: float
    frechet_objective: float
    residual_group: str
    centering_measure: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _POINT_CIRCLE_FACTORY_TOKEN:
            raise TypeError(
                "HyperbolicAreaCentering must be created by a centering factory"
            )
        barycenter = _center(self.barycenter)
        centered_points = _disk_points(
            self.centered_points,
            name="centered_points",
            allow_boundary=True,
        )
        normalized_weights = np.asarray(self.normalized_weights, dtype=np.float64)
        if normalized_weights.ndim != 1 or not np.isfinite(normalized_weights).all():
            raise ValueError("normalized weights must be one finite vector")
        if centered_points.shape != (len(normalized_weights), 2):
            raise ValueError("centered points and weights are inconsistent")
        object.__setattr__(self, "barycenter", _readonly(barycenter))
        object.__setattr__(self, "centered_points", _readonly(centered_points))
        object.__setattr__(self, "normalized_weights", _readonly(normalized_weights))
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Replay all local invariants after construction or deserialization."""

        barycenter = _center(self.barycenter)
        centered_points = _disk_points(
            self.centered_points,
            name="centered_points",
            allow_boundary=True,
        )
        normalized_weights = np.asarray(self.normalized_weights, dtype=np.float64)
        if normalized_weights.ndim != 1 or not np.isfinite(normalized_weights).all():
            raise ValueError("normalized weights must be one finite vector")
        if centered_points.shape != (len(normalized_weights), 2):
            raise ValueError("centered points and weights are inconsistent")
        if not np.array_equal(barycenter, self.barycenter):
            raise ValueError("centering barycenter is not canonical")
        if (
            type(self.iteration_count) is not int
            or self.iteration_count < 1
            or not math.isfinite(self.hyperbolic_gradient_residual)
            or self.hyperbolic_gradient_residual < 0.0
            or not math.isfinite(self.frechet_objective)
            or self.frechet_objective < 0.0
        ):
            raise ValueError("centering numerical evidence is invalid")
        if self.converged is not True:
            raise ValueError("a centering record requires numerical convergence")
        if self.residual_group != "SO(2)":
            raise ValueError("area centering must retain exactly the rotational gauge")
        if self.centering_measure not in {
            "physical_area_hyperbolic_frechet",
            "physical_area_hyperbolic_frechet_numerical_quadrature",
        }:
            raise ValueError("unknown disk centering measure")
        if self.centering_measure == "physical_area_hyperbolic_frechet":
            if (
                len(self.normalized_weights) == 0
                or np.any(self.normalized_weights <= 0.0)
                or not math.isclose(
                    math.fsum(float(value) for value in self.normalized_weights),
                    1.0,
                    rel_tol=0.0,
                    abs_tol=64.0 * np.finfo(np.float64).eps,
                )
            ):
                raise ValueError("atomic centering weights must be normalized")
        elif len(self.normalized_weights) != 0:
            raise ValueError("streamed quadrature nodes must not be retained")


def fit_hyperbolic_area_centering(
    points: np.ndarray,
    weights: np.ndarray,
    *,
    maximum_iterations: int = 512,
    tolerance: float = 1e-12,
) -> HyperbolicAreaCentering:
    """Find the unique physical-area Karcher center in the Poincare disk."""

    native = _disk_points(points, name="points", allow_boundary=False)
    raw_weights = np.asarray(weights, dtype=np.float64)
    if raw_weights.shape != (len(native),) or not np.isfinite(raw_weights).all():
        raise ValueError("weights must be one finite scalar per point")
    if np.any(raw_weights <= 0.0):
        raise ValueError("hyperbolic centering weights must be strictly positive")
    if isinstance(maximum_iterations, bool) or not isinstance(
        maximum_iterations, Integral
    ):
        raise TypeError("maximum_iterations must be an integer")
    maximum_iterations = int(maximum_iterations)
    if maximum_iterations < 1:
        raise ValueError("maximum_iterations must be positive")
    tolerance = _phase(tolerance)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be strictly positive")
    normalized = raw_weights / math.fsum(float(value) for value in raw_weights)
    initial = np.average(native, axis=0, weights=normalized)

    def gradient(center: np.ndarray) -> np.ndarray:
        if (
            center.shape != (2,)
            or not np.isfinite(center).all()
            or float(np.dot(center, center)) >= 1.0
        ):
            return np.full(2, 1.0e6, dtype=np.float64)
        return np.sum(
            np.asarray(
                [_log_map(center, point) for point in native],
                dtype=np.float64,
            )
            * normalized[:, None],
            axis=0,
        )

    solution = optimize.root(
        gradient,
        initial,
        method="hybr",
        options={"xtol": tolerance, "maxfev": maximum_iterations},
    )
    center = np.asarray(solution.x, dtype=np.float64)
    residual = float(np.linalg.norm(gradient(center)))
    converged = bool(
        np.isfinite(center).all()
        and float(np.dot(center, center)) < 1.0
        and residual <= tolerance
    )
    if not converged:
        raise ArithmeticError(
            "hyperbolic area centering did not meet its gradient tolerance"
        )
    objective = _frechet_objective(center, native, normalized)
    centered = apply_disk_automorphism(native, center=center, phase=0.0)
    return HyperbolicAreaCentering(
        barycenter=center,
        centered_points=centered,
        normalized_weights=normalized,
        iteration_count=int(solution.nfev),
        converged=True,
        hyperbolic_gradient_residual=residual,
        frechet_objective=objective,
        residual_group="SO(2)",
        centering_measure="physical_area_hyperbolic_frechet",
        _factory_token=_POINT_CIRCLE_FACTORY_TOKEN,
    )


WeightedDiskBatchFactory = Callable[
    [],
    Iterable[tuple[np.ndarray, np.ndarray]],
]


def _streamed_weighted_sum(
    batch_factory: WeightedDiskBatchFactory,
    *,
    total_weight: float,
    transform: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    component_sums: list[list[float]] | None = None
    observed_weights: list[float] = []
    observed_rows = 0
    for raw_points, raw_weights in batch_factory():
        points = _disk_points(
            raw_points,
            name="quadrature points",
            allow_boundary=False,
        )
        weights = np.asarray(raw_weights, dtype=np.float64)
        if (
            weights.shape != (len(points),)
            or not np.isfinite(weights).all()
            or np.any(weights <= 0.0)
        ):
            raise ValueError(
                "quadrature weights must be one finite positive scalar per point"
            )
        values = np.asarray(transform(points), dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(points):
            raise ValueError("streamed centering transform has inconsistent shape")
        if not np.isfinite(values).all():
            raise ArithmeticError("streamed centering transform is non-finite")
        weighted = values * weights[:, None]
        if component_sums is None:
            component_sums = [[] for _ in range(values.shape[1])]
        elif len(component_sums) != values.shape[1]:
            raise ValueError("streamed centering transform changed dimension")
        for component in range(values.shape[1]):
            component_sums[component].append(
                float(np.sum(weighted[:, component], dtype=np.float64))
            )
        observed_weights.append(float(np.sum(weights, dtype=np.float64)))
        observed_rows += len(points)
    if component_sums is None or observed_rows == 0:
        raise ValueError("streamed centering quadrature must contain points")
    observed_total = math.fsum(observed_weights)
    allowed = 512.0 * np.finfo(np.float64).eps * max(1.0, total_weight)
    if not math.isclose(
        observed_total,
        total_weight,
        rel_tol=0.0,
        abs_tol=allowed,
    ):
        raise ArithmeticError("streamed quadrature does not close physical area")
    return np.asarray(
        [math.fsum(partials) / total_weight for partials in component_sums],
        dtype=np.float64,
    )


def _batch_log_map(base: np.ndarray, targets: np.ndarray) -> np.ndarray:
    base_squared = float(np.dot(base, base))
    first = -base
    target_squared = np.einsum("ij,ij->i", targets, targets)
    inner = targets @ first
    denominator = 1.0 + 2.0 * inner + base_squared * target_squared
    if np.any(denominator <= np.finfo(np.float64).tiny):
        raise ArithmeticError("hyperbolic addition denominator is unresolved")
    delta = (
        (1.0 + 2.0 * inner + target_squared)[:, None] * first[None, :]
        + (1.0 - base_squared) * targets
    ) / denominator[:, None]
    norm = np.linalg.norm(delta, axis=1)
    clipped = np.minimum(norm, 1.0 - 8.0 * np.finfo(np.float64).eps)
    scale = np.zeros_like(norm)
    nonzero = norm > np.finfo(np.float64).eps
    scale[nonzero] = (1.0 - base_squared) * np.arctanh(clipped[nonzero]) / norm[nonzero]
    return delta * scale[:, None]


def fit_hyperbolic_area_centering_streaming(
    batch_factory: WeightedDiskBatchFactory,
    *,
    total_weight: float,
    maximum_iterations: int = 512,
    tolerance: float = 1e-12,
) -> HyperbolicAreaCentering:
    """Fit a finite quadrature measure without retaining its material nodes."""

    if not callable(batch_factory):
        raise TypeError("batch_factory must be callable")
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError("total_weight must be finite and strictly positive")
    if isinstance(maximum_iterations, bool) or not isinstance(
        maximum_iterations,
        Integral,
    ):
        raise TypeError("maximum_iterations must be an integer")
    maximum_iterations = int(maximum_iterations)
    if maximum_iterations < 1:
        raise ValueError("maximum_iterations must be positive")
    tolerance = _phase(tolerance)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be strictly positive")

    initial = _streamed_weighted_sum(
        batch_factory,
        total_weight=total_weight,
        transform=lambda points: points,
    )

    def gradient(center: np.ndarray) -> np.ndarray:
        candidate = np.asarray(center, dtype=np.float64)
        if (
            candidate.shape != (2,)
            or not np.isfinite(candidate).all()
            or float(np.dot(candidate, candidate)) >= 1.0
        ):
            return np.full(2, 1.0e6, dtype=np.float64)
        return _streamed_weighted_sum(
            batch_factory,
            total_weight=total_weight,
            transform=lambda points: _batch_log_map(candidate, points),
        )

    solution = optimize.root(
        gradient,
        initial,
        method="hybr",
        options={"xtol": tolerance, "maxfev": maximum_iterations},
    )
    center = np.asarray(solution.x, dtype=np.float64)
    residual = float(np.linalg.norm(gradient(center)))
    converged = bool(
        np.isfinite(center).all()
        and float(np.dot(center, center)) < 1.0
        and residual <= tolerance
    )
    if not converged:
        raise ArithmeticError(
            "streamed hyperbolic area centering did not meet its gradient tolerance"
        )

    def objective_terms(points: np.ndarray) -> np.ndarray:
        logs = _batch_log_map(center, points)
        conformal_factor = 2.0 / (1.0 - float(np.dot(center, center)))
        distances = conformal_factor * np.linalg.norm(logs, axis=1)
        return (0.5 * np.square(distances))[:, None]

    objective = float(
        _streamed_weighted_sum(
            batch_factory,
            total_weight=total_weight,
            transform=objective_terms,
        )[0]
    )
    return HyperbolicAreaCentering(
        barycenter=center,
        centered_points=np.empty((0, 2), dtype=np.float64),
        normalized_weights=np.empty(0, dtype=np.float64),
        iteration_count=int(solution.nfev),
        converged=True,
        hyperbolic_gradient_residual=residual,
        frechet_objective=objective,
        residual_group="SO(2)",
        centering_measure=("physical_area_hyperbolic_frechet_numerical_quadrature"),
        _factory_token=_POINT_CIRCLE_FACTORY_TOKEN,
    )


class DiskPhaseState(str, Enum):
    """Identifiability state of the residual disk rotation."""

    FIXED = "fixed"
    ABSTAINED = "abstained"


@dataclass(frozen=True, slots=True)
class LandmarkDiskPhase:
    """Landmark estimate of the residual rotation, or a typed abstention."""

    state: DiskPhaseState
    phase: float | None
    resultant_concentration: float
    usable_landmark_count: int
    aligned_landmarks: np.ndarray | None = field(repr=False, compare=False)
    anatomical_claim_eligible: bool = False
    evidence_role: str = "coordinate_phase_fit_not_address_validation"
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _POINT_CIRCLE_FACTORY_TOKEN:
            raise TypeError("LandmarkDiskPhase must be created by a phase factory")
        if self.aligned_landmarks is not None:
            aligned = _disk_points(
                self.aligned_landmarks,
                name="aligned_landmarks",
                allow_boundary=True,
            )
            object.__setattr__(self, "aligned_landmarks", _readonly(aligned))
        if self.phase is not None:
            object.__setattr__(self, "phase", _phase(self.phase))
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Replay fitted-phase and abstention invariants."""

        if not isinstance(self.state, DiskPhaseState):
            raise TypeError("state must be a DiskPhaseState")
        if isinstance(self.usable_landmark_count, bool) or not isinstance(
            self.usable_landmark_count, Integral
        ):
            raise TypeError("usable_landmark_count must be an integer")
        if self.usable_landmark_count < 0:
            raise ValueError("usable_landmark_count cannot be negative")
        if not math.isfinite(self.resultant_concentration) or not (
            0.0 <= self.resultant_concentration <= 1.0 + _DISK_TOLERANCE
        ):
            raise ValueError("resultant concentration must lie in the unit interval")
        if self.anatomical_claim_eligible is not False:
            raise ValueError("phase fitting cannot establish anatomical address")
        if self.state is DiskPhaseState.FIXED:
            if self.evidence_role != "coordinate_phase_fit_not_address_validation":
                raise ValueError("fixed phase has an invalid evidence role")
            if self.phase is None or self.aligned_landmarks is None:
                raise ValueError(
                    "fixed phase requires an estimate and aligned landmarks"
                )
            _phase(self.phase)
            aligned = _disk_points(
                self.aligned_landmarks,
                name="aligned_landmarks",
                allow_boundary=True,
            )
            if not 1 <= self.usable_landmark_count <= len(aligned):
                raise ValueError(
                    "fixed phase usable count must match retained landmarks"
                )
        else:
            if self.evidence_role not in {
                "coordinate_phase_fit_not_address_validation",
                "no_independent_landmarks",
            }:
                raise ValueError("abstained phase has an invalid evidence role")
            if self.phase is not None or self.aligned_landmarks is not None:
                raise ValueError(
                    "an abstention cannot expose a phase or anatomical claim"
                )


class PointCirclePhaseState(str, Enum):
    """What remains after the point-and-circle disk gauge is certified."""

    RESIDUAL_SO2_ORBIT = "residual_so2_orbit"
    FIXED_COORDINATE_ONLY = "fixed_coordinate_only"
    ABSTAINED = "abstained"


class PointCircleAnatomicalState(str, Enum):
    """Anatomical meaning established by the gauge certificate."""

    NOT_ESTABLISHED = "not_established"


def _validated_sha256(value: str, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be one lowercase SHA-256 digest")
    return value


def _canonical_float_array_sha256(values: np.ndarray, *, tag: bytes) -> str:
    array = np.ascontiguousarray(values, dtype=np.dtype("<f8")).copy()
    array[array == 0.0] = 0.0
    digest = hashlib.sha256()
    digest.update(tag)
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _canonical_int_array_sha256(values: np.ndarray, *, tag: bytes) -> str:
    array = np.ascontiguousarray(values, dtype=np.dtype("<i8"))
    digest = hashlib.sha256()
    digest.update(tag)
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _centering_record_sha256(centering: HyperbolicAreaCentering) -> str:
    payload = {
        "barycenter_sha256": _canonical_float_array_sha256(
            centering.barycenter,
            tag=b"point-circle/centering/barycenter/v1\0",
        ),
        "centered_points_sha256": _canonical_float_array_sha256(
            centering.centered_points,
            tag=b"point-circle/centering/points/v1\0",
        ),
        "centering_measure": centering.centering_measure,
        "converged": centering.converged,
        "frechet_objective": centering.frechet_objective.hex(),
        "hyperbolic_gradient_residual": (centering.hyperbolic_gradient_residual.hex()),
        "iteration_count": centering.iteration_count,
        "normalized_weights_sha256": _canonical_float_array_sha256(
            centering.normalized_weights,
            tag=b"point-circle/centering/weights/v1\0",
        ),
        "residual_group": centering.residual_group,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(b"point-circle/centering-record/v1\0" + encoded).hexdigest()


def _phase_record_sha256(phase: LandmarkDiskPhase) -> str:
    payload = {
        "aligned_landmarks_sha256": (
            None
            if phase.aligned_landmarks is None
            else _canonical_float_array_sha256(
                phase.aligned_landmarks,
                tag=b"point-circle/phase/aligned-landmarks/v1\0",
            )
        ),
        "anatomical_claim_eligible": phase.anatomical_claim_eligible,
        "evidence_role": phase.evidence_role,
        "phase": None if phase.phase is None else float(phase.phase).hex(),
        "resultant_concentration": phase.resultant_concentration.hex(),
        "state": phase.state.value,
        "usable_landmark_count": phase.usable_landmark_count,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(b"point-circle/phase-record/v1\0" + encoded).hexdigest()


def _phase_source_evidence_digest(
    *,
    landmark_vertex_indices: np.ndarray,
    subject_landmarks: np.ndarray,
    reference_landmarks: np.ndarray,
    normalized_weights: np.ndarray,
    concentration_tolerance: float,
    phase: LandmarkDiskPhase,
    source_kind: str,
) -> str:
    payload = {
        "concentration_tolerance": concentration_tolerance.hex(),
        "landmark_vertex_indices_sha256": _canonical_int_array_sha256(
            landmark_vertex_indices,
            tag=b"point-circle/phase-source/indices/v1\0",
        ),
        "normalized_weights_sha256": _canonical_float_array_sha256(
            normalized_weights,
            tag=b"point-circle/phase-source/weights/v1\0",
        ),
        "phase_record_sha256": _phase_record_sha256(phase),
        "reference_landmarks_sha256": _canonical_float_array_sha256(
            reference_landmarks,
            tag=b"point-circle/phase-source/reference/v1\0",
        ),
        "source_kind": source_kind,
        "subject_landmarks_sha256": _canonical_float_array_sha256(
            subject_landmarks,
            tag=b"point-circle/phase-source/subject/v1\0",
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(
        b"point-circle/phase-source-evidence/v1\0" + encoded
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class LandmarkDiskPhaseSourceEvidence:
    """Sealed raw inputs and deterministic replay for a residual phase fit."""

    landmark_vertex_indices: np.ndarray = field(repr=False, compare=False)
    subject_landmarks: np.ndarray = field(repr=False, compare=False)
    reference_landmarks: np.ndarray = field(repr=False, compare=False)
    normalized_weights: np.ndarray = field(repr=False, compare=False)
    concentration_tolerance: float
    phase: LandmarkDiskPhase
    source_kind: str
    evidence_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _POINT_CIRCLE_FACTORY_TOKEN:
            raise TypeError(
                "LandmarkDiskPhaseSourceEvidence must be created by its factory"
            )
        raw_indices = np.asarray(self.landmark_vertex_indices)
        if raw_indices.ndim != 1 or raw_indices.dtype.kind not in {"i", "u"}:
            raise ValueError("landmark vertex indices must be one integer vector")
        indices = np.array(raw_indices, dtype=np.dtype("<i8"), order="C", copy=True)
        indices.setflags(write=False)
        subject = _readonly(
            _disk_points(
                self.subject_landmarks,
                name="subject_landmarks",
                allow_boundary=True,
            )
        )
        reference = _readonly(
            _disk_points(
                self.reference_landmarks,
                name="reference_landmarks",
                allow_boundary=True,
            )
        )
        weights = _readonly(np.asarray(self.normalized_weights, dtype=np.float64))
        object.__setattr__(self, "landmark_vertex_indices", indices)
        object.__setattr__(self, "subject_landmarks", subject)
        object.__setattr__(self, "reference_landmarks", reference)
        object.__setattr__(self, "normalized_weights", weights)
        object.__setattr__(
            self,
            "concentration_tolerance",
            _validated_concentration_tolerance(self.concentration_tolerance),
        )
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Replay the fit from its retained inputs and verify its evidence hash."""

        if type(self.phase) is not LandmarkDiskPhase:
            raise TypeError("phase source evidence requires a LandmarkDiskPhase")
        self.phase.validate_integrity()
        indices = np.asarray(self.landmark_vertex_indices)
        if (
            indices.ndim != 1
            or indices.dtype.kind not in {"i", "u"}
            or np.any(indices < 0)
        ):
            raise ValueError("landmark vertex indices are invalid")
        subject = _disk_points(
            self.subject_landmarks,
            name="subject_landmarks",
            allow_boundary=True,
        )
        reference = _disk_points(
            self.reference_landmarks,
            name="reference_landmarks",
            allow_boundary=True,
        )
        weights = np.asarray(self.normalized_weights, dtype=np.float64)
        tolerance = _validated_concentration_tolerance(self.concentration_tolerance)
        if self.source_kind == "external_landmarks":
            if (
                len(indices) == 0
                or subject.shape != reference.shape
                or subject.shape != (len(indices), 2)
                or weights.shape != (len(indices),)
                or not np.isfinite(weights).all()
                or np.any(weights <= 0.0)
                or not math.isclose(
                    math.fsum(float(value) for value in weights),
                    1.0,
                    rel_tol=0.0,
                    abs_tol=64.0 * np.finfo(np.float64).eps,
                )
            ):
                raise ValueError("external landmark phase inputs are inconsistent")
            replayed = fix_landmark_disk_phase(
                subject,
                reference,
                weights,
                concentration_tolerance=tolerance,
            )
        elif self.source_kind == "no_independent_landmarks":
            if (
                len(indices) != 0
                or subject.shape != (0, 2)
                or reference.shape != (0, 2)
                or weights.shape != (0,)
            ):
                raise ValueError("residual SO(2) evidence cannot retain landmarks")
            replayed = _residual_disk_phase_record()
        else:
            raise ValueError("unknown phase source evidence kind")
        if _phase_record_sha256(replayed) != _phase_record_sha256(self.phase):
            raise ValueError("landmark phase fit does not replay from its source")
        expected = _phase_source_evidence_digest(
            landmark_vertex_indices=indices,
            subject_landmarks=subject,
            reference_landmarks=reference,
            normalized_weights=weights,
            concentration_tolerance=tolerance,
            phase=self.phase,
            source_kind=self.source_kind,
        )
        if self.evidence_sha256 != expected:
            raise ValueError("landmark phase source evidence digest is stale")

    def validate_subject_binding(self, centered_vertex_samples: np.ndarray) -> None:
        """Require retained subjects to equal their declared native vertex rows."""

        self.validate_integrity()
        samples = _disk_points(
            centered_vertex_samples,
            name="centered_vertex_samples",
            allow_boundary=True,
        )
        if self.source_kind == "no_independent_landmarks":
            return
        indices = np.asarray(self.landmark_vertex_indices, dtype=np.int64)
        if np.any(indices >= len(samples)) or not np.array_equal(
            samples[indices],
            self.subject_landmarks,
        ):
            raise ValueError("landmark phase subjects do not bind native vertex rows")


def _normalized_landmark_weights(
    weights: np.ndarray | None,
    *,
    count: int,
) -> np.ndarray:
    if weights is None:
        return np.full(count, 1.0 / count, dtype=np.float64)
    raw = np.asarray(weights, dtype=np.float64)
    if raw.shape != (count,) or not np.isfinite(raw).all() or np.any(raw <= 0.0):
        raise ValueError("landmark weights must be finite and strictly positive")
    return raw / math.fsum(float(value) for value in raw)


def _validated_concentration_tolerance(value: float) -> float:
    tolerance = _phase(value)
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("concentration_tolerance must lie in [0, 1)")
    return tolerance


def build_landmark_disk_phase_source_evidence(
    landmark_vertex_indices: np.ndarray,
    subject_landmarks: np.ndarray,
    reference_landmarks: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    concentration_tolerance: float = 1e-8,
) -> LandmarkDiskPhaseSourceEvidence:
    """Fit and seal the complete source of a landmark coordinate-phase choice."""

    raw_indices = np.asarray(landmark_vertex_indices)
    if (
        raw_indices.ndim != 1
        or raw_indices.dtype.kind not in {"i", "u"}
        or len(raw_indices) == 0
    ):
        raise ValueError("landmark vertex indices must be a nonempty integer vector")
    indices = np.asarray(raw_indices, dtype=np.int64)
    if np.any(indices < 0):
        raise ValueError("landmark vertex indices cannot be negative")
    subject = _disk_points(
        subject_landmarks,
        name="subject_landmarks",
        allow_boundary=True,
    )
    reference = _disk_points(
        reference_landmarks,
        name="reference_landmarks",
        allow_boundary=True,
    )
    if subject.shape != reference.shape or subject.shape != (len(indices), 2):
        raise ValueError("landmark indices and coordinate rows are inconsistent")
    normalized = _normalized_landmark_weights(weights, count=len(indices))
    tolerance = _validated_concentration_tolerance(concentration_tolerance)
    phase = fix_landmark_disk_phase(
        subject,
        reference,
        normalized,
        concentration_tolerance=tolerance,
    )
    digest = _phase_source_evidence_digest(
        landmark_vertex_indices=indices,
        subject_landmarks=subject,
        reference_landmarks=reference,
        normalized_weights=normalized,
        concentration_tolerance=tolerance,
        phase=phase,
        source_kind="external_landmarks",
    )
    return LandmarkDiskPhaseSourceEvidence(
        landmark_vertex_indices=indices,
        subject_landmarks=subject,
        reference_landmarks=reference,
        normalized_weights=normalized,
        concentration_tolerance=tolerance,
        phase=phase,
        source_kind="external_landmarks",
        evidence_sha256=digest,
        _factory_token=_POINT_CIRCLE_FACTORY_TOKEN,
    )


def _residual_disk_phase_record() -> LandmarkDiskPhase:
    return LandmarkDiskPhase(
        state=DiskPhaseState.ABSTAINED,
        phase=None,
        resultant_concentration=0.0,
        usable_landmark_count=0,
        aligned_landmarks=None,
        anatomical_claim_eligible=False,
        evidence_role="no_independent_landmarks",
        _factory_token=_POINT_CIRCLE_FACTORY_TOKEN,
    )


def declare_residual_disk_phase_orbit_evidence(
    *,
    concentration_tolerance: float = 1e-8,
) -> LandmarkDiskPhaseSourceEvidence:
    """Seal the absence of independent evidence for choosing the SO(2) phase."""

    tolerance = _validated_concentration_tolerance(concentration_tolerance)
    indices = np.empty(0, dtype=np.int64)
    points = np.empty((0, 2), dtype=np.float64)
    weights = np.empty(0, dtype=np.float64)
    phase = _residual_disk_phase_record()
    digest = _phase_source_evidence_digest(
        landmark_vertex_indices=indices,
        subject_landmarks=points,
        reference_landmarks=points,
        normalized_weights=weights,
        concentration_tolerance=tolerance,
        phase=phase,
        source_kind="no_independent_landmarks",
    )
    return LandmarkDiskPhaseSourceEvidence(
        landmark_vertex_indices=indices,
        subject_landmarks=points,
        reference_landmarks=points,
        normalized_weights=weights,
        concentration_tolerance=tolerance,
        phase=phase,
        source_kind="no_independent_landmarks",
        evidence_sha256=digest,
        _factory_token=_POINT_CIRCLE_FACTORY_TOKEN,
    )


def _point_circle_certificate_digest(
    *,
    topology_sha256: str,
    base_carrier_sha256: str,
    canonical_carrier_sha256: str,
    centering_evidence_sha256: str,
    boundary_disk_points_sha256: str,
    centering_record_sha256: str,
    phase_source_evidence_sha256: str,
    phase_record_sha256: str,
    center: np.ndarray,
    boundary_circle_maximum_residual: float,
    center_to_origin_residual: float,
    circle_normalization: str,
    centering_measure: str,
    residual_group: str,
    phase_state: PointCirclePhaseState,
    coordinate_phase: float | None,
    phase_evidence_role: str,
    anatomical_state: PointCircleAnatomicalState,
    has_anatomical_address: bool,
) -> str:
    payload = {
        "anatomical_state": anatomical_state.value,
        "base_carrier_sha256": base_carrier_sha256,
        "boundary_disk_points_sha256": boundary_disk_points_sha256,
        "boundary_circle_maximum_residual": (boundary_circle_maximum_residual.hex()),
        "canonical_carrier_sha256": canonical_carrier_sha256,
        "center": [float(value).hex() for value in center],
        "center_to_origin_residual": center_to_origin_residual.hex(),
        "centering_evidence_sha256": centering_evidence_sha256,
        "centering_record_sha256": centering_record_sha256,
        "centering_measure": centering_measure,
        "circle_normalization": circle_normalization,
        "coordinate_phase": (
            None if coordinate_phase is None else coordinate_phase.hex()
        ),
        "has_anatomical_address": has_anatomical_address,
        "phase_evidence_role": phase_evidence_role,
        "phase_source_evidence_sha256": phase_source_evidence_sha256,
        "phase_record_sha256": phase_record_sha256,
        "phase_state": phase_state.value,
        "residual_group": residual_group,
        "topology_sha256": topology_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(b"point-circle-gauge-certificate/v1\0" + encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class PointCircleGaugeCertificate:
    """Sealed evidence that disk automorphisms reduce to an SO(2) orbit.

    This is a coordinate certificate.  It deliberately cannot establish that
    equal carrier coordinates identify homologous anatomy across subjects.
    """

    topology_sha256: str
    base_carrier_sha256: str
    canonical_carrier_sha256: str
    centering_evidence_sha256: str
    boundary_disk_points_sha256: str
    centering_record_sha256: str
    phase_source_evidence_sha256: str
    phase_record_sha256: str
    center: np.ndarray = field(repr=False, compare=False)
    boundary_circle_maximum_residual: float
    center_to_origin_residual: float
    circle_normalization: str
    centering_measure: str
    residual_group: str
    phase_state: PointCirclePhaseState
    coordinate_phase: float | None
    phase_evidence_role: str
    anatomical_state: PointCircleAnatomicalState
    has_anatomical_address: bool
    certificate_sha256: str
    _factory_token: InitVar[object | None] = None

    def __post_init__(self, _factory_token: object | None) -> None:
        if _factory_token is not _POINT_CIRCLE_FACTORY_TOKEN:
            raise TypeError(
                "PointCircleGaugeCertificate must be created by its certifier"
            )
        center = _readonly(_center(self.center))
        object.__setattr__(self, "center", center)
        self.validate_integrity()

    def validate_integrity(self) -> None:
        """Check point-circle normalization, residual phase and the semantic digest.

        Require the declared boundary/centre tolerances and a consistent SO(2)
        phase state. Anatomical address must remain unestablished. Invalid
        evidence raises ValueError; undeclared phase types raise TypeError.
        This validates stored evidence rather than rerunning the centring fit.
        """
        for name in (
            "topology_sha256",
            "base_carrier_sha256",
            "canonical_carrier_sha256",
            "centering_evidence_sha256",
            "boundary_disk_points_sha256",
            "centering_record_sha256",
            "phase_source_evidence_sha256",
            "phase_record_sha256",
        ):
            _validated_sha256(getattr(self, name), name=name)
        _center(self.center)
        for name in (
            "boundary_circle_maximum_residual",
            "center_to_origin_residual",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.boundary_circle_maximum_residual > _DISK_TOLERANCE:
            raise ValueError("certified boundary does not lie on the unit circle")
        if self.center_to_origin_residual > _DISK_TOLERANCE:
            raise ValueError("certified physical-area point does not map to the origin")
        if self.circle_normalization != "unit_circle_boundary":
            raise ValueError("unknown disk boundary normalization")
        if self.centering_measure not in {
            "physical_area_hyperbolic_frechet",
            "physical_area_hyperbolic_frechet_numerical_quadrature",
        }:
            raise ValueError("unknown point-circle centering measure")
        if self.residual_group != "SO(2)":
            raise ValueError("point-circle gauge must retain the SO(2) isotropy")
        if not isinstance(self.phase_state, PointCirclePhaseState):
            raise TypeError("phase_state must be a PointCirclePhaseState")
        if self.phase_state is PointCirclePhaseState.FIXED_COORDINATE_ONLY:
            if self.coordinate_phase is None:
                raise ValueError("fixed coordinate phase requires an angle")
            _phase(self.coordinate_phase)
            if (
                self.phase_evidence_role
                != "coordinate_phase_fit_not_address_validation"
            ):
                raise ValueError("fixed coordinate phase has invalid evidence")
        elif self.coordinate_phase is not None:
            raise ValueError("an unresolved SO(2) orbit cannot expose a phase")
        elif self.phase_state is PointCirclePhaseState.RESIDUAL_SO2_ORBIT:
            if self.phase_evidence_role != "no_independent_landmarks":
                raise ValueError("residual phase orbit has invalid evidence")
        elif self.phase_evidence_role != "coordinate_phase_fit_not_address_validation":
            raise ValueError("phase abstention has invalid evidence")
        if self.anatomical_state is not PointCircleAnatomicalState.NOT_ESTABLISHED:
            raise ValueError("point-circle gauge cannot certify anatomical address")
        if self.has_anatomical_address is not False:
            raise ValueError("point-circle gauge cannot expose anatomical address")
        expected = _point_circle_certificate_digest(
            topology_sha256=self.topology_sha256,
            base_carrier_sha256=self.base_carrier_sha256,
            canonical_carrier_sha256=self.canonical_carrier_sha256,
            centering_evidence_sha256=self.centering_evidence_sha256,
            boundary_disk_points_sha256=self.boundary_disk_points_sha256,
            centering_record_sha256=self.centering_record_sha256,
            phase_source_evidence_sha256=self.phase_source_evidence_sha256,
            phase_record_sha256=self.phase_record_sha256,
            center=self.center,
            boundary_circle_maximum_residual=(self.boundary_circle_maximum_residual),
            center_to_origin_residual=self.center_to_origin_residual,
            circle_normalization=self.circle_normalization,
            centering_measure=self.centering_measure,
            residual_group=self.residual_group,
            phase_state=self.phase_state,
            coordinate_phase=self.coordinate_phase,
            phase_evidence_role=self.phase_evidence_role,
            anatomical_state=self.anatomical_state,
            has_anatomical_address=self.has_anatomical_address,
        )
        if self.certificate_sha256 != expected:
            raise ValueError("point-circle gauge certificate digest is stale")


def certify_point_circle_gauge(
    *,
    topology_sha256: str,
    base_carrier_sha256: str,
    canonical_carrier_sha256: str,
    centering_evidence: PhysicalAreaCenteringQuadratureEvidence,
    boundary_disk_points: np.ndarray,
    centering: HyperbolicAreaCentering,
    phase_evidence: LandmarkDiskPhaseSourceEvidence,
) -> PointCircleGaugeCertificate:
    """Certify circle normalization, physical-area centering, and phase state."""

    for name, value in (
        ("topology_sha256", topology_sha256),
        ("base_carrier_sha256", base_carrier_sha256),
        ("canonical_carrier_sha256", canonical_carrier_sha256),
    ):
        _validated_sha256(value, name=name)
    from .disk_pipeline import PhysicalAreaCenteringQuadratureEvidence

    if type(centering_evidence) is not PhysicalAreaCenteringQuadratureEvidence:
        raise TypeError(
            "centering_evidence must be PhysicalAreaCenteringQuadratureEvidence"
        )
    centering_evidence.validate_integrity()
    if (
        centering_evidence.topology_sha256 != topology_sha256
        or centering_evidence.base_carrier_sha256 != base_carrier_sha256
    ):
        raise ValueError("centering evidence does not bind the certified carrier")
    if type(centering) is not HyperbolicAreaCentering:
        raise TypeError("centering must be a HyperbolicAreaCentering record")
    centering_evidence.validate_final_fit(centering)
    if type(phase_evidence) is not LandmarkDiskPhaseSourceEvidence:
        raise TypeError("phase_evidence must be LandmarkDiskPhaseSourceEvidence")
    phase_evidence.validate_integrity()
    phase = phase_evidence.phase
    boundary = _disk_points(
        boundary_disk_points,
        name="boundary_disk_points",
        allow_boundary=True,
    )
    if len(boundary) < 3:
        raise ValueError("point-circle gauge requires at least three boundary points")
    boundary_residual = float(
        np.max(np.abs(np.linalg.norm(boundary, axis=1) - 1.0), initial=0.0)
    )
    centered_origin = apply_disk_automorphism(
        centering.barycenter[None, :],
        center=centering.barycenter,
        phase=0.0,
    )[0]
    origin_residual = float(np.linalg.norm(centered_origin))
    if phase.state is DiskPhaseState.FIXED:
        phase_state = PointCirclePhaseState.FIXED_COORDINATE_ONLY
        coordinate_phase = _phase(phase.phase)
    elif phase.evidence_role == "no_independent_landmarks":
        phase_state = PointCirclePhaseState.RESIDUAL_SO2_ORBIT
        coordinate_phase = None
    else:
        phase_state = PointCirclePhaseState.ABSTAINED
        coordinate_phase = None
    fields = {
        "topology_sha256": topology_sha256,
        "base_carrier_sha256": base_carrier_sha256,
        "canonical_carrier_sha256": canonical_carrier_sha256,
        "centering_evidence_sha256": centering_evidence.evidence_sha256,
        "boundary_disk_points_sha256": _canonical_float_array_sha256(
            boundary,
            tag=b"point-circle/boundary-points/v1\0",
        ),
        "centering_record_sha256": _centering_record_sha256(centering),
        "phase_source_evidence_sha256": phase_evidence.evidence_sha256,
        "phase_record_sha256": _phase_record_sha256(phase),
        "center": centering.barycenter,
        "boundary_circle_maximum_residual": boundary_residual,
        "center_to_origin_residual": origin_residual,
        "circle_normalization": "unit_circle_boundary",
        "centering_measure": centering.centering_measure,
        "residual_group": "SO(2)",
        "phase_state": phase_state,
        "coordinate_phase": coordinate_phase,
        "phase_evidence_role": phase.evidence_role,
        "anatomical_state": PointCircleAnatomicalState.NOT_ESTABLISHED,
        "has_anatomical_address": False,
    }
    digest = _point_circle_certificate_digest(**fields)
    return PointCircleGaugeCertificate(
        **fields,
        certificate_sha256=digest,
        _factory_token=_POINT_CIRCLE_FACTORY_TOKEN,
    )


def require_matching_point_circle_gauge(
    certificate: PointCircleGaugeCertificate,
    *,
    topology_sha256: str,
    base_carrier_sha256: str,
    canonical_carrier_sha256: str,
    centering_evidence: PhysicalAreaCenteringQuadratureEvidence,
    boundary_disk_points: np.ndarray,
    centering: HyperbolicAreaCentering,
    phase_evidence: LandmarkDiskPhaseSourceEvidence,
) -> None:
    """Replay and reject stale or independently substituted gauge evidence."""

    if type(certificate) is not PointCircleGaugeCertificate:
        raise TypeError("a PointCircleGaugeCertificate is required")
    certificate.validate_integrity()
    replayed = certify_point_circle_gauge(
        topology_sha256=topology_sha256,
        base_carrier_sha256=base_carrier_sha256,
        canonical_carrier_sha256=canonical_carrier_sha256,
        centering_evidence=centering_evidence,
        boundary_disk_points=boundary_disk_points,
        centering=centering,
        phase_evidence=phase_evidence,
    )
    if replayed.certificate_sha256 != certificate.certificate_sha256:
        raise ValueError("point-circle gauge certificate does not replay")


def fix_landmark_disk_phase(
    subject_landmarks: np.ndarray,
    reference_landmarks: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    concentration_tolerance: float = 1e-8,
) -> LandmarkDiskPhase:
    """Estimate the residual rotation from paired, externally identified landmarks."""

    subject = _disk_points(
        subject_landmarks,
        name="subject_landmarks",
        allow_boundary=True,
    )
    reference = _disk_points(
        reference_landmarks,
        name="reference_landmarks",
        allow_boundary=True,
    )
    if subject.shape != reference.shape or len(subject) == 0:
        raise ValueError(
            "subject and reference landmarks must have equal nonzero shape"
        )
    normalized = _normalized_landmark_weights(weights, count=len(subject))
    concentration_tolerance = _validated_concentration_tolerance(
        concentration_tolerance
    )
    subject_complex = _as_complex(subject)
    reference_complex = _as_complex(reference)
    usable = (np.abs(subject_complex) > 64.0 * np.finfo(np.float64).eps) & (
        np.abs(reference_complex) > 64.0 * np.finfo(np.float64).eps
    )
    usable_count = int(np.count_nonzero(usable))
    if usable_count == 0:
        concentration = 0.0
    else:
        usable_weights = normalized[usable]
        usable_weights /= np.sum(usable_weights)
        rotations = (
            reference_complex[usable]
            / np.abs(reference_complex[usable])
            * np.conjugate(subject_complex[usable] / np.abs(subject_complex[usable]))
        )
        resultant = np.sum(usable_weights * rotations)
        concentration = float(abs(resultant))
    if usable_count == 0 or concentration <= concentration_tolerance:
        return LandmarkDiskPhase(
            state=DiskPhaseState.ABSTAINED,
            phase=None,
            resultant_concentration=concentration,
            usable_landmark_count=usable_count,
            aligned_landmarks=None,
            anatomical_claim_eligible=False,
            _factory_token=_POINT_CIRCLE_FACTORY_TOKEN,
        )
    phase = float(np.angle(resultant))
    aligned = apply_disk_automorphism(subject, center=np.zeros(2), phase=phase)
    return LandmarkDiskPhase(
        state=DiskPhaseState.FIXED,
        phase=phase,
        resultant_concentration=concentration,
        usable_landmark_count=usable_count,
        aligned_landmarks=aligned,
        anatomical_claim_eligible=False,
        evidence_role="coordinate_phase_fit_not_address_validation",
        _factory_token=_POINT_CIRCLE_FACTORY_TOKEN,
    )


__all__ = [
    "DiskPhaseState",
    "HyperbolicAreaCentering",
    "LandmarkDiskPhase",
    "LandmarkDiskPhaseSourceEvidence",
    "PointCircleAnatomicalState",
    "PointCircleGaugeCertificate",
    "PointCirclePhaseState",
    "apply_disk_automorphism",
    "disk_automorphism_jacobian",
    "canonicalize_disk_boundary_image",
    "build_landmark_disk_phase_source_evidence",
    "certify_point_circle_gauge",
    "declare_residual_disk_phase_orbit_evidence",
    "fit_hyperbolic_area_centering",
    "fix_landmark_disk_phase",
    "inverse_disk_automorphism",
    "require_matching_point_circle_gauge",
]
