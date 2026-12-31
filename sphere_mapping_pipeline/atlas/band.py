"""Training-fold modulus normalization and analytic spherical-band geometry."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import InitVar, dataclass, field, fields as dataclass_fields
from enum import Enum, IntEnum
import hashlib
import hmac
import json
import math
from numbers import Complex, Integral, Real
from typing import ClassVar

import numpy as np

from .topology import _FactoryIssuedRecord, _require_factory_issued_record


_REFERENCE_CHOICE_FACTORY_TOKEN = object()
_REFERENCE_MODULUS_ALGORITHM_VERSION = "reference-modulus-selection-v1"
_REFERENCE_MODULUS_TIE_POLICY = "log-optimizer-interval-midpoint-v1"
_NORMALIZATION_ALGORITHM_VERSION = "conditional-sharp-radial-normalization-v1"
_TWO_PI = 2.0 * math.pi
_NORMALIZATION_FACTORY_TOKEN = object()
_GEOMETRY_FACTORY_TOKEN = object()
_EVALUATION_FACTORY_TOKEN = object()
_INVERSE_FACTORY_TOKEN = object()
_CLASSIFICATION_FACTORY_TOKEN = object()
_LOG_TWO = math.log(2.0)
_FLOAT_EPS = np.finfo(np.float64).eps
_DISTORTION_IDENTITY_RELATIVE_ERROR_BUDGET = 8.0 * _FLOAT_EPS
_FACTORY_ENDPOINT_ABSOLUTE_ERROR_BUDGET = 8.0 * _FLOAT_EPS
_SPHERE_UNIT_TOLERANCE = 128.0 * _FLOAT_EPS
_MAX_BOUNDARY_ROUNDING_STEPS = 256
_LOG_FLOAT_MAX = math.log(np.finfo(np.float64).max)
_MAX_ORIGINAL_INDEX = int(np.iinfo(np.int64).max)
_ASCII_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


class ReferenceModulusObjective(str, Enum):
    """Supported training-fold objectives in log-modulus coordinates."""

    LOG_MEAN = "log_mean"
    LOG_MEDIAN = "log_median"
    MINIMAX = "minimax"


class NumericalModulusEvidenceScope(str, Enum):
    """Numerical scope of a finite-modulus distortion statement."""

    SUPPLIED_NUMERICAL_MODULI_ONLY = "supplied_numerical_moduli_only"


class SharpAnnulusMapClass(str, Enum):
    """Map class in which radial modulus normalization is sharp."""

    ORIENTATION_PRESERVING_DEGREE_ONE_BOUNDARY_SETWISE_UNMARKED_UNTWISTED = (
        "orientation_preserving_degree_one_annulus_homeomorphisms_preserving_"
        "each_labeled_boundary_setwise_"
        "without_pointwise_angular_marking_without_prescribed_relative_twist"
    )


class ReferenceBandBoundary(str, Enum):
    """Fixed labels and hemispheres of the reference-band boundaries."""

    START_SOUTH = "start_south"
    END_NORTH = "end_north"


class ReferenceBandRegion(IntEnum):
    """Typed partition of the sphere into physical band and virtual caps."""

    SOUTH_VIRTUAL_CAP = 0
    PHYSICAL_BAND = 1
    NORTH_VIRTUAL_CAP = 2


class BandStage(str, Enum):
    """Stage that rejected a reference-band operation."""

    REFERENCE_SELECTION = "reference_selection"
    RADIAL_NORMALIZATION = "radial_normalization"
    GEOMETRY = "geometry"
    FORWARD_MAP = "forward_map"
    INVERSE_MAP = "inverse_map"
    CLASSIFICATION = "classification"


class BandFailureReason(str, Enum):
    """Typed reason for unavailable reference-band evidence."""

    INVALID_TRAINING_ROW = "invalid_training_row"
    INVALID_ORIGINAL_INDEX = "invalid_original_index"
    INVALID_SUBJECT_ID = "invalid_subject_id"
    INVALID_MODULUS = "invalid_modulus"
    MALFORMED_DIGEST = "malformed_digest"
    EMPTY_TRAINING_SET = "empty_training_set"
    DUPLICATE_ORIGINAL_INDEX = "duplicate_original_index"
    DUPLICATE_SUBJECT_ID = "duplicate_subject_id"
    UNSUPPORTED_OBJECTIVE = "unsupported_objective"
    INVALID_FOLD_ID = "invalid_fold_id"
    UNREPRESENTABLE_DISTORTION = "unrepresentable_distortion"
    INVALID_REFERENCE_CHOICE = "invalid_reference_choice"
    PROVENANCE_MISMATCH = "provenance_mismatch"
    UNREPRESENTABLE_METRIC = "unrepresentable_metric"
    UNREPRESENTABLE_REFERENCE_BAND = "unrepresentable_reference_band"
    INVALID_GEOMETRY = "invalid_geometry"
    INVALID_CYLINDER_COORDINATES = "invalid_cylinder_coordinates"
    INVALID_SPHERE_POINT = "invalid_sphere_point"
    POINT_OUTSIDE_CLOSED_BAND = "point_outside_closed_band"


class BandError(ValueError):
    """Typed failure to construct or evaluate reference-band evidence."""

    def __init__(
        self,
        stage: BandStage,
        reason: BandFailureReason,
        message: str,
    ) -> None:
        self.stage = stage
        self.reason = reason
        self.message = str(message)
        super().__init__(f"{stage.value}/{reason.value}: {self.message}")


def _raise_band_error(
    stage: BandStage,
    reason: BandFailureReason,
    message: str,
) -> None:
    raise BandError(stage, reason, message)


def _validate_digest(
    value: str,
    *,
    name: str,
    stage: BandStage = BandStage.REFERENCE_SELECTION,
) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or not value.isascii()
        or any(character not in _ASCII_HEX_DIGITS for character in value)
    ):
        _raise_band_error(
            stage,
            BandFailureReason.MALFORMED_DIGEST,
            f"{name} must be a SHA-256 hexadecimal digest",
        )
    return value.lower()


def _positive_float(
    value: Real,
    *,
    name: str,
    stage: BandStage = BandStage.REFERENCE_SELECTION,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        _raise_band_error(
            stage,
            BandFailureReason.INVALID_MODULUS,
            f"{name} must be a real number",
        )
    try:
        validated = float(value)
    except (OverflowError, TypeError, ValueError):
        _raise_band_error(
            stage,
            BandFailureReason.INVALID_MODULUS,
            f"{name} must be representable as binary64",
        )
    if not math.isfinite(validated) or validated <= 0.0:
        _raise_band_error(
            stage,
            BandFailureReason.INVALID_MODULUS,
            f"{name} must be finite and strictly positive",
        )
    return validated


def _is_canonical_float(value: object) -> bool:
    return type(value) is float and math.isfinite(value)


def _real_float_array(
    values: object,
    *,
    stage: BandStage,
    reason: BandFailureReason,
    message: str,
) -> np.ndarray:
    try:
        untyped = np.asarray(values)
        contains_object_complex = untyped.dtype.kind == "O" and any(
            isinstance(value, Complex) and not isinstance(value, Real)
            for value in untyped.flat
        )
        if np.iscomplexobj(untyped) or contains_object_complex:
            _raise_band_error(stage, reason, message)
        return np.asarray(untyped, dtype=np.float64)
    except BandError:
        raise
    except (OverflowError, TypeError, ValueError):
        _raise_band_error(stage, reason, message)


def _bytes_backed_array(values: object, dtype: np.dtype) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    shape = array.shape
    contiguous = np.ascontiguousarray(array)
    return np.frombuffer(
        contiguous.tobytes(order="C"),
        dtype=contiguous.dtype,
    ).reshape(shape)


def _has_immutable_bytes_storage(values: np.ndarray) -> bool:
    if values.flags.writeable:
        return False
    owner: object = values
    while isinstance(owner, np.ndarray):
        owner = owner.base
        if owner is None:
            return False
    return isinstance(owner, bytes)


def _factory_record_contents_match(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    try:
        record_fields = dataclass_fields(type(expected))
    except TypeError:
        return False
    for item in record_fields:
        try:
            actual_value = getattr(actual, item.name)
            expected_value = getattr(expected, item.name)
        except (AttributeError, TypeError):
            return False
        if isinstance(expected_value, np.ndarray):
            if (
                not isinstance(actual_value, np.ndarray)
                or actual_value.dtype != expected_value.dtype
                or actual_value.shape != expected_value.shape
                or not _has_immutable_bytes_storage(actual_value)
                or not np.array_equal(actual_value, expected_value)
            ):
                return False
        elif type(actual_value) is not type(expected_value):
            return False
        elif actual_value != expected_value:
            return False
    return True


def _require_sealed_band_record(
    value: object,
    expected_type: type,
    *,
    stage: BandStage,
    message: str,
) -> None:
    try:
        _require_factory_issued_record(value, expected_type)
    except (AttributeError, TypeError):
        _raise_band_error(
            stage,
            BandFailureReason.PROVENANCE_MISMATCH,
            message,
        )


@dataclass(frozen=True, slots=True)
class TrainingModulusRow:
    """One explicitly supplied training subject and its numerical modulus."""

    original_index: int
    subject_id: str
    modulus: float
    source_digest: str

    def __post_init__(self) -> None:
        if isinstance(self.original_index, bool) or not isinstance(
            self.original_index, Integral
        ):
            _raise_band_error(
                BandStage.REFERENCE_SELECTION,
                BandFailureReason.INVALID_ORIGINAL_INDEX,
                "original_index must be an integer",
            )
        original_index = int(self.original_index)
        if original_index < 0 or original_index > _MAX_ORIGINAL_INDEX:
            _raise_band_error(
                BandStage.REFERENCE_SELECTION,
                BandFailureReason.INVALID_ORIGINAL_INDEX,
                "original_index must be representable as a nonnegative int64",
            )
        if not isinstance(self.subject_id, str) or not self.subject_id:
            _raise_band_error(
                BandStage.REFERENCE_SELECTION,
                BandFailureReason.INVALID_SUBJECT_ID,
                "subject_id must be nonempty text",
            )

        object.__setattr__(self, "original_index", original_index)
        object.__setattr__(
            self,
            "modulus",
            _positive_float(self.modulus, name="modulus"),
        )
        object.__setattr__(
            self,
            "source_digest",
            _validate_digest(self.source_digest, name="source_digest"),
        )


@dataclass(frozen=True, slots=True)
class ReferenceModulusChoice(_FactoryIssuedRecord):
    """Factory-issued training-fold reference choice and finite-set evidence."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = (
        _REFERENCE_CHOICE_FACTORY_TOKEN
    )
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    objective: ReferenceModulusObjective
    algorithm_version: str
    tie_policy: str
    fold_id: str
    split_manifest_digest: str
    reference_modulus: float
    original_indices: np.ndarray = field(compare=False, repr=False)
    subject_ids: tuple[str, ...]
    training_moduli: np.ndarray = field(compare=False, repr=False)
    source_digests: tuple[str, ...]
    signed_log_residuals: np.ndarray = field(compare=False, repr=False)
    absolute_log_dilations: np.ndarray = field(compare=False, repr=False)
    dilatations: np.ndarray = field(compare=False, repr=False)
    maximum_dilatation: float
    binding_digest: str
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _REFERENCE_CHOICE_FACTORY_TOKEN:
            raise TypeError(
                "ReferenceModulusChoice must be created by select_reference_modulus"
            )
        object.__setattr__(
            self,
            "original_indices",
            _bytes_backed_array(self.original_indices, np.dtype(np.int64)),
        )
        for name in (
            "training_moduli",
            "signed_log_residuals",
            "absolute_log_dilations",
            "dilatations",
        ):
            object.__setattr__(
                self,
                name,
                _bytes_backed_array(getattr(self, name), np.dtype(np.float64)),
            )
        self._seal_factory_record(_factory_token)

    @property
    def m_star(self) -> float:
        """Mathematical alias for the selected reference modulus."""

        return self.reference_modulus

    @property
    def K_i(self) -> np.ndarray:
        """Per-training-subject sharp finite-modulus dilatations."""

        return self.dilatations

    @property
    def max_K_i(self) -> float:
        """Largest sharp finite-training-set dilatation."""

        return self.maximum_dilatation

    @property
    def ordered_provenance(self) -> tuple[TrainingModulusRow, ...]:
        """Canonical training rows ordered by their original indices."""

        return tuple(
            TrainingModulusRow(
                original_index=int(original_index),
                subject_id=subject_id,
                modulus=float(modulus),
                source_digest=source_digest,
            )
            for original_index, subject_id, modulus, source_digest in zip(
                self.original_indices,
                self.subject_ids,
                self.training_moduli,
                self.source_digests,
                strict=True,
            )
        )

    def __copy__(self) -> ReferenceModulusChoice:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> ReferenceModulusChoice:
        memo[id(self)] = self
        return self


@dataclass(frozen=True, slots=True)
class ConditionalSharpRadialNormalizationEvidence(_FactoryIssuedRecord):
    """Sharpness evidence conditional on supplied moduli and the unmarked map class."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _NORMALIZATION_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    algorithm_version: str
    binding_digest: str
    reference_binding_digest: str
    subject_modulus: float
    source_digest: str
    reference_modulus: float
    alpha: float
    signed_log_dilation: float
    beltrami_magnitude: float
    dilatation: float
    source_metric: np.ndarray = field(compare=False, repr=False)
    target_metric: np.ndarray = field(compare=False, repr=False)
    generalized_singular_values: np.ndarray = field(compare=False, repr=False)
    normalized_s_is_identity: bool
    numerical_scope: NumericalModulusEvidenceScope
    map_class: SharpAnnulusMapClass
    claims_population_bound: bool
    claims_continuum_numerical_bound: bool
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _NORMALIZATION_FACTORY_TOKEN:
            raise TypeError(
                "ConditionalSharpRadialNormalizationEvidence must be created "
                "by certify_conditional_sharp_radial_normalization"
            )
        for name, shape in (
            ("source_metric", (2, 2)),
            ("target_metric", (2, 2)),
            ("generalized_singular_values", (2,)),
        ):
            values = _bytes_backed_array(
                getattr(self, name),
                np.dtype(np.float64),
            )
            if values.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            object.__setattr__(self, name, values)
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> ConditionalSharpRadialNormalizationEvidence:
        return self

    @property
    def metric_coordinate_order(self) -> tuple[str, str]:
        """Coordinate order of the exported source and target metric tensors."""

        return ("s", "theta")

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> ConditionalSharpRadialNormalizationEvidence:
        memo[id(self)] = self
        return self


@dataclass(frozen=True, slots=True)
class ReferenceBandGeometry(_FactoryIssuedRecord):
    """Immutable constants for one analytically embedded closed spherical band."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _GEOMETRY_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    reference_binding_digest: str
    geometry_binding_digest: str
    reference_modulus: float
    a: float
    inverse_a: float
    b: float
    boundary_sech: float
    inverse_boundary_sech: float
    boundary_tanh: float
    south_boundary_latitude: float
    north_boundary_latitude: float
    virtual_cap_angular_radius: float
    start_boundary: ReferenceBandBoundary
    end_boundary: ReferenceBandBoundary
    physical_band_is_closed: bool
    south_virtual_cap_is_open: bool
    north_virtual_cap_is_open: bool
    virtual_caps_have_physical_field_values: bool
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _GEOMETRY_FACTORY_TOKEN:
            raise TypeError(
                "ReferenceBandGeometry must be created by build_reference_band_geometry"
            )
        self._seal_factory_record(_factory_token)

    @property
    def q_b(self) -> float:
        """Boundary value of ``sech(pi * m_*)``."""

        return self.boundary_sech

    @property
    def t_b(self) -> float:
        """Boundary value of ``tanh(pi * m_*)``."""

        return self.boundary_tanh

    @property
    def cap_angular_radius(self) -> float:
        """Pole-centered angular radius shared by the virtual caps."""

        return self.virtual_cap_angular_radius

    def __copy__(self) -> ReferenceBandGeometry:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> ReferenceBandGeometry:
        memo[id(self)] = self
        return self


@dataclass(frozen=True, slots=True)
class ReferenceBandEvaluation(_FactoryIssuedRecord):
    """Immutable unit vectors and analytic first derivatives of the band map."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _EVALUATION_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    geometry_reference_binding_digest: str
    s: np.ndarray = field(compare=False, repr=False)
    phase: np.ndarray = field(compare=False, repr=False)
    y: np.ndarray = field(compare=False, repr=False)
    sech_y: np.ndarray = field(compare=False, repr=False)
    tanh_y: np.ndarray = field(compare=False, repr=False)
    unit_vectors: np.ndarray = field(compare=False, repr=False)
    E_theta: np.ndarray = field(compare=False, repr=False)
    E_s: np.ndarray = field(compare=False, repr=False)
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _EVALUATION_FACTORY_TOKEN:
            raise TypeError(
                "ReferenceBandEvaluation must be created by evaluate_reference_band"
            )
        for name in ("s", "y", "sech_y", "tanh_y"):
            object.__setattr__(
                self,
                name,
                _bytes_backed_array(getattr(self, name), np.dtype(np.float64)),
            )
        object.__setattr__(
            self,
            "phase",
            _bytes_backed_array(self.phase, np.dtype(np.complex128)),
        )
        coordinate_shape = self.s.shape
        if any(
            getattr(self, name).shape != coordinate_shape
            for name in ("phase", "y", "sech_y", "tanh_y")
        ):
            raise ValueError("evaluation scalar arrays must have one common shape")
        for name in ("unit_vectors", "E_theta", "E_s"):
            values = _bytes_backed_array(
                getattr(self, name),
                np.dtype(np.float64),
            )
            if values.shape != coordinate_shape + (3,):
                raise ValueError(
                    f"{name} must have the coordinate shape followed by length 3"
                )
            object.__setattr__(self, name, values)
        self._seal_factory_record(_factory_token)

    @property
    def points(self) -> np.ndarray:
        """Alias for the exported unit-sphere vectors."""

        return self.unit_vectors

    def __copy__(self) -> ReferenceBandEvaluation:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> ReferenceBandEvaluation:
        memo[id(self)] = self
        return self


@dataclass(frozen=True, slots=True)
class ReferenceBandInverse(_FactoryIssuedRecord):
    """Stable inverse coordinates with authoritative circle-valued phase."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _INVERSE_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    geometry_reference_binding_digest: str
    s: np.ndarray = field(compare=False, repr=False)
    phase: np.ndarray = field(compare=False, repr=False)
    principal_theta: np.ndarray = field(compare=False, repr=False)
    radial_distance: np.ndarray = field(compare=False, repr=False)
    phase_is_authoritative: bool
    principal_theta_is_display_only: bool
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _INVERSE_FACTORY_TOKEN:
            raise TypeError(
                "ReferenceBandInverse must be created by invert_reference_band"
            )
        for name in ("s", "principal_theta", "radial_distance"):
            object.__setattr__(
                self,
                name,
                _bytes_backed_array(getattr(self, name), np.dtype(np.float64)),
            )
        object.__setattr__(
            self,
            "phase",
            _bytes_backed_array(self.phase, np.dtype(np.complex128)),
        )
        if any(
            getattr(self, name).shape != self.s.shape
            for name in ("phase", "principal_theta", "radial_distance")
        ):
            raise ValueError("inverse coordinate arrays must have one common shape")
        self._seal_factory_record(_factory_token)

    def __copy__(self) -> ReferenceBandInverse:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> ReferenceBandInverse:
        memo[id(self)] = self
        return self


@dataclass(frozen=True, slots=True)
class ReferenceBandClassification(_FactoryIssuedRecord):
    """Immutable exhaustive region codes and physical/virtual masks."""

    _factory_record_token: ClassVar[object] = object()
    _factory_record_constructor_token: ClassVar[object] = _CLASSIFICATION_FACTORY_TOKEN
    _factory_record_token_parameter: ClassVar[str] = "_factory_token"

    geometry_reference_binding_digest: str
    region_codes: np.ndarray = field(compare=False, repr=False)
    physical_band_mask: np.ndarray = field(compare=False, repr=False)
    south_virtual_cap_mask: np.ndarray = field(compare=False, repr=False)
    north_virtual_cap_mask: np.ndarray = field(compare=False, repr=False)
    physical_field_value_mask: np.ndarray = field(compare=False, repr=False)
    _factory_token: InitVar[object]

    def __post_init__(self, _factory_token: object) -> None:
        if _factory_token is not _CLASSIFICATION_FACTORY_TOKEN:
            raise TypeError(
                "ReferenceBandClassification must be created by classify_reference_band"
            )
        region_codes = _bytes_backed_array(
            self.region_codes,
            np.dtype(np.uint8),
        )
        object.__setattr__(self, "region_codes", region_codes)
        for name in (
            "physical_band_mask",
            "south_virtual_cap_mask",
            "north_virtual_cap_mask",
            "physical_field_value_mask",
        ):
            values = _bytes_backed_array(
                getattr(self, name),
                np.dtype(np.bool_),
            )
            if values.shape != region_codes.shape:
                raise ValueError("classification arrays must have one common shape")
            object.__setattr__(self, name, values)
        mask_count = (
            self.physical_band_mask.astype(np.uint8)
            + self.south_virtual_cap_mask.astype(np.uint8)
            + self.north_virtual_cap_mask.astype(np.uint8)
        )
        if not np.all(mask_count == 1):
            raise ValueError("band and cap masks must be disjoint and exhaustive")
        if not np.array_equal(
            self.physical_field_value_mask,
            self.physical_band_mask,
        ):
            raise ValueError("physical field values must exist only on the band")
        expected_codes = np.where(
            self.south_virtual_cap_mask,
            int(ReferenceBandRegion.SOUTH_VIRTUAL_CAP),
            np.where(
                self.north_virtual_cap_mask,
                int(ReferenceBandRegion.NORTH_VIRTUAL_CAP),
                int(ReferenceBandRegion.PHYSICAL_BAND),
            ),
        ).astype(np.uint8, copy=False)
        if not np.array_equal(self.region_codes, expected_codes):
            raise ValueError("region_codes must agree exactly with the region masks")
        self._seal_factory_record(_factory_token)

    @property
    def physical_band(self) -> np.ndarray:
        """Return the stored mask of points in the closed physical band."""
        return self.physical_band_mask

    @property
    def south_cap(self) -> np.ndarray:
        """Return the stored mask of the open southern virtual cap.

        These points have no physical field values.
        """
        return self.south_virtual_cap_mask

    @property
    def north_cap(self) -> np.ndarray:
        """Return the stored mask of the open northern virtual cap.

        These points have no physical field values.
        """
        return self.north_virtual_cap_mask

    def __copy__(self) -> ReferenceBandClassification:
        return self

    def __deepcopy__(
        self,
        memo: dict[int, object],
    ) -> ReferenceBandClassification:
        memo[id(self)] = self
        return self


def _overflow_safe_sech(values: object) -> np.ndarray:
    absolute = np.abs(np.asarray(values, dtype=np.float64))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        numerator = np.exp(_LOG_TWO - absolute)
        denominator = 1.0 + np.exp(-2.0 * absolute)
    return numerator / denominator


def _geometry_binding(
    *,
    reference_binding_digest: str,
    reference_modulus: float,
    a: float,
    inverse_a: float,
    b: float,
    boundary_sech: float,
    inverse_boundary_sech: float,
    boundary_tanh: float,
    south_boundary_latitude: float,
    north_boundary_latitude: float,
    virtual_cap_angular_radius: float,
    start_boundary: ReferenceBandBoundary,
    end_boundary: ReferenceBandBoundary,
    physical_band_is_closed: bool,
    south_virtual_cap_is_open: bool,
    north_virtual_cap_is_open: bool,
    virtual_caps_have_physical_field_values: bool,
) -> str:
    payload = {
        "a": a.hex(),
        "b": b.hex(),
        "boundary_sech": boundary_sech.hex(),
        "boundary_tanh": boundary_tanh.hex(),
        "end_boundary": end_boundary.value,
        "inverse_a": inverse_a.hex(),
        "inverse_boundary_sech": inverse_boundary_sech.hex(),
        "north_boundary_latitude": north_boundary_latitude.hex(),
        "north_virtual_cap_is_open": north_virtual_cap_is_open,
        "physical_band_is_closed": physical_band_is_closed,
        "reference_binding_digest": reference_binding_digest,
        "reference_modulus": reference_modulus.hex(),
        "south_boundary_latitude": south_boundary_latitude.hex(),
        "south_virtual_cap_is_open": south_virtual_cap_is_open,
        "start_boundary": start_boundary.value,
        "virtual_cap_angular_radius": virtual_cap_angular_radius.hex(),
        "virtual_caps_have_physical_field_values": (
            virtual_caps_have_physical_field_values
        ),
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(
        b"sphere-mapping-pipeline/reference-band-geometry/v1\0" + canonical
    ).hexdigest()


def build_reference_band_geometry(
    *,
    reference_choice: ReferenceModulusChoice,
) -> ReferenceBandGeometry:
    """Build representable constants for the closed band and open virtual caps."""

    choice = _require_valid_reference_choice(
        reference_choice,
        stage=BandStage.GEOMETRY,
    )
    reference_modulus = choice.reference_modulus
    a = _TWO_PI * reference_modulus
    b = 0.5 * a
    inverse_a = math.inf if a == 0.0 else 1.0 / a
    boundary_sech = float(_overflow_safe_sech(b))
    inverse_boundary_sech = math.inf if boundary_sech == 0.0 else 1.0 / boundary_sech
    required_factors = (a, inverse_a, boundary_sech, inverse_boundary_sech)
    if (
        any(not math.isfinite(value) or value == 0.0 for value in required_factors)
        or a != 2.0 * b
    ):
        _raise_band_error(
            BandStage.GEOMETRY,
            BandFailureReason.UNREPRESENTABLE_REFERENCE_BAND,
            "a, its exact half b, and all required band factors must be representable",
        )

    boundary_tanh = math.tanh(b)
    boundary_latitude = math.atan2(boundary_tanh, boundary_sech)
    cap_angular_radius = math.atan2(boundary_sech, boundary_tanh)
    geometry_binding_digest = _geometry_binding(
        reference_binding_digest=choice.binding_digest,
        reference_modulus=reference_modulus,
        a=a,
        inverse_a=inverse_a,
        b=b,
        boundary_sech=boundary_sech,
        inverse_boundary_sech=inverse_boundary_sech,
        boundary_tanh=boundary_tanh,
        south_boundary_latitude=-boundary_latitude,
        north_boundary_latitude=boundary_latitude,
        virtual_cap_angular_radius=cap_angular_radius,
        start_boundary=ReferenceBandBoundary.START_SOUTH,
        end_boundary=ReferenceBandBoundary.END_NORTH,
        physical_band_is_closed=True,
        south_virtual_cap_is_open=True,
        north_virtual_cap_is_open=True,
        virtual_caps_have_physical_field_values=False,
    )
    geometry = ReferenceBandGeometry(
        reference_binding_digest=choice.binding_digest,
        geometry_binding_digest=geometry_binding_digest,
        reference_modulus=reference_modulus,
        a=a,
        inverse_a=inverse_a,
        b=b,
        boundary_sech=boundary_sech,
        inverse_boundary_sech=inverse_boundary_sech,
        boundary_tanh=boundary_tanh,
        south_boundary_latitude=-boundary_latitude,
        north_boundary_latitude=boundary_latitude,
        virtual_cap_angular_radius=cap_angular_radius,
        start_boundary=ReferenceBandBoundary.START_SOUTH,
        end_boundary=ReferenceBandBoundary.END_NORTH,
        physical_band_is_closed=True,
        south_virtual_cap_is_open=True,
        north_virtual_cap_is_open=True,
        virtual_caps_have_physical_field_values=False,
        _factory_token=_GEOMETRY_FACTORY_TOKEN,
    )
    _verify_factory_geometry_self_consistency(geometry)
    return geometry


def _require_geometry(
    geometry: ReferenceBandGeometry,
    *,
    stage: BandStage,
) -> ReferenceBandGeometry:
    if type(geometry) is not ReferenceBandGeometry:
        _raise_band_error(
            stage,
            BandFailureReason.INVALID_GEOMETRY,
            "geometry must be factory-issued ReferenceBandGeometry",
        )
    _require_sealed_band_record(
        geometry,
        ReferenceBandGeometry,
        stage=stage,
        message="reference band geometry is not a sealed factory record",
    )
    try:
        reference_binding_digest = geometry.reference_binding_digest
        geometry_binding_digest = geometry.geometry_binding_digest
    except AttributeError:
        _raise_band_error(
            stage,
            BandFailureReason.PROVENANCE_MISMATCH,
            "reference band geometry digest fields are missing",
        )
    validated_reference_binding = _validate_digest(
        reference_binding_digest,
        name="reference_binding_digest",
        stage=stage,
    )
    validated_geometry_binding = _validate_digest(
        geometry_binding_digest,
        name="geometry_binding_digest",
        stage=stage,
    )
    try:
        scalar_fields = (
            geometry.reference_modulus,
            geometry.a,
            geometry.inverse_a,
            geometry.b,
            geometry.boundary_sech,
            geometry.inverse_boundary_sech,
            geometry.boundary_tanh,
            geometry.south_boundary_latitude,
            geometry.north_boundary_latitude,
            geometry.virtual_cap_angular_radius,
        )
        expected_a = _TWO_PI * geometry.reference_modulus
        expected_b = 0.5 * expected_a
        expected_boundary_sech = float(_overflow_safe_sech(expected_b))
        expected_boundary_tanh = math.tanh(expected_b)
        expected_latitude = math.atan2(
            expected_boundary_tanh,
            expected_boundary_sech,
        )
        expected_cap_radius = math.atan2(
            expected_boundary_sech,
            expected_boundary_tanh,
        )
        if (
            reference_binding_digest != validated_reference_binding
            or geometry_binding_digest != validated_geometry_binding
            or not all(_is_canonical_float(value) for value in scalar_fields)
            or geometry.reference_modulus <= 0.0
            or geometry.a <= 0.0
            or geometry.inverse_a <= 0.0
            or geometry.b <= 0.0
            or geometry.boundary_sech <= 0.0
            or geometry.inverse_boundary_sech <= 0.0
            or geometry.boundary_tanh <= 0.0
            or geometry.a != expected_a
            or geometry.inverse_a != 1.0 / expected_a
            or geometry.b != expected_b
            or geometry.boundary_sech != expected_boundary_sech
            or geometry.inverse_boundary_sech != 1.0 / expected_boundary_sech
            or geometry.boundary_tanh != expected_boundary_tanh
            or geometry.south_boundary_latitude != -expected_latitude
            or geometry.north_boundary_latitude != expected_latitude
            or geometry.virtual_cap_angular_radius != expected_cap_radius
            or geometry.a != 2.0 * geometry.b
            or geometry.inverse_a != 1.0 / geometry.a
            or geometry.inverse_boundary_sech != 1.0 / geometry.boundary_sech
            or geometry.start_boundary is not ReferenceBandBoundary.START_SOUTH
            or geometry.end_boundary is not ReferenceBandBoundary.END_NORTH
            or type(geometry.physical_band_is_closed) is not bool
            or type(geometry.south_virtual_cap_is_open) is not bool
            or type(geometry.north_virtual_cap_is_open) is not bool
            or type(geometry.virtual_caps_have_physical_field_values) is not bool
            or not geometry.physical_band_is_closed
            or not geometry.south_virtual_cap_is_open
            or not geometry.north_virtual_cap_is_open
            or geometry.virtual_caps_have_physical_field_values
        ):
            raise ValueError("geometry fields are not canonical")
        expected_binding = _geometry_binding(
            reference_binding_digest=validated_reference_binding,
            reference_modulus=geometry.reference_modulus,
            a=geometry.a,
            inverse_a=geometry.inverse_a,
            b=geometry.b,
            boundary_sech=geometry.boundary_sech,
            inverse_boundary_sech=geometry.inverse_boundary_sech,
            boundary_tanh=geometry.boundary_tanh,
            south_boundary_latitude=geometry.south_boundary_latitude,
            north_boundary_latitude=geometry.north_boundary_latitude,
            virtual_cap_angular_radius=geometry.virtual_cap_angular_radius,
            start_boundary=geometry.start_boundary,
            end_boundary=geometry.end_boundary,
            physical_band_is_closed=geometry.physical_band_is_closed,
            south_virtual_cap_is_open=geometry.south_virtual_cap_is_open,
            north_virtual_cap_is_open=geometry.north_virtual_cap_is_open,
            virtual_caps_have_physical_field_values=(
                geometry.virtual_caps_have_physical_field_values
            ),
        )
        if not hmac.compare_digest(expected_binding, validated_geometry_binding):
            raise ValueError("geometry binding mismatch")
    except (AttributeError, TypeError, ValueError, OverflowError):
        _raise_band_error(
            stage,
            BandFailureReason.PROVENANCE_MISMATCH,
            "reference band geometry contents are stale or malformed",
        )
    return geometry


def _require_matching_reference_band_geometry(
    geometry: ReferenceBandGeometry,
    *,
    reference_choice: ReferenceModulusChoice,
    stage: BandStage,
) -> ReferenceBandGeometry:
    choice = _require_valid_reference_choice(reference_choice, stage=stage)
    band = _require_geometry(geometry, stage=stage)
    try:
        replayed = build_reference_band_geometry(reference_choice=choice)
        if not _factory_record_contents_match(band, replayed):
            raise ValueError("geometry does not match sealed reference choice")
    except Exception:
        _raise_band_error(
            stage,
            BandFailureReason.PROVENANCE_MISMATCH,
            "reference band geometry does not match its generating choice",
        )
    return band


def _broadcast_cylinder_coordinates(
    s: object,
    theta: object,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        message = "s and theta must be broadcast-compatible real binary64 values"
        s_values = _real_float_array(
            s,
            stage=BandStage.FORWARD_MAP,
            reason=BandFailureReason.INVALID_CYLINDER_COORDINATES,
            message=message,
        )
        theta_values = _real_float_array(
            theta,
            stage=BandStage.FORWARD_MAP,
            reason=BandFailureReason.INVALID_CYLINDER_COORDINATES,
            message=message,
        )
        s_values, theta_values = np.broadcast_arrays(s_values, theta_values)
    except BandError:
        raise
    except (OverflowError, TypeError, ValueError):
        _raise_band_error(
            BandStage.FORWARD_MAP,
            BandFailureReason.INVALID_CYLINDER_COORDINATES,
            message,
        )
    if (
        not np.isfinite(s_values).all()
        or not np.isfinite(theta_values).all()
        or np.any(s_values < 0.0)
        or np.any(s_values > 1.0)
    ):
        _raise_band_error(
            BandStage.FORWARD_MAP,
            BandFailureReason.INVALID_CYLINDER_COORDINATES,
            "s must lie in [0, 1] and theta must be finite",
        )
    return s_values, theta_values


def _validated_sphere_points(
    points: object,
    *,
    stage: BandStage,
) -> np.ndarray:
    values = _real_float_array(
        points,
        stage=stage,
        reason=BandFailureReason.INVALID_SPHERE_POINT,
        message="points must be real binary64 vectors",
    )
    if values.ndim == 0 or values.shape[-1] != 3:
        _raise_band_error(
            stage,
            BandFailureReason.INVALID_SPHERE_POINT,
            "points must have final dimension 3",
        )
    if not np.isfinite(values).all():
        _raise_band_error(
            stage,
            BandFailureReason.INVALID_SPHERE_POINT,
            "sphere points must be finite",
        )
    norms = np.hypot(np.hypot(values[..., 0], values[..., 1]), values[..., 2])
    if np.any(np.abs(norms - 1.0) > _SPHERE_UNIT_TOLERANCE):
        _raise_band_error(
            stage,
            BandFailureReason.INVALID_SPHERE_POINT,
            "sphere points must already have unit norm",
        )
    return values


def _open_cap_masks(
    geometry: ReferenceBandGeometry,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radial_distance = np.hypot(points[..., 0], points[..., 1])
    z_values = points[..., 2]
    strictly_poleward = (
        radial_distance * geometry.boundary_tanh
        < np.abs(z_values) * geometry.boundary_sech
    )
    north_cap = (z_values > 0.0) & strictly_poleward
    south_cap = (z_values < 0.0) & strictly_poleward
    return south_cap, north_cap, radial_distance


def _round_endpoint_radial_pair_toward_band(
    geometry: ReferenceBandGeometry,
    y_values: np.ndarray,
    radial_x: np.ndarray,
    radial_y: np.ndarray,
    z_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Round only endpoint positions toward the closed side of the cap rule."""

    represented_boundary = (y_values == -geometry.b) | (y_values == geometry.b)
    if not np.any(represented_boundary):
        return radial_x, radial_y

    rounded_x = np.array(radial_x, copy=True)
    rounded_y = np.array(radial_y, copy=True)
    for values in (rounded_x, rounded_y):
        outward = np.copysign(np.inf, values)
        move = represented_boundary & (values != 0.0)
        values[move] = np.nextafter(
            values[move],
            outward[move],
        )

    for _ in range(_MAX_BOUNDARY_ROUNDING_STEPS):
        points = np.stack((rounded_x, rounded_y, z_values), axis=-1)
        south_cap, north_cap, radial_distance = _open_cap_masks(geometry, points)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            reconstructed_s = (
                0.5 + np.arcsinh(z_values / radial_distance) * geometry.inverse_a
            )
        needs_repair = represented_boundary & (
            south_cap
            | north_cap
            | ~np.isfinite(reconstructed_s)
            | (reconstructed_s < 0.0)
            | (reconstructed_s > 1.0)
        )
        if not np.any(needs_repair):
            norms = np.hypot(radial_distance, z_values)
            if np.any(np.abs(norms - 1.0) > _SPHERE_UNIT_TOLERANCE):
                break
            return rounded_x, rounded_y
        for values in (rounded_x, rounded_y):
            move = needs_repair & (values != 0.0)
            values[move] = np.nextafter(
                values[move],
                np.copysign(np.inf, values[move]),
            )
    _raise_band_error(
        BandStage.FORWARD_MAP,
        BandFailureReason.UNREPRESENTABLE_REFERENCE_BAND,
        "represented boundary cannot satisfy sphere, cap, and inverse invariants",
    )


def evaluate_reference_band(
    *,
    geometry: ReferenceBandGeometry,
    s: object,
    theta: object,
) -> ReferenceBandEvaluation:
    """Evaluate the centered analytic band map and its first derivatives."""

    band = _require_geometry(geometry, stage=BandStage.FORWARD_MAP)
    s_values, theta_values = _broadcast_cylinder_coordinates(s, theta)
    periodic_theta = np.remainder(theta_values, _TWO_PI)
    cosine = np.cos(periodic_theta)
    sine = np.sin(periodic_theta)
    y = band.a * (s_values - 0.5)
    sech_y = _overflow_safe_sech(y)
    tanh_y = np.tanh(y)
    phase = cosine + 1j * sine
    analytic_radial_x = sech_y * cosine
    analytic_radial_y = sech_y * sine
    point_x, point_y = _round_endpoint_radial_pair_toward_band(
        band,
        y,
        analytic_radial_x,
        analytic_radial_y,
        tanh_y,
    )
    unit_vectors = np.stack(
        (point_x, point_y, tanh_y),
        axis=-1,
    )
    E_theta = np.stack(
        (-sech_y * sine, sech_y * cosine, np.zeros_like(sech_y)),
        axis=-1,
    )
    E_s = band.a * np.stack(
        (
            -sech_y * tanh_y * cosine,
            -sech_y * tanh_y * sine,
            sech_y * sech_y,
        ),
        axis=-1,
    )
    return ReferenceBandEvaluation(
        geometry_reference_binding_digest=band.reference_binding_digest,
        s=s_values,
        phase=phase,
        y=y,
        sech_y=sech_y,
        tanh_y=tanh_y,
        unit_vectors=unit_vectors,
        E_theta=E_theta,
        E_s=E_s,
        _factory_token=_EVALUATION_FACTORY_TOKEN,
    )


def invert_reference_band(
    *,
    geometry: ReferenceBandGeometry,
    points: object,
) -> ReferenceBandInverse:
    """Invert valid closed-band unit vectors without normalization or clipping."""

    band = _require_geometry(geometry, stage=BandStage.INVERSE_MAP)
    point_values = _validated_sphere_points(points, stage=BandStage.INVERSE_MAP)
    south_cap, north_cap, radial_distance = _open_cap_masks(band, point_values)
    if np.any(south_cap | north_cap):
        _raise_band_error(
            BandStage.INVERSE_MAP,
            BandFailureReason.POINT_OUTSIDE_CLOSED_BAND,
            "inverse points must lie in the closed physical band",
        )
    if np.any(radial_distance <= 0.0):
        _raise_band_error(
            BandStage.INVERSE_MAP,
            BandFailureReason.INVALID_SPHERE_POINT,
            "closed-band inverse requires hypot(X, Y) > 0",
        )

    x_values = point_values[..., 0]
    y_values = point_values[..., 1]
    z_values = point_values[..., 2]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        axial_ratio = z_values / radial_distance
        s_values = 0.5 + np.arcsinh(axial_ratio) * band.inverse_a
        phase = (x_values + 1j * y_values) / radial_distance
    principal_theta = np.arctan2(y_values, x_values)
    if (
        not np.isfinite(s_values).all()
        or not np.isfinite(phase.real).all()
        or not np.isfinite(phase.imag).all()
    ):
        _raise_band_error(
            BandStage.INVERSE_MAP,
            BandFailureReason.INVALID_SPHERE_POINT,
            "inverse coordinates are not representable",
        )
    if np.any(s_values < 0.0) or np.any(s_values > 1.0):
        _raise_band_error(
            BandStage.INVERSE_MAP,
            BandFailureReason.POINT_OUTSIDE_CLOSED_BAND,
            "reconstructed s must lie in the closed interval [0, 1]",
        )
    return ReferenceBandInverse(
        geometry_reference_binding_digest=band.reference_binding_digest,
        s=s_values,
        phase=phase,
        principal_theta=principal_theta,
        radial_distance=radial_distance,
        phase_is_authoritative=True,
        principal_theta_is_display_only=True,
        _factory_token=_INVERSE_FACTORY_TOKEN,
    )


def classify_reference_band(
    *,
    geometry: ReferenceBandGeometry,
    points: object,
) -> ReferenceBandClassification:
    """Partition valid unit vectors by pole-centered angles into band and caps."""

    band = _require_geometry(geometry, stage=BandStage.CLASSIFICATION)
    point_values = _validated_sphere_points(
        points,
        stage=BandStage.CLASSIFICATION,
    )
    south_cap, north_cap, _ = _open_cap_masks(band, point_values)
    physical_band = ~(south_cap | north_cap)
    region_codes = np.where(
        south_cap,
        int(ReferenceBandRegion.SOUTH_VIRTUAL_CAP),
        np.where(
            north_cap,
            int(ReferenceBandRegion.NORTH_VIRTUAL_CAP),
            int(ReferenceBandRegion.PHYSICAL_BAND),
        ),
    ).astype(np.uint8, copy=False)
    return ReferenceBandClassification(
        geometry_reference_binding_digest=band.reference_binding_digest,
        region_codes=region_codes,
        physical_band_mask=physical_band,
        south_virtual_cap_mask=south_cap,
        north_virtual_cap_mask=north_cap,
        physical_field_value_mask=physical_band,
        _factory_token=_CLASSIFICATION_FACTORY_TOKEN,
    )


def _verify_factory_geometry_self_consistency(
    geometry: ReferenceBandGeometry,
) -> None:
    theta = np.asarray(
        [
            0.0,
            np.nextafter(0.0, 1.0),
            math.pi / 4.0,
            math.pi / 2.0,
            math.pi,
            _TWO_PI,
        ]
    )
    expected_s = np.concatenate((np.zeros(theta.size), np.ones(theta.size)))
    try:
        forward = evaluate_reference_band(
            geometry=geometry,
            s=expected_s,
            theta=np.tile(theta, 2),
        )
        classification = classify_reference_band(
            geometry=geometry,
            points=forward.unit_vectors,
        )
        inverse = invert_reference_band(
            geometry=geometry,
            points=forward.unit_vectors,
        )
    except BandError:
        _raise_band_error(
            BandStage.GEOMETRY,
            BandFailureReason.UNREPRESENTABLE_REFERENCE_BAND,
            "factory endpoint forward/classification/inverse check failed",
        )
    expected_y = np.where(expected_s == 0.0, -geometry.b, geometry.b)
    endpoint_error = np.abs(inverse.s - expected_s)
    if (
        geometry.a != 2.0 * geometry.b
        or abs(math.hypot(geometry.boundary_sech, geometry.boundary_tanh) - 1.0)
        > _SPHERE_UNIT_TOLERANCE
        or not np.array_equal(forward.y, expected_y)
        or not np.all(classification.physical_band_mask)
        or np.any(endpoint_error > _FACTORY_ENDPOINT_ABSOLUTE_ERROR_BUDGET)
    ):
        _raise_band_error(
            BandStage.GEOMETRY,
            BandFailureReason.UNREPRESENTABLE_REFERENCE_BAND,
            "stored constants do not maintain closed-band endpoint invariants",
        )


def _reference_choice_binding(
    *,
    objective: ReferenceModulusObjective,
    algorithm_version: str,
    tie_policy: str,
    fold_id: str,
    split_manifest_digest: str,
    reference_modulus: float,
    rows: tuple[TrainingModulusRow, ...],
    signed_log_residuals: np.ndarray,
    absolute_log_dilations: np.ndarray,
    dilatations: np.ndarray,
    maximum_dilatation: float,
) -> str:
    payload = {
        "algorithm_version": algorithm_version,
        "fold_id": fold_id,
        "maximum_dilatation": maximum_dilatation.hex(),
        "objective": objective.value,
        "reference_modulus": reference_modulus.hex(),
        "rows": [
            {
                "absolute_log_dilation": float(absolute).hex(),
                "dilatation": float(dilatation).hex(),
                "modulus": row.modulus.hex(),
                "original_index": row.original_index,
                "signed_log_residual": float(residual).hex(),
                "source_digest": row.source_digest,
                "subject_id": row.subject_id,
            }
            for row, residual, absolute, dilatation in zip(
                rows,
                signed_log_residuals,
                absolute_log_dilations,
                dilatations,
                strict=True,
            )
        ],
        "split_manifest_digest": split_manifest_digest,
        "tie_policy": tie_policy,
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(
        b"sphere-mapping-pipeline/reference-modulus-choice/v1\0" + canonical
    ).hexdigest()


def _require_valid_reference_choice(
    reference_choice: ReferenceModulusChoice,
    *,
    stage: BandStage,
) -> ReferenceModulusChoice:
    if type(reference_choice) is not ReferenceModulusChoice:
        _raise_band_error(
            stage,
            BandFailureReason.INVALID_REFERENCE_CHOICE,
            "reference_choice must be factory-issued",
        )
    _require_sealed_band_record(
        reference_choice,
        ReferenceModulusChoice,
        stage=stage,
        message="reference choice is not a sealed factory record",
    )
    try:
        split_manifest_digest = reference_choice.split_manifest_digest
        binding_digest = reference_choice.binding_digest
    except AttributeError:
        _raise_band_error(
            stage,
            BandFailureReason.PROVENANCE_MISMATCH,
            "reference choice digest fields are missing",
        )
    validated_split_digest = _validate_digest(
        split_manifest_digest,
        name="split_manifest_digest",
        stage=stage,
    )
    validated_binding_digest = _validate_digest(
        binding_digest,
        name="binding_digest",
        stage=stage,
    )
    try:
        array_fields = (
            reference_choice.original_indices,
            reference_choice.training_moduli,
            reference_choice.signed_log_residuals,
            reference_choice.absolute_log_dilations,
            reference_choice.dilatations,
        )
        if (
            type(reference_choice.objective) is not ReferenceModulusObjective
            or type(reference_choice.algorithm_version) is not str
            or reference_choice.algorithm_version
            != _REFERENCE_MODULUS_ALGORITHM_VERSION
            or type(reference_choice.tie_policy) is not str
            or reference_choice.tie_policy != _REFERENCE_MODULUS_TIE_POLICY
            or type(reference_choice.fold_id) is not str
            or not reference_choice.fold_id
            or split_manifest_digest != validated_split_digest
            or binding_digest != validated_binding_digest
            or not _is_canonical_float(reference_choice.reference_modulus)
            or reference_choice.reference_modulus <= 0.0
            or not _is_canonical_float(reference_choice.maximum_dilatation)
            or reference_choice.maximum_dilatation < 1.0
            or type(reference_choice.subject_ids) is not tuple
            or type(reference_choice.source_digests) is not tuple
            or not all(isinstance(values, np.ndarray) for values in array_fields)
            or reference_choice.original_indices.dtype != np.dtype(np.int64)
            or any(values.dtype != np.dtype(np.float64) for values in array_fields[1:])
            or any(values.ndim != 1 for values in array_fields)
        ):
            raise ValueError("reference choice fields are not canonical")
        row_count = reference_choice.original_indices.size
        if (
            row_count == 0
            or len(reference_choice.subject_ids) != row_count
            or len(reference_choice.source_digests) != row_count
            or any(values.size != row_count for values in array_fields[1:])
            or not all(
                np.isfinite(values).all()
                for values in (
                    reference_choice.training_moduli,
                    reference_choice.signed_log_residuals,
                    reference_choice.absolute_log_dilations,
                    reference_choice.dilatations,
                )
            )
        ):
            raise ValueError("reference choice arrays are inconsistent")
        rows = tuple(
            TrainingModulusRow(
                original_index=int(original_index),
                subject_id=subject_id,
                modulus=float(modulus),
                source_digest=source_digest,
            )
            for original_index, subject_id, modulus, source_digest in zip(
                reference_choice.original_indices,
                reference_choice.subject_ids,
                reference_choice.training_moduli,
                reference_choice.source_digests,
                strict=True,
            )
        )
        expected_binding = _reference_choice_binding(
            objective=reference_choice.objective,
            algorithm_version=reference_choice.algorithm_version,
            tie_policy=reference_choice.tie_policy,
            fold_id=reference_choice.fold_id,
            split_manifest_digest=validated_split_digest,
            reference_modulus=reference_choice.reference_modulus,
            rows=rows,
            signed_log_residuals=reference_choice.signed_log_residuals,
            absolute_log_dilations=reference_choice.absolute_log_dilations,
            dilatations=reference_choice.dilatations,
            maximum_dilatation=reference_choice.maximum_dilatation,
        )
        if not hmac.compare_digest(expected_binding, validated_binding_digest):
            raise ValueError("reference choice binding mismatch")
        replayed = select_reference_modulus(
            rows,
            objective=reference_choice.objective,
            fold_id=reference_choice.fold_id,
            split_manifest_digest=validated_split_digest,
        )
        if not _factory_record_contents_match(reference_choice, replayed):
            raise ValueError("reference choice does not match optimizer replay")
    except Exception:
        _raise_band_error(
            stage,
            BandFailureReason.PROVENANCE_MISMATCH,
            "reference choice contents do not match factory provenance",
        )
    return reference_choice


def _metric_for_modulus(modulus: float, *, stage: BandStage) -> np.ndarray:
    scale = _TWO_PI * modulus
    if not math.isfinite(scale) or scale == 0.0:
        _raise_band_error(
            stage,
            BandFailureReason.UNREPRESENTABLE_METRIC,
            "cylinder metric is not representable in binary64",
        )
    inverse_scale = 1.0 / scale
    scale_squared = scale * scale
    if not math.isfinite(scale_squared) or scale_squared == 0.0:
        _raise_band_error(
            stage,
            BandFailureReason.UNREPRESENTABLE_METRIC,
            "cylinder metric is not representable in binary64",
        )
    inverse_scale_squared = 1.0 / scale_squared
    if any(
        not math.isfinite(value) or value == 0.0
        for value in (inverse_scale, inverse_scale_squared)
    ):
        _raise_band_error(
            stage,
            BandFailureReason.UNREPRESENTABLE_METRIC,
            "cylinder metric and its factors must be representable in binary64",
        )
    return np.diag([scale_squared, 1.0])


def _conditional_distortion(
    reference_modulus: float,
    subject_modulus: float,
) -> tuple[float, float, float, float]:
    stage = BandStage.RADIAL_NORMALIZATION
    signed_log_dilation = math.log(reference_modulus) - math.log(subject_modulus)
    if (
        not math.isfinite(signed_log_dilation)
        or abs(signed_log_dilation) > _LOG_FLOAT_MAX
    ):
        _raise_band_error(
            stage,
            BandFailureReason.UNREPRESENTABLE_DISTORTION,
            "alpha and K must be finite and nonzero in binary64",
        )
    alpha = reference_modulus / subject_modulus
    reverse_alpha = subject_modulus / reference_modulus
    if any(
        not math.isfinite(value) or value == 0.0 for value in (alpha, reverse_alpha)
    ):
        _raise_band_error(
            stage,
            BandFailureReason.UNREPRESENTABLE_DISTORTION,
            "both direct modulus ratios must be finite and nonzero in binary64",
        )
    dilatation = max(alpha, reverse_alpha)
    if not math.isfinite(dilatation) or dilatation < 1.0:
        _raise_band_error(
            stage,
            BandFailureReason.UNREPRESENTABLE_DISTORTION,
            "K must be finite with K >= 1",
        )
    # Sterbenz makes K - 1 exact through K=2; above it, use the stable complement.
    if dilatation <= 2.0:
        beltrami_magnitude = (dilatation - 1.0) / (dilatation + 1.0)
    else:
        beltrami_magnitude = 1.0 - 2.0 / (dilatation + 1.0)
    if (
        not math.isfinite(beltrami_magnitude)
        or beltrami_magnitude < 0.0
        or beltrami_magnitude >= 1.0
    ):
        _raise_band_error(
            stage,
            BandFailureReason.UNREPRESENTABLE_DISTORTION,
            "|mu| must be finite with 0 <= |mu| < 1",
        )
    recovered_dilatation = (1.0 + beltrami_magnitude) / (1.0 - beltrami_magnitude)
    if not math.isfinite(recovered_dilatation) or not math.isclose(
        recovered_dilatation,
        dilatation,
        rel_tol=_DISTORTION_IDENTITY_RELATIVE_ERROR_BUDGET,
        abs_tol=0.0,
    ):
        _raise_band_error(
            stage,
            BandFailureReason.UNREPRESENTABLE_DISTORTION,
            "the K=(1+|mu|)/(1-|mu|) identity exceeds its binary64 error budget",
        )
    return (
        alpha,
        signed_log_dilation,
        beltrami_magnitude,
        dilatation,
    )


def _normalization_binding(
    *,
    reference_binding_digest: str,
    subject_modulus: float,
    source_digest: str,
    reference_modulus: float,
    alpha: float,
    signed_log_dilation: float,
    beltrami_magnitude: float,
    dilatation: float,
    source_metric: np.ndarray,
    target_metric: np.ndarray,
    generalized_singular_values: np.ndarray,
) -> str:
    payload = {
        "algorithm_version": _NORMALIZATION_ALGORITHM_VERSION,
        "alpha": alpha.hex(),
        "beltrami_magnitude": beltrami_magnitude.hex(),
        "claims_continuum_numerical_bound": False,
        "claims_population_bound": False,
        "dilatation": dilatation.hex(),
        "generalized_singular_values": [
            float(value).hex() for value in generalized_singular_values
        ],
        "map_class": (
            SharpAnnulusMapClass.ORIENTATION_PRESERVING_DEGREE_ONE_BOUNDARY_SETWISE_UNMARKED_UNTWISTED.value
        ),
        "normalized_s_is_identity": True,
        "numerical_scope": (
            NumericalModulusEvidenceScope.SUPPLIED_NUMERICAL_MODULI_ONLY.value
        ),
        "reference_binding_digest": reference_binding_digest,
        "reference_modulus": reference_modulus.hex(),
        "signed_log_dilation": signed_log_dilation.hex(),
        "source_digest": source_digest,
        "source_metric": [float(value).hex() for value in source_metric.flat],
        "subject_modulus": subject_modulus.hex(),
        "target_metric": [float(value).hex() for value in target_metric.flat],
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(
        b"sphere-mapping-pipeline/conditional-radial-normalization/v1\0" + canonical
    ).hexdigest()


def certify_conditional_sharp_radial_normalization(
    *,
    reference_choice: ReferenceModulusChoice,
    subject_modulus: Real,
    source_digest: str,
) -> ConditionalSharpRadialNormalizationEvidence:
    """Apply a frozen training choice to any supplied subject modulus."""

    choice = _require_valid_reference_choice(
        reference_choice,
        stage=BandStage.RADIAL_NORMALIZATION,
    )
    modulus = _positive_float(
        subject_modulus,
        name="subject_modulus",
        stage=BandStage.RADIAL_NORMALIZATION,
    )
    digest = _validate_digest(
        source_digest,
        name="source_digest",
        stage=BandStage.RADIAL_NORMALIZATION,
    )
    (
        alpha,
        signed_log_dilation,
        beltrami_magnitude,
        dilatation,
    ) = _conditional_distortion(choice.reference_modulus, modulus)
    source_metric = _metric_for_modulus(
        modulus,
        stage=BandStage.RADIAL_NORMALIZATION,
    )
    target_metric = _metric_for_modulus(
        choice.reference_modulus,
        stage=BandStage.RADIAL_NORMALIZATION,
    )
    generalized_singular_values = np.sort(np.asarray([alpha, 1.0]))
    binding_digest = _normalization_binding(
        reference_binding_digest=choice.binding_digest,
        subject_modulus=modulus,
        source_digest=digest,
        reference_modulus=choice.reference_modulus,
        alpha=alpha,
        signed_log_dilation=signed_log_dilation,
        beltrami_magnitude=beltrami_magnitude,
        dilatation=dilatation,
        source_metric=source_metric,
        target_metric=target_metric,
        generalized_singular_values=generalized_singular_values,
    )

    return ConditionalSharpRadialNormalizationEvidence(
        algorithm_version=_NORMALIZATION_ALGORITHM_VERSION,
        binding_digest=binding_digest,
        reference_binding_digest=choice.binding_digest,
        subject_modulus=modulus,
        source_digest=digest,
        reference_modulus=choice.reference_modulus,
        alpha=alpha,
        signed_log_dilation=signed_log_dilation,
        beltrami_magnitude=beltrami_magnitude,
        dilatation=dilatation,
        source_metric=source_metric,
        target_metric=target_metric,
        generalized_singular_values=generalized_singular_values,
        normalized_s_is_identity=True,
        numerical_scope=(NumericalModulusEvidenceScope.SUPPLIED_NUMERICAL_MODULI_ONLY),
        map_class=(
            SharpAnnulusMapClass.ORIENTATION_PRESERVING_DEGREE_ONE_BOUNDARY_SETWISE_UNMARKED_UNTWISTED
        ),
        claims_population_bound=False,
        claims_continuum_numerical_bound=False,
        _factory_token=_NORMALIZATION_FACTORY_TOKEN,
    )


def select_reference_modulus(
    training_rows: Iterable[TrainingModulusRow],
    *,
    objective: ReferenceModulusObjective | str,
    fold_id: str,
    split_manifest_digest: str,
) -> ReferenceModulusChoice:
    """Select one reference modulus solely from explicitly supplied training rows."""

    try:
        selected_objective = ReferenceModulusObjective(objective)
    except (TypeError, ValueError):
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.UNSUPPORTED_OBJECTIVE,
            "objective must be log_mean, log_median, or minimax",
        )
    if not isinstance(fold_id, str) or not fold_id:
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.INVALID_FOLD_ID,
            "fold_id must be nonempty text",
        )
    validated_split_digest = _validate_digest(
        split_manifest_digest,
        name="split_manifest_digest",
    )
    try:
        supplied_rows = tuple(training_rows)
    except TypeError:
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.INVALID_TRAINING_ROW,
            "training_rows must be an iterable of TrainingModulusRow values",
        )
    if not supplied_rows:
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.EMPTY_TRAINING_SET,
            "training_rows must be nonempty",
        )
    if any(not isinstance(row, TrainingModulusRow) for row in supplied_rows):
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.INVALID_TRAINING_ROW,
            "training_rows must contain TrainingModulusRow values",
        )
    try:
        validated_rows = tuple(
            TrainingModulusRow(
                original_index=row.original_index,
                subject_id=row.subject_id,
                modulus=row.modulus,
                source_digest=row.source_digest,
            )
            for row in supplied_rows
        )
    except AttributeError:
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.INVALID_TRAINING_ROW,
            "training row fields are missing or malformed",
        )
    rows = tuple(sorted(validated_rows, key=lambda row: row.original_index))
    if len({row.original_index for row in rows}) != len(rows):
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.DUPLICATE_ORIGINAL_INDEX,
            "training_rows contain duplicate original indices",
        )
    if len({row.subject_id for row in rows}) != len(rows):
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.DUPLICATE_SUBJECT_ID,
            "training_rows contain duplicate subject IDs",
        )

    log_moduli = np.asarray([math.log(row.modulus) for row in rows])
    if selected_objective is ReferenceModulusObjective.LOG_MEAN:
        selected_log_modulus = math.fsum(map(float, log_moduli)) / len(rows)
    elif selected_objective is ReferenceModulusObjective.LOG_MEDIAN:
        ordered_logs = sorted(map(float, log_moduli))
        midpoint = len(ordered_logs) // 2
        if len(ordered_logs) % 2:
            selected_log_modulus = ordered_logs[midpoint]
        else:
            selected_log_modulus = (
                math.fsum((ordered_logs[midpoint - 1], ordered_logs[midpoint])) / 2.0
            )
    else:
        selected_log_modulus = (
            math.fsum((float(np.min(log_moduli)), float(np.max(log_moduli)))) / 2.0
        )

    reference_modulus = math.exp(selected_log_modulus)
    signed_log_residuals = selected_log_modulus - log_moduli
    absolute_log_dilations = np.abs(signed_log_residuals)
    if np.any(absolute_log_dilations > _LOG_FLOAT_MAX):
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.UNREPRESENTABLE_DISTORTION,
            "finite-set dilatation is not representable in binary64",
        )
    dilatations = np.exp(absolute_log_dilations)
    maximum_dilatation = float(np.max(dilatations))
    if (
        not math.isfinite(reference_modulus)
        or reference_modulus <= 0.0
        or not np.isfinite(dilatations).all()
    ):
        _raise_band_error(
            BandStage.REFERENCE_SELECTION,
            BandFailureReason.UNREPRESENTABLE_DISTORTION,
            "selected modulus or finite-set dilatation is not representable",
        )
    binding_digest = _reference_choice_binding(
        objective=selected_objective,
        algorithm_version=_REFERENCE_MODULUS_ALGORITHM_VERSION,
        tie_policy=_REFERENCE_MODULUS_TIE_POLICY,
        fold_id=fold_id,
        split_manifest_digest=validated_split_digest,
        reference_modulus=reference_modulus,
        rows=rows,
        signed_log_residuals=signed_log_residuals,
        absolute_log_dilations=absolute_log_dilations,
        dilatations=dilatations,
        maximum_dilatation=maximum_dilatation,
    )
    return ReferenceModulusChoice(
        objective=selected_objective,
        algorithm_version=_REFERENCE_MODULUS_ALGORITHM_VERSION,
        tie_policy=_REFERENCE_MODULUS_TIE_POLICY,
        fold_id=fold_id,
        split_manifest_digest=validated_split_digest,
        reference_modulus=reference_modulus,
        original_indices=np.asarray(
            [row.original_index for row in rows],
            dtype=np.int64,
        ),
        subject_ids=tuple(row.subject_id for row in rows),
        training_moduli=np.asarray([row.modulus for row in rows]),
        source_digests=tuple(row.source_digest for row in rows),
        signed_log_residuals=signed_log_residuals,
        absolute_log_dilations=absolute_log_dilations,
        dilatations=dilatations,
        maximum_dilatation=maximum_dilatation,
        binding_digest=binding_digest,
        _factory_token=_REFERENCE_CHOICE_FACTORY_TOKEN,
    )
