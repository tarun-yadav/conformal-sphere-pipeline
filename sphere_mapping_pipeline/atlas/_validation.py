"""Checks shared by native point queries and immutable field records."""

from numbers import Integral

import numpy as np


class AtlasTransportError(ValueError):
    """Invalid native record, field declaration, or atlas query."""


def _validated_barycentric(values: object) -> np.ndarray:
    barycentric = np.asarray(values, dtype=np.float64)
    if barycentric.shape != (3,) or not np.isfinite(barycentric).all():
        raise AtlasTransportError("barycentric coordinates must have shape (3,)")
    tolerance = 64.0 * np.finfo(float).eps
    if (
        np.any(barycentric < -tolerance)
        or abs(float(np.sum(barycentric)) - 1.0) > tolerance
    ):
        raise AtlasTransportError("barycentric coordinates must lie in the simplex")
    return barycentric


def _validated_index(value: object, *, upper: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    index = int(value)
    if index < 0 or index >= upper:
        raise IndexError(f"{name} is outside the valid range")
    return index


def _require_bytes_backed(values: np.ndarray, *, name: str) -> None:
    if values.flags.writeable or values.flags.owndata:
        raise ValueError(f"{name} is not persistently immutable")
    owner: object = values
    while isinstance(owner, np.ndarray):
        owner = owner.base
    if not isinstance(owner, bytes):
        raise ValueError(f"{name} is not backed by immutable bytes")


def _validate_digest(value: object, *, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value
