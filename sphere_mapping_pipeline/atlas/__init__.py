"""Certified disk and annular maps on the sphere.

Resolve the public names on first use so a disk fit need not load the
periodic solver and its transport machinery.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    ".contracts": ("AnnularAtlasConfig",),
    ".annular_pipeline": (
        "AnnularAtlasResult",
        "AnnularMappingError",
        "build_annular_spherical_atlas",
    ),
    ".band": (
        "ReferenceModulusChoice",
        "TrainingModulusRow",
        "select_reference_modulus",
    ),
    ".certificate": (
        "MapState",
        "MetricState",
        "NumericalQualityState",
    ),
    ".disk_pipeline": (
        "CertifiedDiskSphereAtlas",
        "DiskAtlasState",
        "DiskSphereAtlasError",
        "build_disk_sphere_atlas",
    ),
    ".disk_transport": (
        "DiskTransportRecord",
        "DoubledDiskDomain",
        "build_disk_transport",
        "build_doubled_disk_domain",
    ),
    ".topology": (
        "DeclaredCutMetadata",
        "GeometryOrigin",
    ),
    ".transport": (
        "AtlasTransportError",
        "NativeAtlasRecord",
        "build_native_atlas_record",
    ),
}
_MODULE = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = sorted(_MODULE)


def __getattr__(name: str) -> Any:
    if name not in _MODULE:
        raise AttributeError(name)
    value = getattr(import_module(_MODULE[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
