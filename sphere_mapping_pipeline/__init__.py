"""Spherical maps of closed, disk and annular triangle meshes."""

from importlib import import_module
from typing import Any


_LAZY_EXPORTS = {
    "AnnulusInputs": (".mapping", "AnnulusInputs"),
    "BalancedCircle": (".atlas.balanced_circle", "BalancedCircle"),
    "fit_balanced_circle": (".atlas.balanced_circle", "fit_balanced_circle"),
    "DiskInputs": (".mapping", "DiskInputs"),
    "MappingResult": (".mapping", "MappingResult"),
    "MissingMappingInputError": (".mapping", "MissingMappingInputError"),
    "ParameterizationResult": (".spherical.parameterize", "ParameterizationResult"),
    "StereographicConfig": (".spherical.stereographic", "StereographicConfig"),
    "SurfaceKind": (".mapping", "SurfaceKind"),
    "SurfaceTopology": (".mapping", "SurfaceTopology"),
    "UnsupportedTopologyError": (".mapping", "UnsupportedTopologyError"),
    "classify_surface": (".mapping", "classify_surface"),
    "load_triangle_mesh": (".io", "load_triangle_mesh"),
    "map_surface": (".mapping", "map_surface"),
    "parameterize_sphere": (".spherical.parameterize", "parameterize_sphere"),
    "validate_triangle_mesh": (".mesh_qc", "validate_triangle_mesh"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


__all__ = [
    "AnnulusInputs",
    "BalancedCircle",
    "DiskInputs",
    "MappingResult",
    "MissingMappingInputError",
    "ParameterizationResult",
    "StereographicConfig",
    "SurfaceKind",
    "SurfaceTopology",
    "UnsupportedTopologyError",
    "__version__",
    "classify_surface",
    "fit_balanced_circle",
    "load_triangle_mesh",
    "map_surface",
    "parameterize_sphere",
    "validate_triangle_mesh",
]

__version__ = "0.4.0rc1"
