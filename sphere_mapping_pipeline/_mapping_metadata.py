"""Decode mapping metadata without fitting or changing a surface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .atlas.band import (
    ReferenceModulusChoice,
    TrainingModulusRow,
    select_reference_modulus,
)
from .atlas.topology import DeclaredCutMetadata, GeometryOrigin
from .mapping import DEFAULT_DISK_CHART, AnnulusInputs, DiskInputs, SurfaceKind


def _mapping_inputs(
    kind: SurfaceKind,
    metadata: dict[str, Any],
    *,
    chart: str | None,
    orientation: str | None,
) -> tuple[DiskInputs | None, AnnulusInputs | None]:
    """Decode only the metadata that belongs to this surface."""
    if kind is SurfaceKind.DISK:
        return _disk_inputs(metadata, orientation, chart), None
    if chart is not None:
        raise ValueError("a disk chart requires a one-boundary surface")
    if orientation is not None:
        raise ValueError("disk orientation requires a one-boundary surface")
    if kind is SurfaceKind.ANNULUS:
        return None, _annulus_inputs(metadata)
    if metadata:
        raise ValueError("closed surfaces do not accept mapping metadata")
    return None, None


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"manifest is unreadable: {path}") from error
    if not isinstance(value, dict):
        raise ValueError("manifest must contain a JSON object")
    return value


def _cut_metadata(data: object, *, name: str) -> DeclaredCutMetadata:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be an object")
    try:
        return DeclaredCutMetadata(
            biological_designation=data["biological_designation"],
            selection_provenance_method=data["selection_provenance_method"],
            location_definition=data["location_definition"],
            uncertainty_magnitude=data["uncertainty_magnitude"],
            uncertainty_units=data["uncertainty_units"],
            declared_homology_basis=data["declared_homology_basis"],
            geometry_origin=GeometryOrigin(data.get("geometry_origin", "native_input")),
        )
    except KeyError as error:
        raise ValueError(f"{name} is missing {error.args[0]}") from error


def _reference_choice(reference: object) -> ReferenceModulusChoice:
    if not isinstance(reference, dict):
        raise ValueError("annular metadata requires a reference object")
    raw_rows = reference.get("training_rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("annular reference requires training_rows")
    try:
        rows = [
            TrainingModulusRow(
                original_index=row["original_index"],
                subject_id=row["subject_id"],
                modulus=row["modulus"],
                source_digest=row["source_digest"],
            )
            for row in raw_rows
        ]
    except (KeyError, TypeError) as error:
        raise ValueError("annular training row is incomplete") from error
    return select_reference_modulus(
        rows,
        objective=reference.get("objective", "log_mean"),
        fold_id=reference["fold_id"],
        split_manifest_digest=reference["split_manifest_digest"],
    )


def _annulus_inputs(metadata: dict[str, Any]) -> AnnulusInputs:
    if "landmark_vertex_indices" in metadata or "reference_landmarks" in metadata:
        raise ValueError("annular metadata cannot include disk landmarks")
    choice = _reference_choice(metadata.get("reference"))
    try:
        start_boundary = np.asarray(metadata["start_boundary"])
        end_boundary = np.asarray(metadata["end_boundary"])
    except KeyError as error:
        raise ValueError(f"annular metadata is missing {error.args[0]}") from error
    origin = GeometryOrigin(metadata.get("geometry_origin", "native_input"))
    return AnnulusInputs(
        start_boundary=start_boundary,
        end_boundary=end_boundary,
        start_cut_metadata=_cut_metadata(metadata.get("start_cut"), name="start_cut"),
        end_cut_metadata=_cut_metadata(metadata.get("end_cut"), name="end_cut"),
        geometry_origin=origin,
        reference_choice=choice,
    )


def _disk_inputs(
    metadata: dict[str, Any],
    orientation: str | None,
    chart: str | None = None,
) -> DiskInputs:
    annular_fields = {
        "start_boundary",
        "end_boundary",
        "start_cut",
        "end_cut",
        "reference",
        "geometry_origin",
    }
    if annular_fields.intersection(metadata):
        raise ValueError(
            "disk metadata cannot include annular boundary or reference fields"
        )
    indices = metadata.get("landmark_vertex_indices")
    landmarks = metadata.get("reference_landmarks")
    if metadata and (indices is None or landmarks is None):
        raise ValueError(
            "disk metadata requires landmark_vertex_indices and reference_landmarks"
        )
    return DiskInputs(
        landmark_vertex_indices=(None if indices is None else np.asarray(indices)),
        reference_landmarks=(
            None if landmarks is None else np.asarray(landmarks, dtype=np.float64)
        ),
        orientation=orientation,
        chart=DEFAULT_DISK_CHART if chart is None else chart,
    )
