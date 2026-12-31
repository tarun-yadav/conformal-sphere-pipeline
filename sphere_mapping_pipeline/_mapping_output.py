"""Encode a certified map and publish its coordinates and report together."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .atlas.annular_pipeline import AnnularAtlasResult
from .atlas.balanced_circle import BALANCED_CIRCLE_VERSION, BalancedCircle
from .atlas.band import evaluate_reference_band
from .atlas.disk_candidates import (
    CertifiedDiskCandidateSelection,
    DiskCandidateDisposition,
)
from .atlas.disk_pipeline import CertifiedDiskSphereAtlas
from .atlas.hemisphere import disk_to_hemisphere
from .mapping import MappingResult
from .spherical.parameterize import ParameterizationResult

_BFF_FIELDS = (
    "algorithm_version",
    "iteration_count",
    "maximum_iterations",
    "final_scale_factor_change",
    "convergence_tolerance",
    "converged",
)


def _disk_selection_evidence(
    selection: CertifiedDiskCandidateSelection,
) -> dict[str, Any]:
    certificate = selection.selected_certificate
    report: dict[str, Any] = {
        "selected_backend": selection.selected_backend,
        "certificate_sha256": certificate.certificate_sha256,
        "objective_name": selection.objective_name,
        "objective_value": certificate.symmetric_dirichlet_mean,
    }
    if selection.selected_backend == "bff_disk_clean_room":
        winner = next(
            attempt
            for attempt in selection.attempts
            if attempt.disposition is DiskCandidateDisposition.SELECTED
        )
        # The last boundary update and the geometric certificate test different things.
        diagnostics = json.loads(winner.provenance)
        report["bff"] = {key: diagnostics[key] for key in _BFF_FIELDS}
    return report


def _balanced_evidence(
    result: MappingResult, payload: BalancedCircle, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    disk = payload.disk
    native = payload.native
    if result.curvature_meridian != payload.placement:
        raise ValueError("balanced circle and output orientation differ")
    disk.validate_integrity()
    if not (
        np.array_equal(result.native_vertices, native.source_vertices)
        and np.array_equal(result.native_faces, native.source_faces)
    ):
        raise ValueError("balanced circle and output mesh differ")
    arrays["disk_vertices"] = native.uv
    arrays["sphere_vertices"] = payload.placement.forward(disk_to_hemisphere(native.uv))
    source = disk.source_bff_candidate.evidence
    return {
        "disk_chart": BALANCED_CIRCLE_VERSION,
        "has_anatomical_address": False,
        "support": "union of native_faces in disk_vertices",
        "carrier_sha256": native.carrier_sha256,
        "disk_construction": {
            "backend": disk.certificate.backend,
            "certificate_sha256": disk.certificate.certificate_sha256,
            "uv_sha256": disk.certificate.uv_sha256,
            "harmonic_solve_residual": disk.harmonic_solve_residual,
            "fallback_selected": False,
            "boundary_bff": {key: getattr(source, key) for key in _BFF_FIELDS},
        },
        "balance": {
            "measure": "physical area of all native triangles",
            "order": payload.order,
            "check_order": payload.check_order,
            "check_mean_norm": payload.check_mean,
            "max_vertex_chord_shift": payload.max_vertex_shift,
        },
        "orientation": {
            "method": "curvature-meridian",
            "source_frame": "disk_to_hemisphere(disk_vertices)",
            **asdict(payload.placement),
        },
    }


def _fan_evidence(
    result: MappingResult,
    payload: CertifiedDiskSphereAtlas,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    disk = payload.canonical_carrier.disk_vertex_samples
    arrays["disk_vertices"] = disk
    arrays["sphere_vertices"] = disk_to_hemisphere(disk)
    evidence = {
        "disk_chart": "selected-fan-v1",
        "state": payload.state.value,
        "disk_selection": _disk_selection_evidence(payload.selection),
        "gauge_statement": payload.gauge_statement,
        "has_anatomical_address": payload.has_anatomical_address,
        "carrier_sha256": payload.canonical_carrier.carrier_sha256,
    }
    if result.curvature_meridian is not None:
        orientation = result.curvature_meridian
        arrays["sphere_vertices"] = orientation.forward(arrays["sphere_vertices"])
        evidence["orientation"] = {
            "method": "curvature-meridian",
            "source_frame": "disk_to_hemisphere(disk_vertices)",
            **asdict(orientation),
        }
    return evidence


def _encode_chart(
    result: MappingResult, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    payload = result.payload
    if isinstance(payload, ParameterizationResult):
        arrays["sphere_vertices"] = payload.sphere
        return payload.info
    if isinstance(payload, BalancedCircle):
        return _balanced_evidence(result, payload, arrays)
    if isinstance(payload, CertifiedDiskSphereAtlas):
        return _fan_evidence(result, payload, arrays)
    if isinstance(payload, AnnularAtlasResult):
        record = payload.native_record
        original = record.original_vertex_working_indices
        # A refined annulus can contain extra vertices. Sample only the input
        # vertices on the sphere and keep the periodic samples in working order.
        arrays["sphere_vertices"] = evaluate_reference_band(
            geometry=record.reference_geometry,
            s=payload.certificate.longitudinal_v[original],
            theta=2 * np.pi * payload.certificate.canonical_u[original],
        ).unit_vectors
        arrays["original_vertex_working_indices"] = original
        arrays["periodic_coordinates"] = np.column_stack(
            (payload.certificate.canonical_u, payload.certificate.longitudinal_v)
        )
        return {
            "construction": payload.construction,
            "certificate_sha256": payload.certificate.certificate_binding_digest,
            "native_record_sha256": payload.native_record.record_binding_digest,
        }
    raise TypeError(f"unsupported mapping payload {type(payload)!r}")


def _write_mapping_result(output: Path, result: MappingResult) -> Path:
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "native_vertices": result.native_vertices,
        "native_faces": result.native_faces,
    }
    evidence = _encode_chart(result, arrays)
    manifest_path = output.with_suffix(".json")
    for path in (output, manifest_path):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"mapping destination must be a regular file: {path}")
    if output.exists() and manifest_path.exists() and output.samefile(manifest_path):
        raise ValueError("mapping destinations refer to the same file")

    manifest = json.dumps(
        {
            "schema_version": "sphere-map-result-v1",
            "topology": result.topology.kind.value,
            "euler_characteristic": result.topology.euler_characteristic,
            "boundary_count": len(result.topology.boundary_loops),
            "vertex_count": len(result.native_vertices),
            "face_count": len(result.native_faces),
            "npz": output.name,
            "evidence": evidence,
        },
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    _publish_mapping_pair(output, arrays, manifest_path, manifest)
    return manifest_path


def _publish_mapping_pair(output, arrays, manifest_path, manifest):
    """Stage both files on the destination volume. Publish the manifest last."""
    staging = output.with_name(f".{output.name}.pending")
    staging.mkdir(mode=0o700)
    archive = staging / output.name
    report = staging / manifest_path.name
    old_archive = staging / "previous-archive"
    old_report = staging / "previous-report"
    try:
        np.savez_compressed(archive, **arrays)
        report.write_text(manifest + "\n", encoding="utf-8")
        # Withdraw the previous manifest before changing the coordinates.
        if manifest_path.exists():
            manifest_path.replace(old_report)
        try:
            if output.exists():
                output.replace(old_archive)
            archive.replace(output)
            report.replace(manifest_path)
        except OSError:
            if old_archive.exists():
                old_archive.replace(output)
            elif not archive.exists():
                output.unlink(missing_ok=True)
            if old_report.exists():
                old_report.replace(manifest_path)
            raise
        old_archive.unlink(missing_ok=True)
        old_report.unlink(missing_ok=True)
    finally:
        # Retain backups for recovery if the filesystem also refused rollback.
        if not old_archive.exists() and not old_report.exists():
            archive.unlink(missing_ok=True)
            report.unlink(missing_ok=True)
            staging.rmdir()
