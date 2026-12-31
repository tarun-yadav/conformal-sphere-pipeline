"""Certified mapping of one annular surface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .band import (
    BandError,
    ReferenceBandGeometry,
    ReferenceModulusChoice,
    build_reference_band_geometry,
)
from .certificate import (
    AtlasCertificateError,
    FloaterRescueConstruction,
    MapState,
    MetricState,
    NumericalQualityState,
    PeriodicAtlasMapCertificate,
    certify_floater_rescue_map,
    certify_uniformization_map,
    construct_floater_rescue,
)
from .contracts import AnnularAtlasConfig
from .contracts import (
    AtlasThresholds as AtlasThresholds,
)  # Preserve the original import path.
from .embedding import (
    PhysicalEmbeddingCertificate,
    PhysicalEmbeddingError,
    validate_physical_embedding,
)
from .topology import (
    AnnularTopology,
    DeclaredCutMetadata,
    GeometryOrigin,
    SyntheticPreprocessingMetadata,
    validate_annular_topology,
)
from .transport import (
    AtlasTransportError,
    NativeAtlasRecord,
    build_native_atlas_record,
    require_matching_native_atlas_record,
)
from .uniformization import (
    AnnularUniformizationSolve,
    UniformizationError,
    uniformize_annulus,
)


@dataclass(frozen=True, slots=True)
class AnnularAtlasResult:
    """The certified map and native transport record for one annulus."""

    topology: AnnularTopology
    embedding: PhysicalEmbeddingCertificate
    reference_geometry: ReferenceBandGeometry
    certificate: PeriodicAtlasMapCertificate
    native_record: NativeAtlasRecord
    construction: str


class AnnularMappingError(RuntimeError):
    """A failed annular stage with no partial map returned."""

    def __init__(self, stage: str, message: str):
        self.stage = stage
        super().__init__(message)


def _passes(certificate: PeriodicAtlasMapCertificate) -> bool:
    return (
        certificate.map_state is MapState.CERTIFIED
        and certificate.numerical_quality_state is NumericalQualityState.PASS
        and certificate.metric_state is MetricState.PASS
    )


def build_annular_spherical_atlas(
    vertices: object,
    faces: object,
    *,
    start_boundary: object,
    end_boundary: object,
    start_cut_metadata: DeclaredCutMetadata,
    end_cut_metadata: DeclaredCutMetadata,
    annular_wall_geometry_origin: GeometryOrigin,
    reference_choice: ReferenceModulusChoice,
    config: AnnularAtlasConfig | None = None,
    synthetic_preprocessing: SyntheticPreprocessingMetadata | None = None,
) -> AnnularAtlasResult:
    """Construct and certify one periodic annular atlas."""

    selected = AnnularAtlasConfig() if config is None else config
    if not isinstance(selected, AnnularAtlasConfig):
        raise TypeError("config must be AnnularAtlasConfig")
    if not isinstance(reference_choice, ReferenceModulusChoice):
        raise TypeError("reference_choice must be ReferenceModulusChoice")

    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    try:
        topology = validate_annular_topology(
            vertex_array,
            face_array,
            start_boundary=np.asarray(start_boundary),
            end_boundary=np.asarray(end_boundary),
            start_cut_metadata=start_cut_metadata,
            end_cut_metadata=end_cut_metadata,
            annular_wall_geometry_origin=annular_wall_geometry_origin,
            synthetic_preprocessing=synthetic_preprocessing,
        )
    except (TypeError, ValueError, IndexError) as error:
        raise AnnularMappingError("topology", str(error)) from error

    try:
        embedding = validate_physical_embedding(
            vertex_array,
            face_array,
            topology=topology,
            minimum_vertex_disjoint_face_clearance=(
                selected.minimum_vertex_disjoint_face_clearance
            ),
            compute_exact_vertex_disjoint_face_minimum=(
                selected.compute_exact_vertex_disjoint_face_minimum
            ),
        )
    except PhysicalEmbeddingError as error:
        raise AnnularMappingError("embedding", str(error)) from error

    try:
        reference_geometry = build_reference_band_geometry(
            reference_choice=reference_choice
        )
    except BandError as error:
        raise AnnularMappingError("reference", str(error)) from error

    solve: AnnularUniformizationSolve | None = None
    harmonic: PeriodicAtlasMapCertificate | None = None
    try:
        solve = uniformize_annulus(
            vertex_array,
            face_array,
            topology=topology,
            embedding=embedding,
            compute_sensitivity=selected.compute_uniformization_sensitivity,
        )
        harmonic = certify_uniformization_map(
            vertex_array,
            face_array,
            topology=topology,
            embedding=embedding,
            solve=solve,
            reference_choice=reference_choice,
            reference_geometry=reference_geometry,
            thresholds=selected.thresholds,
        )
    except (UniformizationError, AtlasCertificateError):
        harmonic = None

    rescue: FloaterRescueConstruction | None = None
    if harmonic is not None and _passes(harmonic):
        certificate = harmonic
        construction = "harmonic"
    else:
        try:
            rescue = construct_floater_rescue(
                vertex_array,
                face_array,
                topology=topology,
                embedding=embedding,
                force_rational_fallback=selected.force_rational_floater_fallback,
                max_rational_iterations=selected.max_rational_floater_iterations,
            )
            certificate = certify_floater_rescue_map(
                rescue,
                reference_choice=reference_choice,
                reference_geometry=reference_geometry,
                thresholds=selected.thresholds,
            )
        except (AtlasCertificateError, PhysicalEmbeddingError, ValueError) as error:
            raise AnnularMappingError("floater", str(error)) from error
        if not _passes(certificate):
            reasons = ", ".join(reason.value for reason in certificate.failure_reasons)
            raise AnnularMappingError(
                "certificate",
                "annular map failed its certificate"
                + (f": {reasons}" if reasons else ""),
            )
        construction = "floater"

    try:
        native_record = build_native_atlas_record(
            vertex_array,
            face_array,
            topology=topology,
            embedding=embedding,
            certificate=certificate,
            reference_choice=reference_choice,
            reference_geometry=reference_geometry,
            rescue=rescue,
        )
        native_record = require_matching_native_atlas_record(native_record)
    except (AtlasTransportError, TypeError, ValueError) as error:
        raise AnnularMappingError("transport", str(error)) from error

    return AnnularAtlasResult(
        topology=topology,
        embedding=embedding,
        reference_geometry=reference_geometry,
        certificate=certificate,
        native_record=native_record,
        construction=construction,
    )
