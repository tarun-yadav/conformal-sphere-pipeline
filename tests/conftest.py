import numpy as np
import pytest

from sphere_mapping_pipeline.atlas import (
    DeclaredCutMetadata,
    GeometryOrigin,
    TrainingModulusRow,
    select_reference_modulus,
)
from sphere_mapping_pipeline.atlas.annular_pipeline import (
    build_annular_spherical_atlas,
)


def _cut_metadata(designation: str) -> DeclaredCutMetadata:
    return DeclaredCutMetadata(
        biological_designation=designation,
        selection_provenance_method="manufactured boundary",
        location_definition="constant axial coordinate",
        uncertainty_magnitude=0.0,
        uncertainty_units="native length units",
        declared_homology_basis="manufactured boundary label",
        geometry_origin=GeometryOrigin.NATIVE_INPUT,
    )


@pytest.fixture(scope="session")
def current_annulus_case():
    n_theta = 12
    n_levels = 4
    theta = 2.0 * np.pi * np.arange(n_theta) / n_theta
    vertices = np.vstack(
        [
            np.column_stack(
                (
                    np.cos(theta),
                    np.sin(theta),
                    np.full(n_theta, level / n_levels),
                )
            )
            for level in range(n_levels + 1)
        ]
    )
    faces = []
    for level in range(n_levels):
        lower = level * n_theta
        upper = (level + 1) * n_theta
        for index in range(n_theta):
            following = (index + 1) % n_theta
            faces.extend(
                (
                    [lower + index, lower + following, upper + following],
                    [lower + index, upper + following, upper + index],
                )
            )
    reference_choice = select_reference_modulus(
        [
            TrainingModulusRow(
                original_index=0,
                subject_id="manufactured",
                modulus=1.0,
                source_digest="2" * 64,
            )
        ],
        objective="log_mean",
        fold_id="manufactured-fold",
        split_manifest_digest="3" * 64,
    )
    return {
        "vertices": vertices,
        "faces": np.asarray(faces, dtype=np.int64),
        "start_boundary": np.arange(n_theta, dtype=np.int64),
        "end_boundary": np.arange(n_theta, dtype=np.int64) + n_theta * n_levels,
        "start_cut": _cut_metadata("start"),
        "end_cut": _cut_metadata("end"),
        "reference_choice": reference_choice,
    }


@pytest.fixture(scope="session")
def current_annular_result(current_annulus_case):
    case = current_annulus_case
    return build_annular_spherical_atlas(
        case["vertices"],
        case["faces"],
        start_boundary=case["start_boundary"],
        end_boundary=case["end_boundary"],
        start_cut_metadata=case["start_cut"],
        end_cut_metadata=case["end_cut"],
        annular_wall_geometry_origin=GeometryOrigin.NATIVE_INPUT,
        reference_choice=case["reference_choice"],
    )
