import json

import numpy as np
import pytest
import trimesh

from sphere_mapping_pipeline import cli
from sphere_mapping_pipeline.mapping import (
    AnnulusInputs,
    DiskInputs,
    MissingMappingInputError,
    SurfaceKind,
    UnsupportedTopologyError,
    classify_surface,
    map_surface,
)


def _disk(n_boundary: int = 12):
    theta = 2.0 * np.pi * np.arange(n_boundary) / n_boundary
    vertices = np.vstack(
        [
            np.zeros((1, 3)),
            np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n_boundary))),
        ]
    )
    faces = np.asarray(
        [[0, index + 1, (index + 1) % n_boundary + 1] for index in range(n_boundary)],
        dtype=np.int64,
    )
    return vertices, faces


def _annulus(n_theta: int = 12, n_levels: int = 3):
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
    return vertices, np.asarray(faces, dtype=np.int64)


def test_classifies_each_supported_surface_topology():
    closed = trimesh.creation.icosphere(subdivisions=1)
    disk_vertices, disk_faces = _disk()
    annular_vertices, annular_faces = _annulus()

    assert classify_surface(closed.vertices, closed.faces).kind is SurfaceKind.CLOSED
    assert classify_surface(disk_vertices, disk_faces).kind is SurfaceKind.DISK
    assert classify_surface(annular_vertices, annular_faces).kind is SurfaceKind.ANNULUS


def test_refuses_a_closed_genus_one_surface():
    torus = trimesh.creation.torus(major_radius=2.0, minor_radius=0.5)
    with pytest.raises(UnsupportedTopologyError):
        classify_surface(torus.vertices, torus.faces)


def test_annular_auto_route_requires_declared_boundary_roles_and_cuts():
    vertices, faces = _annulus()
    with pytest.raises(MissingMappingInputError, match="AnnulusInputs"):
        map_surface(vertices, faces)


def test_disk_landmarks_must_be_supplied_as_a_pair():
    vertices, faces = _disk()
    with pytest.raises(MissingMappingInputError, match="together"):
        map_surface(
            vertices,
            faces,
            disk_inputs=DiskInputs(
                landmark_vertex_indices=np.array([1, 4, 7]),
                reference_landmarks=None,
            ),
        )


def test_annulus_inputs_are_a_typed_route_contract():
    assert "start_boundary" in AnnulusInputs.__dataclass_fields__


def test_disk_route_builds_the_current_certified_carrier():
    vertices, faces = _disk()

    result = map_surface(vertices, faces, disk_inputs=DiskInputs())

    assert result.topology.kind is SurfaceKind.DISK
    assert result.payload.state.value == "certified_residual_phase_orbit"


@pytest.mark.parametrize("entry", [classify_surface, map_surface])
def test_mapping_routes_reject_fractional_face_indices(entry):
    vertices, faces = _disk()
    with pytest.raises(ValueError, match="integer vertex indices"):
        entry(vertices, faces + 0.2)


@pytest.mark.parametrize("entry", [classify_surface, map_surface])
def test_mapping_routes_reject_inconsistent_face_winding(entry):
    vertices, faces = _disk()
    faces[0] = faces[0, ::-1]
    with pytest.raises(ValueError, match="inconsistent winding"):
        entry(vertices, faces)


@pytest.mark.parametrize("automatic", [True, False])
def test_python_routes_reject_inputs_for_other_surfaces(
    automatic, current_annulus_case
):
    closed = trimesh.creation.icosphere(subdivisions=1)
    disk = DiskInputs(
        landmark_vertex_indices=np.array([1]),
        reference_landmarks=np.array([[1.0, 0.0]]),
    )
    case = current_annulus_case
    band = AnnulusInputs(
        start_boundary=case["start_boundary"],
        end_boundary=case["end_boundary"],
        start_cut_metadata=case["start_cut"],
        end_cut_metadata=case["end_cut"],
        geometry_origin=case["start_cut"].geometry_origin,
        reference_choice=case["reference_choice"],
    )
    with pytest.raises(ValueError, match="disk_inputs"):
        map_surface(
            closed.vertices,
            closed.faces,
            route="auto" if automatic else "closed",
            disk_inputs=disk,
        )
    with pytest.raises(ValueError, match="annulus_inputs"):
        map_surface(
            *_disk(), route="auto" if automatic else "disk", annulus_inputs=band
        )
    with pytest.raises(ValueError, match="disk_inputs"):
        map_surface(
            case["vertices"],
            case["faces"],
            route="auto" if automatic else "annulus",
            annulus_inputs=band,
            disk_inputs=disk,
        )


@pytest.mark.parametrize("automatic", [True, False])
@pytest.mark.parametrize(
    "kind, metadata",
    [
        ("closed", {"landmark_vertex_indices": [1], "reference_landmarks": [[1, 0]]}),
        ("disk", {"start_boundary": [1, 2, 3], "end_boundary": [4, 5, 6]}),
        ("disk", {"landmarks": [[1, 0]]}),
        (
            "disk",
            {
                "landmark_vertex_indices": [1],
                "reference_landmarks": [[1, 0]],
                "start_cut": {},
            },
        ),
        ("annulus", {"landmark_vertex_indices": [1], "reference_landmarks": [[1, 0]]}),
    ],
)
def test_cli_rejects_unusable_metadata_without_writing_results(
    tmp_path, capsys, automatic, kind, metadata
):
    if kind == "closed":
        mesh = trimesh.creation.icosphere(subdivisions=1)
    else:
        geometry = _disk() if kind == "disk" else _annulus()
        mesh = trimesh.Trimesh(*geometry, process=False)
    source = tmp_path / "surface.stl"
    mesh.export(source)
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(metadata))
    output = tmp_path / "result.npz"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "map",
                str(source),
                "--topology",
                "auto" if automatic else kind,
                "--metadata",
                str(inputs),
                "--out",
                str(output),
            ]
        )
    assert exc.value.code == 1
    assert "metadata" in capsys.readouterr().err
    assert not output.exists()
    assert not output.with_suffix(".json").exists()
