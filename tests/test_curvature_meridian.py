import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sphere_mapping_pipeline import cli
from sphere_mapping_pipeline.atlas.curvature_meridian import (
    CurvatureMeridianError,
    fit_curvature_meridian,
)
from sphere_mapping_pipeline.atlas.hemisphere import (
    disk_to_hemisphere,
)
from sphere_mapping_pipeline.mapping import DiskInputs, map_surface


def _disk():
    theta = np.arange(12) * (2 * np.pi / 12)
    rim = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(12)))
    vertices = np.vstack(([0.27, -0.13, 0.75], rim))
    faces = np.asarray([[0, i + 1, (i + 1) % len(rim) + 1] for i in range(len(rim))])
    return vertices, faces


def test_curvature_meridian_replays_a_changed_mobius_representative():
    rng = np.random.default_rng(257)
    sample_disk = rng.uniform(-0.5, 0.5, size=(51, 2))
    sphere = disk_to_hemisphere(sample_disk)
    area = rng.uniform(1, 5, size=51)
    mass = np.array([0.4, 1.5, -0.7, 0.2])
    normal = np.array([0.0, 0.0, 1.0])
    first = fit_curvature_meridian(sphere, area, sphere[:4], mass, normal)

    translation = np.array([0.31, -0.21, 0.17])
    rotation = Rotation.from_rotvec([0.1, -0.27, 0.31]).as_matrix()

    def change(points):
        x = points - translation
        moved = (
            (1 - translation @ translation) * x / np.sum(x**2, axis=-1, keepdims=True)
        )
        return (moved - translation) @ rotation

    equator = change(np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0]]))
    axis = np.cross(equator[1] - equator[0], equator[2] - equator[0])
    axis /= np.linalg.norm(axis)
    height = float(equator[0] @ axis)
    second = fit_curvature_meridian(
        change(sphere), area, change(sphere[:4]), mass, axis, rim_height=height
    )

    np.testing.assert_allclose(
        first.forward(sphere), second.forward(change(sphere)), atol=1e-11
    )
    np.testing.assert_allclose(first.inverse(first.forward(sphere)), sphere, atol=1e-12)
    assert np.linalg.det(first.frame) == pytest.approx(1.0)
    assert first.center_residual < 1e-10


def test_axisymmetric_curvature_does_not_supply_longitude():
    theta = np.arange(16) * (2 * np.pi / 16)
    ring = 0.8 * np.column_stack((np.cos(theta), np.sin(theta)))
    sphere = disk_to_hemisphere(ring)
    with pytest.raises(CurvatureMeridianError, match="ambiguous"):
        fit_curvature_meridian(sphere, np.ones(16), sphere, np.ones(16), [0, 0, 1])


def test_routed_curvature_meridian_retains_continuous_native_addresses():
    vertices, faces = _disk()
    result = map_surface(
        vertices, faces, disk_inputs=DiskInputs(orientation="curvature-meridian")
    )
    carrier = result.payload.canonical_carrier
    placement = result.curvature_meridian
    coordinates = placement.forward(disk_to_hemisphere(carrier.disk_vertex_samples))
    np.testing.assert_array_equal(result.native_faces, faces)
    np.testing.assert_allclose(coordinates[1:, 2], placement.rim_height, atol=2e-13)
    assert coordinates[0, 2] > placement.rim_height
    assert not result.payload.has_anatomical_address

    weights = np.array([0.2, 0.3, 0.5])
    point = placement.forward(carrier.evaluate_sphere(3, weights))
    located = carrier.locate_disk(placement.to_disk(point))
    assert located.native_face_index == 3
    np.testing.assert_allclose(located.native_barycentric, weights, atol=1e-11)
    for vertex, disk in zip(vertices[1:], placement.to_disk(coordinates[1:])):
        np.testing.assert_allclose(
            carrier.locate_disk(disk).physical_point, vertex, atol=1e-11
        )
    for face, indices in enumerate(faces):
        weights = np.array([0.0, 0.3, 0.7])
        rim_point = placement.forward(carrier.evaluate_sphere(face, weights))
        located = carrier.locate_disk(placement.to_disk(rim_point))
        np.testing.assert_allclose(
            located.physical_point, weights @ vertices[indices], atol=1e-11
        )
    with pytest.raises(ValueError, match="outside"):
        placement.to_disk(np.array([0.0, 0.0, -1.0]))


def test_disk_centering_explains_why_one_small_displacement_is_insufficient():
    from sphere_mapping_pipeline.atlas.disk_pipeline import (
        PhysicalAreaCenteringQuadratureError,
    )

    error = PhysicalAreaCenteringQuadratureError(
        final_order=24, center_discrepancy=1.1e-8, center_tolerance=1e-5
    )
    assert "2 consecutive" in str(error)
    assert "last displacement" in str(error)


@pytest.mark.parametrize("include_bff", [False, True])
def test_disk_report_identifies_the_selected_map(tmp_path, monkeypatch, include_bff):
    from functools import partial
    from sphere_mapping_pipeline import mapping

    # Hold the competing backends fixed across installations.
    builder = partial(
        mapping.build_disk_sphere_atlas,
        include_bff=include_bff,
        include_double_cover=False,
        include_slim=False,
    )
    monkeypatch.setattr(mapping, "build_disk_sphere_atlas", builder)
    vertices, faces = _disk()
    result = map_surface(
        vertices, faces, disk_inputs=DiskInputs(orientation="curvature-meridian")
    )
    selection = result.payload.selection
    report = cli._write_mapping_result(tmp_path / "wall.npz", result)
    saved = json.loads(report.read_text())["evidence"]["disk_selection"]
    assert saved["selected_backend"] == selection.selected_backend
    assert (
        saved["certificate_sha256"] == selection.selected_certificate.certificate_sha256
    )
    assert saved["objective_name"] == "symmetric_dirichlet_mean"
    assert (
        saved["objective_value"]
        == selection.selected_certificate.symmetric_dirichlet_mean
    )
    if not include_bff:
        assert saved["selected_backend"] == "positive_weight_baseline"
        assert "bff" not in saved
        return

    assert saved["selected_backend"] == "bff_disk_clean_room"
    observed = json.loads(selection.attempts[0].provenance)
    keys = {
        "algorithm_version",
        "iteration_count",
        "maximum_iterations",
        "final_scale_factor_change",
        "convergence_tolerance",
        "converged",
    }
    assert saved["bff"] == {key: observed[key] for key in keys}
    # This certified map still exceeds the last-update tolerance.
    assert saved["bff"]["converged"] is False
    assert observed["final_scale_factor_change"] > observed["convergence_tolerance"]


def test_cli_declares_orientation_and_rejects_flat_wall(tmp_path, monkeypatch, capsys):
    vertices, faces = _disk()
    monkeypatch.setattr(cli, "load_triangle_mesh", lambda _: (vertices, faces))
    output = tmp_path / "wall.npz"
    command = [
        "map",
        "wall.stl",
        "--out",
        str(output),
        "--orientation",
        "curvature-meridian",
    ]
    assert cli.main(command) == 0
    evidence = json.loads(output.with_suffix(".json").read_text())["evidence"]
    assert evidence["orientation"]["method"] == "curvature-meridian"
    assert evidence["has_anatomical_address"] is False
    with np.load(output) as arrays:
        assert np.allclose(
            arrays["sphere_vertices"][1:, 2], evidence["orientation"]["rim_height"]
        )
    with pytest.raises(SystemExit) as error:
        cli.main([*command, "--topology", "closed"])
    assert error.value.code == 1
    vertices[:, 2] = 0.0
    failed = tmp_path / "flat.npz"
    command[3] = str(failed)
    with pytest.raises(SystemExit) as error:
        cli.main(command)
    assert error.value.code == 1
    assert "ambiguous" in capsys.readouterr().err
    assert not failed.exists()
