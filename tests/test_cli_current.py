from dataclasses import asdict
from pathlib import Path
import json
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import numpy as np
import pytest
import trimesh

from sphere_mapping_pipeline import _mapping_output, cli
import sphere_mapping_pipeline as package


def test_map_command_writes_npz_and_manifest(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=1)
    source = tmp_path / "input.stl"
    mesh.export(source)
    output = tmp_path / "mapped.npz"

    assert cli.main(["map", str(source), "--out", str(output)]) == 0
    manifest = json.loads(output.with_suffix(".json").read_text())
    assert manifest["topology"] == "closed"
    assert manifest["npz"] == output.name
    with np.load(output) as arrays:
        assert set(arrays.files) == {
            "native_vertices",
            "native_faces",
            "sphere_vertices",
        }
        np.testing.assert_allclose(np.linalg.norm(arrays["sphere_vertices"], axis=1), 1)
        assert arrays["native_faces"].shape == mesh.faces.shape


@pytest.fixture(scope="module")
def export_result():
    mesh = trimesh.creation.icosphere(subdivisions=1)
    return package.map_surface(mesh.vertices, mesh.faces)


@pytest.mark.parametrize("failure", ["serialize", "manifest", "archive", "publish"])
@pytest.mark.parametrize("existing", [False, True])
def test_failed_mapping_export_preserves_previous_pair(
    tmp_path, monkeypatch, failure, existing, export_result
):
    output = tmp_path / "wall.npz"
    metadata = output.with_suffix(".json")
    if existing:
        output.write_bytes(b"prior coordinates")
        metadata.write_text("prior report")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    def fail(*args, **kwargs):
        raise OSError("simulated write failure")

    if failure == "serialize":
        monkeypatch.setattr(_mapping_output.json, "dumps", fail)
    elif failure == "manifest":
        monkeypatch.setattr(Path, "write_text", fail)
    elif failure == "archive":

        def partial_write(target, **arrays):
            Path(target).write_bytes(b"truncated")
            fail()

        monkeypatch.setattr(np, "savez_compressed", partial_write)
    else:
        replace = Path.replace

        def fail_once(source, target):
            if target == metadata and source.name == metadata.name:
                fail()
            return replace(source, target)

        monkeypatch.setattr(Path, "replace", fail_once)

    with pytest.raises(OSError, match="simulated"):
        _mapping_output._write_mapping_result(output, export_result)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_mapping_export_rejects_linked_destinations_and_directory(
    tmp_path, export_result
):
    output = tmp_path / "wall.npz"
    output.write_bytes(b"previous")
    metadata = output.with_suffix(".json")
    metadata.hardlink_to(output)
    with pytest.raises(ValueError, match="same file"):
        _mapping_output._write_mapping_result(output, export_result)
    metadata.unlink()
    metadata.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        _mapping_output._write_mapping_result(output, export_result)
    assert output.read_bytes() == b"previous"


def test_mapping_export_respects_pending_work_then_replaces_pair(
    tmp_path, export_result
):
    output = tmp_path / "mapped.npz"
    report = output.with_suffix(".json")
    output.write_bytes(b"old archive")
    report.write_text("old report")
    pending = tmp_path / ".mapped.npz.pending"
    pending.mkdir()
    with pytest.raises(FileExistsError):
        _mapping_output._write_mapping_result(output, export_result)
    assert report.read_text() == "old report"
    assert output.read_bytes() == b"old archive"
    pending.rmdir()
    assert _mapping_output._write_mapping_result(output, export_result) == report
    assert json.loads(report.read_text())["npz"] == output.name
    with np.load(output) as data:
        np.testing.assert_array_equal(data["native_faces"], export_result.native_faces)
    assert not pending.exists()


@pytest.mark.parametrize("filename", ["mapped", "mapped.json", "mapped.NPZ"])
def test_map_rejects_wrong_output_suffix_before_loading(tmp_path, capsys, filename):
    before = set(tmp_path.iterdir())
    with pytest.raises(SystemExit) as exc:
        cli.main(["map", "missing.stl", "--out", str(tmp_path / filename)])
    assert exc.value.code == 2
    assert ".npz" in capsys.readouterr().err
    assert set(tmp_path.iterdir()) == before


def test_map_preserves_metadata_if_output_would_overwrite_it(tmp_path, capsys):
    metadata = tmp_path / "mapped.json"
    metadata.write_text("{}")
    output = tmp_path / "mapped.npz"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            ["map", "missing.stl", "--metadata", str(metadata), "--out", str(output)]
        )
    assert exc.value.code == 1
    assert "overwrite" in capsys.readouterr().err
    assert metadata.read_text() == "{}"
    assert not output.exists()


def test_map_command_auto_uses_disk_landmark_metadata(tmp_path, monkeypatch):
    theta = np.arange(12) * (2.0 * np.pi / 12)
    boundary = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(12)))
    vertices = np.vstack((np.zeros((1, 3)), boundary))
    rim = np.arange(1, 13)
    faces = np.column_stack((np.zeros_like(rim), rim, np.roll(rim, -1)))
    monkeypatch.setattr(cli, "load_triangle_mesh", lambda _: (vertices, faces))
    metadata = tmp_path / "landmarks.json"
    metadata.write_text(
        json.dumps(
            {
                "landmark_vertex_indices": [1],
                "reference_landmarks": [[0.0, 1.0]],
            }
        )
    )
    output = tmp_path / "disk.npz"

    command = ["map", "input.stl", "--metadata", str(metadata), "--out", str(output)]
    assert cli.main(command) == 0
    manifest = json.loads(output.with_suffix(".json").read_text())
    assert manifest["topology"] == "disk"
    assert manifest["evidence"]["state"] == "certified_phase_fixed_no_address"
    assert manifest["evidence"]["has_anatomical_address"] is False
    with np.load(output) as arrays:
        np.testing.assert_allclose(arrays["disk_vertices"][1], [0.0, 1.0], atol=1e-12)

    metadata.write_text(
        json.dumps(
            {
                "landmark_vertex_indices": [1.2],
                "reference_landmarks": [[0.0, 1.0]],
            }
        )
    )
    with pytest.raises(SystemExit):
        cli.main([*command[:-1], str(tmp_path / "fractional.npz")])
    assert not (tmp_path / "fractional.npz").exists()


@pytest.mark.parametrize("refine", [False, True], ids=["harmonic", "floater"])
def test_map_command_auto_uses_annular_cut_metadata(
    tmp_path, monkeypatch, current_annulus_case, current_annular_result, refine
):
    from sphere_mapping_pipeline.atlas import annular_pipeline

    case = current_annulus_case
    if refine:

        def reject_harmonic(*args, **kwargs):
            raise annular_pipeline.AtlasCertificateError("exercise the refined chart")

        monkeypatch.setattr(
            annular_pipeline, "certify_uniformization_map", reject_harmonic
        )

    monkeypatch.setattr(
        cli, "load_triangle_mesh", lambda _: (case["vertices"], case["faces"])
    )
    reference = case["reference_choice"]
    metadata = tmp_path / "cuts.json"
    metadata.write_text(
        json.dumps(
            {
                "start_boundary": case["start_boundary"].tolist(),
                "end_boundary": case["end_boundary"].tolist(),
                "start_cut": asdict(case["start_cut"]),
                "end_cut": asdict(case["end_cut"]),
                "reference": {
                    "fold_id": reference.fold_id,
                    "split_manifest_digest": reference.split_manifest_digest,
                    "training_rows": [
                        {
                            "original_index": int(reference.original_indices[0]),
                            "subject_id": reference.subject_ids[0],
                            "modulus": float(reference.training_moduli[0]),
                            "source_digest": reference.source_digests[0],
                        }
                    ],
                },
            }
        )
    )
    output = tmp_path / "annulus.npz"

    command = ["map", "input.stl", "--metadata", str(metadata), "--out", str(output)]
    assert cli.main(command) == 0
    manifest = json.loads(output.with_suffix(".json").read_text())
    assert manifest["topology"] == "annulus"
    assert manifest["boundary_count"] == 2
    with np.load(output) as arrays:
        if refine:
            assert manifest["evidence"]["construction"] == "floater"
            refined = annular_pipeline.build_annular_spherical_atlas(
                case["vertices"],
                case["faces"],
                start_boundary=case["start_boundary"],
                end_boundary=case["end_boundary"],
                start_cut_metadata=case["start_cut"],
                end_cut_metadata=case["end_cut"],
                annular_wall_geometry_origin=case["start_cut"].geometry_origin,
                reference_choice=case["reference_choice"],
            )
            record = refined.native_record
            assert len(record.working_vertices) > len(case["vertices"])
        else:
            assert manifest["evidence"]["construction"] == "harmonic"
            record = current_annular_result.native_record
        assert arrays["periodic_coordinates"].shape == (len(record.working_vertices), 2)
        np.testing.assert_array_equal(
            arrays["original_vertex_working_indices"],
            record.original_vertex_working_indices,
        )
        sphere = arrays["sphere_vertices"]
        assert sphere.shape == case["vertices"].shape
        np.testing.assert_allclose(
            np.linalg.norm(sphere, axis=1), 1, atol=1e-14, rtol=0
        )
        # Check all face corners, including the two lifts of the periodic seam.
        for face, vertices in enumerate(case["faces"]):
            for vertex, weights in zip(vertices, np.eye(3)):
                expected = record.evaluate_atlas(face, weights)
                np.testing.assert_allclose(sphere[vertex], expected, atol=1e-14, rtol=0)

    valid_metadata = metadata.read_text()
    for field in (
        "start_boundary",
        "end_boundary",
        "original_index",
        "biological_designation",
        "modulus",
    ):
        invalid = json.loads(valid_metadata)
        if field == "biological_designation":
            invalid["start_cut"][field] = None
        elif field == "modulus":
            invalid["reference"]["training_rows"][0][field] = True
        elif field == "original_index":
            invalid["reference"]["training_rows"][0][field] += 0.2
        else:
            invalid[field][0] += 0.2
        metadata.write_text(json.dumps(invalid))
        invalid_output = tmp_path / f"{field}.npz"
        with pytest.raises(SystemExit):
            cli.main([*command[:-1], str(invalid_output)])
        assert not invalid_output.exists()


def test_cli_parses_mesh_and_cut_options():
    parser = cli._build_parser()

    mapped = parser.parse_args(
        ["map", "input.stl", "--out", "output.npz", "--topology", "auto"]
    )
    assert mapped.command == "map"
    assert mapped.topology == "auto"

    annulus = parser.parse_args(
        [
            "map",
            "annulus.stl",
            "--out",
            "output.npz",
            "--topology",
            "annulus",
            "--metadata",
            "annulus.json",
        ]
    )
    assert annulus.metadata == Path("annulus.json")


def test_package_installs_one_console_command():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    assert pyproject["project"]["scripts"] == {
        "sphere-map": "sphere_mapping_pipeline.cli:main"
    }
