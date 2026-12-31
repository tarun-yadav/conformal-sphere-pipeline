from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from sphere_mapping_pipeline.io import load_triangle_mesh
from sphere_mapping_pipeline.mapping import UnsupportedTopologyError, classify_surface
from sphere_mapping_pipeline.mesh_qc import validate_triangle_mesh


def test_load_triangle_mesh_preserves_disconnected_components_for_qc(
    tmp_path: Path,
) -> None:
    first = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    second = first.copy()
    second.apply_translation((5.0, 0.0, 0.0))
    source = trimesh.util.concatenate((first, second))
    path = tmp_path / "two_components.stl"
    source.export(path)

    vertices, faces = load_triangle_mesh(path)
    report = validate_triangle_mesh(vertices, faces, require_manifold=True)

    assert report.connected_components == 2
    assert len(faces) == 2 * len(first.faces)
    assert np.isfinite(vertices).all()


def test_scene_mesh_uses_world_coordinates_and_preserves_winding(
    tmp_path: Path,
) -> None:
    transform = np.diag([-2.0, 3.0, 4.0, 1.0])
    transform[:3, 3] = [10.0, 20.0, 30.0]
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(), transform=transform)
    path = tmp_path / "transformed.glb"
    scene.export(path)

    vertices, faces = load_triangle_mesh(path)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    np.testing.assert_allclose(mesh.bounds, [[9.0, 18.5, 28.0], [11.0, 21.5, 32.0]])
    assert mesh.is_winding_consistent
    assert mesh.volume == pytest.approx(24.0)


def test_scene_instances_remain_distinct_for_topology_checks(tmp_path: Path) -> None:
    scene = trimesh.Scene()
    mesh = trimesh.creation.icosphere(subdivisions=1)
    scene.add_geometry(mesh, geom_name="wall", node_name="first")
    scene.graph.update(
        frame_to="second",
        matrix=trimesh.transformations.translation_matrix([5.0, 0.0, 0.0]),
        geometry="wall",
    )
    path = tmp_path / "instances.glb"
    scene.export(path)

    vertices, faces = load_triangle_mesh(path)
    assert len(faces) == 2 * len(mesh.faces)
    with pytest.raises(UnsupportedTopologyError, match="connected"):
        classify_surface(vertices, faces)
