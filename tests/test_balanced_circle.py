"""Check the published coordinates against the continuous embedded chart."""

import json

import numpy as np
import pytest
import trimesh

from sphere_mapping_pipeline import (
    BalancedCircle,
    DiskInputs,
    cli,
    fit_balanced_circle,
    map_surface,
)
from sphere_mapping_pipeline.atlas.hemisphere import disk_to_hemisphere


def _surface():
    n = 35
    phi = 2 * np.pi * np.arange(n) / n
    rim = np.c_[np.cos(phi), np.sin(phi), 0.05 * np.sin(3 * phi)]
    x = np.vstack(([0.17, 0.05, 0.34], rim))
    f = np.c_[np.zeros(n, int), np.arange(1, n + 1), np.roll(np.arange(1, n + 1), -1)]
    return x, f


@pytest.mark.parametrize("profile", ["balanced-circle", "balanced-circle-v1"])
def test_circle_export_covers_the_lifted_polygon_and_preserves_native_points(
    tmp_path, profile
):
    vertices, faces = _surface()
    source = tmp_path / "wall.stl"
    target = tmp_path / "wall.npz"
    trimesh.Trimesh(vertices, faces, process=False).export(source)
    assert (
        cli.main(
            [
                "map",
                str(source),
                "--disk-chart",
                profile,
                "--out",
                str(target),
            ]
        )
        == 0
    )
    report = json.loads(target.with_suffix(".json").read_text())["evidence"]
    assert report["disk_chart"] == "balanced-circle-v1"
    assert "subdivision" not in report
    assert report["has_anatomical_address"] is False
    construction = report["disk_construction"]
    assert not construction["fallback_selected"]
    assert construction["boundary_bff"]["iteration_count"] == 10
    with np.load(target) as archive:
        x, f = archive["native_vertices"], archive["native_faces"]
        uv, q = archive["disk_vertices"], archive["sphere_vertices"]
    result = map_surface(x, f, disk_inputs=DiskInputs(chart=profile))
    chart = result.payload
    assert isinstance(chart, BalancedCircle)
    assert result.curvature_meridian == chart.placement
    assert (
        chart.disk.certificate.certificate_sha256 == construction["certificate_sha256"]
    )
    np.testing.assert_allclose(uv, chart.native.uv, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        q, chart.placement.forward(disk_to_hemisphere(uv)), atol=1e-12, rtol=0
    )
    loop = np.array(chart.native.topology.boundary_loop)
    disk_edge = (uv[loop] + np.roll(uv[loop], 1, axis=0)) / 2
    wall_edge = (x[loop] + np.roll(x[loop], 1, axis=0)) / 2
    for p, z in [(x, uv), (wall_edge, disk_edge), (x[f].mean(1), uv[f].mean(1))]:
        direction = chart.at_xyz(p)
        np.testing.assert_allclose(
            direction,
            chart.placement.forward(disk_to_hemisphere(z)),
            rtol=0,
            atol=1e-11,
        )
        np.testing.assert_allclose(chart.xyz_at(direction), p, rtol=0, atol=1e-11)
    outer = disk_edge / np.linalg.norm(disk_edge, axis=1)[:, None]
    sliver = chart.placement.forward(disk_to_hemisphere((outer + disk_edge) / 2))
    assert (sliver[:, 2] > chart.placement.rim_height).all()
    assert np.isnan(chart.xyz_at(sliver)).all()
    assert np.isnan(chart.at_xyz(x + [0.0, 0.0, 3.0])).all()


def test_circle_refuses_ambiguous_walls_and_incompatible_metadata(tmp_path):
    x, f = _surface()
    with pytest.raises(ValueError, match="without landmarks"):
        map_surface(
            x, f, disk_inputs=DiskInputs(np.arange(3), x[:3], chart="balanced-circle")
        )
    x[:, 2] = 0
    with pytest.raises(ValueError, match="ambiguous"):
        map_surface(x, f, disk_inputs=DiskInputs(chart="balanced-circle-v1"))
    with pytest.raises(ValueError, match="ambiguous"):
        map_surface(x, f, disk_inputs=DiskInputs(chart="balanced-circle"))
    source = tmp_path / "closed.stl"
    target = tmp_path / "closed.npz"
    trimesh.creation.icosphere(subdivisions=1).export(source)
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "map",
                str(source),
                "--disk-chart",
                "balanced-circle",
                "--out",
                str(target),
            ]
        )
    assert exc.value.code == 1
    assert not target.exists() and not target.with_suffix(".json").exists()


def test_two_fits_preserve_their_own_native_triangles(tmp_path):
    x, f = _surface()
    choice = DiskInputs(chart="balanced-circle")
    a = map_surface(x, f, disk_inputs=choice).payload
    # Insert a sample on the crease (0, 2), then subdivide a child.
    y = np.vstack((x, 0.3 * x[0] + 0.7 * x[2]))
    m = len(x)
    g = np.vstack((f[2:], [[2, m, 1], [m, 0, 1], [0, m, 3], [m, 2, 3]]))
    y = np.vstack((y, y[g[-1]].mean(axis=0)))
    g = np.vstack((g[:-1], [[m, 2, m + 1], [2, 3, m + 1], [3, m, m + 1]]))
    perm = np.random.default_rng(11).permutation(len(y))
    y, g = y[perm], np.argsort(perm)[g[::-1]]
    fit = map_surface(y, g, disk_inputs=choice)
    b = fit.payload
    from sphere_mapping_pipeline.atlas.disk_certificate import certify_disk_map

    assert b.native is b.disk.carrier
    independent = certify_disk_map(
        y,
        g,
        b.native.topology,
        b.native.uv,
        backend=b.native.disk_map_certificate.backend,
        depth_first=True,
    )
    assert independent.certificate_sha256 == b.native.certificate_sha256
    np.testing.assert_array_equal(b.native.source_faces, g)
    np.testing.assert_array_equal(b.native.source_vertices, y)

    # Both meshes contain these physical points. Their spherical addresses
    # need not coincide after each disk is fitted independently.
    probe = [0.13, 0.36, 0.51] @ y[g]
    for chart in (a, b):
        q = chart.at_xyz(probe)
        np.testing.assert_allclose(chart.xyz_at(q), probe, rtol=0, atol=1e-11)
    out = tmp_path / "wall.npz"
    cli._write_mapping_result(out, fit)
    report = json.loads(out.with_suffix(".json").read_text())["evidence"]
    assert (
        report["disk_construction"]["certificate_sha256"] == b.native.certificate_sha256
    )
    with np.load(out) as data:
        assert set(data.files) == {
            "native_vertices",
            "native_faces",
            "disk_vertices",
            "sphere_vertices",
        }
        np.testing.assert_array_equal(data["disk_vertices"], b.native.uv)
        np.testing.assert_array_equal(data["native_faces"], g)


def test_coplanar_neighbors_retain_their_shared_edge_in_every_entry_point():
    x, f = _surface()
    x[1:4, 2] = x[0, 2] * (1 - x[1:4, 0]) / (1 - x[0, 0])
    chart = fit_balanced_circle(x, f)
    assert chart.placement == fit_balanced_circle(x, f, as_sampled=True).placement
    for name in ("balanced-circle", "balanced-circle-v1"):
        candidate = map_surface(x, f, disk_inputs=DiskInputs(chart=name)).payload
        np.testing.assert_array_equal(candidate.native.source_faces, f)
        np.testing.assert_array_equal(candidate.disk.uv, chart.disk.uv)
        assert candidate.placement == chart.placement
        assert candidate.native.certificate_sha256 == chart.native.certificate_sha256


def test_retired_options_cannot_silently_select_a_different_method():
    x, f = _surface()
    with pytest.raises(ValueError, match="retired"):
        fit_balanced_circle(x, f, as_sampled=False)
    with pytest.raises(TypeError, match="boolean"):
        fit_balanced_circle(x, f, as_sampled=1)
    with pytest.raises(ValueError, match="unknown disk chart"):
        map_surface(x, f, disk_inputs=DiskInputs(chart="balanced-circle-v2"))
