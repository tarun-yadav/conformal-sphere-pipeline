"""Exercise the installed command outside the source tree on an asymmetric disk."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import trimesh

from sphere_mapping_pipeline import fit_balanced_circle, load_triangle_mesh, map_surface


def _map(source: Path, name: str, *options: str) -> tuple[dict, dict]:
    output = source.with_name(f"{name}.npz")
    subprocess.run(
        ["sphere-map", "map", str(source), "--out", str(output), *options], check=True
    )
    manifest = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["topology"] == "disk"
    with np.load(output, allow_pickle=False) as data:
        return manifest["evidence"], dict(data)


def _check_disk(folder: Path) -> None:
    angle = 2 * np.pi * np.arange(35) / 35
    rim = np.c_[np.cos(angle), np.sin(angle), 0.05 * np.sin(3 * angle)]
    xyz = np.vstack(([0.17, 0.05, 0.34], rim))
    ids = np.arange(1, len(xyz))
    triangles = np.c_[np.zeros_like(ids), ids, np.roll(ids, -1)]
    source = folder / "wall.stl"
    trimesh.Trimesh(xyz, triangles, process=False).export(source)
    vertices, faces = load_triangle_mesh(source)

    default = map_surface(vertices, faces)
    balanced = fit_balanced_circle(vertices, faces)
    cases = [
        ("auto", (), "selected-fan-v1"),
        ("disk", ("--topology", "disk"), "selected-fan-v1"),
        ("balanced", ("--disk-chart", "balanced-circle"), "balanced-circle-v1"),
        ("pinned", ("--disk-chart", "balanced-circle-v1"), "balanced-circle-v1"),
    ]
    for name, options, method in cases:
        report, arrays = _map(source, name, *options)
        assert report["disk_chart"] == method
        np.testing.assert_array_equal(arrays["native_faces"], faces)
        np.testing.assert_array_equal(arrays["native_vertices"], vertices)
        if method == "balanced-circle-v1":
            assert report["carrier_sha256"] == balanced.native.carrier_sha256
            np.testing.assert_allclose(arrays["disk_vertices"], balanced.disk.uv)
            np.testing.assert_allclose(
                arrays["sphere_vertices"], balanced.at_xyz(vertices), atol=1e-11
            )
        else:
            carrier = default.payload.canonical_carrier
            np.testing.assert_allclose(
                arrays["disk_vertices"], carrier.disk_vertex_samples
            )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        _check_disk(Path(directory))
