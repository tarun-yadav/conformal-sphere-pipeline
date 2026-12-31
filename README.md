# Conformal Sphere Pipeline

Map a connected, consistently oriented triangle mesh of genus zero to the unit
sphere. The map preserves the openings in the surface. The number of boundary
loops determines which solver runs.

## Install and run

From a fresh clone, use Python 3.10–3.12.

```sh
python -m pip install .
sphere-map map surface.stl --out surface.npz
```

| Openings | Image | Required input |
| --- | --- | --- |
| None | Whole sphere | Mesh |
| One | Spherical region bounded by the rim | Mesh |
| Two | Spherical band | Mesh and `--metadata cuts.json` |

The command reads triangle meshes through Trimesh. Loading can merge
coincident vertices or remove degenerate faces. Use the resulting indices
for all metadata. To keep an existing index set, pass vertex coordinates
of shape `(n, 3)` and zero-based triangle indices of shape `(m, 3)` directly
to `map_surface` in Python. Unsupported topologies raise an error.

The output contains `native_vertices`, `native_faces` and one unit vector
in `sphere_vertices` per loaded vertex. The adjacent JSON file records the
method and its numerical checks. Coordinates inside a face depend on the
map. Linear interpolation of the exported unit vectors generally gives a
point inside the sphere.

## One opening

```sh
sphere-map map wall.stl --disk-chart balanced-circle --out wall.npz
```

`balanced-circle` and `balanced-circle-v1` select the same fit. Ten Boundary
First Flattening updates set the rim. A harmonic solve places the interior
vertices on the disk. The lift uses physical area to set the center and a
curvature moment to fix longitude. The fit stops if the disk fails its
geometric checks, the balance is unresolved or the longitude is ambiguous.

To map points inside triangles and recover their physical positions, use
the fitted chart.

```python
from sphere_mapping_pipeline import fit_balanced_circle, load_triangle_mesh

vertices, faces = load_triangle_mesh("wall.stl")
chart = fit_balanced_circle(vertices, faces)
points = vertices[faces[:10]].mean(axis=1)
directions = chart.at_xyz(points)
recovered = chart.xyz_at(directions)
```

The inverse returns NaNs outside the mapped triangles. A new triangulation
can shift addresses. Comparing different scans also requires establishing
which physical points correspond.

Omitting `--disk-chart` keeps the default `selected-fan` method. It compares
disk candidates and records the selected solver and distortion. Use
`--orientation curvature-meridian` or supply paired `landmark_vertex_indices`
and `reference_landmarks` in a JSON file with `--metadata`. Both disk methods
also export `disk_vertices`.

## Two openings

`cuts.json` supplies two lists of vertex indices, `start_boundary` and
`end_boundary`. The corresponding `start_cut` and `end_cut` objects describe
how the boundaries were chosen. Each declares `biological_designation`,
`selection_provenance_method`, `location_definition`, `uncertainty_magnitude`,
`uncertainty_units` and `declared_homology_basis`. A `reference` object sets the
shape of the target band. It supplies `fold_id`, `split_manifest_digest` and
`training_rows`. Each row gives `original_index`, `subject_id`, `modulus` and
`source_digest`. The [annulus example](https://github.com/tarun-yadav/conformal-sphere-pipeline/blob/v0.4.0-rc.1/tests/test_cli_current.py#L188-L232)
shows how the command reads these values.

`periodic_coordinates` contains samples on the solver's working mesh, which
may include extra vertices. Index this array with
`original_vertex_working_indices` to recover the loaded vertex order. For
continuous evaluation across the periodic seam, use the Python result's
`payload.native_record.evaluate_atlas(face_index, barycentric)`.

## Development

Install with `python -m pip install -e '.[dev]'` and run `python -m pytest -q`.
Install Gitleaks and run `git config core.hooksPath .githooks` to enable
the local source and history checks.

This repository starts a separate history for the mapper. Earlier development
repositories are private. Use a fresh clone for this release.
