import numpy as np
import pytest

import sphere_mapping_pipeline.atlas.analytic_disk_carrier as atlas_api
from sphere_mapping_pipeline.atlas.disk_certificate import certify_disk_map
from sphere_mapping_pipeline.atlas.disk_topology import certify_disk_topology
from sphere_mapping_pipeline.atlas.hemisphere import (
    disk_to_hemisphere,
    hemisphere_conformal_scale,
)


def _manufactured_certified_disk() -> tuple[
    np.ndarray,
    np.ndarray,
    object,
    np.ndarray,
    object,
]:
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-2.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
        dtype=np.int64,
    )
    uv = np.asarray(
        [
            [0.0, 0.0],
            [0.7, 0.0],
            [0.0, 0.5],
            [-0.7, 0.0],
            [0.0, -0.5],
        ],
        dtype=np.float64,
    )
    topology = certify_disk_topology(vertices, faces)
    certificate = certify_disk_map(
        vertices,
        faces,
        topology,
        uv,
        backend="manufactured-inscribed-diamond",
    )
    return vertices, faces, topology, uv, certificate


def test_public_analytic_carrier_composes_the_affine_disk_map_with_the_lift() -> None:
    vertices, faces, topology, uv, certificate = _manufactured_certified_disk()
    carrier = atlas_api.build_analytic_disk_subdomain_carrier(
        vertices,
        faces,
        topology,
        uv,
        certificate,
    )
    barycentric = np.asarray([0.2, 0.3, 0.5], dtype=np.float64)

    sample = carrier.evaluate_native(0, barycentric)

    expected_disk = barycentric @ uv[faces[0]]
    assert np.array_equal(sample.disk_point, expected_disk)
    assert np.array_equal(
        sample.spherical_point,
        disk_to_hemisphere(expected_disk[None, :])[0],
    )
    assert sample.disk_orientation > 0.0
    assert sample.spherical_orientation > 0.0
    assert sample.jacobian_rank == 2

    disk_singular_values = np.linalg.svd(
        sample.physical_to_disk_jacobian,
        compute_uv=False,
    )
    sphere_singular_values = np.linalg.svd(
        sample.physical_to_sphere_jacobian,
        compute_uv=False,
    )
    disk_ratio = disk_singular_values[0] / disk_singular_values[1]
    sphere_ratio = sphere_singular_values[0] / sphere_singular_values[1]
    tolerance = 512.0 * np.finfo(np.float64).eps * max(1.0, disk_ratio, sphere_ratio)
    assert abs(disk_ratio - sphere_ratio) <= tolerance

    assert carrier.spherical_domain_kind == "masked_spherical_subdomain_H(P_h)"
    assert carrier.full_hemisphere_coverage is False
    assert carrier.equatorial_boundary_coverage is False
    assert carrier.topology_sha256 == topology.certificate_sha256
    assert carrier.certificate_sha256 == certificate.certificate_sha256
    assert carrier.uv_sha256 == certificate.uv_sha256
    assert not carrier.source_vertices.flags.writeable
    assert not carrier.source_faces.flags.writeable
    assert not carrier.uv.flags.writeable


def test_public_analytic_carrier_retains_the_complete_pullback_metric() -> None:
    vertices, faces, topology, uv, certificate = _manufactured_certified_disk()
    carrier = atlas_api.build_analytic_disk_subdomain_carrier(
        vertices,
        faces,
        topology,
        uv,
        certificate,
    )

    disk_metric = carrier.disk_pullback_metric
    np.testing.assert_array_equal(
        disk_metric,
        atlas_api.disk_pullback_metric(vertices, faces, uv),
    )
    disk_triangles = uv[faces]
    native_triangles = vertices[faces]
    disk_edges = np.stack(
        (
            disk_triangles[:, 1] - disk_triangles[:, 0],
            disk_triangles[:, 2] - disk_triangles[:, 0],
            disk_triangles[:, 2] - disk_triangles[:, 1],
        ),
        axis=1,
    )
    native_edges = np.stack(
        (
            native_triangles[:, 1] - native_triangles[:, 0],
            native_triangles[:, 2] - native_triangles[:, 0],
            native_triangles[:, 2] - native_triangles[:, 1],
        ),
        axis=1,
    )
    reconstructed_squared_lengths = np.einsum(
        "fei,fij,fej->fe",
        disk_edges,
        disk_metric,
        disk_edges,
    )
    np.testing.assert_allclose(
        reconstructed_squared_lengths,
        np.sum(np.square(native_edges), axis=2),
        rtol=2.0e-14,
        atol=2.0e-14,
    )
    assert disk_metric.shape == (len(faces), 2, 2)
    assert np.all(np.linalg.eigvalsh(disk_metric) > 0.0)
    assert not disk_metric.flags.writeable
    metric_digest = atlas_api.disk_pullback_metric_digest(disk_metric)
    changed_metric = disk_metric.copy()
    changed_metric[0, 0, 0] = np.nextafter(changed_metric[0, 0, 0], np.inf)
    assert atlas_api.disk_pullback_metric_digest(changed_metric) != metric_digest

    barycentric = np.asarray([0.2, 0.3, 0.5], dtype=np.float64)
    sample = carrier.evaluate_spherical_metric(0, barycentric)
    lift_scale = float(hemisphere_conformal_scale(sample.disk_point[None, :])[0])
    np.testing.assert_allclose(
        sample.spherical_pullback_metric,
        disk_metric[0] / lift_scale**2,
        rtol=2.0e-14,
        atol=2.0e-14,
    )
    assert sample.physical_area_density == pytest.approx(
        np.sqrt(np.linalg.det(sample.spherical_pullback_metric)),
        rel=2.0e-14,
    )
    assert sample.isotropic_log_scale == pytest.approx(
        0.25 * np.log(np.linalg.det(sample.spherical_pullback_metric)),
        rel=2.0e-14,
    )
    assert np.trace(sample.trace_free_metric) == pytest.approx(0.0, abs=2.0e-14)


def test_pullback_metric_refuses_a_numerically_unresolved_disk_face() -> None:
    vertices = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)
    uv = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [1.0e-4, 1.0e-4]],
        dtype=np.float64,
    )

    with pytest.raises(ValueError, match="condition"):
        atlas_api.disk_pullback_metric(vertices, faces, uv)


def test_pullback_metric_uses_a_stable_fixed_order_two_by_two_solve() -> None:
    vertices = np.asarray(
        [
            [4.018250465393066, 208.6390380859375, -141.3712158203125],
            [4.111868858337402, 208.72706604003906, -141.59378051757812],
            [3.8927736282348633, 208.5616455078125, -141.46331787109375],
        ],
        dtype=np.float64,
    )
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)
    uv = np.asarray(
        [
            [-0.6121480164582161, 0.7907431984824601],
            [-0.6169964120085727, 0.786965963411727],
            [-0.6094759828701019, 0.792804532217446],
        ],
        dtype=np.float64,
    )

    metric = atlas_api.disk_pullback_metric(vertices, faces, uv)

    disk_edges = np.stack(
        (uv[1] - uv[0], uv[2] - uv[0], uv[2] - uv[1]),
    )
    physical_edges = np.stack(
        (
            vertices[1] - vertices[0],
            vertices[2] - vertices[0],
            vertices[2] - vertices[1],
        ),
    )
    reconstructed = np.einsum(
        "ei,ij,ej->e",
        disk_edges,
        metric[0],
        disk_edges,
    )
    expected = np.einsum("ei,ei->e", physical_edges, physical_edges)
    assert np.max(np.abs(reconstructed - expected) / expected) <= 1.0e-11


def test_analytic_carrier_rejects_a_cross_bound_disk_certificate() -> None:
    vertices, faces, topology, uv, certificate = _manufactured_certified_disk()
    changed_uv = uv.copy()
    changed_uv[0] = [0.05, 0.05]

    with pytest.raises(ValueError, match="cross-bound"):
        atlas_api.build_analytic_disk_subdomain_carrier(
            vertices,
            faces,
            topology,
            changed_uv,
            certificate,
        )


def test_analytic_carrier_rejects_cross_bound_native_vertices() -> None:
    vertices, faces, topology, uv, certificate = _manufactured_certified_disk()
    changed_vertices = vertices.copy()
    changed_vertices[0, 2] = 0.1

    with pytest.raises(ValueError, match="binding"):
        atlas_api.build_analytic_disk_subdomain_carrier(
            changed_vertices,
            faces,
            topology,
            uv,
            certificate,
        )


def test_analytic_carrier_rejects_a_certified_image_outside_the_unit_disk() -> None:
    vertices, faces, topology, uv, _ = _manufactured_certified_disk()
    outside_uv = 2.0 * uv
    outside_certificate = certify_disk_map(
        vertices,
        faces,
        topology,
        outside_uv,
        backend="manufactured-outside-diamond",
    )

    with pytest.raises(ValueError, match="closed unit disk"):
        atlas_api.build_analytic_disk_subdomain_carrier(
            vertices,
            faces,
            topology,
            outside_uv,
            outside_certificate,
        )
