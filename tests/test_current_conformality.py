import numpy as np
import pytest
import trimesh

from sphere_mapping_pipeline.atlas import disk_certificate, embedding
from sphere_mapping_pipeline.spherical.conformal import (
    _simplicial_sphere_screen,
    compute_spherical_conformal_map,
    simplicial_sphere_map_certificate,
)
from sphere_mapping_pipeline.spherical.parameterize import parameterize_sphere
from sphere_mapping_pipeline.spherical.conformality import (
    differential_conformality,
    piecewise_linear_conformality_certificate,
)


def _brute_force_aabb_candidates(boxes):
    return [
        (first, second)
        for first in range(len(boxes) - 1)
        for second in range(first + 1, len(boxes))
        if np.all(boxes[first, :, 0] <= boxes[second, :, 1])
        and np.all(boxes[second, :, 0] <= boxes[first, :, 1])
    ]


def _random_boxes():
    rng = np.random.default_rng(20260822)
    lower = rng.uniform(-5.0, 5.0, size=(96, 3))
    upper = lower + rng.uniform(0.0, 2.0, size=(96, 3))
    return np.stack((lower, upper), axis=2)


def _nested_boxes():
    radii = np.linspace(0.25, 5.0, 48)
    return np.stack(
        (
            -np.repeat(radii[:, None], 3, axis=1),
            np.repeat(radii[:, None], 3, axis=1),
        ),
        axis=2,
    )


def _coincident_boxes():
    box = np.array([[-2.0, 3.0], [1.0, 4.0], [-7.0, -1.0]])
    return np.repeat(box[None, :, :], 32, axis=0)


def _disjoint_boxes():
    lower = np.column_stack(
        (
            np.arange(64, dtype=np.float64) * 3.0,
            np.zeros(64),
            np.zeros(64),
        )
    )
    return np.stack((lower, lower + 1.0), axis=2)


def _boundary_touching_boxes():
    lower = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [4.0, 4.0, 4.0],
        ]
    )
    return np.stack((lower, lower + 1.0), axis=2)


def _interleaved_dense_boxes(box_count):
    positions = (
        np.arange(box_count, dtype=np.float64) * (box_count // 2 + 1)
    ) % box_count
    radius = 2.0 * box_count
    lower = np.column_stack(
        (
            positions - radius,
            np.full(box_count, -1.0),
            np.full(box_count, -1.0),
        )
    )
    upper = np.column_stack(
        (
            positions + radius,
            np.full(box_count, 1.0),
            np.full(box_count, 1.0),
        )
    )
    return np.stack((lower, upper), axis=2)


@pytest.mark.parametrize(
    "boxes",
    [
        pytest.param(_random_boxes(), id="randomized"),
        pytest.param(_nested_boxes(), id="nested"),
        pytest.param(_coincident_boxes(), id="coincident"),
        pytest.param(_disjoint_boxes(), id="disjoint"),
        pytest.param(_boundary_touching_boxes(), id="boundary-touching"),
    ],
)
def test_aabb_candidates_match_brute_force_uniquely_and_repeatably(boxes):
    expected = _brute_force_aabb_candidates(boxes)

    first_run = list(embedding._iter_aabb_candidates(boxes))
    second_run = list(embedding._iter_aabb_candidates(boxes))

    assert first_run == expected
    assert first_run == sorted(set(first_run))
    assert second_run == first_run

    shuffled = np.random.default_rng(2026).permutation(boxes)
    observed = list(embedding._iter_aabb_candidates(shuffled, depth_first=True))
    assert sorted(observed) == _brute_force_aabb_candidates(shuffled)


def test_aabb_candidates_traverse_the_bvh_root_once_for_50000_local_boxes(
    monkeypatch,
):
    box_count = 50_000
    lower = np.column_stack(
        (
            np.arange(box_count, dtype=np.float64),
            np.zeros(box_count),
            np.zeros(box_count),
        )
    )
    upper = lower + np.array([1.0, 1.0, 1.0])
    boxes = np.stack((lower, upper), axis=2)
    captured_root = []
    root_overlap_check_count = 0
    original_build_bvh = embedding._build_bvh
    original_boxes_overlap_bounds = embedding._boxes_overlap_bounds

    def capture_root(candidate_boxes, indices, serial):
        node = original_build_bvh(candidate_boxes, indices, serial)
        if len(indices) == box_count:
            captured_root.append(node)
        return node

    def count_root_overlap_checks(lower_a, upper_a, lower_b, upper_b):
        nonlocal root_overlap_check_count
        if captured_root:
            root = captured_root[0]
            if (lower_a is root.lower and upper_a is root.upper) or (
                lower_b is root.lower and upper_b is root.upper
            ):
                root_overlap_check_count += 1
        return original_boxes_overlap_bounds(lower_a, upper_a, lower_b, upper_b)

    monkeypatch.setattr(embedding, "_build_bvh", capture_root)
    monkeypatch.setattr(
        embedding,
        "_boxes_overlap_bounds",
        count_root_overlap_checks,
    )

    candidate_count = sum(1 for _ in embedding._iter_aabb_candidates(boxes))

    assert candidate_count == box_count - 1
    assert len(captured_root) == 1
    assert root_overlap_check_count == 1


def test_dense_aabb_first_candidate_uses_a_bounded_lazy_frontier(monkeypatch):
    box_count = 2_048
    box = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    boxes = np.repeat(box[None, :, :], box_count, axis=0)
    exact_overlap_check_count = 0
    original_boxes_overlap = embedding._boxes_overlap

    def count_exact_overlap_checks(candidate_boxes, first, second):
        nonlocal exact_overlap_check_count
        exact_overlap_check_count += 1
        return original_boxes_overlap(candidate_boxes, first, second)

    monkeypatch.setattr(embedding, "_boxes_overlap", count_exact_overlap_checks)

    candidates = embedding._iter_aabb_candidates(boxes)

    assert next(candidates) == (0, 1)
    assert exact_overlap_check_count < 128


@pytest.mark.parametrize("depth_first", [False, True])
def test_disk_pair_budget_rejects_dense_boxes_without_quadratic_initialization(
    monkeypatch,
    depth_first,
):
    face_count = 2_048
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = np.repeat(np.array([[0, 1, 2]], dtype=np.int64), face_count, axis=0)
    budget = disk_certificate._PairBudget(maximum=1)
    exact_overlap_check_count = 0
    original_boxes_overlap = embedding._boxes_overlap

    def count_exact_overlap_checks(candidate_boxes, first, second):
        nonlocal exact_overlap_check_count
        exact_overlap_check_count += 1
        return original_boxes_overlap(candidate_boxes, first, second)

    monkeypatch.setattr(embedding, "_boxes_overlap", count_exact_overlap_checks)

    with pytest.raises(disk_certificate.DiskMapCertificationError) as caught:
        disk_certificate._validate_vertex_disjoint_triangle_intersections(
            points,
            faces,
            disk_certificate._PredicateCounter(),
            budget,
            stage="dense regression",
            depth_first=depth_first,
        )

    assert caught.value.kind is (
        disk_certificate.DiskMapFailureKind.CERTIFICATION_RESOURCE_LIMIT
    )
    assert budget.consumed == 2
    assert exact_overlap_check_count < 128


def test_disk_certificate_refuses_an_accumulating_interleaved_frontier(
    monkeypatch,
):
    face_count = 512
    boxes = _interleaved_dense_boxes(face_count)
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = np.repeat(np.array([[0, 1, 2]], dtype=np.int64), face_count, axis=0)
    budget = disk_certificate._PairBudget(maximum=10_000_000)
    total_pair_count = face_count * (face_count - 1) // 2
    monkeypatch.setattr(
        disk_certificate,
        "_AABB_FRONTIER_ENTRY_LIMIT",
        128,
        raising=False,
    )
    monkeypatch.setattr(disk_certificate, "_outward_boxes", lambda _points: boxes)

    with pytest.raises(disk_certificate.DiskMapCertificationError) as caught:
        disk_certificate._validate_vertex_disjoint_triangle_intersections(
            points,
            faces,
            disk_certificate._PredicateCounter(),
            budget,
            stage="interleaved dense regression",
        )

    assert caught.value.kind is (
        disk_certificate.DiskMapFailureKind.CERTIFICATION_RESOURCE_LIMIT
    )
    assert 1 < budget.consumed < total_pair_count


def test_depth_first_query_respects_the_frontier_and_visits_each_pair_once():
    boxes = _interleaved_dense_boxes(512)
    with pytest.raises(embedding.AABBCandidateFrontierLimitError):
        list(
            embedding._iter_aabb_candidates(
                boxes, maximum_frontier_entries=1, depth_first=True
            )
        )
    pairs = embedding._iter_aabb_candidates(
        boxes, maximum_frontier_entries=128, depth_first=True
    )
    assert sorted(pairs) == _brute_force_aabb_candidates(boxes)


def test_similarity_has_zero_beltrami_distortion():
    result = differential_conformality(np.array([[2.0, 0.0], [0.0, 2.0]]))
    assert result["condition_number_max"] == 1.0
    assert result["beltrami_abs_max"] == 0.0


def test_identity_icosphere_has_finite_piecewise_linear_certificate():
    mesh = trimesh.creation.icosphere(subdivisions=1)
    result = piecewise_linear_conformality_certificate(
        np.asarray(mesh.vertices),
        np.asarray(mesh.faces),
        np.asarray(mesh.vertices),
    )
    assert result["valid_sample_count"] == len(mesh.faces)
    assert np.isfinite(result["beltrami_abs_p95"])


def test_sphere_screen_uses_exact_orientation_for_tiny_positive_faces():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    sphere = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64)
    moving, fixed = (int(index) for index in faces[0, :2])
    original = sphere[moving].copy()
    sphere[moving] = sphere[fixed] + 1e-12 * (original - sphere[fixed])
    sphere[moving] /= np.linalg.norm(sphere[moving])

    screen = _simplicial_sphere_screen(sphere, faces)

    assert screen["numerically_small_face_count"] > 0
    assert screen["exact_nonpositive_face_count"] == 0
    assert screen["passed"] is True


def test_sphere_screen_rejects_an_exactly_degenerate_face():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    sphere = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64)
    moving, fixed = (int(index) for index in faces[0, :2])
    sphere[moving] = sphere[fixed]

    screen = _simplicial_sphere_screen(sphere, faces)

    assert screen["exact_zero_face_count"] > 0
    assert screen["passed"] is False


def test_public_sphere_certificate_carries_the_exact_screen_scope():
    mesh = trimesh.creation.icosphere(subdivisions=1)

    certificate = simplicial_sphere_map_certificate(mesh.vertices, mesh.faces)

    assert certificate["type"] == ("degree_one_piecewise_radial_sphere_homeomorphism")
    assert certificate["available"] is True
    assert certificate["passed"] is True
    assert certificate["exact_nonpositive_face_count"] == 0
    assert "degree one" in certificate["scope"]


def test_returned_raw_map_is_recertified_after_global_orientation(monkeypatch):
    from sphere_mapping_pipeline.spherical import conformal

    mesh = trimesh.creation.icosphere(subdivisions=1)
    reflected = np.asarray(mesh.vertices, dtype=np.float64).copy()
    reflected[:, 0] *= -1.0

    def fake_compute(*_args, **_kwargs):
        return (
            reflected,
            2,
            {
                "map_certificate": {"passed": False, "scope": "stale"},
                "simplicial_sphere_screen": {"passed": False},
            },
        )

    monkeypatch.setattr(conformal, "_compute_lapy_map", fake_compute)

    sphere, info = compute_spherical_conformal_map(
        mesh.vertices,
        mesh.faces,
        return_info=True,
    )

    assert info["orientation_flipped"] is True
    assert info["map_certificate"] == simplicial_sphere_map_certificate(
        sphere,
        mesh.faces,
    )
    assert info["simplicial_sphere_screen"]["passed"] is True


def test_corrected_lapy_map_preserves_an_elongated_closed_surface():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    vertices = np.asarray(mesh.vertices, dtype=np.float64).copy()
    vertices[:, 2] *= 2.0

    result = parameterize_sphere(vertices, mesh.faces, method="conformal")

    assert result.info["backend"] == "lapy"
    assert result.info["simplicial_sphere_screen"]["passed"] is True
    assert np.max(np.abs(np.linalg.norm(result.sphere, axis=1) - 1.0)) < 1e-10


def test_auto_mapping_does_not_hide_a_failed_conformal_map(monkeypatch):
    from sphere_mapping_pipeline.spherical import conformal

    mesh = trimesh.creation.icosphere(subdivisions=1)
    monkeypatch.setattr(
        conformal,
        "compute_spherical_conformal_map",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("map failed")),
    )

    with pytest.raises(RuntimeError, match="map failed"):
        parameterize_sphere(mesh.vertices, mesh.faces, method="auto")
