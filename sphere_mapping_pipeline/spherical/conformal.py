"""Optional lapy-backed spherical conformal parameterization."""

from __future__ import annotations

from fractions import Fraction
import logging
import threading
from typing import Any

import numpy as np
from scipy import sparse

from sphere_mapping_pipeline.mesh_qc import validate_triangle_mesh

from .quality import normalize_rows

logger = logging.getLogger(__name__)
_lapy_patch_lock = threading.Lock()
_ORIENT3D_ERROR_BOUND = (7.0 + 56.0 * np.finfo(np.float64).eps) * np.finfo(
    np.float64
).eps


def _as_mesh_arrays(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if faces.min(initial=0) < 0 or faces.max(initial=-1) >= len(vertices):
        raise ValueError("faces contain vertex indices outside the vertex array")
    return vertices, faces


def _spherical_conformal_map_lapy_160(
    tria: Any,
    lapy_conformal: Any,
    *,
    anchor_triangle: int | None = None,
) -> np.ndarray:
    """Run LaPy's linear map with its final stereographic denominator refreshed.

    LaPy 1.6.0 rescales the planar harmonic map and recomputes its spherical
    coordinates, but the subsequent south-pole projection divides by a
    denominator saved before that rescaling.  The stale value can collapse
    elongated surfaces.  This is the upstream algorithm with that denominator
    recomputed from the final spherical coordinates.
    """

    if tria.euler() != 2:
        raise ValueError("mesh must be genus-0 for conformal mapping")

    big_triangle = (
        int(np.argmax(tria.tria_qualities()))
        if anchor_triangle is None
        else int(anchor_triangle)
    )
    if big_triangle < 0 or big_triangle >= len(tria.t):
        raise ValueError("anchor_triangle is outside the face array")
    vertex_count = int(tria.v.shape[0])
    stiffness = lapy_conformal.Solver(tria).stiffness.astype(complex)

    p0, p1, p2 = (int(index) for index in tria.t[big_triangle])
    fixed = np.asarray(tria.t[big_triangle], dtype=np.int64)
    row, column, value = sparse.find(stiffness[fixed, :])
    stiffness = (
        stiffness
        - sparse.csc_matrix(
            (value, (fixed[row], column)),
            shape=(vertex_count, vertex_count),
        )
        + sparse.csc_matrix(
            (np.ones(3), (fixed, fixed)),
            shape=(vertex_count, vertex_count),
        )
    )

    edge_a = tria.v[p1] - tria.v[p0]
    edge_b = tria.v[p2] - tria.v[p0]
    norm_a = float(np.linalg.norm(edge_a))
    norm_b = float(np.linalg.norm(edge_b))
    lapy_conformal._ensure_nonzero(norm_a, "edge a")
    lapy_conformal._ensure_nonzero(norm_b, "edge b")
    denominator = norm_a * norm_b
    lapy_conformal._ensure_nonzero(denominator, "area denominator")
    local_y = (
        norm_b * float(np.linalg.norm(np.cross(edge_a, edge_b))) / denominator / norm_a
    )
    local_x_squared = norm_b * norm_b / (norm_a * norm_a) - local_y * local_y
    if local_x_squared < -1e-12:
        raise ValueError(
            f"negative value encountered in local triangle coordinate: {local_x_squared}"
        )
    local_x = float(np.sqrt(max(local_x_squared, 0.0)))

    right_hand_side = np.zeros(vertex_count, dtype=complex)
    right_hand_side[[p0, p1, p2]] = [0.0, 1.0, local_x + 1j * local_y]
    planar = np.squeeze(
        np.asarray(
            lapy_conformal._sparse_symmetric_solve(
                stiffness,
                right_hand_side,
                use_cholmod=False,
            )
        )
    )
    planar = planar - np.mean(planar)

    initial_sphere = lapy_conformal.inverse_stereographic(planar)
    north_denominator = 1.0 + initial_sphere[:, 2]
    lapy_conformal._ensure_nonzero_array(
        north_denominator,
        "northern stereographic denominator",
    )
    opposite_planar = (
        initial_sphere[:, 0] / north_denominator
        + 1j * initial_sphere[:, 1] / north_denominator
    )

    triangle_order = np.argsort(
        np.abs(planar[tria.t[:, 0]])
        + np.abs(planar[tria.t[:, 1]])
        + np.abs(planar[tria.t[:, 2]])
    )
    inner_triangle = int(triangle_order[0])
    if inner_triangle == big_triangle:
        inner_triangle = int(triangle_order[1])

    north_side = (
        sum(
            abs(
                planar[tria.t[big_triangle, index]]
                - planar[tria.t[big_triangle, (index + 1) % 3]]
            )
            for index in range(3)
        )
        / 3.0
    )
    south_side = (
        sum(
            abs(
                opposite_planar[tria.t[inner_triangle, index]]
                - opposite_planar[tria.t[inner_triangle, (index + 1) % 3]]
            )
            for index in range(3)
        )
        / 3.0
    )
    lapy_conformal._ensure_nonzero(float(north_side), "north triangle side")
    planar = planar * np.sqrt(north_side * south_side) / north_side

    sphere = lapy_conformal.inverse_stereographic(planar)
    if not np.all(np.isfinite(sphere)):
        raise ValueError("projection contains non-finite values")

    south_order = np.argsort(sphere[:, 2])
    fixed_count = max(round(vertex_count / 10), 3)
    fixed = south_order[: min(vertex_count, fixed_count)]

    # This value must correspond to sphere after the planar rescaling above.
    north_denominator = 1.0 + sphere[:, 2]
    lapy_conformal._ensure_nonzero_array(
        north_denominator,
        "final northern stereographic denominator",
    )
    south_projection = np.column_stack(
        (
            sphere[:, 0] / north_denominator,
            sphere[:, 1] / north_denominator,
            np.zeros(vertex_count),
        )
    )
    planar_mesh = type(tria)(south_projection, tria.t)
    beltrami = lapy_conformal.beltrami_coefficient(planar_mesh, tria.v)
    mapping = lapy_conformal.linear_beltrami_solver(
        planar_mesh,
        beltrami,
        fixed,
        south_projection[fixed],
        use_cholmod=False,
    )
    if not np.all(np.isfinite(mapping)):
        retry_count = min(vertex_count, fixed_count * 5)
        fixed = south_order[:retry_count]
        mapping = lapy_conformal.linear_beltrami_solver(
            planar_mesh,
            beltrami,
            fixed,
            south_projection[fixed],
            use_cholmod=False,
        )
    if not np.all(np.isfinite(mapping)):
        mapping = south_projection
    return lapy_conformal.inverse_stereographic(mapping)


def _stable_anchor_candidates(
    qualities: np.ndarray,
    faces: np.ndarray,
    vertex_count: int,
    *,
    limit: int = 64,
) -> np.ndarray:
    values = np.asarray(qualities, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("triangle qualities must be a finite nonempty vector")
    face_array = np.asarray(faces, dtype=np.int64)
    if face_array.shape != (len(values), 3):
        raise ValueError("faces must align with triangle qualities")
    vertex_degree = np.bincount(face_array.ravel(), minlength=int(vertex_count))
    maximum_face_degree = np.max(vertex_degree[face_array], axis=1)
    conditioning_score = values / np.maximum(maximum_face_degree, 1)
    indices = np.arange(len(values), dtype=np.int64)
    maximum = float(np.max(conditioning_score))
    tied = indices[conditioning_score >= maximum - 1e-12 * max(1.0, abs(maximum))]
    tied = np.sort(tied)
    rounded = np.round(conditioning_score, decimals=12)
    remainder = np.lexsort((indices, -rounded))
    remainder = remainder[~np.isin(remainder, tied)]
    return np.concatenate((tied, remainder))[: min(int(limit), len(values))]


def _exact_sphere_determinant_sign(
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
) -> int:
    ax, ay, az = (Fraction.from_float(float(value)) for value in first)
    bx, by, bz = (Fraction.from_float(float(value)) for value in second)
    cx, cy, cz = (Fraction.from_float(float(value)) for value in third)
    determinant = (
        ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    )
    return int(determinant > 0) - int(determinant < 0)


def _sphere_face_orientation_signs(
    points: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Return certified signs of ``det(v0, v1, v2)`` for float64 vertices."""

    face_array = np.asarray(faces, dtype=np.int64)
    v0 = points[face_array[:, 0]]
    v1 = points[face_array[:, 1]]
    v2 = points[face_array[:, 2]]
    bycz = v1[:, 1] * v2[:, 2]
    bzcy = v1[:, 2] * v2[:, 1]
    bxcz = v1[:, 0] * v2[:, 2]
    bzcx = v1[:, 2] * v2[:, 0]
    bxcy = v1[:, 0] * v2[:, 1]
    bycx = v1[:, 1] * v2[:, 0]
    cross0 = bycz - bzcy
    cross1 = bxcz - bzcx
    cross2 = bxcy - bycx
    term0 = v0[:, 0] * cross0
    term1 = v0[:, 1] * cross1
    term2 = v0[:, 2] * cross2
    determinant = term0 - term1 + term2
    permanent = (
        np.abs(v0[:, 0]) * (np.abs(bycz) + np.abs(bzcy))
        + np.abs(v0[:, 1]) * (np.abs(bxcz) + np.abs(bzcx))
        + np.abs(v0[:, 2]) * (np.abs(bxcy) + np.abs(bycx))
    )
    error_bound = _ORIENT3D_ERROR_BOUND * permanent

    tiny = np.finfo(np.float64).tiny

    def normal_or_zero(values: np.ndarray) -> np.ndarray:
        return np.isfinite(values) & ((values == 0.0) | (np.abs(values) >= tiny))

    def safe_product(
        first: np.ndarray,
        second: np.ndarray,
        product: np.ndarray,
    ) -> np.ndarray:
        return normal_or_zero(product) & ~(
            (first != 0.0) & (second != 0.0) & (product == 0.0)
        )

    reliable = np.ones(len(face_array), dtype=bool)
    for values in (
        *np.moveaxis(v0, 1, 0),
        *np.moveaxis(v1, 1, 0),
        *np.moveaxis(v2, 1, 0),
        bycz,
        bzcy,
        bxcz,
        bzcx,
        bxcy,
        bycx,
        cross0,
        cross1,
        cross2,
        term0,
        term1,
        term2,
        determinant,
        permanent,
        error_bound,
    ):
        reliable &= normal_or_zero(values)
    for first, second, product in (
        (v1[:, 1], v2[:, 2], bycz),
        (v1[:, 2], v2[:, 1], bzcy),
        (v1[:, 0], v2[:, 2], bxcz),
        (v1[:, 2], v2[:, 0], bzcx),
        (v1[:, 0], v2[:, 1], bxcy),
        (v1[:, 1], v2[:, 0], bycx),
        (v0[:, 0], cross0, term0),
        (v0[:, 1], cross1, term1),
        (v0[:, 2], cross2, term2),
        (np.full(len(face_array), _ORIENT3D_ERROR_BOUND), permanent, error_bound),
    ):
        reliable &= safe_product(first, second, product)
    reliable &= error_bound > 0.0
    reliable &= np.abs(determinant) > error_bound

    signs = np.sign(determinant).astype(np.int8)
    fallback_indices = np.flatnonzero(~reliable)
    for index in fallback_indices:
        signs[index] = _exact_sphere_determinant_sign(v0[index], v1[index], v2[index])
    return signs, int(len(fallback_indices))


def _simplicial_sphere_screen(sphere: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    points = normalize_rows(np.asarray(sphere, dtype=np.float64))
    face_array = np.asarray(faces, dtype=np.int64)
    v0 = points[face_array[:, 0]]
    v1 = points[face_array[:, 1]]
    v2 = points[face_array[:, 2]]
    signed_chord_area = np.einsum(
        "ij,ij->i",
        np.cross(v1 - v0, v2 - v0),
        (v0 + v1 + v2) / 3.0,
    )
    signed_solid_angle = 2.0 * np.arctan2(
        np.einsum("ij,ij->i", v0, np.cross(v1, v2)),
        1.0
        + np.einsum("ij,ij->i", v0, v1)
        + np.einsum("ij,ij->i", v1, v2)
        + np.einsum("ij,ij->i", v2, v0),
    )
    orientation_sign = 1.0 if float(np.sum(signed_solid_angle)) >= 0.0 else -1.0
    chord = orientation_sign * signed_chord_area
    solid = orientation_sign * signed_solid_angle
    exact_signs, exact_fallback_count = _sphere_face_orientation_signs(
        points,
        face_array,
    )
    exact_signs = int(orientation_sign) * exact_signs
    minimum_resolved_area = max(
        1024.0 * np.finfo(np.float64).eps,
        1e-10 * 4.0 * np.pi / max(len(face_array), 1),
    )
    degree = float(np.sum(solid) / (4.0 * np.pi))
    unsigned_area_ratio = float(np.sum(np.abs(solid)) / (4.0 * np.pi))
    edge_dots = np.concatenate(
        (
            np.einsum("ij,ij->i", v0, v1),
            np.einsum("ij,ij->i", v1, v2),
            np.einsum("ij,ij->i", v2, v0),
        )
    )
    maximum_edge_angle = float(np.max(np.arccos(np.clip(edge_dots, -1.0, 1.0))))
    chord_normal_norm = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    hemisphere_margin = float(
        np.min(np.abs(signed_chord_area) / np.maximum(chord_normal_norm, 1e-300))
    )
    numerically_small = (chord <= minimum_resolved_area) | (
        solid <= minimum_resolved_area
    )
    passed = bool(
        np.isfinite(chord).all()
        and np.isfinite(solid).all()
        and np.all(exact_signs > 0)
        and abs(degree - 1.0) <= 1e-8
        and abs(unsigned_area_ratio - 1.0) <= 1e-8
        and maximum_edge_angle < np.pi - 1e-10
        and hemisphere_margin > 1e-12
    )
    return {
        "passed": passed,
        "orientation_sign": int(orientation_sign),
        "degree": degree,
        "unsigned_area_ratio": unsigned_area_ratio,
        "minimum_resolved_area": float(minimum_resolved_area),
        "minimum_oriented_chord_area": float(np.min(chord)),
        "minimum_oriented_solid_angle": float(np.min(solid)),
        "reversed_face_count": int(np.sum(chord <= 0.0)),
        "unresolved_face_count": int(np.count_nonzero(numerically_small)),
        "numerically_small_face_count": int(np.count_nonzero(numerically_small)),
        "exact_negative_face_count": int(np.count_nonzero(exact_signs < 0)),
        "exact_zero_face_count": int(np.count_nonzero(exact_signs == 0)),
        "exact_nonpositive_face_count": int(np.count_nonzero(exact_signs <= 0)),
        "exact_orientation_fallback_count": exact_fallback_count,
        "orientation_certificate": "adaptive_exact_dyadic_determinant",
        "minimum_coordinate_extent": float(np.min(np.ptp(points, axis=0))),
        "maximum_edge_angle_radians": maximum_edge_angle,
        "minimum_face_hemisphere_margin": hemisphere_margin,
    }


def simplicial_sphere_map_certificate(
    sphere: np.ndarray,
    faces: np.ndarray,
) -> dict[str, Any]:
    """Certify the piecewise-radial simplicial map represented by its vertices."""

    screen = _simplicial_sphere_screen(sphere, faces)
    return {
        "type": "degree_one_piecewise_radial_sphere_homeomorphism",
        "available": True,
        "scope": (
            "closed oriented genus-zero triangulation; nondegenerate "
            "minor-arc faces; exact positive local orientation; degree one"
        ),
        **screen,
    }


def _require_closed_oriented_genus_zero(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> dict[str, Any]:
    report = validate_triangle_mesh(vertices, faces, require_manifold=True)
    if not report.is_watertight:
        raise ValueError("mesh must be watertight for conformal sphere mapping")
    if report.connected_components != 1:
        raise ValueError("mesh must have one connected face component")
    if report.genus != 0 or report.euler_characteristic != 2:
        raise ValueError("mesh must be a closed genus-zero surface")

    directed: dict[tuple[int, int], int] = {}
    for tri in np.asarray(faces, dtype=np.int64):
        for first, second in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            a, b = int(first), int(second)
            edge = (a, b) if a < b else (b, a)
            direction = 1 if a < b else -1
            directed[edge] = directed.get(edge, 0) + direction
    inconsistent = sum(value != 0 for value in directed.values())
    if inconsistent:
        raise ValueError(
            f"mesh has inconsistent winding across {inconsistent} shared edge(s)"
        )
    return report.to_dict()


def _compute_lapy_map(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    try:
        from lapy import TriaMesh
        import lapy.conformal as lapy_conformal
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise ImportError(
            "lapy is required for method='conformal'. Reinstall "
            "sphere-mapping-pipeline with its runtime dependencies."
        ) from exc

    topology = _require_closed_oriented_genus_zero(vertices, faces)
    tria = TriaMesh(vertices.astype(np.float64), faces.astype(np.int32))
    euler_number = int(tria.euler())
    if euler_number != 2:
        raise ValueError(
            f"mesh must be genus-0 for conformal mapping; Euler number is {euler_number}"
        )

    def _patched_ensure_inplace(arr: np.ndarray, name: str = "array") -> None:
        near_zero = np.abs(arr) < 1e-15
        if np.any(near_zero):
            logger.warning(
                "lapy pole safeguard perturbed %d near-zero value(s) in %s",
                int(np.sum(near_zero)),
                name,
            )
            arr[near_zero] = 1e-10

    original_ensure: Any = getattr(lapy_conformal, "_ensure_nonzero_array", None)
    if original_ensure is None:
        raise RuntimeError("the installed LaPy conformal backend is incompatible")

    with _lapy_patch_lock:
        try:
            lapy_conformal._ensure_nonzero_array = _patched_ensure_inplace
            candidates = _stable_anchor_candidates(
                tria.tria_qualities(),
                faces,
                len(vertices),
            )
            attempts: list[dict[str, Any]] = []
            selected_sphere: np.ndarray | None = None
            selected_anchor: int | None = None
            selected_screen: dict[str, Any] | None = None
            for anchor in candidates:
                try:
                    trial = _spherical_conformal_map_lapy_160(
                        tria,
                        lapy_conformal,
                        anchor_triangle=int(anchor),
                    )
                    screen = _simplicial_sphere_screen(trial, faces)
                    attempts.append({"anchor_triangle": int(anchor), **screen})
                    if screen["passed"]:
                        selected_sphere = trial
                        selected_anchor = int(anchor)
                        selected_screen = screen
                        break
                except Exception as exc:
                    attempts.append(
                        {
                            "anchor_triangle": int(anchor),
                            "passed": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
            if (
                selected_sphere is None
                or selected_screen is None
                or selected_anchor is None
            ):
                best = max(
                    (
                        item
                        for item in attempts
                        if "minimum_oriented_chord_area" in item
                    ),
                    key=lambda item: float(item["minimum_oriented_chord_area"]),
                    default=None,
                )
                raise RuntimeError(
                    "no deterministic LaPy anchor produced a resolved "
                    f"degree-one simplicial sphere map; best screen={best}"
                )
            sphere = selected_sphere
        finally:
            lapy_conformal._ensure_nonzero_array = original_ensure
    return (
        sphere,
        euler_number,
        {
            "anchor_selection": "quality_over_max_vertex_degree_with_stable_ties",
            "anchor_candidate_limit": int(len(candidates)),
            "anchor_attempt_count": int(len(attempts)),
            "selected_anchor_triangle": selected_anchor,
            "simplicial_sphere_screen": selected_screen,
            "anchor_attempts": attempts,
            "input_topology": topology,
            "map_certificate": simplicial_sphere_map_certificate(sphere, faces),
        },
    )


def _fix_global_orientation(
    sphere: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, float, bool]:
    v0 = sphere[faces[:, 0]]
    v1 = sphere[faces[:, 1]]
    v2 = sphere[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    centroid_dir = (v0 + v1 + v2) / 3.0
    signed_area = np.sum(cross * centroid_dir, axis=1)
    positive_fraction = float(np.mean(signed_area > 0.0))
    flipped = positive_fraction < 0.5
    if flipped:
        sphere = sphere.copy()
        sphere[:, 0] *= -1.0
    return sphere, positive_fraction, flipped


def _orientation_positive_fraction(sphere: np.ndarray, faces: np.ndarray) -> float:
    v0 = sphere[faces[:, 0]]
    v1 = sphere[faces[:, 1]]
    v2 = sphere[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    centroid_direction = (v0 + v1 + v2) / 3.0
    signed_area = np.sum(cross * centroid_direction, axis=1)
    return float(np.mean(signed_area > 0.0))


def compute_spherical_conformal_map(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Compute a genus-0 spherical conformal map with lapy.

    The output is normalized onto the unit sphere and globally flipped if
    LaPy returns an orientation-reversing parameterization. Missing or failed
    backends are reported instead of being replaced by a radial map.
    """

    vertices, faces = _as_mesh_arrays(vertices, faces)
    sphere, euler_number, backend_info = _compute_lapy_map(vertices, faces)
    sphere = normalize_rows(np.asarray(sphere, dtype=np.float64))
    sphere, input_positive_fraction, flipped = _fix_global_orientation(sphere, faces)
    sphere = normalize_rows(sphere)
    positive_fraction = _orientation_positive_fraction(sphere, faces)
    returned_certificate = simplicial_sphere_map_certificate(sphere, faces)
    if returned_certificate["passed"] is not True:
        raise RuntimeError("returned conformal map failed its simplicial certificate")
    backend_info = dict(backend_info)
    backend_info["simplicial_sphere_screen"] = {
        key: value
        for key, value in returned_certificate.items()
        if key not in {"type", "available", "scope"}
    }
    backend_info["map_certificate"] = returned_certificate

    from .conformality import piecewise_linear_conformality_certificate

    info = {
        "method": "conformal",
        "backend": "lapy",
        "backend_correction": "refresh_final_stereographic_denominator",
        "euler_number": euler_number,
        "max_sphere_norm_error": float(
            np.max(np.abs(np.linalg.norm(sphere, axis=1) - 1.0))
        ),
        "orientation_positive_fraction": positive_fraction,
        "orientation_positive_fraction_before_flip": input_positive_fraction,
        "orientation_flipped": bool(flipped),
        "conformality": piecewise_linear_conformality_certificate(
            vertices,
            faces,
            sphere,
        ),
        **backend_info,
    }
    if return_info:
        return sphere, info
    return sphere
