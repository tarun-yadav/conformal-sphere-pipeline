import pytest

from sphere_mapping_pipeline.atlas import (
    GeometryOrigin,
    MapState,
    MetricState,
    NumericalQualityState,
)
from sphere_mapping_pipeline.atlas.annular_pipeline import (
    AnnularMappingError,
    build_annular_spherical_atlas,
)


def test_current_annular_route_returns_a_certified_native_record(
    current_annular_result,
    current_annulus_case,
):
    result = current_annular_result
    assert (
        result.native_record.native_vertices.shape
        == current_annulus_case["vertices"].shape
    )
    assert result.certificate.map_state is MapState.CERTIFIED
    assert result.certificate.numerical_quality_state is NumericalQualityState.PASS
    assert result.certificate.metric_state is MetricState.PASS


def test_current_annular_route_refuses_missing_cut_metadata(current_annulus_case):
    case = current_annulus_case
    with pytest.raises(AnnularMappingError) as failure:
        build_annular_spherical_atlas(
            case["vertices"],
            case["faces"],
            start_boundary=case["start_boundary"],
            end_boundary=case["end_boundary"],
            start_cut_metadata=None,
            end_cut_metadata=case["end_cut"],
            annular_wall_geometry_origin=GeometryOrigin.NATIVE_INPUT,
            reference_choice=case["reference_choice"],
        )
    assert failure.value.stage == "topology"


def test_packaged_annulus_settings_match_the_solver_defaults():
    from dataclasses import asdict
    from importlib.resources import files

    import yaml

    from sphere_mapping_pipeline.atlas import AnnularAtlasConfig

    path = files("sphere_mapping_pipeline").joinpath("configs", "annular_atlas.yaml")
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert settings["schema_version"] == "annular-atlas-config-v1"
    assert set(settings) == {"schema_version", "map", "geometry", "thresholds"}
    assert settings["map"].keys().isdisjoint(settings["geometry"])
    assert asdict(AnnularAtlasConfig()) == {
        **settings["map"],
        **settings["geometry"],
        "thresholds": settings["thresholds"],
    }
