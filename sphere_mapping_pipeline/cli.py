"""Map a triangle mesh to the sphere from the command line."""

from __future__ import annotations

import argparse
from pathlib import Path


from ._mapping_metadata import _mapping_inputs, _read_manifest
from ._mapping_output import _write_mapping_result
from .atlas.balanced_circle import BALANCED_CIRCLE_VERSION, BalancedCircle
from .atlas.disk_pipeline import CertifiedDiskSphereAtlas
from .io import load_triangle_mesh
from .mapping import DEFAULT_DISK_CHART, DISK_CHARTS, SurfaceKind, _Surface


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sphere-map")
    commands = parser.add_subparsers(dest="command", required=True)

    _add_map_command(commands)
    return parser


def _add_map_command(commands) -> None:
    mapping = commands.add_parser("map", help="map one supported triangle surface")
    mapping.add_argument("input", type=Path)
    mapping.add_argument(
        "--out",
        required=True,
        type=Path,
        metavar="FILE.npz",
        help="write the mapping here and metadata to FILE.json",
    )
    mapping.add_argument(
        "--topology",
        choices=("auto", "closed", "disk", "annulus"),
        default="auto",
    )
    mapping.add_argument("--metadata", type=Path)
    mapping.add_argument(
        "--disk-chart",
        choices=DISK_CHARTS,
        help=(
            "one-rim construction. The balanced circle fits the input triangles "
            f"({BALANCED_CIRCLE_VERSION}). Default: {DEFAULT_DISK_CHART}."
        ),
    )
    mapping.add_argument(
        "--orientation",
        choices=("curvature-meridian",),
        help="choose the frame only. The balanced circle already uses this orientation",
    )


def _protect_inputs(output: Path, *sources: Path | None) -> None:
    output = output.expanduser()
    for target in (output, output.with_suffix(".json")):
        for source in sources:
            if source is None:
                continue
            if target.resolve() == source.resolve() or (
                target.exists() and source.exists() and target.samefile(source)
            ):
                raise ValueError("mapping output would overwrite an input file")


def _run_map(arguments: argparse.Namespace) -> int:
    _protect_inputs(arguments.out, arguments.input, arguments.metadata)
    vertices, faces = load_triangle_mesh(arguments.input)
    metadata = _read_manifest(arguments.metadata) if arguments.metadata else {}
    mesh = _Surface(vertices, faces)
    route = arguments.topology
    if route == "auto" and not any(
        (arguments.metadata, arguments.disk_chart, arguments.orientation)
    ):
        disk = annulus = None
    else:
        kind = mesh.topology.kind if route == "auto" else SurfaceKind(route)
        disk, annulus = _mapping_inputs(
            kind,
            metadata,
            chart=arguments.disk_chart,
            orientation=arguments.orientation,
        )
    result = mesh.map(route, disk, annulus)
    manifest = _write_mapping_result(arguments.out, result)
    print(f"mapped {result.topology.kind.value} surface to {arguments.out}")
    if isinstance(result.payload, BalancedCircle):
        print(f"{BALANCED_CIRCLE_VERSION}, fixed BFF boundary and curvature meridian")
    elif isinstance(result.payload, CertifiedDiskSphereAtlas):
        print(f"selected-fan-v1, backend {result.payload.selection.selected_backend}")
    print(f"wrote {manifest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch command-line arguments and return the subcommand exit status.

    Pass an argv list without the executable name, or None to read sys.argv.
    Argument errors exit with status 2; handled computation and I/O failures
    exit with status 1 after printing their cause. Outputs follow the selected
    subcommand contract.
    """
    parser = _build_parser()
    arguments = parser.parse_args(argv)
    if arguments.out.suffix != ".npz":
        parser.error("map --out requires a path ending in .npz")
    try:
        return _run_map(arguments)
    except (
        ArithmeticError,
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
