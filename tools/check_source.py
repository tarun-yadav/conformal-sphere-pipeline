#!/usr/bin/env python3
"""Reject private inputs, generated artifacts and common credential signatures.

Run before committing; --history also scans all reachable Git objects. Dedicated
secret scanning and human review remain required before publication.
"""

import argparse
import re
import subprocess
from pathlib import Path

SECRET = re.compile(
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{60,}|AKIA[0-9A-Z]{16}|(?:sk-proj-|sk-ant-api)[A-Za-z0-9_-]{20,}"
)
PRIVATE = re.compile(
    rb"/(?:Users|Volumes|home)/[A-Za-z0-9_. -]+/|(?<![A-Za-z0-9])(?:EU|JK|JX)[0-9]{2,}(?![A-Za-z0-9])",
    re.IGNORECASE,
)
EXCLUDED = {
    "local",
    "private",
    "data",
    "datasets",
    "scans",
    "artifacts",
    "evidence",
    "figures",
    "reports",
    "results",
    "exports",
    "output",
    "tmp",
    "node_modules",
    ".venv",
    "dist",
    "build",
    "__pycache__",
    "cache",
    "coverage",
}
SOURCE_FILES = {
    ".gitignore",
    ".githooks/pre-commit",
    ".githooks/pre-push",
    ".github/workflows/ci.yml",
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "MANIFEST.in",
    "sphere_mapping_pipeline/configs/annular_atlas.yaml",
}
SOURCE_DIRS = {
    "sphere_mapping_pipeline": {".py"},
    "sphere_mapping_pipeline/atlas": {".py"},
    "sphere_mapping_pipeline/backends": {".py"},
    "sphere_mapping_pipeline/geometry": {".py"},
    "sphere_mapping_pipeline/spherical": {".py"},
    "tests": {".py"},
    "tools": {".py"},
}


def _allowed(name):
    if name in SOURCE_FILES:
        return True
    path = Path(name)
    if len(path.parts) < 2 or any(
        part.lower() in EXCLUDED or part.startswith(".") for part in path.parts
    ):
        return False
    return path.suffix in SOURCE_DIRS.get(path.parent.as_posix(), ())


def _entries(records):
    # Both ls-files and ls-tree use NUL-terminated, unquoted paths with -z.
    for record in records.split(b"\0"):
        if not record:
            continue
        meta, name = record.split(b"\t", 1)
        mode, second, third = meta.decode().split()
        if mode not in {"100644", "100755"} or (second != "blob" and third != "0"):
            raise ValueError("nonregular or conflicted source")
        yield third if second == "blob" else second, name.decode()


def check(history=False, outgoing=()):
    """Inspect the index or every reachable revision without printing file contents."""
    root = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    if history:
        # A single blob can have several names, even in a deleted directory.
        trees = set(git("log", "--all", "--format=%T", *outgoing).decode().splitlines())
        pairs = {
            pair for tree in trees for pair in _entries(git("ls-tree", "-rz", tree))
        }
        named = {oid for oid, _ in pairs}
        objects = (
            git("rev-list", "--objects", "--no-object-names", "--all", *outgoing)
            .decode()
            .splitlines()
        )
        pairs.update((oid, "") for oid in objects if oid not in named)
    else:
        pairs = set(_entries(git("ls-files", "--stage", "-z")))

    failures = []
    for oid, name in pairs:
        kind = git("cat-file", "-t", oid).decode().strip()
        if kind == "tree":
            continue
        label = name or f"{kind}:{oid[:12]}"
        if SECRET.search(name.encode()):
            label = f"{kind}:{oid[:12]}"
            failures.append(f"{label}: credential signature in path")
        if PRIVATE.search(name.encode()):
            label = f"{kind}:{oid[:12]}"
            failures.append(f"{label}: private identifier in path")
        if kind == "blob" and not _allowed(name):
            failures.append(f"{label}: unapproved source path")
        if int(git("cat-file", "-s", oid)) > 10 * 1024**2:
            failures.append(f"{label}: oversized source object")
            continue
        content = git("cat-file", kind, oid)
        try:
            content.decode("utf-8")
            binary = b"\0" in content
        except UnicodeError:
            binary = True
        if binary:
            failures.append(f"{label}: binary source requires explicit review")
        if SECRET.search(content):
            failures.append(f"{label}: credential signature")
        if PRIVATE.search(content):
            failures.append(f"{label}: private identifier or machine path")
    for item in sorted(set(failures)):
        print(item)
    return int(bool(failures))


def main():
    """Return a failing exit status when review candidates are present."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    parser.add_argument(
        "outgoing", nargs="*", help="additional outgoing Git object IDs"
    )
    args = parser.parse_args()
    if args.outgoing and (
        not args.history
        or not all(
            re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", oid) for oid in args.outgoing
        )
    ):
        parser.error("outgoing IDs require --history and full object IDs")
    return check(args.history, args.outgoing)


if __name__ == "__main__":
    raise SystemExit(main())
