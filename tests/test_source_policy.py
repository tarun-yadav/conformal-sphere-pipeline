"""Exercise source guards against staged inputs and secrets in deleted history."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

GUARD = Path(__file__).resolve().parents[1] / "tools/check_source.py"


class SourcePolicyTest(unittest.TestCase):
    def git(self, repo, *args):
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        )

    def scan(self, repo, *args):
        return subprocess.run(
            [sys.executable, str(GUARD), *args],
            cwd=repo,
            capture_output=True,
            text=True,
        )

    def test_force_added_exports_and_ignore_rules(self):
        blocked = (
            "private/notes.md",
            "docs/results/trace.md",
            "tmp/manifest.json",
            "src/data/points.tsv",
            "scan.dicom",
            "notes.json",
            "report.xlsx",
            "fields.csv",
            "image.nrrd",
            "backup.zip",
            "tests/data/extra.py",
            "research/analysis.py",
            "sphere_mapping_pipeline/workflows/rebuild.py",
            "tests/data/measurements.csv",
        )
        allowed = ("README.md",)
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            self.git(repo, "init", "-q")
            (repo / ".gitignore").write_bytes(
                (GUARD.parents[1] / ".gitignore").read_bytes()
            )
            ignored = self.git(
                repo,
                "-c",
                "core.excludesFile=/dev/null",
                "check-ignore",
                "--no-index",
                "--",
                *blocked,
                *allowed,
            )
            self.assertEqual(set(ignored.stdout.splitlines()), set(blocked))
            for name in blocked:
                path = repo / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("example")
            self.git(repo, "add", "-f", "--", *blocked)
            result = self.scan(repo)
            self.assertEqual(result.returncode, 1)
            for name in blocked:
                self.assertIn(name + ":", result.stdout)

    def test_identifier_in_path_or_text_is_rejected_without_echoing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            self.git(repo, "init", "-q")
            token = "JK" + "0" * 12
            (repo / "docs").mkdir()
            (repo / "docs" / f"notes_{token}_review.md").write_text("example")
            secret = "ghp_" + "a" * 36
            (repo / "docs" / f"{secret}.md").write_text("example")
            (repo / "README.md").write_text("sample_" + token.lower())
            self.git(repo, "add", ".")
            result = self.scan(repo)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout.count("private identifier"), 2)
            self.assertNotIn(token.lower(), result.stdout.lower())
            self.assertIn("credential signature", result.stdout)
            self.assertNotIn(secret, result.stdout + result.stderr)

    def test_history_checks_each_path_of_a_reused_blob(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            self.git(repo, "init", "-q")
            commit = [
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
            ]
            (repo / "README.md").write_text("identical")
            (repo / "results").mkdir()
            (repo / "results/example.md").write_text("identical")
            self.git(repo, "add", "-f", ".")
            self.git(repo, *commit, "both names")
            self.git(repo, "rm", "-q", "results/example.md")
            self.git(repo, *commit, "source only")
            self.assertEqual(self.scan(repo).returncode, 0)
            result = self.scan(repo, "--history")
            self.assertEqual(result.returncode, 1)
            self.assertIn("results/example.md", result.stdout)

    def test_historical_config_path_does_not_authorize_new_content(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            self.git(repo, "init", "-q")
            name = "configs/canonical_sphere.yaml"
            (repo / "configs").mkdir()
            (repo / name).write_text("unreviewed: true")
            self.git(repo, "add", name)
            self.assertIn(name, self.scan(repo).stdout)
            self.git(
                repo,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
                "changed configuration",
            )
            self.assertIn(name, self.scan(repo, "--history").stdout)

    def test_push_checks_an_unreferenced_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            self.git(repo, "init", "-q", "-b", "main")
            commit = [
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
            ]
            (repo / "README.md").write_text("source")
            self.git(repo, "add", ".")
            self.git(repo, *commit, "source only")
            self.git(repo, "checkout", "--detach")
            (repo / "results").mkdir()
            (repo / "results/example.md").write_text("export")
            self.git(repo, "add", "-f", "results/example.md")
            self.git(repo, *commit, "detached")
            detached = self.git(repo, "rev-parse", "HEAD").stdout.strip()
            self.git(repo, "checkout", "main")
            self.assertEqual(self.scan(repo, "--history").returncode, 0)
            result = self.scan(repo, "--history", detached)
            self.assertIn("results/example.md", result.stdout)

    def test_staged_private_mesh_and_binary_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            self.git(repo, "init", "-q")
            (repo / "private.stl").write_text("private input")
            (repo / "payload.bin").write_bytes(b"binary\0payload")
            self.git(repo, "add", ".")
            result = self.scan(repo)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("private.stl", result.stdout)
            self.assertIn("binary source", result.stdout)
            self.assertNotIn("private input", result.stdout)

    def test_deleted_secret_is_still_rejected_in_history(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            self.git(repo, "init", "-q")
            secret = "ghp_" + "z" * 36
            (repo / "example.txt").write_text(secret)
            self.git(repo, "add", ".")
            commit = [
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
            ]
            self.git(repo, *commit, "first")
            (repo / "example.txt").unlink()
            (repo / "README.md").write_text("source")
            self.git(repo, "add", "-A")
            self.git(repo, *commit, "second")
            self.assertEqual(self.scan(repo).returncode, 0)
            result = self.scan(repo, "--history")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("credential signature", result.stdout)
            self.assertNotIn(secret, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
