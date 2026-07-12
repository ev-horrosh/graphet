"""Packaging checks — do not depend on examples/."""

import subprocess
import tarfile
from pathlib import Path


def test_sdist_includes_library_package():
    repo_root = Path(__file__).resolve().parents[1]
    dist_dir = repo_root / "dist"
    if dist_dir.exists():
        for path in dist_dir.iterdir():
            if path.is_file():
                path.unlink()

    subprocess.run(["uv", "build", "--sdist"], cwd=repo_root, check=True)

    sdist_path = next(dist_dir.glob("*.tar.gz"))
    with tarfile.open(sdist_path, "r:gz") as archive:
        names = set(archive.getnames())

    has_package = any("graphet/__init__.py" in name for name in names)
    has_readme = any(name.endswith("README.md") for name in names)
    assert has_package, f"sdist should include graphet package; sample names: {sorted(names)[:20]}"
    assert has_readme, "sdist should include README.md"
