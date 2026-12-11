import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize("profile", ["doc", "examples"])
@pytest.mark.parametrize("python_version", ["3.11", "3.12", "3.13"])
def test_notebook_environment(tmp_path, profile, python_version):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "environment.yml"
    subprocess.run(
        [
            sys.executable,
            str(root / "make_env.py"),
            profile,
            "-p",
            python_version,
            "-o",
            str(output),
        ],
        cwd=root,
        check=True,
    )
    dependencies = yaml.safe_load(output.read_text())["dependencies"]
    conda_dependencies = [dep for dep in dependencies if isinstance(dep, str)]
    assert f"python={python_version}" in conda_dependencies
    assert not any(dep.startswith("python~=") for dep in conda_dependencies)
    assert "matplotlib-base" in conda_dependencies
    assert "matplotlib" not in conda_dependencies
    assert "ffmpeg" in conda_dependencies
    assert "jupyterlab" in conda_dependencies
    assert ("nbsphinx" in conda_dependencies) == (profile == "doc")
