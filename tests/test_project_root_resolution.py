"""
Project-root resolution for notebooks (``init()``) and ``setup_environment()``.

A generated client project has no ``pyproject.toml``. When its notebook ran on a kernel
that loads the package from a source checkout, the resolver walked up from the package
to the checkout's ``pyproject.toml`` and ``init()`` chdir'd into it: the run then read
and wrote the checkout's ``inputs/`` and ``results/``, with no error. The root found from
the package is now kept only when the working directory is inside it.
"""

import os
import sys
from pathlib import Path

import pytest

from earthdaily.agriculture.core import functions_enhanced as fe
from earthdaily.agriculture.notebook_setup import find_project_root, init

pytestmark = pytest.mark.public


@pytest.fixture
def checkout(tmp_path):
    """A source checkout: pyproject.toml at the root, the package under src/."""
    root = tmp_path / "checkout"
    package = root / "src" / "earthdaily" / "agriculture"
    package.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (root / "notebooks").mkdir()
    return root, package


@pytest.fixture
def client_project(tmp_path):
    """A generated client project: no pyproject.toml anywhere above it."""
    project = tmp_path / "client" / "Corteva-weather"
    (project / "inputs").mkdir(parents=True)
    return project


class TestFindProjectRoot:
    def test_notebook_inside_the_checkout_resolves_to_the_checkout(self, checkout):
        root, package = checkout
        assert find_project_root(package_dir=package, cwd=root / "notebooks") == root

    def test_working_directory_at_the_checkout_root(self, checkout):
        root, package = checkout
        assert find_project_root(package_dir=package, cwd=root) == root

    def test_client_project_on_a_checkout_kernel_stays_in_the_project(self, checkout, client_project):
        # The bug: this returned the checkout, and init() moved the run into it.
        _, package = checkout
        assert find_project_root(package_dir=package, cwd=client_project) == client_project

    def test_installed_package_falls_back_to_the_working_directory(self, tmp_path, client_project):
        site_packages = tmp_path / "venv" / "Lib" / "site-packages" / "earthdaily" / "agriculture"
        site_packages.mkdir(parents=True)
        assert find_project_root(package_dir=site_packages, cwd=client_project) == client_project

    def test_project_with_its_own_pyproject_resolves_to_it(self, checkout, tmp_path):
        _, package = checkout
        other = tmp_path / "other_repo"
        (other / "notebooks").mkdir(parents=True)
        (other / "pyproject.toml").write_text("")
        assert find_project_root(package_dir=package, cwd=other / "notebooks") == other

    def test_real_package_location_with_an_outside_working_directory(self, client_project):
        # No injection: wherever this test suite's package lives (source checkout or
        # site-packages), a working directory outside it must win.
        assert find_project_root(cwd=client_project) == client_project


class TestInit:
    @pytest.fixture(autouse=True)
    def _isolate(self, monkeypatch):
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.delenv("EDAGRO_TEST_ROOT_MARKER", raising=False)
        cwd = os.getcwd()
        yield
        os.chdir(cwd)

    def test_explicit_project_root_wins_and_loads_its_env(self, checkout, client_project):
        pytest.importorskip("dotenv")
        (client_project / ".env").write_text("EDAGRO_TEST_ROOT_MARKER=project\n")
        os.chdir(checkout[0] / "notebooks")
        init(project_root=str(client_project))
        assert Path.cwd() == client_project.resolve()
        assert os.environ["EDAGRO_TEST_ROOT_MARKER"] == "project"

    def test_no_src_dir_is_not_added_to_sys_path(self, client_project):
        init(project_root=str(client_project))
        assert str(client_project / "src") not in sys.path

    def test_root_env_comes_before_src_env(self, client_project):
        pytest.importorskip("dotenv")
        (client_project / "src").mkdir()
        (client_project / "src" / ".env").write_text("EDAGRO_TEST_ROOT_MARKER=src\n")
        (client_project / ".env").write_text("EDAGRO_TEST_ROOT_MARKER=root\n")
        init(project_root=str(client_project))
        assert os.environ["EDAGRO_TEST_ROOT_MARKER"] == "root"

    def test_without_argument_a_client_project_stays_put(self, client_project):
        os.chdir(client_project)
        init()
        assert Path.cwd() == client_project.resolve()


def test_setup_environment_resolver_uses_the_same_rule(client_project, monkeypatch):
    monkeypatch.chdir(client_project)
    assert Path(fe._resolve_project_root()) == client_project.resolve()
