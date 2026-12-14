"""A project directory for record conversion tests."""

import pytest


@pytest.fixture
def project_root(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return root
