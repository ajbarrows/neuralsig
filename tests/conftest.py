"""Shared fixtures. Tests use synthetic data only — never files under data/ or models/."""

from pathlib import Path

from abcd_tools.utils.config_loader import load_yaml
import matplotlib
import pytest

matplotlib.use("Agg")

PROJ_ROOT = Path(__file__).resolve().parent.parent
CONF = PROJ_ROOT / "conf"


@pytest.fixture(scope="session")
def filepaths():
    return load_yaml(str(CONF / "filepaths.yaml"))


@pytest.fixture(scope="session")
def parameters():
    return load_yaml(str(CONF / "parameters.yaml"))


@pytest.fixture(scope="session")
def mappings():
    return load_yaml(str(CONF / "mappings.yaml"))
