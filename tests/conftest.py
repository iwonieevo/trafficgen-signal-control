"""Shared test data: synthetic counts, so tests run without downloading the dataset."""

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
SCENARIOS_DIR = Path(__file__).parent.parent / "scenarios"


@pytest.fixture
def hourly_counts() -> pd.Series:
    """Eight weeks of Poisson counts that are busier in the afternoon and on weekdays."""
    index = pd.date_range("2024-01-01", periods=8 * 168, freq="h", name="datetime")
    daily = 30 + 20 * np.sin((index.hour.to_numpy() - 8) / 24 * 2 * np.pi)
    weekly = np.where(index.day_of_week < 5, 1.0, 0.5)
    values = np.random.default_rng(0).poisson(daily * weekly)
    return pd.Series(values, index=index, name="vehicles")


@pytest.fixture
def load_script():
    """Return a function that imports a module from the scripts directory."""

    def load(name: str) -> ModuleType:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture
def scenario_config(tmp_path, hourly_counts):
    """Return a function that copies the config of a scenario, with synthetic data.

    Every junction of the copy uses the same synthetic counts. The copy lives in
    ``tmp_path`` and points at a copy of the network file in ``tmp_path/<name>/``, so the
    controllers that tests make for generated runs go to ``tmp_path/<name>/controllers/``
    and not into the repository.
    """
    hourly_counts.to_csv(tmp_path / "data.csv")

    def copy(name: str) -> Path:
        scenario_dir = SCENARIOS_DIR / name
        lines = []
        for line in (scenario_dir / "scenario.toml").read_text().splitlines():
            if line.startswith("data = "):
                line = 'data = "data.csv"'
            elif line.startswith("file = "):
                net_name = line.split('"')[1]
                net_file = tmp_path / name / net_name
                net_file.parent.mkdir(exist_ok=True)
                shutil.copy(scenario_dir / net_name, net_file)
                line = f'file = "{net_file.as_posix()}"'
            lines.append(line)
        path = tmp_path / f"{name}.toml"
        path.write_text("\n".join(lines) + "\n")
        return path

    return copy


@pytest.fixture
def grid_config_path(scenario_config) -> Path:
    """The config of the grid-2x2 scenario, with synthetic data for every junction."""
    return scenario_config("grid-2x2")


@pytest.fixture
def scenario_copy(tmp_path):
    """Return a function that copies the committed files of a scenario into ``tmp_path``.

    Controllers that tests make for the copy go to its own ``controllers/`` directory, so
    nothing is written into the repository.
    """

    def copy(name: str) -> Path:
        target = tmp_path / "scenarios" / name
        ignore = shutil.ignore_patterns("runs", "controllers")
        shutil.copytree(SCENARIOS_DIR / name, target, ignore=ignore)
        return target

    return copy
