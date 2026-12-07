"""Shared test data: synthetic counts, so tests run without downloading the dataset.

Tests read the committed examples and never write into them: every output goes to
``tmp_path``.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

REPO_DIR = Path(__file__).parent.parent
SCRIPTS_DIR = REPO_DIR / "scripts"
EXAMPLES_DIR = REPO_DIR / "examples"
NETS_DIR = EXAMPLES_DIR / "nets"
FLOWS_CONFIGS_DIR = EXAMPLES_DIR / "traffic_generator_configs" / "flows"
SIMULATION_CONFIGS_DIR = EXAMPLES_DIR / "simulation_configs"
GRID_FLOWS_CONFIG = FLOWS_CONFIGS_DIR / "grid-2x2.toml"
SINGLE_FLOWS_CONFIG = FLOWS_CONFIGS_DIR / "single-intersection.toml"
GRID_SIMULATION = SIMULATION_CONFIGS_DIR / "grid-2x2-x12" / "simulation.sumocfg"
SINGLE_SIMULATION = SIMULATION_CONFIGS_DIR / "single-intersection-manual" / "simulation.sumocfg"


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
def counts_config(tmp_path, hourly_counts) -> Path:
    """A counts config of the junctions J1 to J4, all with the same synthetic data."""
    hourly_counts.to_csv(tmp_path / "data.csv")
    path = tmp_path / "counts.toml"
    path.write_text(
        "".join(f'[[junctions]]\nid = "J{n}"\ndata = "data.csv"\n\n' for n in range(1, 5))
    )
    return path


@pytest.fixture
def grid_simulation(tmp_path, counts_config) -> Path:
    """Two hours of generated traffic on the grid at eight times the synthetic counts.

    Returns:
        Its simulation config. Needs SUMO for jtrrouter.
    """
    from trafficgen import generate_counts, generate_flows

    counts = generate_counts(
        counts_config, "2024-03-04T06:00", "2024-03-04T08:00", seed=3, scale=8.0
    ).counts
    run = generate_flows(GRID_FLOWS_CONFIG, counts, seed=3, output_dir=tmp_path / "grid-run")
    assert run.config_file is not None
    return run.config_file


@pytest.fixture
def day_counts(tmp_path) -> Path:
    """A CSV file with a day of counts for the junctions J1 to J4."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2024-03-04", periods=24, freq="h", name="datetime")
    counts = pd.DataFrame(
        rng.integers(0, 100, size=(24, 4)), index=index, columns=["J1", "J2", "J3", "J4"]
    )
    path = tmp_path / "day_counts.csv"
    counts.to_csv(path)
    return path
