"""Run every example simulation config in the real SUMO simulator. Needs SUMO installed."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[2]
SIMULATION_CONFIGS = sorted(
    (REPO_ROOT / "examples" / "simulation_configs").glob("*/simulation.sumocfg")
)


def test_examples_exist():
    assert len(SIMULATION_CONFIGS) >= 4


@pytest.mark.parametrize("config", SIMULATION_CONFIGS, ids=lambda path: path.parent.name)
def test_example_runs_in_sumo(config):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "simulate.py"), str(config)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "not saved" in result.stdout
