"""Simulate generated traffic with every kind of controller in SUMO, and replay it.

Every output goes to ``tmp_path``: the generated traffic, the tuned programs and the agents
are made by the tests. Agents are trained for a few decisions only, enough to save, load
and run them.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from signalcontrol.rl import EnvSettings, make_env
from signalcontrol.rl.training import train_agent
from signalcontrol.simulation import replay, simulate
from signalcontrol.sumo import read_simulation_config

REPO_ROOT = Path(__file__).parents[2]
SINGLE = (
    REPO_ROOT / "examples" / "simulation_configs" / "single-intersection-manual"
    / "simulation.sumocfg"
)  # fmt: skip
NO_LIGHTS = REPO_ROOT / "tests" / "data" / "no-lights" / "simulation.sumocfg"


def run_script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run a script of the repository."""
    command = [sys.executable, str(REPO_ROOT / "scripts" / f"{name}.py"), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def tune(config: Path, output: Path, *options: str) -> Path:
    """Tune fixed-time programs and return their controller.json."""
    result = run_script("tune_fixed_time", str(config), "--output-dir", str(output), *options)
    assert result.returncode == 0, result.stderr
    return output / "controller.json"


def train_short_agent(config: Path, output: Path, delta_time: int = 5) -> Path:
    """Train a DQN agent on the traffic of a config for a few decisions."""
    files = read_simulation_config(config)
    env = make_env(files, EnvSettings(num_seconds=120, delta_time=delta_time))
    train_agent("dqn", env, 48, output, 0, {}, simulation_configs=[files.config_file])
    return output / "controller.json"


@pytest.mark.parametrize("controller", ["network", "random", "tuned"])
def test_simulation_is_stored_and_replays_the_same(tmp_path, grid_simulation, controller):
    spec = tune(grid_simulation, tmp_path / "tuned") if controller == "tuned" else controller
    output = tmp_path / "sim"

    simulation = simulate(grid_simulation, spec, seed=3, output_dir=output)

    assert simulation.output_dir == output.resolve()
    assert sorted(path.name for path in output.iterdir()) == ["simulation.json", "tripinfo.xml"]
    record = json.loads((output / "simulation.json").read_text())
    assert record == simulation.record
    assert record["simulation_config"] == grid_simulation.resolve().as_posix()
    assert record["controller"]["name"] == controller
    assert record["seed"] == 3
    assert record["measures"]["vehicles"] > 0

    stored = sorted((path.name, path.stat().st_mtime_ns) for path in output.iterdir())
    again = replay(output)
    assert again.same and again.changed == []
    assert again.record["measures"] == record["measures"]
    # A replay writes nothing.
    assert sorted((path.name, path.stat().st_mtime_ns) for path in output.iterdir()) == stored

    # The same inputs again replace the stored simulation.
    assert simulate(grid_simulation, spec, seed=3, output_dir=output).record == record


def test_replay_names_the_inputs_that_changed(tmp_path, grid_simulation):
    controller = tune(grid_simulation, tmp_path / "tuned")
    simulate(grid_simulation, controller, output_dir=tmp_path / "sim")
    tune(grid_simulation, tmp_path / "tuned", "--min-green", "20")
    routes = grid_simulation.parent / "routes.rou.xml"
    routes.write_text(routes.read_text().replace("</routes>", "<!-- edited --></routes>"))

    again = replay(tmp_path / "sim")

    assert again.changed == ["routes", "controller"]
    assert not again.same


def test_replay_needs_a_stored_simulation(tmp_path):
    with pytest.raises(ValueError, match="simulation.json is missing"):
        replay(tmp_path)


def test_agent_runs_with_the_settings_it_was_trained_with(tmp_path, grid_simulation):
    controller = train_short_agent(grid_simulation, tmp_path / "dqn-test", delta_time=10)
    record = json.loads(controller.read_text())
    assert record["kind"] == "agent"
    assert record["agent"]["algorithm"] == "dqn"
    assert record["traffic_lights"] == ["A0", "A1", "B0", "B1"]
    assert record["made_by"]["simulation_configs"] == [grid_simulation.resolve().as_posix()]

    simulation = simulate(grid_simulation, controller)

    assert simulation.output_dir is None
    record = simulation.record
    assert record["controller"]["kind"] == "agent"
    assert record["settings"]["delta_time"] == 10
    assert record["measures"]["decisions"] == pytest.approx(record["seconds"] / 10, abs=1)


def test_agent_of_another_network_is_rejected(tmp_path, grid_simulation):
    controller = train_short_agent(SINGLE, tmp_path / "single")
    with pytest.raises(ValueError, match="made for the network"):
        simulate(grid_simulation, controller, output_dir=tmp_path / "sim")
    assert not (tmp_path / "sim").exists()


def test_hand_written_example_is_simulated_but_not_stored():
    simulation = simulate(SINGLE, "random")
    assert simulation.output_dir is None
    assert simulation.record["measures"]["vehicles"] > 0


def test_network_without_traffic_lights_runs_only_as_it_is():
    simulation = simulate(NO_LIGHTS)
    assert simulation.record["settings"] is None
    assert simulation.record["measures"]["vehicles"] > 0
    with pytest.raises(ValueError, match="no traffic lights"):
        simulate(NO_LIGHTS, "random")


def test_scripts_simulate_and_replay(tmp_path, grid_simulation):
    output = tmp_path / "sim"
    arguments = [str(grid_simulation), "--controller", "random", "--output-dir", str(output)]
    result = run_script("simulate", *arguments)
    assert result.returncode == 0, result.stderr
    assert "waiting time per vehicle" in result.stdout

    assert "scripts/replay.py" in result.stdout

    again = run_script("replay", str(output))
    assert again.returncode == 0, again.stderr
    assert "same as the stored simulation" in again.stdout

    record = output / "simulation.json"
    changed = json.loads(record.read_text())
    changed["measures"]["waiting_time_s"] += 1
    record.write_text(json.dumps(changed))
    differs = run_script("replay", str(output))
    assert differs.returncode != 0
    assert "differs: waiting_time_s" in differs.stdout
    assert "different measures" in differs.stderr

    other = run_script("simulate", *arguments, "--seed", "7")
    assert other.returncode != 0
    assert "other inputs (seed)" in other.stderr

    unknown = run_script("simulate", str(grid_simulation), "--controller", "nope")
    assert unknown.returncode != 0
    assert "network, random or the path of a controller.json" in unknown.stderr
