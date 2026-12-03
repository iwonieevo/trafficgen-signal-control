"""Run the signal control environment, the baselines and short training in SUMO."""

import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from trafficgen.rl import (
    EnvSettings,
    SignalControlEnv,
    evaluate,
    make_env,
    run_episode,
    scenario_files,
    summarize,
)
from trafficgen.rl.training import load_agent, train_agent

REPO_ROOT = Path(__file__).parents[2]
SCENARIOS_DIR = REPO_ROOT / "scenarios"
INTERSECTION = scenario_files(SCENARIOS_DIR / "single-intersection" / "intersection.sumocfg")
SHORT = EnvSettings(num_seconds=120)


@pytest.fixture
def env():
    """A short episode of the single intersection: 120 s, so 24 decisions."""
    environment = make_env(INTERSECTION, SHORT)
    yield environment
    environment.close()


def rollout(env, seed: int) -> tuple[list[np.ndarray], list[float]]:
    """Run one episode with seeded random actions."""
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    observations, rewards, truncated = [observation], [], False
    while not truncated:
        observation, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert not terminated
        observations.append(observation)
        rewards.append(reward)
    return observations, rewards


def write_routes(path: Path, vehicles_per_hour: int) -> Path:
    """Straight-through routes of the single intersection with a given volume."""
    flows = "".join(
        f'<flow id="{name}" route="{name}" begin="0" end="120" vehsPerHour="{vehicles_per_hour}"/>'
        for name in ("north_south", "east_west")
    )
    path.write_text(
        '<routes><route id="north_south" edges="-E0 E3"/><route id="east_west" edges="-E1 E2"/>'
        f"{flows}</routes>",
        encoding="utf-8",
    )
    return path


# The checker warns about any wrapper; this one only chooses the route file per episode.
@pytest.mark.filterwarnings("ignore:.*different from the unwrapped version")
def test_env_follows_the_gymnasium_api(env):
    check_env(env, skip_render_check=True)


def test_env_has_one_action_per_green_phase(env):
    # The network has two green phases: north-south and east-west.
    assert env.action_space.n == 2
    observation, _ = env.reset(seed=0)
    assert env.observation_space.contains(observation)


def test_episode_ends_after_num_seconds(env):
    _, rewards = rollout(env, seed=0)
    assert len(rewards) == 120 // SHORT.delta_time


def test_same_seed_gives_the_same_episode(env):
    first_observations, first_rewards = rollout(env, seed=3)
    second_observations, second_rewards = rollout(env, seed=3)
    np.testing.assert_array_equal(first_observations, second_observations)
    assert first_rewards == second_rewards


def test_default_episode_lasts_until_the_last_departure():
    environment = make_env(INTERSECTION)
    try:
        environment.reset(seed=0)
        assert environment.unwrapped.sim_max_time == 600  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        environment.close()


def test_episodes_draw_from_several_route_files(tmp_path):
    light = write_routes(tmp_path / "light.rou.xml", 60)
    heavy = write_routes(tmp_path / "heavy.rou.xml", 600)
    runs = [INTERSECTION.__class__(INTERSECTION.net_file, path) for path in (light, heavy)]
    environment = make_env(runs, SHORT)
    try:
        drawn = set()
        for seed in range(8):
            environment.reset(seed=seed)
            drawn.add(environment.route_file)
        assert drawn == {light, heavy}
        result = run_episode(environment, None, seed=0, route_file=heavy)
        assert environment.route_file == heavy
        assert result["vehicles"] == 40
    finally:
        environment.close()


def test_network_without_traffic_light_is_rejected():
    hello = scenario_files(SCENARIOS_DIR / "hello-world" / "hello.sumocfg")
    with pytest.raises(ValueError, match="expected at least one traffic light, found 0"):
        make_env(hello)


def test_fixed_time_follows_the_program_of_the_network():
    environment = make_env(INTERSECTION, EnvSettings(num_seconds=120, fixed_time=True))
    assert isinstance(environment, SignalControlEnv)
    try:
        environment.reset(seed=0)
        states = []
        for _ in range(12):  # 60 s: the first green phase of the network lasts 42 s.
            environment.step(1)
            sumo = environment.unwrapped.sumo  # pyright: ignore[reportAttributeAccessIssue]
            states.append(sumo.trafficlight.getRedYellowGreenState("J0"))
        assert states[0] == "GGgrrrGGgrrr"
        assert "yyyrrryyyrrr" in states
    finally:
        environment.close()


def test_evaluate_runs_every_controller_on_the_same_episodes():
    fixed = make_env(INTERSECTION, EnvSettings(num_seconds=120, fixed_time=True))
    random = make_env(INTERSECTION, SHORT)
    try:
        results = evaluate({"fixed": (fixed, None), "random": (random, None)}, seeds=[0, 1])
    finally:
        fixed.close()
        random.close()
    assert list(results["controller"]) == ["fixed", "fixed", "random", "random"]
    assert (results["decisions"] == 24).all()
    # All vehicles that departed are counted, including those still on the way.
    assert (results["vehicles"] >= 30).all()
    assert summarize(results)["episodes"].tolist() == [2, 2]


@pytest.mark.parametrize(
    ("algorithm", "hyperparameters"),
    [("dqn", {}), ("ppo", {"n_steps": 24, "batch_size": 24})],
)
def test_trained_agent_is_saved_and_loaded(
    tmp_path, algorithm, hyperparameters, caplog, capfd
):
    caplog.set_level(logging.INFO, logger="trafficgen")
    environment = make_env(INTERSECTION, SHORT)
    model_file = train_agent(algorithm, environment, 48, tmp_path, 0, hyperparameters)

    # One line per episode of 24 decisions, and nothing from SUMO or TraCI.
    messages = caplog.messages
    assert messages[0].startswith(f"training {algorithm} agent")
    assert sum(message.lstrip().startswith(("1 ", "2 ")) for message in messages) == 2
    assert messages[-1].startswith("trained in")
    printed = capfd.readouterr().out
    assert "Step #" not in printed
    assert "Retrying" not in printed

    info = json.loads((tmp_path / "training.json").read_text())
    assert info["algorithm"] == algorithm
    assert (tmp_path / "monitor.csv").is_file()

    _, policy = load_agent(model_file)
    environment = make_env(INTERSECTION, SHORT)
    try:
        result = run_episode(environment, policy, seed=0)
        again = run_episode(environment, policy, seed=0)
    finally:
        environment.close()
    assert result["decisions"] == 24
    assert result == again


def test_scripts_train_and_evaluate(tmp_path, scenario_copy):
    # A copy of the scenario, so the agent is saved to its controllers and not the repository.
    config = str(scenario_copy("single-intersection") / "intersection.sumocfg")
    scripts = REPO_ROOT / "scripts"
    train = subprocess.run(
        [
            sys.executable,
            str(scripts / "train_agent.py"),
            config,
            "--algorithm=ppo",
            "--timesteps=24",
            "--seconds=120",
            '--hyperparameters={"n_steps": 24, "batch_size": 24}',
            "--name=ppo-test",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert train.returncode == 0, train.stderr
    assert (Path(config).parent / "controllers" / "ppo-test" / "model.zip").is_file()

    output = tmp_path / "results.csv"
    evaluation = subprocess.run(
        [
            sys.executable,
            str(scripts / "evaluate_agents.py"),
            config,
            "--controllers",
            "network",
            "random",
            "ppo-test",
            "--seeds",
            "0",
            "--seconds=120",
            f"--output={output}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert evaluation.returncode == 0, evaluation.stderr
    assert "ppo-test" in evaluation.stdout
    assert output.read_text().count("\n") == 4


def test_fixed_time_runs_the_program_of_an_additional_file(tmp_path):
    program = tmp_path / "tls.short.add.xml"
    program.write_text(
        '<additional><tlLogic id="J0" type="static" programID="short" offset="0">'
        '<phase duration="10" state="GGgrrrGGgrrr"/><phase duration="3" state="yyyrrryyyrrr"/>'
        '<phase duration="10" state="rrrGGgrrrGGg"/><phase duration="3" state="rrryyyrrryyy"/>'
        "</tlLogic></additional>",
        encoding="utf-8",
    )
    settings = EnvSettings(num_seconds=120, fixed_time=True, additional_files=(program,))
    environment = make_env(INTERSECTION, settings)
    try:
        environment.reset(seed=0)
        for _ in range(3):  # 15 s: past the 10 s green of the file, within the 42 s of the network.
            environment.step(None)
        sumo = environment.unwrapped.sumo  # pyright: ignore[reportAttributeAccessIssue]
        assert sumo.trafficlight.getProgram("J0") == "short"
        assert sumo.trafficlight.getRedYellowGreenState("J0") == "rrrGGgrrrGGg"
    finally:
        environment.close()
