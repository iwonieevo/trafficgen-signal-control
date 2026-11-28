"""Run the signal control environment in the real SUMO simulator."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from trafficgen.rl_env import EnvSettings, make_env, scenario_files

REPO_ROOT = Path(__file__).parents[2]
SCENARIOS_DIR = REPO_ROOT / "sumo" / "scenarios"
INTERSECTION = scenario_files(SCENARIOS_DIR / "single-intersection" / "intersection.sumocfg")


@pytest.fixture
def env():
    """A short episode of the single intersection: 120 s, so 24 decisions."""
    environment = make_env(INTERSECTION, EnvSettings(num_seconds=120))
    yield environment
    environment.close()


def rollout(env, seed: int) -> tuple[list[np.ndarray], list[float], int]:
    """Run one episode with seeded random actions."""
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    observations, rewards, truncated = [observation], [], False
    while not truncated:
        observation, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert not terminated
        observations.append(observation)
        rewards.append(reward)
    return observations, rewards, len(rewards)


def test_env_follows_the_gymnasium_api(env):
    check_env(env, skip_render_check=True)


def test_env_has_one_action_per_green_phase(env):
    # The network has two green phases: north-south and east-west.
    assert env.action_space.n == 2
    observation, _ = env.reset(seed=0)
    assert env.observation_space.contains(observation)


def test_episode_ends_after_num_seconds(env):
    _, _, steps = rollout(env, seed=0)
    assert steps == 120 // EnvSettings().delta_time


def test_same_seed_gives_the_same_episode(env):
    first_observations, first_rewards, _ = rollout(env, seed=3)
    second_observations, second_rewards, _ = rollout(env, seed=3)
    np.testing.assert_array_equal(first_observations, second_observations)
    assert first_rewards == second_rewards


def test_default_episode_lasts_until_the_last_departure():
    environment = make_env(INTERSECTION)
    try:
        assert environment.sim_max_time == 600  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        environment.close()


def test_network_without_traffic_light_is_rejected():
    hello = scenario_files(SCENARIOS_DIR / "hello-world" / "hello.sumocfg")
    with pytest.raises(ValueError, match="expected one traffic light, found 0"):
        make_env(hello)


def test_script_runs_an_episode():
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_rl_env.py"), "single-intersection"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "episode 0: decisions=120.00," in result.stdout
