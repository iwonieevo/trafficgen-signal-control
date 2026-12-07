"""Step 4 (optional): train a DQN or PPO agent to control the traffic lights of a network.

The traffic is one or more simulation configs on the same network; every training episode
draws one of them. The agent is saved as a controller in --output-dir: model.zip,
controller.json, monitor.csv and progress.csv. It runs with:
uv run python scripts/simulate.py <simulation config> --controller <output dir>/controller.json
Described in docs/rl.md.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from signalcontrol.controllers import CONTROLLER_FILE
from signalcontrol.messages import short_path
from signalcontrol.rl import REWARDS, EnvSettings, make_env
from signalcontrol.sumo import prepare_output_dir, read_simulation_config


def main() -> None:
    """Train the agent and print how to use it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "simulation_configs",
        type=Path,
        nargs="+",
        help="SUMO configs (.sumocfg) on one network; each episode draws one of them",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="directory of the trained controller"
    )
    parser.add_argument("--algorithm", choices=("dqn", "ppo"), required=True)
    parser.add_argument("--timesteps", type=int, default=50_000, help="decisions to train on")
    parser.add_argument("--seed", type=int, default=0, help="seed of the training (default 0)")
    parser.add_argument("--seconds", type=int, help="episode length, default: last departure")
    parser.add_argument("--reward", choices=REWARDS, default="diff-waiting-time")
    parser.add_argument(
        "--hyperparameters",
        type=json.loads,
        default={},
        help="changes to the default hyperparameters as JSON, e.g. '{\"learning_rate\": 0.0005}'",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        configs = [read_simulation_config(path) for path in args.simulation_configs]
        settings = EnvSettings(num_seconds=args.seconds, reward=args.reward)
        output_dir = prepare_output_dir(args.output_dir, CONTROLLER_FILE)
        env = make_env(configs, settings)
    except ValueError as error:
        sys.exit(f"error: {error}")

    from signalcontrol.rl.training import train_agent  # PyTorch takes a few seconds to load.

    train_agent(
        args.algorithm,
        env,
        args.timesteps,
        output_dir,
        args.seed,
        args.hyperparameters,
        simulation_configs=[config.config_file for config in configs],
    )
    print(
        "simulate it with: uv run python scripts/simulate.py "
        f"{short_path(configs[0].config_file)} "
        f"--controller {short_path(output_dir / CONTROLLER_FILE)}"
    )


if __name__ == "__main__":
    main()
