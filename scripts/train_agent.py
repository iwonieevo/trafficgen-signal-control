"""Train a DQN or PPO agent to control the traffic lights of a scenario or of generated runs.

The agent is saved to controllers/<name>/ of the scenario, as model.zip with training.json
and monitor.csv, and runs with: uv run python scripts/simulate.py <run> --controller <name>.
Described in docs/rl.md.
"""

import argparse
import json
import sys

from trafficgen.rl import REWARDS, EnvSettings, make_env, scenario_files
from trafficgen.rl.training import ALGORITHMS, train_agent
from trafficgen.scenarios import find_config, new_controller_dir


def main() -> None:
    """Train the agent and print where it was saved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "traffic",
        nargs="+",
        help="scenario names or .sumocfg files of runs; each episode draws one of them",
    )
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--timesteps", type=int, default=50_000, help="decisions to train on")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=int, help="episode length, default: last departure")
    parser.add_argument("--reward", choices=REWARDS, default="diff-waiting-time")
    parser.add_argument(
        "--hyperparameters",
        type=json.loads,
        default={},
        help="changes to the default hyperparameters as JSON, e.g. '{\"learning_rate\": 0.0005}'",
    )
    parser.add_argument(
        "--name", help="name of the controller, default: <algorithm>-seed<seed>"
    )
    args = parser.parse_args()

    try:
        runs = [scenario_files(find_config(traffic)) for traffic in args.traffic]
        name = args.name or f"{args.algorithm}-seed{args.seed}"
        output_dir = new_controller_dir(runs[0].net_file, name)
    except ValueError as error:
        sys.exit(f"error: {error}")
    settings = EnvSettings(num_seconds=args.seconds, reward=args.reward)

    env = make_env(runs, settings)
    model = train_agent(
        args.algorithm, env, args.timesteps, output_dir, args.seed, args.hyperparameters
    )
    print(f"saved {args.algorithm} agent to {model}")


if __name__ == "__main__":
    main()
