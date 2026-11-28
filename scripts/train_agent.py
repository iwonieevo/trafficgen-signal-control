"""Train a DQN or PPO agent to control the traffic light of a scenario or of generated runs."""

import argparse
import json
from pathlib import Path

from run_sumo import find_config

from trafficgen.rl import REWARDS, EnvSettings, make_env, scenario_files
from trafficgen.rl.training import ALGORITHMS, train_agent

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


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
        help='changes to the default hyperparameters as JSON, e.g. \'{"learning_rate": 0.0005}\'',
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory of the agent, default: models/<algorithm>-seed<seed>",
    )
    args = parser.parse_args()

    runs = [scenario_files(find_config(traffic)) for traffic in args.traffic]
    settings = EnvSettings(num_seconds=args.seconds, reward=args.reward)
    output_dir = args.output_dir or MODELS_DIR / f"{args.algorithm}-seed{args.seed}"

    env = make_env(runs, settings)
    model = train_agent(
        args.algorithm, env, args.timesteps, output_dir, args.seed, args.hyperparameters
    )
    print(f"saved {args.algorithm} agent to {model}")


if __name__ == "__main__":
    main()
