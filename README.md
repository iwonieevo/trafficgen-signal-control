# Traffic Generation and Signal Control

The project aims to simulate road traffic and develop intelligent traffic signal control using machine learning.

The system combines:

- Traffic generation based on historical traffic volume data.
- Traffic simulation using Eclipse SUMO.
- Traffic signal control using Reinforcement Learning.
- Evaluation against conventional traffic signal control strategies.

The primary data source is the [Traffic Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset).

## Setup

Requirements:

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs the Python version from `.python-version` and all Python dependencies
- Git

Clone the repository and install the project dependencies, including SUMO 1.28.0 (about 500 MB), into `.venv`:

```bash
git clone https://github.com/iwonieevo/trafficgen-signal-control.git
cd trafficgen-signal-control
uv sync
```

SUMO is installed from the `eclipse-sumo` package, which has builds for Linux, Windows (x86-64) and macOS 15 or newer on Apple silicon. There is no build for Intel Macs: install [SUMO](https://sumo.dlr.de/docs/Installing/index.html) separately, and add `--no-group sumo` to the `uv` commands. On macOS, the official documentation lists [XQuartz](https://sumo.dlr.de/docs/Installing/index.html) as a requirement for `sumo-gui`.

Download the Kaggle dataset and split it into one file per junction in `data/processed/` (no Kaggle account is needed):

```bash
uv run python scripts/download_kaggle_data.py
```

## Quick start

All commands run from the repository root, on any platform. A first look at a scenario, with its small demo traffic and no data needed:

```bash
uv run python scripts/simulate.py grid-2x2 --gui
```

From the Kaggle data to a simulated run of the 2x2 grid, in four steps. How they fit together and what each one stores is in [docs/simulation.md](docs/simulation.md).

1. Generate one hour of traffic, at 12 times the Kaggle volume, into `scenarios/grid-2x2/runs/demo-x12/` ([docs/traffic-generation.md](docs/traffic-generation.md)):

   ```bash
   uv run python scripts/generate_traffic.py --config scenarios/grid-2x2/scenario.toml --start 2017-04-10T10:00 --end 2017-04-10T11:00 --seed 5 --scale 12 --run demo-x12
   ```

2. Optionally, make controllers for the grid, saved in `scenarios/grid-2x2/controllers/`. Fixed-time programs tuned for the x12 level on a design run ([docs/sumo.md](docs/sumo.md#fixed-time-baselines)), and a short demo RL agent, about a minute of training ([docs/rl.md](docs/rl.md)):

   ```bash
   uv run python scripts/generate_traffic.py --config scenarios/grid-2x2/scenario.toml --start 2017-04-03T07:00 --end 2017-04-03T13:00 --seed 1 --scale 12 --run weekday-x12
   uv run python scripts/tune_fixed_time.py scenarios/grid-2x2/runs/weekday-x12 --name fixed-x12
   uv run python scripts/train_agent.py scenarios/grid-2x2/runs/demo-x12/sumo/run.sumocfg --algorithm dqn --timesteps 2880 --name dqn-demo
   ```

3. Simulate the run with a controller, headless or in sumo-gui. `network`, the programs of the network, needs no step 2. The outcome is stored in the run ([docs/simulation.md](docs/simulation.md)):

   ```bash
   uv run python scripts/simulate.py scenarios/grid-2x2/runs/demo-x12 --controller network
   uv run python scripts/simulate.py scenarios/grid-2x2/runs/demo-x12 --controller fixed-x12
   uv run python scripts/simulate.py scenarios/grid-2x2/runs/demo-x12 --controller dqn-demo --gui
   ```

4. Replay a stored simulation in sumo-gui:

   ```bash
   uv run python scripts/simulate.py --replay scenarios/grid-2x2/runs/demo-x12/sim/fixed-x12-seed1000 --gui
   ```

Comparing controllers over many runs and seeds is described in [docs/rl.md](docs/rl.md#running).

## Documentation

| Doc | Contents |
|---|---|
| [docs/simulation.md](docs/simulation.md) | The whole flow from data to a simulated run, what is stored where and what is committed, simulating a run with a controller and replaying it, sumo-gui |
| [docs/traffic-generation.md](docs/traffic-generation.md) | The traffic generator as a whole: what you provide, configure and get, its steps, the shared config, the SUMO input and using a run from code |
| [docs/junction-counts.md](docs/junction-counts.md) | Junction counts: the model of hourly counts per junction, its data, config, script and output |
| [docs/network-flows.md](docs/network-flows.md) | Network flows: how counts are spread over the roads and turns of a network, config, script and output |
| [docs/sumo.md](docs/sumo.md) | SUMO scenarios: their files, the available scenarios, the fixed-time baselines and tuning them |
| [docs/rl.md](docs/rl.md) | Reinforcement learning: the environment, training DQN and PPO agents, comparing them with fixed-time control, results |

Notebooks, opened with `uv run jupyter lab`:

- `notebooks/kaggle_data_eda.ipynb`: exploratory analysis of the Kaggle dataset.
- `notebooks/junction_counts_fit.ipynb`: how well the junction counts models fit the data.
- `notebooks/network_flows.ipynb`: what the network flows do with a week of counts.
- `notebooks/traffic_generation.ipynb`: the whole traffic generator for one day, run in SUMO and compared with the requested counts.

## Development

Add a dependency with `uv add <package>`, or `uv add --group <group> <package>` for a dependency group. Commit the updated `uv.lock`.

Run the same checks as CI before pushing:

```bash
uv run ruff check .
uv run pyright
uv run pytest tests/main
```

Tests are grouped by what they need:

| Group | What it tests | Where it runs |
|---|---|---|
| `tests/main/` | Generator, RL helpers, scripts and scenario files, without SUMO | `CI` workflow, on every pull request |
| `tests/sumo/` | Scenarios, generated traffic, the RL environment, short training and simulations with every kind of controller in the real simulator | `SUMO` workflow, when the scenarios, the generator, scripts or SUMO tests change |
| `tests/notebooks/` | Runs every notebook, needs the downloaded dataset | Only by hand |

`uv run pytest` runs the first two groups. Run the notebooks with `uv run pytest tests/notebooks` when a change could affect them.

Workflows run on Ubuntu with the Python version from `.python-version`. To check Windows and macOS as well, start the `All platforms` workflow by hand, from the Actions tab or with:

```bash
gh workflow run all-platforms.yml --ref <branch>
```

The project is pinned to Python 3.14, the only version used in development and CI. `pyproject.toml` allows Python 3.12 and newer, so 3.12 should work in theory, but it is not tested.

## Project structure

| Path | Description |
|---|---|
| `src/trafficgen/` | Traffic generator package: junction counts in `counts/`, network flows in `flows/`, SUMO input in `simulation/`, all together in `pipeline.py`, reinforcement learning in `rl/`, simulating with a controller in `control.py`, scenario files in `scenarios.py` |
| `data/` | Downloaded and processed data, ignored by git |
| `scenarios/` | One directory per scenario: SUMO files, traffic generator config, and generated runs and controllers (ignored by git) |
| `scripts/` | Downloading data, generating traffic, running simulations, training and evaluating agents |
| `notebooks/` | Data analysis, model fit and network flows |
| `tests/` | Automated tests, grouped by what they need |
| `docs/` | Documentation of the project parts |

## License

[MIT](LICENSE)

## References

- [SUMO Documentation](https://sumo.dlr.de/docs/)
- [Traffic Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset)
- [SUMO-RL](https://github.com/LucasAlegre/sumo-rl)
