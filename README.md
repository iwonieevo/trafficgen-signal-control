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

## Quick start

All commands run from the repository root, on any platform. `examples/` holds inputs for every step, so each one runs on its own; [docs/simulation.md](docs/simulation.md) lists them and shows how the steps fit together.

A first look, with an hour of generated traffic on the 2x2 grid and the signal programs of the network:

```bash
uv run python scripts/simulate.py examples/simulation_configs/grid-2x2-x12/simulation.sumocfg --gui
```

From the Kaggle data to a simulation, in five steps. Every script writes only into the `--output-dir` it is given; without one, `generate_counts.py`, `generate_flows.py` and `simulate.py` save nothing and only print the result.

1. Download the Kaggle dataset into `data/`, no Kaggle account needed ([docs/junction-counts.md](docs/junction-counts.md#running)):

   ```bash
   uv run python scripts/download_kaggle_data.py
   ```

2. Generate one hour of counts for the four junctions, at 12 times the Kaggle volume ([docs/junction-counts.md](docs/junction-counts.md#running)):

   ```bash
   uv run python scripts/generate_counts.py examples/traffic_generator_configs/counts/kaggle.toml --start 2017-04-10T10:00 --end 2017-04-10T11:00 --seed 5 --scale 12 --output-dir outputs/counts/demo-x12
   ```

3. Spread them over the roads and turns of the grid, into a SUMO config with a route for every vehicle ([docs/network-flows.md](docs/network-flows.md#running)):

   ```bash
   uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/grid-2x2.toml --counts outputs/counts/demo-x12/counts.csv --seed 5 --output-dir outputs/traffic/demo-x12
   ```

4. Optionally, make controllers: fixed-time programs tuned for this traffic ([docs/sumo.md](docs/sumo.md#fixed-time-baselines)), and a short demo RL agent, about a minute of training ([docs/rl.md](docs/rl.md)):

   ```bash
   uv run python scripts/tune_fixed_time.py outputs/traffic/demo-x12/simulation.sumocfg --output-dir outputs/controllers/fixed-demo
   uv run python scripts/train_agent.py outputs/traffic/demo-x12/simulation.sumocfg --algorithm dqn --timesteps 2880 --output-dir outputs/controllers/dqn-demo
   ```

5. Simulate the traffic with a controller, headless or in sumo-gui, and store the outcome ([docs/simulation.md](docs/simulation.md)). `network`, the programs of the network, needs no step 4:

   ```bash
   uv run python scripts/simulate.py outputs/traffic/demo-x12/simulation.sumocfg --controller network --output-dir outputs/sim/demo-x12-network
   uv run python scripts/simulate.py outputs/traffic/demo-x12/simulation.sumocfg --controller outputs/controllers/fixed-demo/controller.json --output-dir outputs/sim/demo-x12-fixed
   uv run python scripts/simulate.py outputs/traffic/demo-x12/simulation.sumocfg --controller outputs/controllers/dqn-demo/controller.json --gui
   ```

   `scripts/replay.py outputs/sim/demo-x12-fixed --gui` runs a stored simulation again exactly as it was, saves nothing and checks that it comes out the same.

Steps 2 and 3 give the same files as `examples/counts/kaggle-x12-2017-04-10-10h/` and `examples/simulation_configs/grid-2x2-x12/`. Comparing controllers over many hours and seeds is described in [docs/rl.md](docs/rl.md#evaluation).

## Documentation

| Doc | Contents |
|---|---|
| [docs/simulation.md](docs/simulation.md) | The steps from data to a simulation, the examples, what is stored where, controllers and `controller.json`, simulating and replaying, sumo-gui |
| [docs/traffic-generation.md](docs/traffic-generation.md) | The traffic generator as a whole: its two steps, their configs, the SUMO input and using it from code |
| [docs/junction-counts.md](docs/junction-counts.md) | Junction counts: downloading the data, the model of hourly counts per junction, its config, script and output |
| [docs/network-flows.md](docs/network-flows.md) | Network flows: how counts are spread over the roads and turns of a network and turned into SUMO routes, config, script and output |
| [docs/sumo.md](docs/sumo.md) | The example SUMO networks, the fixed-time baselines and tuning them |
| [docs/rl.md](docs/rl.md) | Reinforcement learning: the environment, training DQN and PPO agents, comparing controllers, results |

Notebooks, opened with `uv run jupyter lab`. Each has its settings in its first code cell and downloads the Kaggle data if it is missing:

- `notebooks/kaggle_data_eda.ipynb`: exploratory analysis of the Kaggle dataset.
- `notebooks/junction_counts_fit.ipynb`: how well the junction counts models fit the data.
- `notebooks/network_flows.ipynb`: what the network flows do with a week of counts.
- `notebooks/traffic_generation.ipynb`: the whole traffic generator for one day, run in SUMO and compared with the requested counts.
- `notebooks/rl_training.ipynb`: the reinforcement learning step on the 2x2 grid: training DQN and PPO agents, their progress, running, replaying and watching a trained agent.
- `notebooks/grid_experiments.ipynb`: the experiments for the report: DQN and PPO agents against tuned fixed-time programs and random control on the 2x2 grid, in three test scenarios. A first run takes about three hours, see the notebook.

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
| `tests/main/` | Generator, controllers, RL helpers, scripts and example files, without SUMO | `CI` workflow, on every pull request |
| `tests/sumo/` | The example simulation configs, generated traffic, the RL environment, short training and simulations with every kind of controller in the real simulator | `SUMO` workflow, when the examples, the code, scripts or SUMO tests change |
| `tests/notebooks/` | Runs every notebook; they download the dataset if it is missing | Only by hand |

`uv run pytest` runs the first two groups. Run the notebooks with `uv run pytest tests/notebooks` when a change could affect them.

Workflows run on Ubuntu with the Python version from `.python-version`. To check Windows and macOS as well, start the `All platforms` workflow by hand, from the Actions tab or with:

```bash
gh workflow run all-platforms.yml --ref <branch>
```

The project is pinned to Python 3.14, the only version used in development and CI. `pyproject.toml` allows Python 3.12 and newer, so 3.12 should work in theory, but it is not tested.

## Project structure

| Path | Description |
|---|---|
| `src/trafficgen/` | Traffic generator: downloading data, junction counts in `counts/`, network flows in `flows/`, SUMO routes in `routes/`, both steps with their outputs in `pipeline.py` |
| `src/signalcontrol/` | Signal control: simulation configs and SUMO in `sumo.py`, controllers in `controllers.py`, simulating in `simulation.py`, reinforcement learning in `rl/`. It does not import `trafficgen`, and `trafficgen` does not import it |
| `examples/` | Inputs for every step: networks, generator configs, counts and simulation configs |
| `scripts/` | One script per step: downloading data, generating counts and flows, tuning programs, training agents, simulating, replaying |
| `notebooks/` | Data analysis, model fit, network flows, the whole generator and the experiments |
| `tests/` | Automated tests, grouped by what they need, and small test inputs in `tests/data/` |
| `docs/` | Documentation of the project parts |
| `data/`, `outputs/` | Downloaded data and everything the scripts write, ignored by git |

## License

[MIT](LICENSE)

## References

- [SUMO Documentation](https://sumo.dlr.de/docs/)
- [Traffic Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset)
- [SUMO-RL](https://github.com/LucasAlegre/sumo-rl)
