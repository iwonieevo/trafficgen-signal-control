# SUMO networks and fixed-time baselines

The simulations run in [Eclipse SUMO](https://eclipse.dev/sumo/), installed into `.venv` by `uv sync` (see the README). This doc describes the example networks, the fixed-time baselines tuned for them and `scripts/tune_fixed_time.py`. How a simulation config, a controller and `scripts/simulate.py` fit together is in [simulation.md](simulation.md).

## Networks

The networks are in `examples/nets/`. Each one is used by the flows configs of `examples/traffic_generator_configs/flows/` and by the simulation configs of `examples/simulation_configs/`, which name it with a relative path. A first look at a network with a hand-written demand, from the repository root, on any platform:

```bash
uv run python scripts/simulate.py examples/simulation_configs/single-intersection-manual/simulation.sumocfg --gui
uv run python scripts/simulate.py examples/simulation_configs/grid-2x2-manual/simulation.sumocfg --gui
```

A new network is a new `.net.xml`. Controllers made for a network carry its SHA-256 and do not run on another one, see [simulation.md](simulation.md#controllers); after a change of a network, tune the programs and train the agents again.

### single-intersection

`single-intersection.net.xml`: a four-way signalized intersection, node `J0`, with bidirectional roads and one lane per direction, and a fixed-time program of the network. Its hand-written demand, `simulation_configs/single-intersection-manual/`, has straight-through flows only: 180 vehicles over 600 seconds.

![Single intersection in SUMO-GUI](images/single-intersection.png)

### grid-2x2

`grid-2x2.net.xml`: four signalized junctions in a 2x2 grid, 300 m apart, with one lane per direction, 50 km/h and 300 m roads leading in and out of the grid. The network holds the default fixed-time programs of SUMO, and tuned ones are loaded as a [controller](#fixed-time-baselines). Its hand-written demand, `simulation_configs/grid-2x2-manual/`, is six flows, straight and with turns, over 600 seconds; `simulation_configs/grid-2x2-x12/` is an hour of generated traffic.

The network was generated with [netgenerate](https://sumo.dlr.de/docs/netgenerate.html); the options are also stored at the top of the file:

```bash
uv run netgenerate --grid --grid.number 2 --grid.length 300 --grid.attach-length 300 --default.lanenumber 1 --default.speed 13.89 --default-junction-type traffic_light --no-turnarounds -o examples/nets/grid-2x2.net.xml
```

`netgenerate` prints a warning that it could not build a program for the traffic light `top1`. It can be ignored: `top1` is a dead end with nothing to control, and the four junctions get their programs.

Junction ids are `A0`, `A1`, `B0` and `B1` (column letter, row number from the bottom), and the outer nodes are `left0`, `top1` and so on. Edge ids join the ids of their start and end node, for example `A0B0`.

The traffic generator and the RL environment rely on these ids, on the turns of every approach and on one signal program per junction. `tests/main/test_grid_network.py` checks them on the network file, so a rebuilt network cannot change them unnoticed.

#### Fixed-time baselines

The fixed-time baseline has one set of programs for each traffic level of the experiments: `fixed-x1`, `fixed-x7`, `fixed-x12` and `fixed-x16`, for the scales 1, 7, 12 and 16 of the traffic generator. Each one is a controller: a directory with `programs.add.xml`, a program for every junction, and `controller.json`, which says what it is, the network it was made for and how it was tuned. They are tuned by `scripts/tune_fixed_time.py` on a design run of the traffic generator, a Monday morning, and are not committed, so make them once after downloading the data:

```bash
uv run python scripts/generate_counts.py examples/traffic_generator_configs/counts/kaggle.toml --start 2017-04-03T07:00 --end 2017-04-03T13:00 --seed 1 --scale 1 --output-dir outputs/counts/design-x1
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/grid-2x2.toml --counts outputs/counts/design-x1/counts.csv --seed 1 --output-dir outputs/traffic/design-x1
uv run python scripts/tune_fixed_time.py outputs/traffic/design-x1/simulation.sumocfg --output-dir outputs/controllers/fixed-x1

uv run python scripts/generate_counts.py examples/traffic_generator_configs/counts/kaggle.toml --start 2017-04-03T07:00 --end 2017-04-03T13:00 --seed 1 --scale 7 --output-dir outputs/counts/design-x7
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/grid-2x2.toml --counts outputs/counts/design-x7/counts.csv --seed 1 --output-dir outputs/traffic/design-x7
uv run python scripts/tune_fixed_time.py outputs/traffic/design-x7/simulation.sumocfg --output-dir outputs/controllers/fixed-x7

uv run python scripts/generate_counts.py examples/traffic_generator_configs/counts/kaggle.toml --start 2017-04-03T07:00 --end 2017-04-03T13:00 --seed 1 --scale 12 --output-dir outputs/counts/design-x12
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/grid-2x2.toml --counts outputs/counts/design-x12/counts.csv --seed 1 --output-dir outputs/traffic/design-x12
uv run python scripts/tune_fixed_time.py outputs/traffic/design-x12/simulation.sumocfg --output-dir outputs/controllers/fixed-x12

uv run python scripts/generate_counts.py examples/traffic_generator_configs/counts/kaggle.toml --start 2017-04-03T07:00 --end 2017-04-03T13:00 --seed 1 --scale 16 --output-dir outputs/counts/design-x16
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/grid-2x2.toml --counts outputs/counts/design-x16/counts.csv --seed 1 --output-dir outputs/traffic/design-x16
uv run python scripts/tune_fixed_time.py outputs/traffic/design-x16/simulation.sumocfg --output-dir outputs/controllers/fixed-x16
```

Then any traffic on the grid can be simulated with any of them, for example `uv run python scripts/simulate.py outputs/traffic/design-x12/simulation.sumocfg --controller outputs/controllers/fixed-x12/controller.json`. With `--controller network`, the default, the 90 s programs of the network are used. Code that starts SUMO itself passes `programs.add.xml` as `--additional-files`: a program with a new `programID`, the name of the controller directory, replaces the one of the network.

The table shows the programs these commands made. The routes of a design run are fixed by its seed, so tuning again gives the same programs.

| Controller | Cycle | Green at `A0` | `A1` | `B0` | `B1` | Offset of `A0`, `A1`, `B0`, `B1` |
|---|---|---|---|---|---|---|
| `fixed-x1` | 22 s | 8 / 8 s | 8 / 8 s | 8 / 8 s | 8 / 8 s | 0, 3.7, 3.7, 18.4 s |
| `fixed-x7` | 25 s | 9 / 10 s | 11 / 8 s | 8 / 11 s | 8 / 11 s | 0, 0.7, 2.7, 15.4 s |
| `fixed-x12` | 72 s | 33 / 33 s | 58 / 8 s | 8 / 58 s | 30 / 36 s | 0, 25.7, 50.7, 18.4 s |
| `fixed-x16` | 120 s | 57 / 57 s | 106 / 8 s | 8 / 106 s | 53 / 61 s | 0, 25.7, 74.7, 115.4 s |

Green times are for north and south / west and east. The phases are those of the network, two greens with 3 s of yellow after each, so every controller and the RL agent work with the same phases. `tests/main/test_grid_network.py` checks this.

**How they are tuned.** `scripts/tune_fixed_time.py` applies the method of Webster to a run of the traffic generator:

1. *Design hour.* The run of a level is a Monday morning from the Kaggle data, 2017-04-03 from 07:00 to 13:00, with seed 1 and the scale of the level. The flows are counted from `routes.rou.xml` of its simulation config: every vehicle counts on every road of its route, in the hour it departs. The design hour is the busiest hour: hour 4 of the run, 11:00 to 12:00, at x1, x12 and x16, and hour 3, 10:00 to 11:00, at x7, where the drawn departures make it a little busier.
2. *Flow ratios.* The flow ratio of a green phase is the highest flow per lane among its approaches, divided by the saturation flow. `Y` is the sum over the phases of a junction.
3. *Cycle.* The busiest junction, `A0`, sets the cycle `C = (1.5 L + 5) / (1 - Y)`, with the lost time `L` of a cycle. It is rounded up to whole seconds and kept between 22 s, which the minimum greens need, and 120 s. All junctions use this cycle, because offsets only hold between equal cycles.
4. *Green split.* At every junction the green time of the cycle is split in proportion to the flow ratios of its phases, with at least the minimum green for each.
5. *Offsets.* `tlsCoordinator.py` of the SUMO tools sets the offsets for the routes of the simulation config, so that vehicles that leave `A0` on green arrive at the next junction on green.

| Assumption | Value | Source |
|---|---|---|
| Saturation flow | 1580 vehicles per hour and lane | Measured in SUMO on the entry lanes of `A0`: vehicles passed per cycle under more demand than capacity, for greens of 12 to 57 s. The slope gives 1570 to 1600 |
| Lost time | 3.3 s per phase, 6.6 s per cycle | Same measurement: about the 3 s of yellow |
| Minimum green | 8 s | Assumed |
| Maximum cycle | 120 s | Assumed |

| Level | Flow on `left0A0` / `bottom0A0` | `Y` at `A0` | Cycle of the formula | Cycle used |
|---|---|---|---|---|
| x1 | 55 / 61 vehicles per hour | 0.07 | 16.1 s | 22 s |
| x7 | 341 / 291 | 0.40 | 24.8 s | 25 s |
| x12 | 622 / 628 | 0.79 | 71.3 s | 72 s |
| x16 | 824 / 829 | 1.05 | none | 120 s |

The flows are the vehicles drawn for the design hour, not the expected flows of the generator, so they vary around the counts: the generator puts the same expected flow on both entry roads of `A0`.

After a change of the network, tune the programs again with the commands above.

**What they achieve.** Mean waiting time of every set of programs on the run of every level, in brackets the mean depart delay where it is 1 s or more. One run each, with 445, 3210, 5487 and 7281 vehicles:

| Programs | x1 run | x7 run | x12 run | x16 run |
|---|---|---|---|---|
| Network, 90 s | 19.0 s | 21.1 s | 29.0 s | 59.7 s (195 s) |
| `fixed-x1` | **3.2 s** | 5.7 s | 22.2 s (146 s) | 27.4 s (670 s) |
| `fixed-x7` | 3.6 s | **5.1 s** | 20.0 s (58 s) | 25.1 s (518 s) |
| `fixed-x12` | 9.4 s | 11.3 s | **16.6 s** | 42.4 s (168 s) |
| `fixed-x16` | 16.2 s | 18.7 s | 22.7 s | **49.4 s (110 s)** |

Simulated with `scripts/simulate.py`, SUMO seed 1000. The programs of a level are the best ones for its run; at x16, programs with less waiting let far more vehicles wait outside the network. The earlier tuning from the expected flows of the generator gave a 65 s cycle at x12, which waited 14.6 s on the same run: counting the drawn vehicles makes the design hour of x12 a little busier, and the longer cycle costs 2 s. The numbers in the limits below were measured with that earlier tuning; they show the direction of each effect.

`notebooks/grid_experiments.ipynb` makes `fixed-x7` and `fixed-x12` again from the same design runs and compares them with RL agents and random control on test days the tuning did not see.

**Limits.** This is what an RL agent is compared against, so it matters what the method cannot do:

- *One design hour.* The programs fit the busiest hour of one morning. The same run starts at 07:00 with 40% of that traffic, and gets the long cycle all the same. The table shows what a wrong level costs: `fixed-x16` on the x7 run waits almost four times as long as `fixed-x7`, and `fixed-x7` on the x16 run lets the queues grow out of the network.
- *Blind to the queues.* Durations are fixed. The side roads of `A1` and `B0` get 8 s of green in every cycle, used or not, and a queue on the main road gets no second more.
- *Undefined near saturation.* At x16 the flow ratios of `A0` add up to 1.05, so no cycle serves the design hour and the formula has no answer. `fixed-x16` uses the maximum cycle as a best effort, and the queues still grow out of the network. A longer cycle only moves the wait: in a test without offsets, 180 s instead of 120 s lowered the depart delay from 143 s to 108 s and raised the waiting time from 53 s to 67 s.
- *One junction at a time.* The formula treats a junction on its own, with random arrivals. `A0` sets the cycle for all, so the quiet junctions wait longer than they would with a cycle of their own. Without offsets, the cycle of the formula was the best of five tried at x7, and 2 s behind the best at x12, where 50 s gave 15.0 s against 16.8 s.
- *Coordination is static.* The offsets assume free travel between the junctions for the routes of the design run. They lower the waiting time at x12 from 16.8 s to 14.6 s and by less than 0.5 s at x1 and x7. At x16, where queues decide, runs with different SUMO seeds show no clear difference.
- *Assumptions of the tuning.* The saturation flow depends on the share of turning vehicles and was measured for the entry roads of `A0`. The script also takes all lanes of an approach as served by the same phases, so a network with turn lanes needs an extension.

#### Validation

The network and its signal programs were checked with SUMO 1.28.0 ([#17](https://github.com/iwonieevo/trafficgen-signal-control/issues/17)). One thing changed because of it: the roads in and out of the grid were 100 m long at first and are 300 m now. Ids, lanes, connections and signal programs are the same as before.

**Network.** The `netgenerate` command above recreates `grid-2x2.net.xml` exactly, apart from the header comment.

- Nodes: four signalized junctions and eight dead ends, where vehicles enter and leave.
- Edges: 24, one per direction, each with one lane at 13.89 m/s (50 km/h). Lanes are 285.6 m long between junctions and 292.8 m on the roads in and out, because the junction area is cut off the 300 m.
- Connections: every approach turns right, straight and left, which gives 12 connections per junction. There are no U-turns.
- `--no-turnarounds` stays. The traffic generator leaves U-turns out, and its routes go from an entry road to an exit road, so U-turn connections would only add signal links that no vehicle uses.

**Signal programs.** All four junctions have the same fixed-time program with a 90 s cycle, and all start at offset 0:

| Phase | Duration | State | Meaning |
|---|---|---|---|
| 0 | 42 s | `GGgrrrGGgrrr` | Green for north and south |
| 1 | 3 s | `yyyrrryyyrrr` | Yellow |
| 2 | 42 s | `rrrGGgrrrGGg` | Green for west and east |
| 3 | 3 s | `rrryyyrrryyy` | Yellow |

Left turns are permitted, not protected (`g`): they give way to oncoming traffic. There is no all-red phase. Every green is followed by 3 s of yellow, and the runs below had no collisions, emergency braking or teleports.

**Behaviour under load.** Measured with generated traffic: two hours of constant junction counts of 90, 30, 30 and 13 vehicles per hour for J1 to J4, about twice the Kaggle means, times a scale. Departures are `poisson`, and each number is the mean of one run with seed 1, so they show a direction and are not results.

| Scale | Vehicles | Waiting time, 90 s cycle | Waiting time, 40 s cycle |
|---|---|---|---|
| 1 | 182 | 15.5 s | 9.7 s |
| 10 | 1891 | 23.7 s | 11.5 s |
| 15 | 2752 | 45.5 s (8 s) | 43.3 s (90 s) |
| 20 | 3662 | 85.1 s (607 s) | 62.6 s (1053 s) |

In brackets: the mean depart delay, the time a vehicle waits outside the network because its entry lane is full. It is below 1 s where it is not shown. The 40 s cycle is the same program with 17 s of green.

What follows from this:

- **The entry roads have to hold the queues.** Almost all traffic enters at `A0`, on `left0A0` and `bottom0A0`: 675 vehicles per hour each at scale 15. One lane with 42 s of green in 90 s passes about 735, measured under more demand than capacity, so at scale 15 queues build up whenever vehicles arrive in bunches. A 100 m entry road holds about 12 standing vehicles, and the rest of the queue waits outside the network, where the waiting time, detectors and the lane observations of an RL agent do not see it: at scale 15 the waiting time was 33.7 s with a depart delay of 28 s. A 300 m entry road holds about 39, so the same queue stands in the network and is counted: 45.5 s and 8 s. Up to scale 10 both lengths give the same waiting time within 1 s.
- **One lane per approach carries up to about scale 15.** Longer roads add no capacity. At scale 20, each entry road of `A0` gets 900 vehicles per hour, more than the 735 that its lane passes, and the queue grows out of the network again.
- **The 90 s cycle is long for light traffic.** Up to scale 10, a 40 s cycle halves the waiting time. At scale 15 it has too little capacity: the depart delay grows from 8 s to 90 s. The cycle has to be tuned to the load that the experiments use.
- **The junctions are not coordinated.** With offsets from `tlsCoordinator.py` of the SUMO tools, the waiting time at scale 10 drops from 23.7 s to 16.1 s with the same 90 s cycle.
- **The Kaggle volume alone is too low to compare controllers.** At scale 1 the network is almost empty: 182 vehicles in two hours.

The tuned and coordinated programs are the [fixed-time baselines](#fixed-time-baselines) above. Detectors and an actuated controller follow in the next changes for #17.

## Scripts

### tune_fixed_time.py

Tunes fixed-time programs for a simulation config with the method of Webster, as described in [Fixed-time baselines](#fixed-time-baselines), and saves them as a controller.

```bash
uv run python scripts/tune_fixed_time.py SIMULATION_CONFIG --output-dir DIR [options]
```

| Option | Meaning |
|---|---|
| `SIMULATION_CONFIG` | A `.sumocfg`. Its routes give the design flows, its network the phases. Vehicles and flows need routes: SUMO `trip`s and flows between edges, as in `grid-2x2-manual`, are rejected |
| `--output-dir` | Directory of the controller, required. Its name becomes the `programID` of the programs, for example `fixed-x12` |
| `--hour` | Design hour, counted from 0 at the start of the simulation. Default: the busiest hour |
| `--saturation-flow` | Vehicles per hour and lane of green, default 1580 |
| `--lost-time` | Seconds lost per phase, default 3.3 |
| `--min-green` | Shortest green in seconds, default 8 |
| `--max-cycle` | Longest cycle in seconds, default 120 |
| `--no-offsets` | Leave all offsets at 0 instead of coordinating the junctions with `tlsCoordinator.py` |

It writes `programs.add.xml` and `controller.json`, whose `made_by` holds the simulation config, the method, the design hour, the cycle and the settings above, and prints the cycle and the greens and offset of every junction. Tuning into the same directory again replaces the programs.

## Code

| Path | Contents |
|---|---|
| `scripts/tune_fixed_time.py` | Reading programs and routes, the method of Webster, offsets with `tlsCoordinator.py`, writing the controller |
| `tests/main/test_grid_network.py` | What the generator and the RL environment rely on in `grid-2x2.net.xml`: ids, turns, phases |
| `tests/main/test_tune_fixed_time.py`, `tests/sumo/test_controllers.py` | Tests of the tuning without and with SUMO |
