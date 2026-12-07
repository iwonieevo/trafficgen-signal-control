"""Generate road traffic from historical junction counts, as SUMO routes.

The generator is one tool of the project, independent of the signal control in
``signalcontrol``: what it writes is a plain SUMO config with routes. It has two steps, each
usable on its own:

- ``trafficgen.counts``, junction counts: models fitted on historical data generate hourly
  vehicle counts per junction.
- ``trafficgen.flows`` and ``trafficgen.routes``, network flows: hourly junction counts
  from any source are spread over the roads and turns of a SUMO network and turned into
  vehicles with routes.
- ``trafficgen.pipeline``: each step in one call, ``generate_counts`` and
  ``generate_flows``, with its output directory.

Shared modules: ``trafficgen.config`` reads the config files, ``trafficgen.data``
downloads the Kaggle data and reads CSV files, and ``trafficgen.timeutils`` holds time
constants. Described in docs/traffic-generation.md.
"""

from trafficgen.counts.config import (
    CountsConfig,
    JunctionData,
    fit_count_models,
    load_counts_config,
)
from trafficgen.counts.models import HourlyCountModel, MeanProfileModel, StatisticalCountModel
from trafficgen.counts.sampling import sample_junctions
from trafficgen.data import download_kaggle_data, load_counts, load_junction_counts
from trafficgen.flows.config import FlowsConfig, load_flows_config
from trafficgen.flows.network import FlowSettings, NetworkConfig, RoadConfig, TurnConfig
from trafficgen.flows.result import FlowWarning, NetworkFlows
from trafficgen.flows.solver import FlowSolver
from trafficgen.pipeline import GeneratedCounts, GeneratedFlows, generate_counts, generate_flows
from trafficgen.routes.feed import SumoInput, write_sumo_input
from trafficgen.routes.tools import find_sumo_program

__all__ = [
    "CountsConfig",
    "FlowSettings",
    "FlowSolver",
    "FlowWarning",
    "FlowsConfig",
    "GeneratedCounts",
    "GeneratedFlows",
    "HourlyCountModel",
    "JunctionData",
    "MeanProfileModel",
    "NetworkConfig",
    "NetworkFlows",
    "RoadConfig",
    "StatisticalCountModel",
    "SumoInput",
    "TurnConfig",
    "download_kaggle_data",
    "find_sumo_program",
    "fit_count_models",
    "generate_counts",
    "generate_flows",
    "load_counts",
    "load_counts_config",
    "load_flows_config",
    "load_junction_counts",
    "sample_junctions",
    "write_sumo_input",
]
