"""The network flows config: the SUMO network, its junctions and the solver settings.

A flows config has:

- ``network``: the SUMO ``.net.xml`` file, relative to the config file. Roads and turns
  are read from it, so road ids are edge ids.
- ``turn_preferences``: optional preference of each turn direction.
- ``[[junctions]]``: ``id`` and ``node``, the SUMO node of every junction of the counts.
- ``[flows]``: optional solver settings.

The seed and the departures of the routes are chosen per call. The format is described in
docs/network-flows.md.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trafficgen.config import junction_ids, parse_table, read_config
from trafficgen.flows.network import FlowSettings, NetworkConfig
from trafficgen.flows.sumo_network import TURN_DIRECTIONS, read_sumo_network

CONFIG_KEYS = ("network", "turn_preferences", "junctions", "flows")
JUNCTION_KEYS = ("id", "node")
DEFAULT_TURN_PREFERENCES = {"right": 0.15, "straight": 0.7, "left": 0.15}


@dataclass(frozen=True)
class FlowsConfig:
    """Everything the network flows need from a config file.

    Attributes:
        net_file: Absolute path of the SUMO network file.
        network: The roads, turns and solver settings read from it.
    """

    net_file: Path
    network: NetworkConfig


def load_flows_config(path: str | Path) -> FlowsConfig:
    """Read a network flows config file and the network it names.

    Args:
        path: TOML config file. The network file is resolved against its directory.

    Returns:
        The network file and the checked network.

    Raises:
        ValueError: If the file has other keys, the network file is missing, a junction
            has no node, or ``[flows]`` is invalid. The message names the file.
    """
    path = Path(path)
    config_tables = read_config(path, CONFIG_KEYS)
    try:
        if "network" not in config_tables:
            raise ValueError("'network', the SUMO .net.xml file, is required")
        net_file = (path.parent / str(config_tables["network"])).resolve()
        if not net_file.is_file():
            raise ValueError(f"network file not found: {net_file}")
        ids = junction_ids(config_tables, JUNCTION_KEYS)
        preferences = DEFAULT_TURN_PREFERENCES | _turn_preferences(
            config_tables.get("turn_preferences", {})
        )
        roads, turns = read_sumo_network(
            net_file, _junction_by_node(config_tables["junctions"]), preferences
        )
        network = NetworkConfig(
            junction_ids=ids,
            roads=roads,
            turns=turns,
            settings=parse_table(config_tables.get("flows", {}), FlowSettings, "[flows]"),
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    return FlowsConfig(net_file=net_file, network=network)


def _turn_preferences(table: Any) -> dict[str, float]:
    """Check the turn preferences.

    Raises:
        ValueError: If a direction is unknown or a preference is negative.
    """
    if not isinstance(table, dict):
        raise ValueError("turn_preferences must be a table, e.g. { right = 0.15, ... }")
    unknown = sorted(set(table) - set(TURN_DIRECTIONS))
    if unknown:
        raise ValueError(
            f"turn_preferences has unknown directions {unknown}, allowed: {list(TURN_DIRECTIONS)}"
        )
    for direction, preference in table.items():
        if not preference >= 0:
            raise ValueError(f"turn preference of {direction!r} is negative")
    return {str(direction): float(preference) for direction, preference in table.items()}


def _junction_by_node(tables: list[dict[str, Any]]) -> dict[str, str]:
    """Map every SUMO node to its junction.

    Raises:
        ValueError: If a junction has no node, or two junctions share a node.
    """
    junction_by_node: dict[str, str] = {}
    for table in tables:
        if "node" not in table:
            raise ValueError(f"junction {table.get('id')!r} needs the 'node' of the network")
        node = str(table["node"])
        if node in junction_by_node:
            raise ValueError(f"node {node!r} is used by two junctions")
        junction_by_node[node] = str(table["id"])
    return junction_by_node
