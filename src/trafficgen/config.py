"""Read the TOML config files of the generator.

There are two kinds of config, one per step, and each step reads only its own:

- Junction counts (``trafficgen.counts.config``): ``[[junctions]]`` with ``id`` and ``data``.
- Network flows (``trafficgen.flows.config``): ``network``, ``turn_preferences``,
  ``[[junctions]]`` with ``id`` and ``node``, and ``[flows]``.

A config describes a setup that can be reused. The choices of one call, such as the time
range, the seed or the scale, are options of the scripts and functions, not config. The
formats are described in docs/junction-counts.md and docs/network-flows.md.
"""

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


def read_config(path: str | Path, allowed_keys: Sequence[str]) -> dict[str, Any]:
    """Read a config file and check its top-level keys and sections.

    Args:
        path: TOML config file.
        allowed_keys: Top-level keys and sections of this kind of config.

    Returns:
        The parsed file.

    Raises:
        ValueError: If the file has a key or section that is not allowed, for example a
            typo or a section of the other kind of config.
    """
    with Path(path).open("rb") as file:
        config_tables = tomllib.load(file)
    unknown = sorted(set(config_tables) - set(allowed_keys))
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}, allowed: {list(allowed_keys)}")
    return config_tables


def junction_ids(
    config_tables: Mapping[str, Any], allowed_keys: Sequence[str]
) -> tuple[str, ...]:
    """Read the ids of the junctions, which both steps use as keys.

    Args:
        config_tables: A parsed config file.
        allowed_keys: Keys a junction may have in this kind of config.

    Returns:
        Junction ids in the order of the file.

    Raises:
        ValueError: If there are no junctions, a junction has no id or an unknown key, or two
            junctions share an id.
    """
    tables = config_tables.get("junctions", [])
    if not tables:
        raise ValueError("the config defines no junctions")
    if any("id" not in table for table in tables):
        raise ValueError("every junction needs an 'id'")
    for table in tables:
        unknown = sorted(set(table) - set(allowed_keys))
        if unknown:
            raise ValueError(
                f"junction {table['id']!r} has unknown keys {unknown}, "
                f"allowed: {list(allowed_keys)}"
            )
    ids = tuple(str(table["id"]) for table in tables)
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate junction ids: {list(ids)}")
    return ids


def parse_table[T: DataclassInstance](
    table: Mapping[str, Any],
    dataclass_type: type[T],
    table_name: str,
    renamed_keys: Mapping[str, str] | None = None,
) -> T:
    """Turn one TOML table into a dataclass, rejecting unknown and missing keys.

    Args:
        table: Keys and values of the table.
        dataclass_type: Dataclass to create. Its fields are the allowed keys, and fields
            without a default are required.
        table_name: Name of the table in error messages, for example ``"[flows]"``.
        renamed_keys: TOML keys that differ from the field names.

    Returns:
        The created dataclass. Its own checks run as usual.

    Raises:
        ValueError: If a key is unknown or a required key is missing.
    """
    renamed_keys = renamed_keys or {}
    key_of_field = {field_name: key for key, field_name in renamed_keys.items()}
    dataclass_fields = fields(dataclass_type)
    allowed_keys = {key_of_field.get(field.name, field.name) for field in dataclass_fields}
    required_keys = {
        key_of_field.get(field.name, field.name)
        for field in dataclass_fields
        if field.default is MISSING and field.default_factory is MISSING
    }

    unknown_keys = sorted(set(table) - allowed_keys)
    if unknown_keys:
        raise ValueError(
            f"{table_name} has unknown keys {unknown_keys}, allowed: {sorted(allowed_keys)}"
        )
    missing_keys = sorted(required_keys - set(table))
    if missing_keys:
        raise ValueError(f"{table_name} is missing {missing_keys}")
    return dataclass_type(**{renamed_keys.get(key, key): value for key, value in table.items()})
