"""Tests of the config reader and of the junction counts config."""

from pathlib import Path

import pytest

from trafficgen import (
    StatisticalCountModel,
    fit_count_models,
    load_counts_config,
    load_flows_config,
)
from trafficgen.config import junction_ids, read_config

CONFIGS_DIR = Path(__file__).parents[2] / "examples" / "traffic_generator_configs"
COUNTS_CONFIGS = sorted((CONFIGS_DIR / "counts").glob("*.toml"))
FLOWS_CONFIGS = sorted((CONFIGS_DIR / "flows").glob("*.toml"))


def write_config(directory: Path, *ids: str, extra: str = "") -> Path:
    """Write a counts config with one junction per id, all using data.csv."""
    junctions = "".join(f'[[junctions]]\nid = "{id_}"\ndata = "data.csv"\n\n' for id_ in ids)
    path = directory / "config.toml"
    path.write_text(junctions + extra)
    return path


def test_unknown_keys_are_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"unknown keys \['balance'\]"):
        read_config(
            write_config(tmp_path, "A", extra="[balance]\nweighting = 'absolute'\n"),
            ("junctions",),
        )


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        ({}, "no junctions"),
        ({"junctions": [{"id": "A"}, {"id": "A"}]}, "duplicate junction ids"),
        ({"junctions": [{"data": "a.csv"}]}, "needs an 'id'"),
        ({"junctions": [{"id": "A", "node": "N"}]}, r"unknown keys \['node'\]"),
    ],
)
def test_junction_ids_are_checked(tables, message):
    with pytest.raises(ValueError, match=message):
        junction_ids(tables, ("id", "data"))


def test_data_paths_are_relative_to_the_config_file(tmp_path, monkeypatch):
    path = write_config(tmp_path, "A", "B")
    monkeypatch.chdir("/")
    config = load_counts_config(path)
    assert config.junction_ids == ["A", "B"]
    assert config.junctions[0].data == (tmp_path / "data.csv").resolve()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("[counts]\nscale = 2\n", r"unknown keys \['counts'\]"),
        ('network = "net.net.xml"\n', r"unknown keys \['network'\]"),
    ],
)
def test_choices_of_a_call_and_flows_keys_are_not_counts_config(tmp_path, extra, message):
    path = tmp_path / "config.toml"
    path.write_text(extra + write_config(tmp_path, "A").read_text())
    with pytest.raises(ValueError, match=message):
        load_counts_config(path)


def test_junction_needs_data_and_no_node(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[[junctions]]\nid = "A"\n')
    with pytest.raises(ValueError, match=r"config.toml: junction 'A' is missing \['data'\]"):
        load_counts_config(path)
    path.write_text('[[junctions]]\nid = "A"\ndata = "a.csv"\nnode = "N1"\n')
    with pytest.raises(ValueError, match=r"junction 'A' has unknown keys \['node'\]"):
        load_counts_config(path)


def test_example_configs_exist():
    assert COUNTS_CONFIGS
    assert len(FLOWS_CONFIGS) >= 2


@pytest.mark.parametrize("path", COUNTS_CONFIGS, ids=lambda path: path.stem)
def test_example_counts_configs_are_valid(path):
    config = load_counts_config(path)
    assert all(junction.data.name.startswith("kaggle_junction_") for junction in config.junctions)


@pytest.mark.parametrize("path", FLOWS_CONFIGS, ids=lambda path: path.stem)
def test_example_flows_configs_take_junctions_of_the_counts_config(path):
    counts_ids = set(load_counts_config(COUNTS_CONFIGS[0]).junction_ids)
    config = load_flows_config(path)
    assert set(config.network.junction_ids) <= counts_ids


def test_missing_data_names_the_download_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_kaggle_data.py"):
        fit_count_models(load_counts_config(write_config(tmp_path, "A")))


def test_fit_count_models_fits_one_model_per_junction(tmp_path, hourly_counts):
    hourly_counts.to_csv(tmp_path / "data.csv")
    models = fit_count_models(load_counts_config(write_config(tmp_path, "A", "B")))

    assert list(models) == ["A", "B"]
    assert all(isinstance(model, StatisticalCountModel) for model in models.values())
    assert models["A"].sample("2024-03-04", "2024-03-05", seed=1).sum() > 0
