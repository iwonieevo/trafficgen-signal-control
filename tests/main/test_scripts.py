"""Tests of the scripts of the generator that need no SUMO and no network access."""

import io
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from trafficgen import download_kaggle_data, load_counts, load_junction_counts

KAGGLE_CSV = (
    "DateTime,Junction,Vehicles,ID\n"
    "2024-01-01 00:00:00,1,5,101\n"
    "2024-01-01 00:00:00,2,7,102\n"
    "2024-01-01 01:00:00,1,6,103\n"
)


@pytest.fixture
def fake_kaggle(monkeypatch):
    """Answer the download with a small archive, and count the downloads."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("traffic.csv", KAGGLE_CSV)
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        return io.BytesIO(archive.getvalue())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def test_download_writes_one_file_per_junction(tmp_path, fake_kaggle):
    download_kaggle_data(tmp_path)

    assert (tmp_path / "raw" / "kaggle_traffic.csv").read_text() == KAGGLE_CSV
    assert sorted(path.name for path in (tmp_path / "processed").iterdir()) == [
        "kaggle_junction_1.csv",
        "kaggle_junction_2.csv",
    ]
    junction_1 = tmp_path / "processed" / "kaggle_junction_1.csv"
    assert junction_1.read_text().splitlines()[0] == "datetime,vehicles"
    assert load_counts(junction_1).to_list() == [5, 6]


def test_download_can_keep_existing_files(tmp_path, fake_kaggle):
    download_kaggle_data(tmp_path, overwrite=False)
    assert len(fake_kaggle) == 1
    for name in ("kaggle_junction_3.csv", "kaggle_junction_4.csv"):
        (tmp_path / "processed" / name).write_text("datetime,vehicles\n")
    download_kaggle_data(tmp_path, overwrite=False)
    assert len(fake_kaggle) == 1
    download_kaggle_data(tmp_path)
    assert len(fake_kaggle) == 2


def test_download_script_takes_the_output_dir(tmp_path, monkeypatch, load_script, fake_kaggle):
    run_script(monkeypatch, load_script, "download_kaggle_data", "--output-dir", str(tmp_path))
    assert (tmp_path / "processed" / "kaggle_junction_2.csv").is_file()


def run_script(monkeypatch, load_script, name, *arguments):
    """Run the main function of a script with the given arguments."""
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *arguments])
    load_script(name).main()


def generate_counts(monkeypatch, load_script, config, *arguments):
    """Run scripts/generate_counts.py for three hours with the given arguments."""
    run_script(
        monkeypatch,
        load_script,
        "generate_counts",
        str(config),
        "--start",
        "2024-03-04T00:00",
        "--end",
        "2024-03-04T03:00",
        *arguments,
    )


def test_generate_counts_writes_counts_and_record_to_a_new_directory(
    tmp_path, monkeypatch, load_script, counts_config
):
    output = tmp_path / "new" / "directory"
    generate_counts(
        monkeypatch, load_script, counts_config, "--seed", "3", "--scale", "2", "--output-dir",
        str(output),
    )  # fmt: skip

    assert sorted(path.name for path in output.iterdir()) == ["counts.csv", "counts.json"]
    counts = load_junction_counts(output / "counts.csv")
    assert list(counts.columns) == ["J1", "J2", "J3", "J4"]
    assert len(counts) == 3
    record = json.loads((output / "counts.json").read_text())
    assert record["config"] == counts_config.resolve().as_posix()
    assert Path(record["data"]["J1"]).is_absolute()
    assert (record["start"], record["end"]) == ("2024-03-04 00:00:00", "2024-03-04 03:00:00")
    assert (record["seed"], record["scale"]) == (3, 2.0)


def test_generate_counts_has_defaults_and_is_reproducible(
    tmp_path, monkeypatch, load_script, counts_config
):
    generate_counts(monkeypatch, load_script, counts_config, "--output-dir", str(tmp_path / "a"))
    generate_counts(
        monkeypatch, load_script, counts_config, "--seed", "1", "--output-dir", str(tmp_path / "b")
    )
    record = json.loads((tmp_path / "a" / "counts.json").read_text())
    assert (record["seed"], record["scale"]) == (1, 1.0)
    first, second = (tmp_path / name / "counts.csv" for name in ("a", "b"))
    assert first.read_text() == second.read_text()


def test_generate_counts_prints_without_an_output_dir(
    tmp_path, monkeypatch, load_script, counts_config, capsys
):
    generate_counts(monkeypatch, load_script, counts_config)

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "datetime,J1,J2,J3,J4"
    assert pd.Timestamp(lines[1].split(",")[0]) == pd.Timestamp("2024-03-04 00:00")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["counts.toml", "data.csv"]


def test_generate_counts_stdout_has_clean_line_endings_when_redirected(counts_config):
    script = Path(__file__).parents[2] / "scripts" / "generate_counts.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            str(counts_config),
            "--start",
            "2024-03-04T00:00",
            "--end",
            "2024-03-04T03:00",
        ],
        capture_output=True,
        check=True,
    )
    assert b"\r\r\n" not in result.stdout
    assert len(result.stdout.splitlines()) == 4


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--scale", "0"], "scale must be positive"),
        (["--output-dir", "."], "is not empty and holds no counts.json"),
    ],
)
def test_generate_counts_rejects_invalid_options(
    monkeypatch, load_script, counts_config, arguments, message
):
    with pytest.raises(SystemExit, match=message):
        generate_counts(monkeypatch, load_script, counts_config, *arguments)


def test_generate_counts_reports_missing_data(tmp_path, monkeypatch, load_script):
    config = tmp_path / "counts.toml"
    config.write_text('[[junctions]]\nid = "J1"\ndata = "missing.csv"\n')
    with pytest.raises(SystemExit, match="data of junction J1 not found"):
        generate_counts(monkeypatch, load_script, config)


@pytest.mark.parametrize(
    ("name", "arguments", "missing"),
    [
        ("generate_counts", ["--start", "2024-03-04"], "config, --end"),
        ("generate_flows", ["--seed", "1"], "config, --counts"),
    ],
)
def test_scripts_require_their_inputs(monkeypatch, load_script, capsys, name, arguments, missing):
    with pytest.raises(SystemExit):
        run_script(monkeypatch, load_script, name, *arguments)
    assert f"the following arguments are required: {missing}" in capsys.readouterr().err
