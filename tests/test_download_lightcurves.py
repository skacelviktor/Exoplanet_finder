"""Tests for scripts/download_lightcurves.py.

The script isn't part of the package, so it is loaded from its file. The KOI
table, ``LIGHT_CURVES_DIR`` and ``download_stars()`` are replaced, so
nothing touches the network or the real data.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from test_build_dataset import make_koi_table

from exoplanet_finder.download_data.s3_download import DownloadResult

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def koi_table_with_a_candidate_only_star():
    """``make_koi_table()`` plus star 105, whose only KOI is a CANDIDATE."""
    candidate = pd.DataFrame(
        [
            {
                "kepoi_name": "K00005.01",
                "kepid": 105,
                "koi_disposition": "CANDIDATE",
                "koi_period": 4.0,
                "koi_time0bk": 1.0,
                "koi_duration": 2.0,
            }
        ]
    )
    return pd.concat([make_koi_table(), candidate], ignore_index=True)


@pytest.fixture
def script(tmp_path, monkeypatch):
    """Load the script with fakes; ``calls`` records each ``download_stars()`` call."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))  # for `from build_full_dataset import ...`
    spec = importlib.util.spec_from_file_location(
        "download_lightcurves", SCRIPTS_DIR / "download_lightcurves.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fake = SimpleNamespace(
        module=module,
        main=module.main,
        find_running_builds=module.find_running_builds,
        calls=[],
        result=DownloadResult(4, 0, {}),
        directory=tmp_path / "light_curves",
    )

    def download_stars(kepids, directory, workers):
        fake.calls.append({"kepids": list(kepids), "directory": directory, "workers": workers})
        return fake.result

    monkeypatch.setattr(
        module, "load_from_api", lambda *args, **kwargs: koi_table_with_a_candidate_only_star()
    )
    monkeypatch.setattr(module, "LIGHT_CURVES_DIR", fake.directory)
    monkeypatch.setattr(module, "download_stars", download_stars)
    # A real build may be running on this machine; tests must not depend on it.
    monkeypatch.setattr(module, "find_running_builds", lambda: [])
    return fake


def test_downloads_every_training_star_once_with_16_workers(script):
    # Act
    script.main([])

    # Assert: star 101 has two KOIs but is asked for once; 105 has only a CANDIDATE.
    assert script.calls == [
        {"kepids": [101, 102, 103, 104], "directory": script.directory, "workers": 16}
    ]


def test_uses_the_number_of_workers_given_on_the_command_line(script):
    # Act
    script.main(["--workers", "4"])

    # Assert
    assert script.calls[0]["workers"] == 4


@pytest.mark.parametrize("workers", ["0", "-3", "many"])
def test_rejects_a_worker_count_that_is_not_a_positive_number(script, workers):
    # Act / Assert
    with pytest.raises(SystemExit):
        script.main(["--workers", workers])
    assert script.calls == []


def test_refuses_to_run_while_a_dataset_build_is_running(script, monkeypatch):
    # Arrange
    monkeypatch.setattr(script.module, "find_running_builds", lambda: [4242])

    # Act / Assert: the exit message (printed to stderr by Python) names the process.
    with pytest.raises(SystemExit) as stopped:
        script.main([])
    assert script.calls == []
    assert "4242" in str(stopped.value.code)


def test_find_running_builds_reads_the_command_line_of_each_process(script, tmp_path):
    # Arrange: a fake /proc with two builds, this script, a shell, a process
    # that ended before its command line was read, and a non-process entry.
    proc = tmp_path / "proc"
    command_lines = {
        "101": ["uv", "run", "python", "-u", "scripts/build_full_dataset.py"],
        "202": ["/home/me/.venv/bin/python", "scripts/build_subset.py", "--fresh"],
        "303": ["python", "scripts/download_lightcurves.py"],
        "404": ["-bash"],
    }
    for pid, args in command_lines.items():
        (proc / pid).mkdir(parents=True)
        (proc / pid / "cmdline").write_bytes(b"\0".join(a.encode() for a in args) + b"\0")
    (proc / "505").mkdir()
    (proc / "self").mkdir()

    # Act
    pids = script.find_running_builds(proc)

    # Assert
    assert pids == [101, 202]


def test_ctrl_c_ends_with_a_hint_instead_of_a_traceback(script, monkeypatch, capsys):
    # Arrange
    def interrupted(kepids, directory, workers):
        raise KeyboardInterrupt

    monkeypatch.setattr(script.module, "download_stars", interrupted)

    # Act / Assert: exit code 130 is the usual one for Ctrl+C.
    with pytest.raises(SystemExit) as stopped:
        script.main([])
    assert stopped.value.code == 130
    assert "run the same command again" in capsys.readouterr().out


def test_prints_the_counts_and_every_failed_star(script, capsys):
    # Arrange
    script.result = DownloadResult(
        2, 1, {103: "LookupError: not in the bucket", 104: "HTTPError: HTTP 503"}
    )

    # Act
    script.main([])

    # Assert
    out = capsys.readouterr().out
    assert "downloaded 2, already complete 1, failed 2" in out
    assert "KIC 103: LookupError: not in the bucket" in out
    assert "KIC 104: HTTPError: HTTP 503" in out


def test_shortens_a_long_list_of_failed_stars(script, capsys):
    # Arrange: e.g. the network went down for the last 30 stars.
    script.result = DownloadResult(
        0, 0, {kepid: "ConnectionError: no network" for kepid in range(1, 31)}
    )

    # Act
    script.main([])

    # Assert
    out = capsys.readouterr().out
    shown = script.module.MAX_FAILURES_SHOWN
    assert out.count("ConnectionError: no network") == shown
    assert f"... and {30 - shown} more" in out
