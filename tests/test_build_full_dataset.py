"""Tests for scripts/build_full_dataset.py.

The script isn't part of the package, so it is loaded from its file. Its
output paths, ``LIGHT_CURVES_DIR`` and ``load_from_api`` are pointed at
pytest's temporary folder and a small fake KOI table, and the light curves
and ``build_signal_input()`` are replaced by the fake pipeline from
test_build_dataset.py, so nothing touches the network or the real data.
"""

import importlib.util
from pathlib import Path

import h5py
import pytest
from test_build_dataset import ALL_TRAINING, FakePipeline, make_koi_table

from exoplanet_finder.dataset import build

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


class FlakyPipeline(FakePipeline):
    """A fake pipeline whose stars in ``fail_once`` fail only on the first try."""

    def __init__(self):
        super().__init__()
        self.fail_once = set()

    def get_lightcurve(self, kepid, path):
        if kepid in self.fail_once:
            self.fail_once.remove(kepid)
            raise TimeoutError(f"MAST did not answer for KIC {kepid}")
        return super().get_lightcurve(kepid, path)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Load the script with fakes; return (call main, pipeline, output paths)."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))  # for `from build_subset import ...`
    spec = importlib.util.spec_from_file_location(
        "build_full_dataset", SCRIPTS_DIR / "build_full_dataset.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    paths = {"h5": tmp_path / "dataset" / "dataset.h5", "log": tmp_path / "dataset" / "failures.csv"}
    monkeypatch.setattr(script, "H5_PATH", paths["h5"])
    monkeypatch.setattr(script, "LOG_PATH", paths["log"])
    monkeypatch.setattr(script, "LIGHT_CURVES_DIR", tmp_path / "light_curves")
    monkeypatch.setattr(script, "load_from_api", lambda *args, **kwargs: make_koi_table())

    pipeline = FlakyPipeline()
    monkeypatch.setattr(build, "get_lightcurve", pipeline.get_lightcurve)
    monkeypatch.setattr(build, "build_signal_input", pipeline.build_signal_input)
    return script.main, pipeline, paths


def saved_names_and_settings(h5_path):
    with h5py.File(h5_path, "r") as f:
        return list(f["kepoi_name"].asstr()[()]), dict(f.attrs)


def test_builds_every_training_koi_with_the_final_settings(run):
    # Arrange
    main, _, paths = run

    # Act
    main([])

    # Assert: all CONFIRMED / FALSE POSITIVE KOIs, none of the CANDIDATEs.
    names, settings = saved_names_and_settings(paths["h5"])
    assert names == ALL_TRAINING
    assert settings["n_bins"] == 100
    assert settings["n_durations"] == 2.0


def test_uses_the_settings_given_on_the_command_line(run):
    # Arrange
    main, _, paths = run

    # Act
    main(["--n-bins", "8", "--n-durations", "3"])

    # Assert
    _, settings = saved_names_and_settings(paths["h5"])
    assert settings["n_bins"] == 8
    assert settings["n_durations"] == 3.0


def test_running_again_after_an_interruption_continues_without_duplicates(run):
    # Arrange: Ctrl+C while building K00003.01.
    main, pipeline, paths = run
    pipeline.interrupt_on = "K00003.01"
    with pytest.raises(KeyboardInterrupt):
        main([])

    # Act: the same command again.
    pipeline.interrupt_on = None
    main([])

    # Assert
    names, _ = saved_names_and_settings(paths["h5"])
    assert names == ALL_TRAINING


def test_gives_logged_failures_one_more_try(run):
    # Arrange: star 102 times out once, then works.
    main, pipeline, paths = run
    pipeline.fail_once = {102}

    # Act
    main([])

    # Assert: K00002.01 failed in the main pass, then was saved by the retry.
    names, _ = saved_names_and_settings(paths["h5"])
    assert sorted(names) == ALL_TRAINING
    assert pipeline.built.count("K00002.01") == 1
    assert paths["log"].read_text().count("K00002.01") == 1


def test_prints_a_summary_of_the_file(run, capsys):
    # Arrange
    main, _, _ = run

    # Act
    main([])

    # Assert
    out = capsys.readouterr().out
    assert "main pass: saved 4, failed 0" in out
    assert "retry pass: saved 0, failed 0" in out
    assert "file: 4 rows" in out
    assert "filled channels" in out


def test_has_no_option_that_deletes_the_dataset(run):
    # Arrange
    main, _, _ = run

    # Act / Assert: argparse rejects an unknown option and exits.
    with pytest.raises(SystemExit):
        main(["--fresh"])
