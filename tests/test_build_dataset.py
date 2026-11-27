"""Tests for exoplanet_finder.dataset.build.

Light curves and build_signal_input() are replaced with a small fake
pipeline, so these tests are fast and never touch the network. Files go
to pytest's temporary folder.
"""

import csv
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
import pytest
from lightkurve.utils import LightkurveError

from exoplanet_finder.dataset import build
from exoplanet_finder.dataset.build import (
    append_example,
    build_dataset,
    log_failure,
    pop_last_example,
    read_failed_kois,
    retry_failures,
    select_training_kois,
)

N_BINS = 8
N_DURATIONS = 3.0


def make_koi_table():
    """Five KOIs on four stars; star 101 also has a CANDIDATE."""
    rows = [
        ("K00001.01", 101, "CONFIRMED", 3.0, 1.0, 2.4),
        ("K00001.02", 101, "CANDIDATE", 5.0, 2.0, 3.6),
        ("K00002.01", 102, "FALSE POSITIVE", 1.5, 0.5, 1.2),
        ("K00003.01", 103, "CONFIRMED", 10.0, 4.0, 4.8),
        ("K00004.01", 104, "FALSE POSITIVE", 2.0, 1.0, 2.4),
    ]
    columns = ["kepoi_name", "kepid", "koi_disposition", "koi_period", "koi_time0bk", "koi_duration"]
    return pd.DataFrame(rows, columns=columns)


def read_dataset(h5_path):
    """Read the whole HDF5 file into plain Python/numpy values."""
    with h5py.File(h5_path, "r") as f:
        return {
            "channels": f["channels"][()],
            "flags": f["flags"][()],
            "label": f["label"][()],
            "kepid": f["kepid"][()],
            "kepoi_name": list(f["kepoi_name"].asstr()[()]),
            "attrs": dict(f.attrs),
            "dtypes": {name: f[name].dtype for name in ("channels", "flags", "label", "kepid")},
            "lengths": {name: f[name].shape[0] for name in f.keys()},
        }


def save(h5_path, name, kepid=101, label=1, value=1.0, n_bins=N_BINS, n_durations=N_DURATIONS):
    append_example(
        h5_path, name, kepid, label, np.zeros(3), np.full((3, n_bins), value), n_bins, n_durations
    )


def read_log(log_path):
    with open(log_path, newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------- select_training_kois()


def test_select_training_kois_keeps_confirmed_and_false_positives_in_order():
    # Act
    kois = select_training_kois(make_koi_table())

    # Assert
    assert kois["kepoi_name"].tolist() == ["K00001.01", "K00002.01", "K00003.01", "K00004.01"]
    assert kois["label"].tolist() == [1, 0, 1, 0]
    assert kois.index.tolist() == [0, 1, 2, 3]


def test_select_training_kois_adds_duration_in_days_and_leaves_input_unchanged():
    # Arrange
    table = make_koi_table()
    original = table.copy()

    # Act
    kois = select_training_kois(table)

    # Assert: 2.4 h = 0.1 d, 1.2 h = 0.05 d, 4.8 h = 0.2 d.
    np.testing.assert_allclose(kois["koi_duration_days"], [0.1, 0.05, 0.2, 0.1])
    pd.testing.assert_frame_equal(table, original)


# ------------------------------------------------------------ log_failure()


def test_log_failure_writes_header_once_and_one_line_per_failure(tmp_path):
    # Arrange
    log_path = tmp_path / "failures.csv"

    # Act
    log_failure(log_path, "K00002.01", 102, LookupError("No Kepler long-cadence light curves for KIC 102"))
    log_failure(log_path, "K00004.01", 104, TimeoutError("MAST did not answer"))

    # Assert
    rows = read_log(log_path)
    assert list(rows[0].keys()) == ["time", "kepoi_name", "kepid", "error_type", "message"]
    assert [(r["kepoi_name"], r["kepid"], r["error_type"]) for r in rows] == [
        ("K00002.01", "102", "LookupError"),
        ("K00004.01", "104", "TimeoutError"),
    ]
    assert rows[0]["message"] == "No Kepler long-cadence light curves for KIC 102"
    datetime.fromisoformat(rows[0]["time"])  # raises if not an ISO 8601 time


def test_log_failure_keeps_messages_with_commas_quotes_and_line_breaks(tmp_path):
    # Arrange
    log_path = tmp_path / "failures.csv"
    message = 'bad, worse\n"worst"'

    # Act
    log_failure(log_path, "K00002.01", 102, ValueError(message))

    # Assert
    assert read_log(log_path)[0]["message"] == message


# --------------------------------------------------------- append_example()


def test_append_example_creates_file_and_grows_one_row_per_call(tmp_path):
    # Arrange
    h5_path = tmp_path / "dataset.h5"

    # Act
    save(h5_path, "K00001.01", kepid=101, label=1, value=0.99)
    save(h5_path, "K00002.01", kepid=102, label=0, value=0.98)

    # Assert
    data = read_dataset(h5_path)
    assert data["channels"].shape == (2, 3, N_BINS)
    assert data["flags"].shape == (2, 3)
    assert data["label"].tolist() == [1, 0]
    assert data["kepid"].tolist() == [101, 102]
    assert data["kepoi_name"] == ["K00001.01", "K00002.01"]
    np.testing.assert_allclose(data["channels"][1], 0.98, rtol=1e-6)
    assert data["attrs"]["n_bins"] == N_BINS
    assert data["attrs"]["n_durations"] == N_DURATIONS


def test_append_example_stores_compact_number_types(tmp_path):
    # Arrange
    h5_path = tmp_path / "dataset.h5"

    # Act
    save(h5_path, "K00001.01")

    # Assert
    assert read_dataset(h5_path)["dtypes"] == {
        "channels": np.float32,
        "flags": np.float32,
        "label": np.int8,
        "kepid": np.int64,
    }


@pytest.mark.parametrize(
    ("n_bins", "n_durations"),
    [pytest.param(10, N_DURATIONS, id="other-n_bins"), pytest.param(N_BINS, 2.0, id="other-n_durations")],
)
def test_append_example_rejects_other_settings_and_writes_nothing(tmp_path, n_bins, n_durations):
    # Arrange
    h5_path = tmp_path / "dataset.h5"
    save(h5_path, "K00001.01")

    # Act / Assert
    with pytest.raises(ValueError):
        save(h5_path, "K00002.01", n_bins=n_bins, n_durations=n_durations)
    assert read_dataset(h5_path)["kepoi_name"] == ["K00001.01"]


def test_append_example_rejects_wrong_shapes(tmp_path):
    # Arrange
    h5_path = tmp_path / "dataset.h5"

    # Act / Assert
    with pytest.raises(ValueError):
        append_example(h5_path, "K1", 1, 1, np.zeros(3), np.ones((2, N_BINS)), N_BINS, N_DURATIONS)
    with pytest.raises(ValueError):
        append_example(h5_path, "K1", 1, 1, np.zeros(2), np.ones((3, N_BINS)), N_BINS, N_DURATIONS)


# ------------------------------------------------------- pop_last_example()


def test_pop_last_example_returns_none_without_a_file(tmp_path):
    assert pop_last_example(tmp_path / "missing.h5") is None


def test_pop_last_example_removes_and_returns_the_last_row(tmp_path):
    # Arrange
    h5_path = tmp_path / "dataset.h5"
    for name in ("K00001.01", "K00002.01", "K00003.01"):
        save(h5_path, name)

    # Act
    popped = pop_last_example(h5_path)

    # Assert
    assert popped == "K00003.01"
    data = read_dataset(h5_path)
    assert data["kepoi_name"] == ["K00001.01", "K00002.01"]
    assert set(data["lengths"].values()) == {2}


def test_pop_last_example_returns_none_once_the_file_is_empty(tmp_path):
    # Arrange
    h5_path = tmp_path / "dataset.h5"
    save(h5_path, "K00001.01")

    # Act / Assert
    assert pop_last_example(h5_path) == "K00001.01"
    assert pop_last_example(h5_path) is None


@pytest.mark.parametrize("grown", ["channels", "kepoi_name"])
def test_pop_last_example_first_cuts_a_half_written_row(tmp_path, grown):
    # Arrange: simulate a crash after one dataset grew to 4 rows but before
    # the others did.
    h5_path = tmp_path / "dataset.h5"
    for name in ("K00001.01", "K00002.01", "K00003.01"):
        save(h5_path, name)
    with h5py.File(h5_path, "a") as f:
        f[grown].resize(4, axis=0)

    # Act
    popped = pop_last_example(h5_path)

    # Assert: the half row is gone and the last complete row was popped.
    assert popped == "K00003.01"
    assert set(read_dataset(h5_path)["lengths"].values()) == {2}


# ------------------------------------------------------- read_failed_kois()


def test_read_failed_kois_without_a_log_is_empty(tmp_path):
    assert read_failed_kois(tmp_path / "failures.csv", tmp_path / "dataset.h5") == []


def test_read_failed_kois_lists_unsaved_failures_once_in_order(tmp_path):
    # Arrange: K1 failed twice, K3 failed but was saved later.
    log_path, h5_path = tmp_path / "failures.csv", tmp_path / "dataset.h5"
    for name in ("K00001.01", "K00002.01", "K00001.01", "K00003.01"):
        log_failure(log_path, name, 1, RuntimeError("boom"))
    save(h5_path, "K00003.01")

    # Act / Assert
    assert read_failed_kois(log_path, h5_path) == ["K00001.01", "K00002.01"]


def test_read_failed_kois_works_before_anything_is_saved(tmp_path):
    # Arrange
    log_path = tmp_path / "failures.csv"
    log_failure(log_path, "K00002.01", 102, RuntimeError("boom"))

    # Act / Assert
    assert read_failed_kois(log_path, tmp_path / "missing.h5") == ["K00002.01"]


# ------------------------------------------ build_dataset(), retry_failures()


class FakePipeline:
    """Stands in for get_lightcurve() and build_signal_input()."""

    def __init__(self):
        self.failing_kepids = set()
        self.interrupt_on = None
        self.disguised_interrupt_kepid = None
        self.built = []
        self.star_kois_seen = {}

    def get_lightcurve(self, kepid, path):
        if kepid in self.failing_kepids:
            raise LookupError(f"No Kepler long-cadence light curves for KIC {kepid}")
        if kepid == self.disguised_interrupt_kepid:
            # What lk.read() does with Ctrl+C: it catches every exception.
            try:
                raise KeyboardInterrupt
            except BaseException as exc:
                raise LightkurveError(
                    "Error in reading Data product kplr.fits of type KeplerLightCurve .\n"
                    "This file may be corrupt due to an interrupted download."
                ) from exc
        return f"light curve of KIC {kepid}"

    def build_signal_input(self, koi, star_kois, light_curve, n_bins, n_durations):
        if koi["kepoi_name"] == self.interrupt_on:
            raise KeyboardInterrupt
        self.built.append(koi["kepoi_name"])
        self.star_kois_seen[koi["kepoi_name"]] = sorted(star_kois["kepoi_name"])
        return np.zeros(3), np.full((3, n_bins), 1.0 + koi["kepid"] / 1000)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Fake pipeline, the KOI tables, and a function that runs a step."""
    pipeline = FakePipeline()
    monkeypatch.setattr(build, "get_lightcurve", pipeline.get_lightcurve)
    monkeypatch.setattr(build, "build_signal_input", pipeline.build_signal_input)
    table = make_koi_table()
    all_kois = table.assign(koi_duration_days=table["koi_duration"] / 24)
    kois = select_training_kois(table)
    paths = {"h5": tmp_path / "dataset.h5", "log": tmp_path / "failures.csv"}

    def run(step, training_kois=None, n_bins=N_BINS):
        return step(
            kois if training_kois is None else training_kois,
            all_kois, paths["h5"], paths["log"], tmp_path / "light_curves", n_bins, N_DURATIONS,
        )

    return pipeline, kois, paths, run


ALL_TRAINING = ["K00001.01", "K00002.01", "K00003.01", "K00004.01"]


def test_build_dataset_saves_every_training_koi_in_order(setup):
    # Arrange
    _, _, paths, run = setup

    # Act
    counts = run(build_dataset)

    # Assert
    data = read_dataset(paths["h5"])
    assert counts == (4, 0)
    assert data["kepoi_name"] == ALL_TRAINING
    assert data["label"].tolist() == [1, 0, 1, 0]
    assert data["kepid"].tolist() == [101, 102, 103, 104]
    np.testing.assert_allclose(data["channels"][2], 1.103, rtol=1e-6)


def test_build_dataset_masks_with_all_kois_of_the_star_including_candidates(setup):
    # Arrange
    pipeline, _, _, run = setup

    # Act
    run(build_dataset)

    # Assert: star 101's CANDIDATE is passed along for the flatten masks.
    assert pipeline.star_kois_seen["K00001.01"] == ["K00001.01", "K00001.02"]


def test_build_dataset_logs_failures_and_continues(setup):
    # Arrange
    pipeline, _, paths, run = setup
    pipeline.failing_kepids = {102}

    # Act
    counts = run(build_dataset)

    # Assert
    assert counts == (3, 1)
    assert read_dataset(paths["h5"])["kepoi_name"] == ["K00001.01", "K00003.01", "K00004.01"]
    logged = read_log(paths["log"])
    assert [(r["kepoi_name"], r["error_type"]) for r in logged] == [("K00002.01", "LookupError")]


def test_build_dataset_resumes_after_interruption_without_duplicates(setup):
    # Arrange: Ctrl+C while building K00003.01.
    pipeline, _, paths, run = setup
    pipeline.interrupt_on = "K00003.01"
    with pytest.raises(KeyboardInterrupt):
        run(build_dataset)
    assert read_dataset(paths["h5"])["kepoi_name"] == ["K00001.01", "K00002.01"]

    # Act: start again.
    pipeline.interrupt_on = None
    run(build_dataset)

    # Assert: every KOI exactly once, and the last saved row was redone.
    assert read_dataset(paths["h5"])["kepoi_name"] == ALL_TRAINING
    assert pipeline.built.count("K00002.01") == 2
    assert pipeline.built.count("K00001.01") == 1


def test_build_dataset_after_a_subset_run_into_the_same_file_adds_the_rest(setup):
    # Arrange: a subset run with the last two KOIs only.
    _, kois, paths, run = setup
    run(build_dataset, training_kois=kois.iloc[2:])

    # Act: the full run into the same file.
    run(build_dataset)

    # Assert: nothing before the subset's last KOI was skipped.
    assert sorted(read_dataset(paths["h5"])["kepoi_name"]) == ALL_TRAINING


def test_build_dataset_refuses_a_file_built_with_other_settings(setup):
    # Arrange
    _, kois, paths, run = setup
    run(build_dataset, training_kois=kois.iloc[:2])

    # Act / Assert: nothing is popped or added.
    with pytest.raises(ValueError):
        run(build_dataset, n_bins=N_BINS + 2)
    assert read_dataset(paths["h5"])["kepoi_name"] == ["K00001.01", "K00002.01"]


def test_build_dataset_stops_on_ctrl_c_that_lightkurve_reports_as_a_corrupt_file(setup):
    # Arrange: Ctrl+C while lk.read() reads star 103's files.
    pipeline, _, paths, run = setup
    pipeline.disguised_interrupt_kepid = 103

    # Act / Assert: the build stops instead of logging a "corrupt file" and going on.
    with pytest.raises(KeyboardInterrupt):
        run(build_dataset)
    assert read_dataset(paths["h5"])["kepoi_name"] == ["K00001.01", "K00002.01"]
    assert not paths["log"].exists()


def test_retry_failures_stops_on_ctrl_c_that_lightkurve_reports_as_a_corrupt_file(setup):
    # Arrange: star 102 failed in the main run; Ctrl+C arrives during its retry.
    pipeline, _, paths, run = setup
    pipeline.failing_kepids = {102}
    run(build_dataset)
    pipeline.failing_kepids = set()
    pipeline.disguised_interrupt_kepid = 102

    # Act / Assert: no second log row, the KOI stays a failure to retry later.
    with pytest.raises(KeyboardInterrupt):
        run(retry_failures)
    assert [r["kepoi_name"] for r in read_log(paths["log"])] == ["K00002.01"]
    assert read_failed_kois(paths["log"], paths["h5"]) == ["K00002.01"]


def test_retry_failures_processes_only_logged_failures(setup):
    # Arrange: two stars fail in the main run, then start working.
    pipeline, _, paths, run = setup
    pipeline.failing_kepids = {102, 104}
    run(build_dataset)
    pipeline.failing_kepids = set()
    pipeline.built.clear()

    # Act
    counts = run(retry_failures)

    # Assert
    assert counts == (2, 0)
    assert pipeline.built == ["K00002.01", "K00004.01"]
    assert sorted(read_dataset(paths["h5"])["kepoi_name"]) == ALL_TRAINING
    assert read_failed_kois(paths["log"], paths["h5"]) == []


def test_retry_failures_logs_kois_that_fail_again(setup):
    # Arrange
    pipeline, _, paths, run = setup
    pipeline.failing_kepids = {102}
    run(build_dataset)

    # Act
    counts = run(retry_failures)

    # Assert
    assert counts == (0, 1)
    assert [r["kepoi_name"] for r in read_log(paths["log"])] == ["K00002.01", "K00002.01"]


def test_build_dataset_after_retries_adds_no_duplicates(setup):
    # Arrange: main run with a failure, then a successful retry pass. The
    # last saved row is now K00002.01, a KOI from early in the table.
    pipeline, _, paths, run = setup
    pipeline.failing_kepids = {102}
    run(build_dataset)
    pipeline.failing_kepids = set()
    run(retry_failures)

    # Act
    run(build_dataset)

    # Assert
    names = read_dataset(paths["h5"])["kepoi_name"]
    assert sorted(names) == ALL_TRAINING
    assert len(names) == len(set(names))
