"""Tests for exoplanet_finder.download_data.download.

Only the test marked ``slow`` touches the network: NASA's archive, MAST,
FITS reading and the waits between retries are otherwise replaced with small
fakes. Run the slow test with ``uv run pytest -m slow``.
"""

from pathlib import Path

import lightkurve as lk
import numpy as np
import pandas as pd
import pytest
import requests
from astropy.utils.masked import Masked
from lightkurve.utils import LightkurveError

from exoplanet_finder.download_data import download
from exoplanet_finder.download_data.download import (
    download_lightcurve,
    get_lightcurve,
    is_download_complete,
    load_from_api,
    load_lightcurve_from_disk,
)

FAKE_TAP_URL = "https://archive.invalid/TAP/sync?"


# --------------------------------------------------------- load_from_api()


@pytest.fixture
def fake_archive(monkeypatch):
    """Answer URL reads with a small table and record each requested URL."""
    requested_urls = []
    real_read_csv = pd.read_csv

    def read_csv(source, *args, **kwargs):
        if str(source).startswith("http"):
            requested_urls.append(source)
            return pd.DataFrame({"kepid": [11904151], "koi_period": [0.837]})
        return real_read_csv(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", read_csv)
    return requested_urls


def test_load_from_api_reads_existing_file_without_downloading(tmp_path, fake_archive):
    # Arrange
    cache = tmp_path / "koi.csv"
    pd.DataFrame({"kepid": [1, 2]}).to_csv(cache, index=False)

    # Act
    table = load_from_api(FAKE_TAP_URL, "select kepid from cumulative", cache)

    # Assert
    assert table["kepid"].tolist() == [1, 2]
    assert fake_archive == []


def test_load_from_api_downloads_saves_and_then_reuses_the_file(tmp_path, fake_archive):
    # Arrange
    cache = tmp_path / "koi.csv"
    query = "select kepid, koi_period from cumulative"

    # Act: the first call downloads; the second (with a str path) reads the file.
    first = load_from_api(FAKE_TAP_URL, query, cache)
    second = load_from_api(FAKE_TAP_URL, query, str(cache))

    # Assert
    assert fake_archive == [
        FAKE_TAP_URL + "query=select+kepid%2C+koi_period+from+cumulative&format=csv"
    ]
    assert cache.is_file()
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------- _delete_downloaded_files()


class FakeSearch:
    """Stands in for lk.SearchResult: a table of rows plus download_all()."""

    def __init__(self, rows, download_result=None, download_error=None):
        self.table = rows
        self.download_result = download_result
        self.download_error = download_error
        self.download_dir = None

    def download_all(self, download_dir):
        self.download_dir = download_dir
        if self.download_error is not None:
            raise self.download_error
        return self.download_result


def make_download_folder(base, obs_id):
    folder = base / "mastDownload" / "Kepler" / obs_id
    folder.mkdir(parents=True)
    (folder / "lightcurve.fits").write_text("partial download")
    return folder


def test_delete_downloaded_files_removes_only_this_searchs_folders(tmp_path):
    # Arrange
    q1 = make_download_folder(tmp_path, "kplr001_q1")
    q2 = make_download_folder(tmp_path, "kplr001_q2")
    other_star = make_download_folder(tmp_path, "kplr002_q1")
    search = FakeSearch(
        [
            {"obs_collection": "Kepler", "obs_id": "kplr001_q1"},
            {"obs_collection": "Kepler", "obs_id": "kplr001_q2"},
            {"obs_collection": "Kepler", "obs_id": "never_downloaded"},
        ]
    )

    # Act
    download._delete_downloaded_files(search, tmp_path)

    # Assert
    assert not q1.exists()
    assert not q2.exists()
    assert (other_star / "lightcurve.fits").is_file()


# ------------------------------------------------- _search_and_download()


def test_search_and_download_asks_mast_for_kepler_long_cadence(monkeypatch, tmp_path):
    # Arrange
    search = FakeSearch([], download_result="quarters")
    calls = []

    def search_lightcurve(target, **kwargs):
        calls.append((target, kwargs))
        return search

    monkeypatch.setattr(lk, "search_lightcurve", search_lightcurve)

    # Act
    result = download._search_and_download(11904151, tmp_path)

    # Assert
    assert result == "quarters"
    assert calls == [
        ("KIC 11904151", {"mission": "Kepler", "author": "Kepler", "cadence": "long"})
    ]
    assert search.download_dir == str(tmp_path)


def test_search_and_download_deletes_partial_files_and_reraises(monkeypatch, tmp_path):
    # Arrange
    partial = make_download_folder(tmp_path, "kplr001_q1")
    search = FakeSearch(
        [{"obs_collection": "Kepler", "obs_id": "kplr001_q1"}],
        download_error=LightkurveError("file may be corrupt"),
    )
    monkeypatch.setattr(lk, "search_lightcurve", lambda *args, **kwargs: search)

    # Act / Assert
    with pytest.raises(LightkurveError):
        download._search_and_download(1, tmp_path)
    assert not partial.exists()


# ------------------------------------------------ _download_with_retries()


@pytest.fixture
def waits(monkeypatch):
    """Record the requested sleep times instead of actually sleeping."""
    recorded = []
    monkeypatch.setattr(download.time, "sleep", recorded.append)
    return recorded


def fake_attempts(monkeypatch, outcomes):
    """Make _search_and_download raise or return each outcome in turn."""
    attempts = []

    def search_and_download(kepid, path):
        attempts.append(kepid)
        outcome = outcomes[len(attempts) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(download, "_search_and_download", search_and_download)
    return attempts


def test_download_with_retries_retries_network_errors_then_succeeds(monkeypatch, waits):
    # Arrange
    outcomes = [
        requests.exceptions.ConnectionError(),
        requests.exceptions.Timeout(),
        "quarters",
    ]
    attempts = fake_attempts(monkeypatch, outcomes)

    # Act
    result = download._download_with_retries(1, "unused")

    # Assert: waits grow with each attempt (5 s, then 10 s).
    assert result == "quarters"
    assert len(attempts) == 3
    assert waits == [download.RETRY_WAIT_SECONDS * 1, download.RETRY_WAIT_SECONDS * 2]


def test_download_with_retries_gives_up_after_max_attempts(monkeypatch, waits):
    # Arrange
    outcomes = [requests.exceptions.ConnectionError()] * download.MAX_ATTEMPTS
    attempts = fake_attempts(monkeypatch, outcomes)

    # Act / Assert
    with pytest.raises(requests.exceptions.ConnectionError):
        download._download_with_retries(1, "unused")
    assert len(attempts) == download.MAX_ATTEMPTS
    assert len(waits) == download.MAX_ATTEMPTS - 1


def test_download_with_retries_does_not_retry_other_errors(monkeypatch, waits):
    # Arrange
    attempts = fake_attempts(monkeypatch, [LightkurveError("corrupt"), "never reached"])

    # Act / Assert
    with pytest.raises(LightkurveError):
        download._download_with_retries(1, "unused")
    assert len(attempts) == 1
    assert waits == []


# ---------------------------------------------------- download_lightcurve()


def two_quarters():
    """Two fake quarters at very different brightness, one with an extra column."""
    quarter_1 = lk.LightCurve(
        time=np.arange(0.0, 1.0, 0.1), flux=np.full(10, 100.0), flux_err=np.full(10, 1.0)
    )
    quarter_1["centroid_col"] = np.zeros(10)
    quarter_2 = lk.LightCurve(
        time=np.arange(1.0, 2.0, 0.1), flux=np.full(10, 200.0), flux_err=np.full(10, 2.0)
    )
    return lk.LightCurveCollection([quarter_1, quarter_2])


def marker(directory, kepid):
    return Path(directory) / "complete" / str(kepid)


def test_download_lightcurve_raises_lookup_error_when_nothing_is_found(monkeypatch, tmp_path):
    # Arrange
    monkeypatch.setattr(download, "_download_with_retries", lambda kepid, path: None)

    # Act / Assert
    with pytest.raises(LookupError, match="KIC 42"):
        download_lightcurve(42, tmp_path)
    assert not marker(tmp_path, 42).exists()


def test_download_lightcurve_stitches_normalized_quarters_and_keeps_three_columns(
    monkeypatch, tmp_path
):
    # Arrange
    monkeypatch.setattr(download, "_download_with_retries", lambda kepid, path: two_quarters())

    # Act
    lc = download_lightcurve(1, tmp_path)

    # Assert
    assert len(lc) == 20
    np.testing.assert_allclose(lc.flux.value, 1.0)
    np.testing.assert_allclose(lc.flux_err.value, 0.01)
    assert set(lc.colnames) == {"time", "flux", "flux_err"}


def test_download_lightcurve_writes_marker_after_success(monkeypatch, tmp_path):
    # Arrange
    monkeypatch.setattr(download, "_download_with_retries", lambda kepid, path: two_quarters())

    # Act
    download_lightcurve(11904151, tmp_path)

    # Assert
    assert marker(tmp_path, 11904151).is_file()


def test_download_lightcurve_writes_no_marker_when_download_fails(monkeypatch, tmp_path):
    # Arrange
    def fail(kepid, path):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(download, "_download_with_retries", fail)

    # Act / Assert
    with pytest.raises(requests.exceptions.ConnectionError):
        download_lightcurve(7, tmp_path)
    assert not marker(tmp_path, 7).exists()


def test_download_lightcurve_writes_no_marker_when_stitching_fails(monkeypatch, tmp_path):
    # Arrange: the download "succeeds" but the quarters can't be joined.
    class UnstitchableQuarters:
        def stitch(self):
            raise ValueError("quarters can't be joined")

    monkeypatch.setattr(download, "_download_with_retries", lambda kepid, path: UnstitchableQuarters())

    # Act / Assert
    with pytest.raises(ValueError):
        download_lightcurve(7, tmp_path)
    assert not marker(tmp_path, 7).exists()


# --------------------------------------------------- is_download_complete()


def test_is_download_complete_only_when_this_stars_marker_exists(tmp_path):
    # Arrange
    assert is_download_complete(5, tmp_path) is False
    marker(tmp_path, 5).parent.mkdir()
    marker(tmp_path, 5).touch()

    # Act / Assert: also accepts the folder as a str.
    assert is_download_complete(5, tmp_path) is True
    assert is_download_complete(5, str(tmp_path)) is True
    assert is_download_complete(6, tmp_path) is False


# ---------------------------------------------- load_lightcurve_from_disk()


def make_fits_placeholder(directory, kepid, stamp, suffix="_llc.fits"):
    """Create an empty file where lightkurve would have saved a quarter."""
    folder = Path(directory) / "mastDownload" / "Kepler" / f"kplr{kepid:09d}_lc_Q111"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"kplr{kepid:09d}-{stamp}{suffix}"
    path.write_text("placeholder")
    return path


@pytest.fixture
def fake_fits_reader(monkeypatch):
    """Replace lk.read: each file read gives a quarter at its own brightness."""
    read_names = []

    def read(path, *args, **kwargs):
        read_names.append(Path(path).name)
        number = len(read_names)
        quarter = lk.LightCurve(
            time=np.arange(number, number + 0.5, 0.1),
            flux=np.full(5, 100.0 * number),
            flux_err=np.full(5, 1.0),
        )
        quarter["centroid_col"] = np.zeros(5)
        return quarter

    monkeypatch.setattr(lk, "read", read)
    return read_names


def test_load_lightcurve_from_disk_reads_only_this_stars_long_cadence_files(
    tmp_path, fake_fits_reader
):
    # Arrange: 3 quarters of this star, plus a file of another star and a
    # short-cadence file of this star, which must both be ignored.
    wanted = [
        make_fits_placeholder(tmp_path, 10797460, stamp).name
        for stamp in ("2009166043257", "2009259160929", "2009350155506")
    ]
    make_fits_placeholder(tmp_path, 10848459, "2009166043257")
    make_fits_placeholder(tmp_path, 10797460, "2009166043257", suffix="_slc.fits")

    # Act
    lc = load_lightcurve_from_disk(10797460, tmp_path)

    # Assert
    assert sorted(fake_fits_reader) == sorted(wanted)
    assert len(lc) == 15
    np.testing.assert_allclose(lc.flux.value, 1.0)
    assert set(lc.colnames) == {"time", "flux", "flux_err"}


def test_load_lightcurve_from_disk_raises_when_files_are_missing(tmp_path, fake_fits_reader):
    # Arrange: the marker says "complete" but the files were deleted.
    marker(tmp_path, 42).parent.mkdir()
    marker(tmp_path, 42).touch()

    # Act / Assert
    with pytest.raises(FileNotFoundError):
        load_lightcurve_from_disk(42, tmp_path)


# --------------------------------------------------------- get_lightcurve()


def tiny_lightcurve(level, mask=None):
    """Four points at flux ``level``; ``mask`` marks points as bad (masked)."""
    flux, flux_err = np.full(4, float(level)), np.full(4, 0.01)
    if mask is not None:
        flux, flux_err = Masked(flux, mask=mask), Masked(flux_err, mask=mask)
    return lk.LightCurve(time=np.arange(4.0), flux=flux, flux_err=flux_err)


@pytest.fixture
def fake_sources(monkeypatch):
    """Replace both ways of getting a light curve and record which one ran.

    The disk returns flux 1.0, the download flux 2.0, so the result shows
    where it came from.
    """
    used = []

    def from_disk(*args, **kwargs):
        used.append("disk")
        return tiny_lightcurve(1.0)

    def from_download(*args, **kwargs):
        used.append("download")
        return tiny_lightcurve(2.0)

    monkeypatch.setattr(download, "load_lightcurve_from_disk", from_disk)
    monkeypatch.setattr(download, "download_lightcurve", from_download)
    return used


def test_get_lightcurve_loads_from_disk_when_download_is_complete(tmp_path, fake_sources):
    # Arrange
    marker(tmp_path, 5).parent.mkdir()
    marker(tmp_path, 5).touch()

    # Act
    result = get_lightcurve(5, tmp_path)

    # Assert
    np.testing.assert_array_equal(result.flux.value, 1.0)
    assert fake_sources == ["disk"]


def test_get_lightcurve_downloads_when_download_is_not_complete(tmp_path, fake_sources):
    # Act
    result = get_lightcurve(5, tmp_path)

    # Assert
    np.testing.assert_array_equal(result.flux.value, 2.0)
    assert fake_sources == ["download"]


@pytest.mark.parametrize("complete", [True, False], ids=["from-disk", "downloaded"])
def test_get_lightcurve_turns_masked_values_into_nan(tmp_path, monkeypatch, complete):
    # Arrange: lightkurve marks bad measurements as "masked" instead of NaN;
    # here the 2nd point is masked, whichever way the light curve arrives.
    mask = [False, True, False, False]
    monkeypatch.setattr(download, "load_lightcurve_from_disk", lambda *a, **k: tiny_lightcurve(1.0, mask))
    monkeypatch.setattr(download, "download_lightcurve", lambda *a, **k: tiny_lightcurve(1.0, mask))
    if complete:
        marker(tmp_path, 5).parent.mkdir()
        marker(tmp_path, 5).touch()

    # Act
    lc = get_lightcurve(5, tmp_path)

    # Assert: plain numbers, NaN where the mask was, everything else unchanged.
    assert not isinstance(lc.flux.value, Masked)
    assert not isinstance(lc.flux_err.value, Masked)
    np.testing.assert_array_equal(lc.flux.value, [1.0, np.nan, 1.0, 1.0])
    np.testing.assert_array_equal(lc.flux_err.value, [0.01, np.nan, 0.01, 0.01])
    np.testing.assert_array_equal(lc.time.value, np.arange(4.0))
    assert not isinstance(lc.time.value, Masked)


def test_get_lightcurve_result_works_with_the_transit_mask(tmp_path, monkeypatch):
    # Arrange: flatten_lightcurve() starts with create_transit_mask(), which
    # fails ("cannot write to unmasked output") if any column is still masked.
    monkeypatch.setattr(
        download, "download_lightcurve", lambda *a, **k: tiny_lightcurve(1.0, [False, True, False, False])
    )

    # Act
    lc = get_lightcurve(5, tmp_path)
    in_transit = lc.create_transit_mask(period=2.0, transit_time=0.0, duration=0.2)

    # Assert
    assert in_transit.tolist() == [True, False, True, False]


# ------------------------------------------------- slow: real NASA data


@pytest.mark.slow
def test_loading_from_disk_matches_downloading_for_a_real_star(tmp_path):
    # Arrange / Act: download Kepler-227 (about 20-30 s), then load it back.
    downloaded = download_lightcurve(10797460, tmp_path)
    loaded = load_lightcurve_from_disk(10797460, tmp_path)

    # Assert: same points, regardless of the order the files were read in.
    d_order = np.argsort(downloaded.time.value)
    l_order = np.argsort(loaded.time.value)
    np.testing.assert_array_equal(loaded.time.value[l_order], downloaded.time.value[d_order])
    np.testing.assert_allclose(
        loaded.flux.value[l_order], downloaded.flux.value[d_order], equal_nan=True
    )


@pytest.mark.slow
def test_real_star_goes_through_get_lightcurve_and_build_signal_input(tmp_path):
    # Arrange: Kepler-227's two KOIs (from the KOI table). Downloads the star
    # (about 20-40 s) and builds K00752.01's CNN input the way build_dataset() does.
    from exoplanet_finder.data_preparation.signal_input import build_signal_input

    star_kois = pd.DataFrame(
        {
            "kepoi_name": ["K00752.01", "K00752.02"],
            "kepid": [10797460, 10797460],
            "koi_period": [9.488036, 54.418383],
            "koi_time0bk": [170.53875, 162.51384],
            "koi_duration_days": [2.9575 / 24, 4.5070 / 24],
        }
    )

    # Act
    lc = get_lightcurve(10797460, tmp_path)
    flags, channels = build_signal_input(
        star_kois.iloc[0], star_kois, lc, n_bins=200, n_durations=2.0
    )

    # Assert: real data in every channel, and the ~600 ppm dip in odd and even.
    np.testing.assert_array_equal(flags, [0.0, 0.0, 0.0])
    assert not np.isnan(channels).any()
    for channel in channels[:2]:
        assert 400e-6 < 1.0 - np.median(channel[90:110]) < 800e-6
