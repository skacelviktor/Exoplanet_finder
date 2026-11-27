"""Tests for exoplanet_finder.download_data.s3_download.

MAST's S3 bucket is replaced by ``FakeS3``, a small stand-in for
``requests.Session`` that serves files from a dict, and the waits between
retries are recorded instead of slept. Only the test marked ``slow`` touches
the network; run it with ``uv run pytest -m slow``.
"""

import threading
import time

import numpy as np
import pytest
import requests
from test_download import fake_fits_reader, make_fits_placeholder  # noqa: F401  (fixture)

from exoplanet_finder.download_data import s3_download
from exoplanet_finder.download_data.download import (
    download_lightcurve,
    is_download_complete,
    load_lightcurve_from_disk,
)
from exoplanet_finder.download_data.s3_download import (
    DownloadResult,
    IncompleteDownloadError,
    download_star,
    download_stars,
    list_star_files,
    star_prefix,
)

BUCKET = s3_download.S3_BUCKET_URL
STAMPS = ("2009166043257", "2009259160929", "2009350155506")


def llc_name(kepid, stamp):
    return f"kplr{kepid:09d}-{stamp}_llc.fits"


def llc_key(kepid, stamp):
    return star_prefix(kepid) + llc_name(kepid, stamp)


def star_files(kepid, stamps=STAMPS):
    """One star's files in the bucket: long-cadence quarters and a short-cadence file."""
    files = {llc_key(kepid, stamp): f"{kepid} {stamp} ".encode() * 10 for stamp in stamps}
    files[f"{star_prefix(kepid)}kplr{kepid:09d}-{stamps[0]}_slc.fits"] = b"short cadence"
    return files


def listing_xml(files, prefix):
    """What S3 answers to a list-objects-v2 request for ``prefix``."""
    contents = "".join(
        f"<Contents><Key>{key}</Key><Size>{len(data)}</Size></Contents>"
        for key, data in sorted(files.items())
        if key.startswith(prefix)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<Prefix>{prefix}</Prefix><IsTruncated>false</IsTruncated>{contents}"
        "</ListBucketResult>"
    ).encode()


class FakeResponse:
    def __init__(self, content=b"", status_code=200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class FakeS3:
    """Stand-in for ``requests.Session`` that serves ``files`` (bucket key -> bytes).

    ``first[key]`` lists answers (responses or exceptions to raise) given
    before the real one; a listing's key is its prefix. ``requested``
    records every file key and listing prefix asked for.
    """

    def __init__(self, files, first=None):
        self.files = files
        self.first = {key: list(answers) for key, answers in (first or {}).items()}
        self.requested = []
        self._lock = threading.Lock()

    def get(self, url, params=None, timeout=None):
        assert timeout is not None, "a hung connection must not stop the download forever"
        key = params["prefix"] if params else url.removeprefix(f"{BUCKET}/")
        with self._lock:
            self.requested.append(key)
            planned = self.first.get(key)
            answer = planned.pop(0) if planned else None
        if isinstance(answer, BaseException):
            raise answer
        if answer is not None:
            return answer
        if params:
            assert url == BUCKET and params["list-type"] == "2"
            return FakeResponse(listing_xml(self.files, key))
        if key not in self.files:
            return FakeResponse(b"<Error><Code>NoSuchKey</Code></Error>", 404)
        return FakeResponse(self.files[key])


@pytest.fixture
def waits(monkeypatch):
    """Record the requested sleep times instead of actually sleeping."""
    recorded = []
    monkeypatch.setattr(s3_download.time, "sleep", recorded.append)
    return recorded


def mark_complete(directory, kepid):
    (directory / "complete").mkdir(exist_ok=True)
    (directory / "complete" / str(kepid)).touch()


# ------------------------------------------------------------ star_prefix()


def test_star_prefix_uses_the_first_four_of_the_nine_digit_kepid():
    assert star_prefix(10147276) == "kepler/public/lightcurves/0101/010147276/"
    assert star_prefix(757450) == "kepler/public/lightcurves/0007/000757450/"


# -------------------------------------------------------- list_star_files()


def test_list_star_files_returns_this_stars_long_cadence_files_and_sizes():
    # Arrange: besides the quarters, a short-cadence file and an oddly named
    # file that must not be downloaded.
    files = star_files(101)
    files[f"{star_prefix(101)}notes_llc.fits"] = b"not a quarter"
    session = FakeS3(files)

    # Act
    found = list_star_files(session, 101)

    # Assert
    assert found == [(llc_key(101, stamp), len(files[llc_key(101, stamp)])) for stamp in STAMPS]
    assert session.requested == [star_prefix(101)]


def test_list_star_files_raises_lookup_error_when_the_star_has_no_long_cadence_files():
    # Arrange: only a short-cadence file.
    session = FakeS3({f"{star_prefix(101)}kplr000000101-{STAMPS[0]}_slc.fits": b"x"})

    # Act / Assert
    with pytest.raises(LookupError, match="101"):
        list_star_files(session, 101)


# ----------------------------------------------------------- download_star()


def test_download_star_saves_files_where_load_lightcurve_from_disk_finds_them(
    tmp_path, fake_fits_reader
):
    # Arrange
    files = star_files(101)

    # Act
    downloaded = download_star(FakeS3(files), 101, tmp_path)

    # Assert: marked complete, every quarter read once, only long-cadence
    # files saved (no .part leftovers), with the bucket's bytes.
    assert downloaded is True
    assert is_download_complete(101, tmp_path)
    load_lightcurve_from_disk(101, tmp_path)
    assert sorted(fake_fits_reader) == [llc_name(101, stamp) for stamp in STAMPS]
    saved = {p.name: p.read_bytes() for p in (tmp_path / "mastDownload").rglob("*") if p.is_file()}
    assert saved == {llc_name(101, stamp): files[llc_key(101, stamp)] for stamp in STAMPS}


def test_download_star_skips_a_star_that_is_already_complete(tmp_path):
    # Arrange
    mark_complete(tmp_path, 101)
    session = FakeS3(star_files(101))

    # Act
    downloaded = download_star(session, 101, tmp_path)

    # Assert
    assert downloaded is False
    assert session.requested == []


def test_download_star_replaces_unfinished_files_of_this_star_only(tmp_path, fake_fits_reader):
    # Arrange: star 101 has an interrupted lightkurve download (no marker)
    # and a left-over .part file; star 102 is finished and must stay.
    make_fits_placeholder(tmp_path, 101, STAMPS[0])
    part = (
        tmp_path / "mastDownload" / "Kepler" / "kplr000000101_lc_s3"
        / f"{llc_name(101, STAMPS[1])}.part"
    )
    part.parent.mkdir(parents=True)
    part.write_text("half a file")
    other_star = make_fits_placeholder(tmp_path, 102, STAMPS[0])
    mark_complete(tmp_path, 102)

    # Act
    download_star(FakeS3(star_files(101)), 101, tmp_path)

    # Assert: each quarter of 101 is found exactly once (no duplicates).
    load_lightcurve_from_disk(101, tmp_path)
    assert sorted(fake_fits_reader) == [llc_name(101, stamp) for stamp in STAMPS]
    assert not part.exists()
    assert other_star.read_text() == "placeholder"


def test_download_star_keeps_old_files_when_the_bucket_has_no_such_star(tmp_path):
    # Arrange: an unfinished lightkurve download; the bucket doesn't know the star.
    old = make_fits_placeholder(tmp_path, 101, STAMPS[0])

    # Act / Assert: nothing is deleted before the listing succeeds.
    with pytest.raises(LookupError):
        download_star(FakeS3({}), 101, tmp_path)
    assert old.exists()


def test_download_star_retries_cut_off_files_server_errors_and_dropped_connections(
    tmp_path, waits
):
    # Arrange: the listing fails once; one file arrives cut off, then gets a 503.
    files = star_files(101)
    key = llc_key(101, STAMPS[1])
    session = FakeS3(
        files,
        first={
            star_prefix(101): [requests.ConnectionError("connection reset")],
            key: [FakeResponse(files[key][:5]), FakeResponse(b"", 503)],
        },
    )

    # Act
    downloaded = download_star(session, 101, tmp_path)

    # Assert
    assert downloaded is True
    saved = next((tmp_path / "mastDownload").rglob(llc_name(101, STAMPS[1])))
    assert saved.read_bytes() == files[key]
    wait = s3_download.RETRY_WAIT_SECONDS
    assert waits == [wait, wait, 2 * wait]


def test_download_star_gives_up_after_max_attempts_and_writes_no_marker(tmp_path, waits):
    # Arrange: one file always arrives cut off.
    files = star_files(101)
    key = llc_key(101, STAMPS[1])
    cut_off = FakeResponse(files[key][:5])
    session = FakeS3(files, first={key: [cut_off] * s3_download.MAX_ATTEMPTS})

    # Act / Assert
    with pytest.raises(IncompleteDownloadError):
        download_star(session, 101, tmp_path)
    assert session.requested.count(key) == s3_download.MAX_ATTEMPTS
    assert not is_download_complete(101, tmp_path)
    # Not even the quarters that did arrive stay: if get_lightcurve() later
    # downloads the star with lightkurve, no quarter may be found twice.
    assert list((tmp_path / "mastDownload").rglob("*")) == [
        tmp_path / "mastDownload" / "Kepler"
    ]


def test_download_star_does_not_retry_a_missing_file(tmp_path, waits):
    # Arrange: the bucket lists a file but then answers 404 for it.
    files = star_files(101)
    key = llc_key(101, STAMPS[1])
    session = FakeS3(files, first={key: [FakeResponse(b"", 404)]})

    # Act / Assert
    with pytest.raises(requests.HTTPError):
        download_star(session, 101, tmp_path)
    assert session.requested.count(key) == 1
    assert waits == []
    assert not is_download_complete(101, tmp_path)


# ---------------------------------------------------------- download_stars()


def test_download_stars_counts_downloaded_skipped_and_failed_stars(tmp_path):
    # Arrange: 103 isn't in the bucket, 102 is complete already, 101 is new
    # and appears twice.
    mark_complete(tmp_path, 102)
    session = FakeS3({**star_files(101), **star_files(102)})

    # Act
    result = download_stars([103, 101, 102, 101], tmp_path, workers=4, session=session)

    # Assert: the failure didn't stop the others; 101 was fetched once.
    assert (result.downloaded, result.skipped) == (1, 1)
    assert list(result.failed) == [103]
    assert result.failed[103].startswith("LookupError")
    assert is_download_complete(101, tmp_path)
    assert not is_download_complete(103, tmp_path)
    assert session.requested.count(star_prefix(101)) == 1


def test_download_stars_starts_no_new_star_after_ctrl_c(tmp_path):
    # Arrange: one worker; Ctrl+C arrives while star 102 downloads, and star
    # 103 is slow, so the interrupt is handled before 104 could start.
    class SlowS3(FakeS3):
        def get(self, url, params=None, timeout=None):
            if params and params["prefix"] == star_prefix(103):
                time.sleep(0.3)
            return super().get(url, params, timeout)

    files = {**star_files(101), **star_files(103), **star_files(104)}
    session = SlowS3(files, first={star_prefix(102): [KeyboardInterrupt()]})

    # Act / Assert
    with pytest.raises(KeyboardInterrupt):
        download_stars([101, 102, 103, 104], tmp_path, workers=1, session=session)
    assert is_download_complete(101, tmp_path)
    assert star_prefix(104) not in session.requested


def test_download_result_reads_like_a_tuple():
    assert tuple(DownloadResult(2, 1, {})) == (2, 1, {})


# ------------------------------------------------- slow: real NASA data


@pytest.mark.slow
def test_real_star_from_s3_matches_the_lightkurve_download(tmp_path):
    # Arrange / Act: Kepler-227 from S3 (a few s) and via lightkurve (20-30 s).
    result = download_stars([10797460], tmp_path / "s3")
    from_s3 = load_lightcurve_from_disk(10797460, tmp_path / "s3")
    from_lightkurve = download_lightcurve(10797460, tmp_path / "lk")

    # Assert: same points, regardless of the order the files were read in.
    assert result == DownloadResult(1, 0, {})
    s3_order = np.argsort(from_s3.time.value)
    lk_order = np.argsort(from_lightkurve.time.value)
    np.testing.assert_array_equal(
        from_s3.time.value[s3_order], from_lightkurve.time.value[lk_order]
    )
    np.testing.assert_allclose(
        from_s3.flux.value[s3_order], from_lightkurve.flux.value[lk_order], equal_nan=True
    )
