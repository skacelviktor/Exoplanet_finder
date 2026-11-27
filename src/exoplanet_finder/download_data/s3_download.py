"""Download Kepler light curves straight from MAST's public S3 bucket, many at once.

``download.py`` asks MAST's search service about every star and then fetches
its quarters one after another through lightkurve: about 25 s per star, most
of it waiting. MAST keeps the same files in a public AWS bucket (no account
needed) at a path built from the Kepler ID, so this module skips the search,
lists a star's folder with one request and downloads several stars at the
same time. Measured on 40 stars: 0.84 s per star with 16 workers, and the
files are byte for byte the ones lightkurve downloads.

Files are saved where ``load_lightcurve_from_disk()`` looks for them, and a
finished star gets the same ``<directory>/complete/<kepid>`` marker that
``download_lightcurve()`` writes, so ``get_lightcurve()`` loads it from disk
without any change. A star's files go to

    <directory>/mastDownload/Kepler/kplr<kepid as 9 digits>_lc_s3/

Don't run this while another process downloads into the same directory
(e.g. ``build_full_dataset.py``): a star without a marker counts as
unfinished, and its files are deleted before it is downloaded again.
"""

import os
import re
import shutil
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from exoplanet_finder.download_data.download import (
    MAX_ATTEMPTS,
    RETRY_WAIT_SECONDS,
    is_download_complete,
)

S3_BUCKET_URL = "https://stpubdata.s3.amazonaws.com"
DEFAULT_WORKERS = 16
REQUEST_TIMEOUT_SECONDS = 60

_S3_XML_NAMESPACE = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


class IncompleteDownloadError(OSError):
    """A file arrived with a different size than the bucket listing gave."""


class DownloadResult(NamedTuple):
    """How a ``download_stars()`` run went.

    Attributes:
        downloaded: Stars downloaded and marked complete in this run.
        skipped: Stars that were already complete; nothing was downloaded.
        failed: ``kepid -> "ErrorType: message"`` for stars that failed.
            They have no marker, so the next run tries them again, and
            ``get_lightcurve()`` would download them with lightkurve.
    """

    downloaded: int
    skipped: int
    failed: dict[int, str]


def star_prefix(kepid: int) -> str:
    """Return a star's folder in the bucket, e.g. ``kepler/public/lightcurves/0101/010147276/``.

    Args:
        kepid: Kepler Input Catalog ID of the star.

    Returns:
        The key prefix: the first 4 of the 9-digit kepid, then all 9 digits.
    """
    digits = f"{int(kepid):09d}"
    return f"kepler/public/lightcurves/{digits[:4]}/{digits}/"


def list_star_files(session: requests.Session, kepid: int) -> list[tuple[str, int]]:
    """Ask the bucket which long-cadence files a star has.

    Keeps only keys directly in the star's folder that are named
    ``kplr<kepid as 9 digits>-<digits>_llc.fits``, so short-cadence files
    (``_slc``) and anything unexpected are never downloaded.

    Args:
        session: An HTTP session (or anything with the same ``get``).
        kepid: Kepler Input Catalog ID of the star.

    Returns:
        ``(key, size in bytes)`` for each long-cadence quarter, sorted by key.

    Raises:
        LookupError: If the bucket has no long-cadence file for the star.
        requests.exceptions.RequestException: If the request fails.
    """
    prefix = star_prefix(kepid)
    response = _get(session, S3_BUCKET_URL, params={"list-type": "2", "prefix": prefix})
    root = ET.fromstring(response.content)
    quarter_name = re.compile(rf"kplr{int(kepid):09d}-\d+_llc\.fits")
    entries = (
        (
            item.findtext("s3:Key", "", _S3_XML_NAMESPACE),
            item.findtext("s3:Size", "", _S3_XML_NAMESPACE),
        )
        for item in root.iterfind("s3:Contents", _S3_XML_NAMESPACE)
    )
    files = sorted(
        (key, int(size))
        for key, size in entries
        if key.startswith(prefix) and quarter_name.fullmatch(key.removeprefix(prefix))
    )
    if not files:
        raise LookupError(f"No Kepler long-cadence light curves for KIC {kepid} in the S3 bucket")
    return files


def download_star(session: requests.Session, kepid: int, directory: str | Path) -> bool:
    """Download one star's long-cadence files from the bucket and mark it complete.

    Does nothing if the star is already marked complete. Otherwise lists
    the star's quarters, deletes whatever an earlier, unfinished download of
    this star left under ``<directory>/mastDownload/Kepler/kplr<kepid>_lc_*``
    (lightkurve's folders and this module's), so
    ``load_lightcurve_from_disk()`` can't find a quarter twice, and
    downloads every quarter. Each file is checked against the size in the
    listing, written to disk under a ``.part`` name and only then renamed,
    so an interrupted download (or a crash) never leaves a cut-off file
    under the real name. If a file fails, the star's folder is deleted
    again, so a later lightkurve download of the star can't add duplicate
    quarters. The marker is written last.

    Network errors, server errors (5xx, 429) and cut-off files are retried
    up to ``MAX_ATTEMPTS`` times per request, waiting
    ``RETRY_WAIT_SECONDS * attempt`` between tries; other errors (e.g. 404)
    are raised at once.

    Args:
        session: An HTTP session (or anything with the same ``get``).
        kepid: Kepler Input Catalog ID of the star.
        directory: Folder for the light curves, e.g. ``LIGHT_CURVES_DIR``.

    Returns:
        True if the star was downloaded, False if it was already complete.

    Raises:
        LookupError: If the bucket has no long-cadence file for the star.
        requests.exceptions.RequestException: If a request keeps failing.
        IncompleteDownloadError: If a file keeps arriving cut off.
    """
    kepid = int(kepid)
    if is_download_complete(kepid, directory):
        return False

    files = _with_retries(list_star_files, session, kepid)
    _delete_unfinished_files(kepid, directory)
    folder = Path(directory) / "mastDownload" / "Kepler" / f"kplr{kepid:09d}_lc_s3"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for key, size in files:
            _with_retries(_download_file, session, key, size, folder)
    except BaseException:
        # A half-downloaded star must not stay: if get_lightcurve() later
        # downloads it with lightkurve, its quarters would be found twice.
        shutil.rmtree(folder, ignore_errors=True)
        raise

    marker = Path(directory) / "complete" / str(kepid)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return True


def download_stars(
    kepids: Iterable[int],
    directory: str | Path,
    workers: int = DEFAULT_WORKERS,
    session: requests.Session | None = None,
) -> DownloadResult:
    """Download many stars with ``download_star()``, ``workers`` at the same time.

    Each kepid is handled once, even if it appears several times. A failing
    star is recorded and the others go on. Progress is shown with tqdm. On
    Ctrl+C no new star starts, the stars in progress finish (usually within
    seconds; up to about a minute if a connection hangs until
    ``REQUEST_TIMEOUT_SECONDS``), and ``KeyboardInterrupt`` is raised; run
    again to continue.

    Args:
        kepids: Kepler IDs of the stars.
        directory: Folder for the light curves, e.g. ``LIGHT_CURVES_DIR``.
        workers: How many stars to download at the same time.
        session: HTTP session shared by the workers. None creates one (and
            closes it at the end) with a connection pool for ``workers``.

    Returns:
        How many stars were downloaded, skipped (already complete), and
        which failed with what error.
    """
    if session is None:
        with _make_session(workers) as own_session:
            return download_stars(kepids, directory, workers, own_session)

    unique_kepids = list(dict.fromkeys(int(kepid) for kepid in kepids))
    downloaded = 0
    skipped = 0
    failed: dict[int, str] = {}
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {
            pool.submit(download_star, session, kepid, directory): kepid
            for kepid in unique_kepids
        }
        with tqdm(
            as_completed(futures), total=len(futures), desc="downloading", unit="star"
        ) as progress:
            for future in progress:
                try:
                    if future.result():
                        downloaded += 1
                    else:
                        skipped += 1
                except Exception as err:  # noqa: BLE001  (one bad star must not stop the rest)
                    failed[futures[future]] = f"{type(err).__name__}: {err}"
    except KeyboardInterrupt:
        tqdm.write("Stopping: no new star starts; finishing the stars in progress (up to a minute) ...")
        raise
    finally:
        # Without cancel_futures, Ctrl+C would wait for every queued star.
        pool.shutdown(wait=True, cancel_futures=True)
    return DownloadResult(downloaded, skipped, failed)


def _make_session(workers: int) -> requests.Session:
    """Create an HTTP session that keeps up to ``workers`` connections open."""
    session = requests.Session()
    session.mount("https://", HTTPAdapter(pool_maxsize=workers))
    return session


def _get(
    session: requests.Session, url: str, params: dict[str, str] | None = None
) -> requests.Response:
    """GET ``url`` with a timeout; raise ``requests.HTTPError`` for 4xx/5xx answers."""
    response = session.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response


def _download_file(session: requests.Session, key: str, size: int, folder: Path) -> None:
    """Download one bucket file into ``folder`` if it arrives with exactly ``size`` bytes."""
    data = _get(session, f"{S3_BUCKET_URL}/{key}").content
    if len(data) != size:
        raise IncompleteDownloadError(f"{key}: got {len(data)} of {size} bytes")
    path = folder / key.rsplit("/", 1)[-1]
    part = path.with_name(f"{path.name}.part")
    with part.open("wb") as stream:
        stream.write(data)
        # On disk before the rename: after a crash (e.g. WSL shut down), a
        # marked star can't have an empty file under the real name.
        stream.flush()
        os.fsync(stream.fileno())
    part.replace(path)


def _delete_unfinished_files(kepid: int, directory: str | Path) -> None:
    """Delete every download folder of this star (lightkurve's or ours)."""
    kepler_folder = Path(directory) / "mastDownload" / "Kepler"
    for folder in kepler_folder.glob(f"kplr{kepid:09d}_lc_*"):
        shutil.rmtree(folder)


def _is_worth_retrying(err: Exception) -> bool:
    """True for network errors, server errors (5xx, 429) and cut-off files."""
    if isinstance(err, requests.HTTPError):
        status = getattr(err.response, "status_code", None)
        return status is None or status >= 500 or status == 429
    return isinstance(err, (requests.RequestException, IncompleteDownloadError))


def _with_retries[T](action: Callable[..., T], *args: object) -> T:
    """Call ``action(*args)``, retrying errors that ``_is_worth_retrying()`` accepts."""
    attempt = 1
    while True:
        try:
            return action(*args)
        except Exception as err:
            if attempt >= MAX_ATTEMPTS or not _is_worth_retrying(err):
                raise
            time.sleep(RETRY_WAIT_SECONDS * attempt)
            attempt += 1
