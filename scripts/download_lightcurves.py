"""Download every training star's Kepler light curve from MAST's S3 bucket, many at once.

Takes the stars of all CONFIRMED and FALSE POSITIVE KOIs (the ones
``build_full_dataset.py`` needs) and downloads their long-cadence files with
``download_stars()`` into ``LIGHT_CURVES_DIR``, marking each finished star
complete. ``build_full_dataset.py`` then loads those stars from disk instead
of downloading them one by one: roughly 1.5 h for all ~6,600 stars (~46 GB)
instead of about two days.

Stop ``build_full_dataset.py`` first (Ctrl+C) and never run both at once: a
star without a marker counts as unfinished, and its files are deleted before
it is downloaded again. The script refuses to start while a build script is
running (checked in /proc, so on Linux/WSL); don't start a build while this
runs either. If this script stops, run it again; finished stars
are skipped. Failed stars are listed at the end. They stay unmarked, so a
rerun tries them again (or ``build_full_dataset.py`` downloads them with
lightkurve).

Run from the project root:

    uv run python scripts/download_lightcurves.py
    uv run python scripts/download_lightcurves.py --workers 8
"""

import argparse
import sys
import time
from pathlib import Path

from build_full_dataset import KOI_QUERY, TAP_URL

from exoplanet_finder.dataset.build import select_training_kois
from exoplanet_finder.download_data.download import load_from_api
from exoplanet_finder.download_data.s3_download import (
    DEFAULT_WORKERS,
    DownloadResult,
    download_stars,
)
from exoplanet_finder.paths import KOI_TABLE_PATH, LIGHT_CURVES_DIR

MAX_FAILURES_SHOWN = 20
BUILD_SCRIPTS = frozenset({"build_full_dataset.py", "build_subset.py"})
EXIT_CODE_CTRL_C = 130  # what shells report for a program stopped with Ctrl+C


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options.

    Args:
        argv: Arguments to parse; None means the real command line.

    Returns:
        The option ``workers``: how many stars to download at the same time
        (default ``DEFAULT_WORKERS``, 16).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=DEFAULT_WORKERS,
        help="stars downloaded at the same time",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Download the training stars' light curves, then print a summary.

    Args:
        argv: Command-line arguments; None means the real command line.
    """
    args = parse_args(argv)

    builds = find_running_builds()
    if builds:
        sys.exit(
            f"A dataset build is running (process {', '.join(map(str, builds))}). "
            f"Stop it first with Ctrl+C in its terminal: both write into "
            f"{LIGHT_CURVES_DIR}, and running them together can mix up the files."
        )

    table = load_from_api(TAP_URL, KOI_QUERY, KOI_TABLE_PATH)
    kepids = select_training_kois(table)["kepid"].astype(int).unique().tolist()
    print(
        f"Light curves for {len(kepids)} training stars, "
        f"{args.workers} at the same time, into {LIGHT_CURVES_DIR}"
    )

    start = time.perf_counter()
    try:
        result = download_stars(kepids, LIGHT_CURVES_DIR, workers=args.workers)
    except KeyboardInterrupt:
        print(
            "Stopped. Finished stars are saved; run the same command again to continue."
        )
        sys.exit(EXIT_CODE_CTRL_C)
    print(_summary(result, time.perf_counter() - start))


def find_running_builds(proc_dir: Path = Path("/proc")) -> list[int]:
    """Return the IDs of running processes started from a dataset build script.

    Reads each process's command line from ``proc_dir`` and looks for an
    argument whose file name is in ``BUILD_SCRIPTS`` (``uv run`` and the
    Python it starts both match). Processes that end while being checked
    are skipped.

    Args:
        proc_dir: The Linux process folder; tests pass a fake one.

    Returns:
        The process IDs, sorted; empty if none, or if ``proc_dir`` doesn't
        exist (not Linux).
    """
    if not proc_dir.is_dir():
        return []
    return sorted(
        int(entry.name)
        for entry in proc_dir.iterdir()
        if entry.name.isdigit()
        and BUILD_SCRIPTS & {Path(arg).name for arg in _command_line(entry)}
    )


def _command_line(process_dir: Path) -> list[str]:
    """A process's arguments, or an empty list if it ended or can't be read."""
    try:
        raw = (process_dir / "cmdline").read_bytes()
    except OSError:
        return []
    return [arg.decode(errors="replace") for arg in raw.split(b"\0") if arg]


def _positive_int(text: str) -> int:
    """Parse a whole number of at least 1 (for ``--workers``)."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _summary(result: DownloadResult, seconds: float) -> str:
    """Describe a finished run: counts, time, and up to MAX_FAILURES_SHOWN failed stars."""
    duration = f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds:.0f} s"
    lines = [
        (
            f"downloaded {result.downloaded}, already complete {result.skipped}, "
            f"failed {len(result.failed)}, took {duration}"
        )
    ]
    if result.failed:
        lines.append(
            "Failed stars (not marked complete; run this script again, or "
            "build_full_dataset.py downloads them with lightkurve):"
        )
        failures = sorted(result.failed.items())
        lines += [
            f"  KIC {kepid}: {error}" for kepid, error in failures[:MAX_FAILURES_SHOWN]
        ]
        if len(failures) > MAX_FAILURES_SHOWN:
            lines.append(f"  ... and {len(failures) - MAX_FAILURES_SHOWN} more")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
