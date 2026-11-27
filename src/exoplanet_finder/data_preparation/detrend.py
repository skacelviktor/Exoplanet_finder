"""Remove slow brightness drift from light curves while protecting the transits."""

import lightkurve as lk
import pandas as pd


class NoBaselineError(ValueError):
    """The transit masks cover the whole light curve, so there is nothing to flatten with."""


def flatten_lightcurve(
    lc: lk.LightCurve,
    periods: pd.Series,
    transit_times: pd.Series,
    durations_days: pd.Series,
) -> lk.LightCurve:
    """Remove slow drift from a light curve without flattening its transits.

    Builds a mask that is True during every transit of every listed signal
    (``lc.create_transit_mask``) and passes it to ``lc.flatten()``. The drift
    is then estimated from the out-of-transit points only, so the dips keep
    their depth. List every signal (KOI) known on this star; a dip that is
    not masked can be partly flattened away.

    Args:
        lc: Light curve to detrend, e.g. from ``get_lightcurve()``.
        periods: Orbital period of each signal on the star, in days.
        transit_times: Mid-transit time of each signal (KOI ``koi_time0bk``),
            in BKJD days.
        durations_days: Transit duration of each signal, in days. KOI
            ``koi_duration`` is in hours; convert it with ``hours_to_days()``.

    Returns:
        A new light curve with the drift divided out (flux close to 1 outside
        the transits). The input light curve is not modified.

    Raises:
        NoBaselineError: If the masks cover every point, e.g. a catalog
            duration longer than the period, or a primary and a secondary
            mask that together span the whole orbit. ``lc.flatten()`` would
            otherwise fail with scipy's "cannot reshape array of size 0".
    """
    mask = lc.create_transit_mask(
        period=periods, transit_time=transit_times, duration=durations_days
    )
    if mask.all():
        raise NoBaselineError(
            "The transit masks cover the whole light curve, so no point is left "
            "outside the transits to measure the drift from (periods "
            f"{[round(float(p) * 24, 2) for p in periods]} h, durations "
            f"{[round(float(d) * 24, 2) for d in durations_days]} h)."
        )

    return lc.flatten(mask=mask)
