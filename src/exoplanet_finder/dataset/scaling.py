"""Scale each example's channels so dips of any depth are usable by the CNN.

Dip depths in the dataset range from about 40 ppm to over 2,000,000 ppm.
Fed in raw, the deep eclipsing binaries would dominate and a shallow planet
would look like a flat line. So every example is scaled on its own: the
baseline 1.0 is subtracted, then all 3 channels are divided by **one**
standard deviation computed over the whole example. One number per example
(not one per channel) keeps the ratios between channels, e.g. a secondary
eclipse at 30% of the primary stays at 30%, and a flat channel stays small.

The scale that was divided out is passed on as ``log10`` of the standard
deviation, so the network still knows how deep the signal was.

Each example uses only its own values, so the same function works for the
training, validation and test sets and for new KOIs, with no information
passing between them.
"""

import numpy as np

MIN_STD = 1e-6


def scale_by_std(channels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale each example by its own standard deviation around the baseline.

    For each example: subtract 1.0 from every value, compute one standard
    deviation over all 3 channels together, and divide all 3 channels by
    it. An example whose standard deviation is below ``MIN_STD`` counts as
    flat and is not divided (it stays at about 0), which avoids dividing by
    zero and blowing up rounding noise.

    Args:
        channels: (N, 3, n_bins) flux around 1.0, as stored in the dataset.
            Filled channels (all 1.0) become all 0. Not modified.

    Returns:
        ``(scaled, log_std)``: ``scaled`` is (N, 3, n_bins) float32, the
        baseline at 0 and a standard deviation of 1 per (non-flat) example;
        ``log_std`` is (N,) float32, ``log10(max(std, MIN_STD))``, always a
        finite number (flat examples get ``log10(MIN_STD)`` = -6).
    """
    stds = np.std(channels, axis=(1, 2), dtype=np.float32)

    scaled = (channels - 1).astype(np.float32)

    logs = np.log10(np.maximum(stds, MIN_STD), dtype=np.float32)

    for i in range(len(scaled)):
        if stds[i] >= MIN_STD:
            scaled[i] = scaled[i] / stds[i]

    return (scaled, logs)
