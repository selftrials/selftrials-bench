"""HRV as RMSSD: the root mean square of the differences between one beat interval and the next, over every interval
that closes in the window. The device's own beat intervals are used as given, after dropping impossible ones.

    selftrials-bench try bench/examples/hrv.py --task hrv-night
"""

import numpy as np

SHORTEST_MS, LONGEST_MS = 300, 2000  # 200 to 30 beats a minute
FEWEST = 30                           # intervals a window needs before it gets an answer


def rmssd(beat_t, beat_ms, starts, width):
    """One RMSSD in ms per window starting at each of `starts`, `width` seconds long; NaN where too few beats.
    beat_t is when each interval ends, in seconds, and beat_ms its length."""
    beat_t, beat_ms = np.asarray(beat_t, float), np.asarray(beat_ms, float)
    out = np.full(len(starts), np.nan)
    for k, start in enumerate(starts):
        inside = (beat_t >= start) & (beat_t < start + width)
        ms = beat_ms[inside]
        ms = ms[(ms >= SHORTEST_MS) & (ms <= LONGEST_MS)]
        if len(ms) >= FEWEST:
            out[k] = np.sqrt(np.mean(np.diff(ms) ** 2))
    return out
