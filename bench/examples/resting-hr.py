"""Resting heart rate: the night's lowest heart rate held for five minutes, from the device's beat intervals. Each
minute's heart rate is 60,000 over its mean interval; the answer is the lowest mean of five minutes in a row.

    selftrials-bench try bench/examples/resting-hr.py
"""

import numpy as np

RUN_MIN = 5                          # minutes the rate has to be held
SHORTEST_MS, LONGEST_MS = 300, 2000  # 200 to 30 beats a minute


def resting_hr(view, at):
    """One resting heart rate per night in `at` (at.t[i] to at.end[i], seconds); NaN for a night with too few beats.
    The view's "beats" signal holds each interval's end time (t, seconds) and its length (ms)."""
    if not view.has("beats"):
        raise ValueError("this device gives no beat intervals")
    t, cols = view.stamped("beats")
    ms = np.asarray(cols["ms"], float)
    ok = (ms >= SHORTEST_MS) & (ms <= LONGEST_MS)
    t, ms = t[ok], ms[ok]
    out = []
    for start, end in zip(at.t, at.end):
        minutes = int((end - start) // 60)
        which = ((t - start) // 60).astype(int)
        keep = (t >= start) & (t < end) & (which < minutes)
        counted = np.bincount(which[keep], minlength=minutes)
        summed = np.bincount(which[keep], ms[keep], minlength=minutes)
        per_minute = np.where(counted >= 20, 60000 * counted / np.maximum(summed, 1), np.nan)
        runs = np.lib.stride_tricks.sliding_window_view(per_minute, RUN_MIN) if minutes >= RUN_MIN else np.empty((0, RUN_MIN))
        held = runs[np.isfinite(runs).all(axis=1)].mean(axis=1)
        out.append(held.min() if len(held) else np.nan)
    return out
