"""Breathing disturbances an hour, from blood oxygen alone: an oxygen desaturation index. Each second's SpO2 is
compared with the highest of the two minutes before it; a dip is a fall of at least DROP points held for MIN_S
seconds or more. The answer is the dips over the hours that have readings.

    selftrials-bench try bench/examples/apnea.py --task apnea-screen
"""

import numpy as np

DROP = 3        # points of SpO2 below the recent high that make a dip
MIN_S = 10      # seconds a dip has to last
BEFORE_S = 120  # seconds the recent high is taken over


def apnea(view, at):
    """Events an hour for each night in `at` (at.t[i] to at.end[i], seconds); NaN for a night under an hour of
    readings. The view's "spo2" signal holds each reading's time t and the saturation in percent."""
    t, cols = view.stamped("spo2")
    spo2 = np.asarray(cols[view.channels("spo2")[0]], float)
    ok = (spo2 >= 50) & (spo2 <= 100)
    t, spo2 = t[ok], spo2[ok]
    out = []
    for start, end in zip(at.t, at.end):
        inside = (t >= start) & (t < end)
        second = np.floor(t[inside] - start).astype(int)
        n = int(np.ceil(end - start))
        counted = np.bincount(second, minlength=n)
        level = np.bincount(second, spo2[inside], minlength=n) / np.maximum(counted, 1)
        held = counted > 0
        if held.sum() < 3600:
            out.append(np.nan)
            continue
        before = np.concatenate([np.full(BEFORE_S, -np.inf), np.where(held, level, -np.inf)])
        high = np.lib.stride_tricks.sliding_window_view(before[:-1], BEFORE_S).max(axis=1)
        dip = np.concatenate([[0], held & (level <= high - DROP), [0]]).astype(int)
        starts, ends = np.flatnonzero(np.diff(dip) == 1), np.flatnonzero(np.diff(dip) == -1)
        out.append(np.sum(ends - starts >= MIN_S) / (held.sum() / 3600))
    return out
