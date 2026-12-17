"""Cadence: steps a minute, from the wrist's acceleration. Steps are found once over the whole recording, as the plain
step counter finds them (a peak in total acceleration above a threshold, never closer than a gap to the last), and
each window's cadence is the steps that fall in it, times 60 over its length.

    selftrials-bench try bench/examples/cadence.py
"""

import numpy as np

THRESHOLD = 1.35  # g: a step is a peak in total acceleration above this
MIN_GAP = 0.35    # seconds: two steps are never closer together than this


def cadence(view, at):
    """Steps a minute for each window in `at` (at.t[i] to at.end[i], seconds from the start). The view's "accel" signal
    holds each reading's time t and x, y and z in g."""
    t, cols = view.stamped("accel")
    magnitude = np.sqrt(sum(np.asarray(cols[c], float) ** 2 for c in "xyz"))
    # A peak is a reading higher than the one before it and at least the one after.
    middle = magnitude[1:-1]
    peak = (middle > magnitude[:-2]) & (middle >= magnitude[2:]) & (middle > THRESHOLD)
    steps = []
    for i in np.flatnonzero(peak) + 1:
        if not steps or t[i] - steps[-1] >= MIN_GAP:
            steps.append(t[i])
    steps = np.array(steps)
    found = np.searchsorted(steps, at.end) - np.searchsorted(steps, at.t)
    return found * 60 / (at.end - at.t)
