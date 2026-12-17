"""Asleep or awake in each 30-second stretch, by Cole and Kripke's 1992 rule: a weighted sum of the movement in the
minute around it and the minutes either side, asleep when the sum is under 1.

    selftrials-bench try bench/examples/sleep-wake.py --task sleep-wake-night
"""

import numpy as np

WEIGHTS = np.array([106, 54, 58, 76, 230, 74, 67])  # minutes -4 to +2 around the scored one (Cole et al. 1992)
SCALE = 0.001                                        # the rule's own P
DEAD_G = 0.002          # movement under this is the sensor's own noise, not the wrist (looked at on a few nights)
COUNTS_PER_G = 2000     # what's left, in g, to counts a minute


def minute_counts(t, x, y, z, start, minutes):
    """A simple count per minute: how much the motion's strength, averaged over each second, changes from one second
    to the next, above a dead band that hides the sensor's noise."""
    strength = np.sqrt(x * x + y * y + z * z)
    second = np.floor(t - start).astype(int)
    keep = (second >= 0) & (second < minutes * 60)
    n = np.bincount(second[keep], minlength=minutes * 60)
    mean = np.bincount(second[keep], strength[keep], minlength=minutes * 60) / np.maximum(n, 1)
    change = np.abs(np.diff(mean, prepend=mean[0]))
    change[(n == 0) | (np.roll(n, 1) == 0)] = 0
    moved = change.reshape(minutes, 60).mean(axis=1)
    return COUNTS_PER_G * np.maximum(moved - DEAD_G, 0)


def sleep_wake(t, x, y, z, epochs):
    """1 asleep or 0 awake for each 30-second stretch starting at `epochs` (seconds); t is seconds, x, y, z are in g."""
    epochs = np.asarray(epochs, dtype=float)
    start = np.floor(epochs[0] / 60) * 60
    minutes = int((epochs[-1] - start) // 60) + 1
    counts = np.pad(minute_counts(t, x, y, z, start, minutes), (4, 2))
    score = SCALE * np.array([WEIGHTS @ counts[m:m + 7] for m in range(minutes)])
    return (score[((epochs - start) // 60).astype(int)] < 1).astype(int)
