"""Steps from wrist motion: a step is a peak in the motion's total strength above a fixed height, and two steps are
never closer together than a fixed gap. The plain counter the playground and bench/CONTRIBUTING.md start from.

    selftrials-bench try bench/examples/steps.py
"""

import numpy as np

THRESHOLD = 1.35  # g: a step is a peak in total acceleration above this
MIN_GAP = 0.35    # seconds: two steps are never closer together than this


def count_steps(t, x, y, z):
    """Return the time, in seconds, of each step found."""
    magnitude = np.sqrt(x**2 + y**2 + z**2)
    # A peak is a reading higher than the one before it and at least the one after.
    middle = magnitude[1:-1]
    peak = (middle > magnitude[:-2]) & (middle >= magnitude[2:]) & (middle > THRESHOLD)
    steps = []
    for i in np.flatnonzero(peak) + 1:
        if not steps or t[i] - steps[-1] >= MIN_GAP:
            steps.append(t[i])
    return steps
