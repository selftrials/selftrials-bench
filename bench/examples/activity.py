"""What the person was doing each minute, from wrist motion alone, by how hard the wrist moves: ENMO, how far the
acceleration's length sits above 1 g. Still is sedentary, middling is walking, hard is running; the cut points were
set by hand, and it never answers rest, sleep, cycling, stairs or housework.

    selftrials-bench try bench/examples/activity.py --task activity-type
"""

import numpy as np

CUTS_MG = ((30, "sedentary"), (250, "walk"))  # under 30 mg sedentary, under 250 walking, else running
HARDEST = "run"


def enmo_mg(view, a, b):
    """The mean ENMO from a to b seconds, in mg, over the readings outside a gap; 0 where there are none."""
    hz, chans, gap = view.even("accel")
    i, j = int(round(a * hz)), int(round(b * hz))
    held = ~gap[i:j]
    if not held.any():
        return 0.0
    x, y, z = (np.asarray(chans[c][i:j], float)[held] for c in "xyz")
    return 1000 * np.mean(np.maximum(np.sqrt(x * x + y * y + z * z) - 1, 0))


def activity(view, at):
    """One of sleep, rest, sedentary, walk, run, cycle, stairs or household for each minute of `at` (at.t[i] to
    at.end[i], seconds); a minute with no motion at all is sedentary, since every minute needs an answer."""
    out = []
    for a, b in zip(at.t, at.end):
        mg = enmo_mg(view, a, b)
        out.append(next((name for cut, name in CUTS_MG if mg < cut), HARDEST))
    return out
