"""Atrial fibrillation from the gaps between heartbeats, which AF makes uneven from one beat to the next. A window is
called AF when the typical change from one gap to the next is over a share of the typical gap: the median of the
successive changes over the median gap, so one early beat doesn't make a whole window look like AF.

    selftrials-bench try bench/examples/af-rr.py --task af-rr
"""

import numpy as np

UNEVEN = 0.06                        # median change over median gap above which a window is AF
FEWEST = 10                          # gaps a window needs before it gets an answer
SHORTEST_MS, LONGEST_MS = 250, 2500  # 240 to 24 beats a minute


def af(view, at):
    """1 (AF) or 0 (not) for each window in `at` (at.t[i] to at.end[i], seconds); NaN where too few beats. The view's
    "beats" signal holds when each gap between beats ends (t, seconds) and its length (ms)."""
    t, cols = view.stamped("beats")
    ms = np.asarray(cols["ms"], float)
    ok = (ms >= SHORTEST_MS) & (ms <= LONGEST_MS)
    t, ms = t[ok], ms[ok]
    out = []
    for a, b in zip(np.searchsorted(t, at.t), np.searchsorted(t, at.end)):
        gaps = ms[a:b]
        if len(gaps) < FEWEST:
            out.append(np.nan)
        else:
            out.append(1 if np.median(np.abs(np.diff(gaps))) / np.median(gaps) > UNEVEN else 0)
    return out
