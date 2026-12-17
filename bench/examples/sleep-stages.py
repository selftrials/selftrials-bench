"""Wake, non-REM or REM in each 30-second stretch, from beat intervals alone, by two rules on the night's own scale:
a heart rate well above the night's usual is wake, and an unsteady heart rate is REM; the rest is non-REM.

    selftrials-bench try bench/examples/sleep-stages.py
"""

import numpy as np

CLASSES = 3                 # answers wake, nrem or rem: light and deep sleep are not told apart
AROUND_S = 150              # each stretch is judged on the five minutes centred on it
WAKE_Z, REM_Z = 1.0, 0.5    # how far above the night's usual, in standard deviations


def zscore(v):
    ok = np.isfinite(v)
    out = np.zeros_like(v)
    if ok.sum() > 1:
        out[ok] = (v[ok] - v[ok].mean()) / (v[ok].std() or 1)
    return out


def sleep_stages(view, epochs):
    """One of "wake", "nrem" or "rem" for each 30-second stretch starting at `epochs` (seconds from the view's start).
    The view's "beats" signal holds each beat interval's end time (t, seconds) and its length (ms)."""
    t, cols = view.stamped("beats")
    hr = 60000 / np.asarray(cols["ms"], float)
    ok = (hr > 30) & (hr < 200)
    t, hr = t[ok], hr[ok]
    middle = np.asarray(epochs, float) + 15
    lo, hi = np.searchsorted(t, middle - AROUND_S), np.searchsorted(t, middle + AROUND_S)
    level = np.array([hr[a:b].mean() if b - a > 10 else np.nan for a, b in zip(lo, hi)])
    unsteady = np.array([hr[a:b].std() if b - a > 10 else np.nan for a, b in zip(lo, hi)])
    level, unsteady = zscore(level), zscore(unsteady)
    return ["wake" if h > WAKE_Z else "rem" if u > REM_Z else "nrem" for h, u in zip(level, unsteady)]
