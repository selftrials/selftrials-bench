"""Adapter: scikit-digital-health's wrist sleep pipeline on raw acceleration.

skdh.sleep.Sleep finds the night's sleep window from the arm's angle (van Hees' method) and calls each minute
asleep or awake with Cole-Kripke weights on the activity index. SLEEP[window] keeps its calls inside the sleep
window and calls everything outside it awake; SLEEP[day] keeps its minute calls for the whole day. Each SLEEP
entry is sleep-wake's simple form, sleep_wake(t, x, y, z, epochs), as the loader (measure_io.py) calls it.
"""

import numpy as np
import pandas as pd
from skdh import Pipeline
from skdh.preprocessing import GetDayWindowIndices
from skdh.sleep import Sleep

ORIGIN = 946764000.0  # 2000-01-01 22:00 UTC: the data carry no clock time, and the method's days run noon to noon
# a gap this long with no sample is non-wear: skdh's own non-wear detection, after van Hees, judges 60-minute
# windows; shorter dropouts are drawn across, where a straight line over hours would read as perfect stillness
OFF = 3600


def even(t, xyz):
    """The watch samples unevenly; put it on an even grid at its own usual rate, starting on a whole minute."""
    rate = max(10, int(round(1.0 / np.median(np.diff(t)))))
    start = np.floor(t[0] / 60.0) * 60.0
    grid = start + np.arange(int((t[-1] - start) * rate)) / rate
    return grid, np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)]), rate


def worn(t, grid):
    """Sleep's documented `wear`: grid index spans between gaps of an hour or more with no sample."""
    off = np.flatnonzero(np.diff(t) >= OFF)
    starts, stops = np.r_[t[0], t[off + 1]], np.r_[t[off], t[-1]]
    return np.column_stack([np.searchsorted(grid, starts), np.minimum(np.searchsorted(grid, stops), len(grid) - 1)])


def calls_by_minute(t, xyz, within):
    grid, acc, rate = even(t, xyz)
    sleep = Sleep(min_day_hours=1, save_per_minute_results=True, day_window=(12, 24))
    pipe = Pipeline()
    pipe.add(GetDayWindowIndices(bases=[12], periods=[24]))
    pipe.add(sleep, make_copy=False)
    pipe.run(time=ORIGIN + grid, accel=acc, fs=float(rate), wear=worn(t, grid))
    out = {}
    aux = sleep.sleep_aux or {"start time": [], "rest predictions": [], "tso indices": []}
    for start, pred, (a, b) in zip(aux["start time"], aux["rest predictions"], aux["tso indices"]):
        first = pd.Timestamp(start).timestamp()  # naive timestamps are read as UTC, as ORIGIN is
        for k, p in enumerate(pred):
            minute = round((first - ORIGIN) / 30.0) * 30.0 + 60.0 * k
            out[minute] = int(p) if within == "day" or a <= k < b else 0
    return out


def sleep_wake(within):
    def fn(t, x, y, z, epochs):
        minutes = calls_by_minute(np.asarray(t, float), np.column_stack([x, y, z]), within)
        last = max(minutes) if minutes else None
        # the pipeline drops a recording's last, unfinished minute: a stretch there takes the minute before it
        at = [np.floor(s / 60.0) * 60.0 for s in epochs]
        at = [last if last is not None and m == last + 60.0 else m for m in at]
        if within == "window":
            return [minutes.get(m, 0) for m in at]
        if missing := [m for m in at if m not in minutes]:
            raise SystemExit(f"the pipeline gave no minute call for {len(missing)} stretches")
        return [minutes[m] for m in at]
    fn.__name__ = f"within_{within}"
    return fn


SLEEP = {w: sleep_wake(w) for w in ("window", "day")}
