"""Adapter: scikit-digital-health's lumbar gait pipeline on raw acceleration, for steps and cadence.

skdh.context.PredictGaitLumbarLgbm finds the bouts of walking with its bundled LightGBM classifier, and
skdh.gait.GaitLumbar finds each step's initial contact inside them. Every initial contact it keeps is a step, stamped
at its time. steps(view, at) counts them in each span and cadence(view, at) in each window, as steps a minute; both
are the measures' view form, fn(view, at), as the loader (measure_io.py) calls them. The whole recording goes through
once, so nothing is cut at a span's or a window's edge.
"""

import warnings

import numpy as np
from skdh import Pipeline
from skdh.context import PredictGaitLumbarLgbm
from skdh.gait import GaitLumbar

RATE = 50.0  # the classifier's own rate: it resamples anything faster to 50 a second itself
ORIGIN = 946720800.0  # 2000-01-01 10:00 UTC: the data carry no clock time, and the pipeline reads unix seconds


def even(t, xyz):
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * RATE)) + 1) / RATE
    return grid, np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)])


def contacts(view):
    """The time of every initial contact GaitLumbar keeps, in seconds on the view's clock, from its defaults."""
    t, cols = view.stamped("accel")
    grid, acc = even(t.astype(float), np.column_stack([cols[c].astype(float) for c in "xyz"]))
    gait = GaitLumbar(day_window=None)
    pipe = Pipeline()
    pipe.add(PredictGaitLumbarLgbm())
    pipe.add(gait)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # no height is given, so it warns that it leaves out distances
        got = pipe.run(time=ORIGIN + grid, accel=acc, fs=RATE)
    ic = np.asarray((got.get(gait._name) or got.get("GaitLumbar") or {}).get("IC Timestamp", []), float)
    return ic[np.isfinite(ic)] - ORIGIN


def steps(view, at):
    ic = contacts(view)
    return [int(np.sum((ic >= a) & (ic <= b))) for a, b in zip(at.t, at.end)]


def cadence(view, at):
    ic = contacts(view)
    return [float(np.sum((ic >= a) & (ic < b))) * 60.0 / (b - a) for a, b in zip(at.t, at.end)]
