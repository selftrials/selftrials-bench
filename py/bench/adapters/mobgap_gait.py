"""Adapter: Mobilise-D's gait blocks (mobgap), as its pipeline for healthy walkers chains them, for steps and cadence.

GsdIluz finds the gait sequences in the whole recording; in each, IcdIonescu finds the initial contacts and
CadFromIcDetector, with its regular-walking settings, gives the cadence of each second. steps(view, at) counts the
contacts in each span; cadence(view, at) averages the per-second cadence over each window's seconds, a second outside
every gait sequence counting as no steps. Both are the measures' view form, fn(view, at), as the loader
(measure_io.py) calls them. Only these three blocks are imported: none reads a trained model or Mobilise-D's data.
"""

import warnings

import numpy as np
import pandas as pd
from mobgap.cadence import CadFromIcDetector
from mobgap.gait_sequences import GsdIluz
from mobgap.initial_contacts import IcdIonescu

RATE = 100  # the rate mobgap's blocks are written for
G = 9.80665  # mobgap reads m/s2; the view gives g
# OxWalk's hip logger has +x up and +y forward (its README), mobgap's body frame is inferior-superior, medio-lateral
# and posterior-anterior; z completes the frame. No other placement has a body frame, so it is read the same way.
FRAME = {"acc_is": "x", "acc_ml": "z", "acc_pa": "y"}


def frame(view):
    """The view's acceleration on an even 100-a-second grid in m/s2, in mobgap's body-frame columns, and its times."""
    t, cols = view.stamped("accel")
    t = t.astype(float)
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * RATE)) + 1) / RATE
    acc = {k: np.interp(grid, t, cols[c].astype(float)) * G for k, c in FRAME.items()}
    # mobgap's input check asks for gyroscope columns, which none of these three blocks reads; OxWalk has no gyroscope
    return grid, pd.DataFrame({**acc, **{f"gyr_{k}": np.zeros(len(grid)) for k in ("is", "ml", "pa")}})


def walk(view):
    """Every initial contact's time, and each second's middle and cadence in steps a minute, inside gait sequences."""
    grid, data = frame(view)
    ics, seconds, cads = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for gs in GsdIluz().detect(data, sampling_rate_hz=RATE).gs_list_.itertuples():
            part = data.iloc[gs.start:gs.end].reset_index(drop=True)
            ic = IcdIonescu().detect(part, sampling_rate_hz=RATE).ic_list_
            cad = CadFromIcDetector(**dict(CadFromIcDetector.PredefinedParameters.regular_walking, silence_ic_warning=True))
            per = cad.calculate(part, initial_contacts=ic, sampling_rate_hz=RATE).cadence_per_sec_
            ics.append(grid[gs.start + ic["ic"].to_numpy(int)])
            seconds.append(grid[np.minimum(gs.start + per.index.to_numpy(int), len(grid) - 1)])
            cads.append(per["cadence_spm"].to_numpy(float))
    join = lambda xs: np.concatenate(xs) if xs else np.zeros(0)  # noqa: E731
    return join(ics), join(seconds), join(cads)


def steps(view, at):
    ic, _, _ = walk(view)
    return [int(np.sum((ic >= a) & (ic <= b))) for a, b in zip(at.t, at.end)]


def cadence(view, at):
    _, sec, cad = walk(view)
    ok = np.isfinite(cad)
    return [float(np.sum(cad[ok & (sec >= a) & (sec < b)])) / (b - a) for a, b in zip(at.t, at.end)]
