"""Active minutes: how many minutes of each stretch were moderate or harder, from the wrist's acceleration. Each
5-second epoch's mean ENMO (total acceleration less 1 g, below zero taken as zero) at or over 100 mg counts as
moderate, the wrist cut point of Hildebrand and colleagues (Med Sci Sports Exerc 2014;46:1816-24).

    selftrials-bench try bench/examples/active-minutes.py
"""

import numpy as np

EPOCH_S = 5        # seconds in an epoch
MODERATE_G = 0.1   # g: an epoch whose mean ENMO reaches this is moderate or harder


def active_minutes(view, at):
    """Active minutes for each stretch in `at` (at.t[i] to at.end[i], seconds from the start); NaN for a stretch with
    no readings. The view's "accel" signal holds each reading's time t and x, y and z in g."""
    t, cols = view.stamped("accel")
    enmo = np.maximum(np.sqrt(sum(np.asarray(cols[c], float) ** 2 for c in "xyz")) - 1, 0)
    out = []
    for start, end in zip(at.t, at.end):
        epochs = int((end - start) // EPOCH_S)
        which = np.floor((t - start) / EPOCH_S).astype(int)
        keep = (which >= 0) & (which < epochs)
        counted = np.bincount(which[keep], minlength=epochs)
        summed = np.bincount(which[keep], enmo[keep], minlength=epochs)
        moderate = (counted > 0) & (summed >= MODERATE_G * counted)
        out.append(moderate.sum() * EPOCH_S / 60 if counted.any() else np.nan)
    return out
