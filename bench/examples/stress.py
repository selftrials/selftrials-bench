"""Stress in each phase as the skin's mean conductance: a sweat gland under stress makes the skin conduct more, so the
plain level of the skin conductance (EDA) sensor, in microsiemens, is the answer. Only its order within one person is
scored, so its scale doesn't matter.

    selftrials-bench try bench/examples/stress.py --task stress-task
"""

import numpy as np

FEWEST_S = 10  # seconds of the phase the sensor has to cover before it gets an answer


def stress(view, at):
    """One number per phase of `at` (at.t[i] to at.end[i], seconds), higher for more stress; NaN for a device with
    no EDA sensor or a phase it covers too little of."""
    if not view.has("eda"):
        return [np.nan] * len(at.t)
    hz, chans, gap = view.even("eda")
    level = np.asarray(next(iter(chans.values())), float)
    out = []
    for a, b in zip(at.t, at.end):
        i, j = int(round(a * hz)), min(int(round(b * hz)), len(level))
        inside = level[i:j][~gap[i:j]] if j > i else np.array([])
        out.append(inside.mean() if len(inside) >= FEWEST_S * hz else np.nan)
    return out
