"""Calories burned each minute from wrist motion: METs rise in a straight line with ENMO, how far the acceleration's
length sits above 1 g, from 1 MET at rest to 3 METs at 100 mg, about where Hildebrand and colleagues (2014) put the
wrist's cut point for moderate activity. One MET is 1 kcal per kg of the person's weight an hour.

    selftrials-bench try bench/examples/energy.py --task energy-activity
"""

import numpy as np

REST_MET = 1.0
MET_PER_MG = 2.0 / 100  # 1 MET at 0 mg, 3 METs at 100 mg


def enmo_mg(view, a, b):
    """The mean ENMO from a to b seconds, in mg; NaN where the motion has a gap."""
    hz, chans, gap = view.even("accel")
    i, j = int(round(a * hz)), int(round(b * hz))
    if j > len(gap) or gap[i:j].any():
        return np.nan
    x, y, z = (np.asarray(chans[c][i:j], float) for c in "xyz")
    return 1000 * np.mean(np.maximum(np.sqrt(x * x + y * y + z * z) - 1, 0))


def energy(view, at):
    """Total kcal in each window of `at` (at.t[i] to at.end[i], seconds), resting included; NaN with no weight.
    view.person holds the person's sex, age_band and mass_kg."""
    mass = view.person.get("mass_kg")
    if not mass:
        return [np.nan] * len(at.t)
    out = []
    for a, b in zip(at.t, at.end):
        mets = REST_MET + MET_PER_MG * enmo_mg(view, a, b)
        out.append(mets * float(mass) * (b - a) / 3600)
    return out
