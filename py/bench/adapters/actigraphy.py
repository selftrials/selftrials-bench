"""Adapter: pyActigraphy's count-based sleep/wake methods (Cole-Kripke, Sadeh, Scripps Clinic, Oakley) on raw acceleration.

Raw acceleration becomes ActiGraph counts with ActiGraph's open count method (agcounts), after straight-line
interpolation onto an even 30-a-second grid, in epochs aligned to the recording's start. Each method's algorithm
file says which counts it is given and why; a one-minute call covers both 30-second stretches in its minute. Each
SLEEP entry is sleep-wake's simple form, sleep_wake(t, x, y, z, epochs), as the loader (measure_io.py) calls it.
"""

import numpy as np
import pandas as pd

np.float = float  # pyActigraphy 1.2.3's Oakley still names np.float, the alias NumPy 1.24 removed; it was the builtin float
from agcounts.extract import get_counts
from pyActigraphy.io import BaseRaw

HZ = 30
ORIGIN = pd.Timestamp("2000-01-01 22:00:00")  # the data carry no clock time; none of these methods reads it


def as_is(c):
    return c


def actigraph_ck(c):
    """ActiLife's Cole-Kripke input, min(axis 1 / 100, 300), times 30 because CK("mean") divides each minute's sum by 30."""
    return 30.0 * np.minimum(c / 100.0, 300.0)


def actigraph_sadeh(c):
    return np.minimum(c, 300.0)


METHODS = {  # method: (counts from, epoch seconds, transform, zero epochs padded at each end, call)
    "cole-kripke": ("vm", 30, as_is, 0, lambda raw: raw.CK()),
    "cole-kripke-actigraph": ("y", 60, actigraph_ck, 5, lambda raw: raw.CK(settings="mean", rescoring=False)),
    "sadeh": ("vm", 60, as_is, 0, lambda raw: raw.Sadeh()),
    "sadeh-actigraph": ("y", 60, actigraph_sadeh, 5, lambda raw: raw.Sadeh(threshold=-4)),
    "scripps": ("vm", 30, as_is, 0, lambda raw: raw.Scripps()),
    "oakley": ("vm", 30, as_is, 0, lambda raw: raw.Oakley()),
}


def counts(t, xyz, epoch, axes):
    """Counts per epoch: the vector magnitude of the three axes' counts, or the watch's y axis alone."""
    start = np.floor(t[0] / 60.0) * 60.0
    stop = np.ceil(t[-1] / 60.0) * 60.0
    grid = start + np.arange(int(round((stop - start) * HZ))) / HZ
    cols = [1] if axes == "y" else [0, 1, 2]
    even = np.column_stack([np.interp(grid, t, xyz[:, i]) for i in cols])
    c = get_counts(even, freq=HZ, epoch=epoch).astype(float)
    return start, np.sqrt((c ** 2).sum(axis=1))


def calls(method, start, c):
    """The method's own calls (1 asleep, 0 awake) on counts c whose first epoch starts `start` seconds in."""
    axes, epoch, transform, pad, call = METHODS[method]
    x = np.concatenate([np.zeros(pad), transform(np.asarray(c, float)), np.zeros(pad)])
    index = pd.date_range(ORIGIN + pd.Timedelta(seconds=start - pad * epoch), periods=len(x), freq=f"{epoch}s")
    raw = BaseRaw(name="person", uuid="0", format="custom", axial_mode="tri-axial", start_time=index[0],
                  period=index[-1] - index[0] + pd.Timedelta(seconds=epoch), frequency=pd.Timedelta(seconds=epoch),
                  data=pd.Series(x, index=index), light=None)
    out = call(raw).dropna()
    return out.loc[index[pad]:index[len(x) - pad - 1]]


def expand(result, stretches):
    """Each 30-second stretch takes the call of the method's epoch holding it (a minute covers two stretches)."""
    width = pd.Timedelta(result.index.freq or pd.infer_freq(result.index))
    got = result.reindex((ORIGIN + pd.to_timedelta(stretches, unit="s")).floor(width))
    return got.to_numpy()


def sleep_wake(method):
    """The method's call for each 30-second stretch starting at `epochs`, from raw acceleration stamped at t."""
    def fn(t, x, y, z, epochs):
        axes, epoch = METHODS[method][:2]
        start, c = counts(t, np.column_stack([x, y, z]), epoch, axes)
        got = expand(calls(method, start, c), np.asarray(epochs, float))
        if np.isnan(got).any():
            raise SystemExit(f"{int(np.isnan(got).sum())} stretches fall outside the method's output")
        return got.astype(int)
    fn.__name__ = method.replace("-", "_")
    return fn


SLEEP = {m: sleep_wake(m) for m in METHODS}
