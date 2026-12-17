"""Adapter: steps over a whole wrist recording, by one open step counter run as its project runs it.

Each counter takes raw acceleration at the rate it was made for, so the recording is put on an even grid at that rate
by straight-line interpolation first; each algorithm file names the rate and the settings. The answer is the
counter's total for each span of the task's grid, from the readings stamped inside it: COUNTERS entries take steps'
view form, fn(view, at), as the loader (measure_io.py) calls them. CADENCE entries run the counter once over the whole
recording and give the steps it found in each window, as steps a minute.
"""

import ctypes
import os
import subprocess
import tempfile

import numpy as np

SRC = "/bench/src"
# Verisense's two documented settings: the repository's own (myscript.R) and Maylor et al. 2022's revision (Table 1)
VERISENSE = {"original": "3, 5, 15, -0.5, 3, 4, 0.001, 1.2", "revised": "4, 4, 20, -1.0, 4, 4, 0.01, 1.25"}


def even(t, xyz, rate):
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * rate)) + 1) / rate
    return grid, np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)])


def oak_seconds(t, xyz, setting):
    """Each whole second's middle and the steps find_walking gives it (its cadence in that second)."""
    from forest.oak.analysis import find_walking
    from forest.oak.preprocess import preprocess_bout

    start, vm = preprocess_bout(t, xyz[:, 0], xyz[:, 1], xyz[:, 2])
    per = find_walking(vm)
    return np.asarray(start, float)[: len(per)] + 0.5, per


def oak(t, xyz, setting):
    return int(np.sum(oak_seconds(t, xyz, setting)[1]))


def verisense_r(t, xyz, setting, out):
    """Rscript's printed `out`, where s is verisense_count_steps' steps in each second of the 15-a-second grid."""
    _, acc = even(t, xyz, 15)
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "acc.f64")
        acc.astype("<f8").tofile(data)
        script = (f"source('{SRC}/Verisense_step_algorithm/verisense_count_steps.R'); "
                  f"x <- matrix(readBin('{data}', 'double', n = {acc.size}, size = 8), ncol = 3, byrow = TRUE); "
                  f"s <- verisense_count_steps(x, c({VERISENSE[setting]})); cat({out})")
        got = subprocess.run(["Rscript", "--vanilla", "-e", script], capture_output=True, text=True)
    if got.returncode != 0:
        raise SystemExit(f"Rscript failed: {got.stderr.strip()[-300:]}")
    return got.stdout.strip().split()


def verisense(t, xyz, setting):
    return int(float(verisense_r(t, xyz, setting, "sum(s)")[-1]))


def verisense_seconds(t, xyz, setting):
    per = np.array(verisense_r(t, xyz, setting, "format(s, scientific = FALSE)"), float)
    return t[0] + np.arange(len(per)) + 0.5, per


def espruino_samples(t, xyz, setting):
    """Bangle.js 2 hands the counter x*x + y*y + z*z at 12.5 a second, 8192 to 1 g, each axis a 16-bit register; the
    steps it returns at each sample, stamped at that sample."""
    lib = ctypes.CDLL(f"{SRC}/stepcount.so")
    lib.stepcount_new.argtypes, lib.stepcount_new.restype = [ctypes.c_int], ctypes.c_int
    lib.stepcount_init()
    grid, acc = even(t, xyz, 12.5)
    raw = np.clip(np.round(acc * 8192), -32768, 32767).astype(np.int64)
    return grid, np.array([lib.stepcount_new(ctypes.c_int(int(m) & 0xFFFFFFFF).value) for m in (raw ** 2).sum(axis=1)], np.int64)


def espruino(t, xyz, setting):
    return int(espruino_samples(t, xyz, setting)[1].sum())


METHODS = {"oak": oak, "verisense": verisense, "espruino": espruino}
SERIES = {"oak": oak_seconds, "verisense": verisense_seconds, "espruino": espruino_samples}


def in_spans(method, setting="default"):
    """The counter's total over the readings stamped in each span, its end included."""
    def fn(view, at):
        t, cols = view.stamped("accel")
        xyz = np.column_stack([cols[c].astype(float) for c in "xyz"])
        out = []
        for a, b in zip(at.t, at.end):
            keep = (t >= a) & (t <= b)
            out.append(METHODS[method](t[keep].astype(float), xyz[keep], setting))
        return out
    fn.__name__ = method if setting == "default" else f"{method}_{setting}"
    return fn


COUNTERS = {"oak": in_spans("oak"), "espruino": in_spans("espruino"),
            "verisense-original": in_spans("verisense", "original"), "verisense-revised": in_spans("verisense", "revised")}


def per_window(when, steps, at):
    """Steps a minute in each window: the steps stamped from its start up to its end, scaled to 60 seconds."""
    when, steps = np.asarray(when, float), np.asarray(steps, float)
    return [float(steps[(when >= a) & (when < b)].sum()) * 60.0 / (b - a) for a, b in zip(at.t, at.end)]


def in_windows(method, setting="default"):
    """The counter run once over every reading, its steps then counted in each window."""
    def fn(view, at):
        t, cols = view.stamped("accel")
        return per_window(*SERIES[method](t.astype(float), np.column_stack([cols[c].astype(float) for c in "xyz"]), setting), at)
    fn.__name__ = f"{method}_cadence" if setting == "default" else f"{method}_{setting}_cadence"
    return fn


CADENCE = {"oak": in_windows("oak"), "espruino": in_windows("espruino"),
           "verisense-original": in_windows("verisense", "original"), "verisense-revised": in_windows("verisense", "revised")}
