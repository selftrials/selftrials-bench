"""Adapter: the rules a contributor's one Python file is run by, the entry every one-file step counter names.

Its measures name `src/<file>:count_steps` in the simple form, so the loader (measure_io.py) calls the file on each
span; load, steps_of and on_grid below are the loader's load_call, count_of and steps_grid, held equal by test_plain.

The file defines count_steps(t, x, y, z): t is seconds from the start, x, y and z are acceleration in g, each a 1-D
float64 numpy array of the same length. The readings are first put on an even grid of 100 a second by drawing straight
lines between the recorded ones, then rounded to 32-bit floats: the very numbers the site's playground and recording
pages hand the same function (selftrials_bench/sample.py writes them). It returns the total steps as a whole number,
or the time in seconds of each step it found, whose count is the answer. Anything else is refused with a message
saying what came back and what was wanted.
"""

import importlib.util
import numbers
import os
import traceback

import numpy as np

SRC = "/bench/src"
RATE = 100
SHAPE = "count_steps(t, x, y, z), returning a whole number of steps or a list of step times in seconds"


class Refused(Exception):
    pass


def first_line(e):
    """An exception's message cut to its first line, so a refusal stays one line whatever the contributor raised."""
    return (str(e).splitlines() or [""])[0]


def load(path):
    """The file's count_steps; any error while the file itself runs is refused with the file's own last words."""
    name = os.path.basename(path)
    if not os.path.isfile(path):
        raise Refused(f"there is no {name} in the run image: the algorithm file's keep and --file should name the same file")
    spec = importlib.util.spec_from_file_location("counter", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:  # noqa: BLE001 - whatever the contributor's file raises is reported, never a crash in the adapter
        traceback.print_exc()
        raise Refused(f"{name} could not be loaded: {type(e).__name__}: {first_line(e)}") from None
    fn = getattr(module, "count_steps", None)
    if not callable(fn):
        raise Refused(f"{name} has no function count_steps; define {SHAPE}")
    return fn


def steps_of(answer):
    """The count an answer gives: a whole number of zero or more, or the length of a flat sequence of step times."""
    got = type(answer).__name__
    if isinstance(answer, (bool, np.bool_)):
        raise Refused(f"count_steps returned {answer!r}, a {got}; return a whole number of steps or a list of step times")
    if isinstance(answer, numbers.Integral):
        if answer < 0:
            raise Refused(f"count_steps returned {answer}; a count of steps can't be below zero")
        return int(answer)
    if isinstance(answer, numbers.Real):
        raise Refused(f"count_steps returned {answer!r}, a {got}; return a whole number, for example int(round(steps))")
    if isinstance(answer, (list, tuple, np.ndarray)):
        try:
            times = np.asarray(answer, dtype=float)
        except (TypeError, ValueError):
            raise Refused(f"count_steps returned a {got} holding something other than numbers; return step times in seconds") from None
        if times.ndim != 1:
            raise Refused(f"count_steps returned a {got} of shape {times.shape}; return one flat list of step times in seconds")
        if not np.isfinite(times).all():
            raise Refused(f"count_steps returned a {got} with a missing or endless time; every step time should be a number of seconds")
        return len(times)
    raise Refused(f"count_steps returned a {got}; return a whole number of steps or a list of step times in seconds")


def on_grid(t, xyz, rate=RATE):
    """t as i / rate from 0 and x, y, z interpolated onto it from the first sample, as float32 widened to float64.
    The grid must stay selftrials_bench/sample.py's even() and adapters/steps.py's even(); test_plain.py holds all three equal."""
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * rate)) + 1) / rate
    values = np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)]).astype(np.float32).astype(np.float64)
    return np.arange(len(grid)) / rate, values


def count(fn, t, xyz, pid):
    axes = [np.ascontiguousarray(a, dtype=np.float64) for a in (t, xyz[:, 0], xyz[:, 1], xyz[:, 2])]
    try:
        answer = fn(*axes)
    except Exception as e:  # noqa: BLE001 - the traceback goes to the run's log, one line to its result
        traceback.print_exc()
        raise Refused(f"count_steps failed on {pid}: {type(e).__name__}: {first_line(e)}") from None
    return steps_of(answer)
