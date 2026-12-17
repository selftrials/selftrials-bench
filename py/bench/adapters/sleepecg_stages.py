"""Adapter: sleep stages from heartbeat times with sleepecg's pretrained classifiers (Hofer and Brunner, BSD-3-Clause).

STAGERS[<classifier>] is sleep-stages' view form, fn(view, at): the view's beat intervals become heartbeat times from
the first stretch to call, the recording's local clock time at that moment is the start time the models read, and
sleepecg.stage() calls every 30-second stretch. Age and sex, which the models also read, are not in the view, so
they are left out; sleepecg then puts each at its training average. The WAKE-REM-NREM models tell no light sleep
from deep, so they answer wake, nrem or rem, as a `classes: 3` algorithm does."""

from datetime import datetime, timedelta

import numpy as np

EPOCH = 30
TO_STAGE = {"WAKE": "wake", "REM": "rem", "NREM": "nrem"}


def beat_times(view) -> np.ndarray:
    """Every beat's time in seconds from the view's origin: each row closes an interval, so the first opens it."""
    if not view.has("beats"):
        raise ValueError("this device gives no beat intervals")
    t, cols = view.stamped("beats")
    if not len(t):
        raise ValueError("the recording holds no beats")
    return np.concatenate([[t[0] - cols["ms"][0] / 1000.0], t])


def local_time(view, seconds: float):
    """The clock time `seconds` after the view's origin, on the recording's own local clock."""
    origin = datetime.strptime(view.about["origin"][:26], "%Y-%m-%dT%H:%M:%S.%f")
    offset = (view.about.get("session") or {}).get("tz_offset_min") or 0
    return (origin + timedelta(seconds=seconds, minutes=offset)).time()


def stager(name: str):
    def stage(view, at) -> list[str | None]:
        import sleepecg

        clf = sleepecg.load_classifier(name, "SleepECG")
        first = float(at.t[0])
        index = np.round((np.asarray(at.t) - first) / EPOCH).astype(int)
        if np.any(np.abs(first + index * EPOCH - at.t) > 1e-6):
            raise ValueError("sleepecg stages 30-second stretches laid end to end; these are not on one 30-second lattice")
        beats = beat_times(view) - first
        record = sleepecg.SleepRecord(sleep_stages=np.zeros(index[-1] + 1, int), sleep_stage_duration=EPOCH,
                                      recording_start_time=local_time(view, first), heartbeat_times=beats[beats >= 0])
        called = sleepecg.stage(clf, record, return_mode="str")
        return [TO_STAGE[called[i]] for i in index]

    stage.__name__ = f"sleepecg_{name.replace('-', '_')}"
    return stage


STAGERS = {name: stager(name) for name in ("wrn-gru-mesa", "wrn-gru-mesa-weighted")}
