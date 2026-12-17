"""Walch et al. 2019: an Apple Watch's raw acceleration and heart rate through a night in the University of Michigan
sleep lab, beside the lab's polysomnography scored in 30-second stretches. Times are seconds since the lab recording
began; stages 0 wake, 1 to 4 N1 to N4, 5 REM, -1 unscored."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..files import Refused, time_key
from . import NO_CLOCK, describe, device, iso, place_on, write_people
from .labels import Keep, Rule

EPOCH = 30.0
BEFORE = 12 * 3600.0  # acceleration kept from this long before the lab recording starts


def _table(path: Path) -> np.ndarray:
    with open(path) as f:
        first = f.readline()
    return np.loadtxt(path, delimiter="," if "," in first else None, ndmin=2)


def _walch_people(raw: Path) -> list[str]:
    return sorted(p.name.split("_")[0] for p in (raw / "labels").glob("*_labeled_sleep.txt"))


def walch_person(raw: Path, pid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """One person's kept acceleration rows (t, x, y, z), heart rate rows (t, bpm), the stretches (t, stage) with motion
    recorded, and how many stretches were left out without it."""
    stages = _table(raw / "labels" / f"{pid}_labeled_sleep.txt")
    t0, t1 = stages[0, 0], stages[-1, 0] + EPOCH
    if np.any(np.diff(stages[:, 0]) != EPOCH):
        raise Refused(f"walch-2019 {pid}: label stretches are not every {EPOCH:g} seconds")
    acc = _table(raw / "motion" / f"{pid}_acceleration.txt")
    keep = (acc[:, 0] >= t0 - BEFORE) & (acc[:, 0] < t1)
    acc = acc[keep]
    order = np.argsort(acc[:, 0], kind="stable")
    acc = acc[order]
    per = np.histogram(acc[:, 0], bins=np.append(stages[:, 0], t1))[0]
    enough = per >= 0.5 * np.median(per[per > 0])  # under half the usual samples: the watch was off or flat
    hr = _table(raw / "heart_rate" / f"{pid}_heartrate.txt")
    hr = hr[(hr[:, 0] >= t0 - BEFORE) & (hr[:, 0] < t1)]
    return acc, hr, stages[enough], int((~enough).sum())


def walch_labels(stages: np.ndarray) -> dict[str, int]:
    """The scored stretches as the labels file holds them: 1 asleep (any sleep stage), 0 awake; unscored ones left out."""
    return {time_key(t): int(s > 0) for t, s in stages if s >= 0}


# ---- the recording ----

PSG, WATCH = "psg", "apple-watch"
STAGES = {0: "wake", 1: "n1", 2: "n2", 3: "n3", 4: "n3", 5: "rem", -1: "unknown"}  # N4, an older rule's stage, is N3 under AASM
LABELS = {"sleep-wake": Rule("sleep-wake", f"{PSG}.stages", given=True, digits=0,
                             keep=(Keep(f"{WATCH}.motion", "half-median", "under half the watch's usual samples"),))}


def micro(t: np.ndarray) -> np.ndarray:
    """Seconds as whole microseconds, the format's resolution; the watch's own stamps carry up to 15 decimals."""
    return np.round(t * 1e6).astype(np.int64)


def person(raw: Path, pid: str, dataset: dict) -> tuple[dict, dict]:
    """One person's night: the lab's stages, and the watch's acceleration and heart rate from BEFORE the lab recording
    began to its end, the stretch the bench has read since its first result. The file's second 0 is stored as 1970."""
    import pyarrow as pa
    from bodydata import recording

    stages = _table(raw / "labels" / f"{pid}_labeled_sleep.txt")
    t0, t1 = stages[0, 0], stages[-1, 0] + EPOCH
    if np.any(np.diff(stages[:, 0]) != EPOCH):
        raise Refused(f"walch-2019 {pid}: label stretches are not every {EPOCH:g} seconds")
    if strange := sorted(set(stages[:, 1].tolist()) - set(STAGES)):
        raise Refused(f"walch-2019 {pid}: stage {strange[0]:g}, which the dataset does not use")
    acc = _table(raw / "motion" / f"{pid}_acceleration.txt")
    acc = acc[(acc[:, 0] >= t0 - BEFORE) & (acc[:, 0] < t1)]
    acc = acc[np.argsort(acc[:, 0], kind="stable")]
    hr = _table(raw / "heart_rate" / f"{pid}_heartrate.txt")
    hr = hr[(hr[:, 0] >= t0 - BEFORE) & (hr[:, 0] < t1)]
    hr = hr[np.argsort(hr[:, 0], kind="stable")]
    rate = round(1 / float(np.median(np.diff(acc[:, 0])))) if len(acc) > 1 else 1
    streams = [
        {"id": f"{PSG}.stages", "device": PSG, "kind": "sleep-stage", "made_by": {"kind": "reference"}, "unit": "stage", "clock": "lab",
         "scored_by": {"kind": "psg"}, "note": "The lab's scoring in 30-second stretches. Stage 4 of the file, N4 under the older "
                                               "Rechtschaffen and Kales rules, is stored as n3; -1, a stretch the lab left unscored, as unknown."},
        {"id": f"{WATCH}.motion", "device": WATCH, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "g", "clock": "lab",
         "rate_hz": rate, "even": False, "sensor": "imu",
         "note": "The watch's raw acceleration on its own axes. Its sampling is uneven and differs by person; rate_hz is this "
                 "person's median. Stamps are rounded to the whole microsecond the format holds."},
        {"id": f"{WATCH}.hr", "device": WATCH, "kind": "heart-rate", "made_by": {"kind": "as-sold"}, "unit": "bpm", "clock": "lab",
         "grain_s": 1, "stamp": "end", "note": "The watch's own heart rate from its light sensor, every few seconds. The span each "
                                               "value covers is not documented; one second, stamped at its end, is assumed."},
    ]
    s = micro(stages[:, 0])
    tables = {
        f"{PSG}.stages": pa.table({"t": recording.stamps(s, "us"), "end": recording.stamps(s + micro(np.array([EPOCH]))[0], "us"),
                                   "stage": [STAGES[int(v)] for v in stages[:, 1]]}),
        f"{WATCH}.motion": pa.table({"t": recording.stamps(micro(acc[:, 0]), "us"), **{c: acc[:, 1 + j] for j, c in enumerate("xyz")}}),
        f"{WATCH}.hr": pa.table({"t": recording.stamps(micro(hr[:, 0]), "us"), "value": hr[:, 1]}),
    }
    devices = [
        device(PSG, "Polysomnography", "University of Michigan sleep lab", "reference", "head and body, as a sleep lab wires it",
               place_on("head", detail="polysomnography: EEG, eye and chin leads, scored by the lab"), "research-logger",
               "the lab's own scoring", "the lab's scoring software"),
        device(WATCH, "Apple Watch", "Apple", "device", "wrist, side not given", place_on("wrist"), "watch",
               "an app on the watch, sent to a server", "the authors' collection app", [{"id": "imu", "kind": "imu"}, {"id": "ppg", "kind": "ppg"}]),
    ]
    session = {"kind": "night", "start": iso(int(micro(np.array([t0]))[0])), "end": iso(int(micro(np.array([t1]))[0])),
               "tz_offset_min": 0, "setting": "lab", "note": "A night in the sleep lab, from its first scored stretch to the end of its last."}
    clocks = [{"id": "lab", "kind": "logger", "to_utc_ms": 0, "note": NO_CLOCK + " The authors put the watch on the lab's clock."}]
    files = [f for f in dataset.get("files", []) if Path(f["path"]).name.split("_")[0] == pid]
    return describe(dataset, pid, person={}, session=session, devices=devices, references={"sleep-wake": PSG, "sleep-stages": PSG}, clocks=clocks,
                    streams=streams, members=files, consent="Published by its authors on PhysioNet under the dataset's licence; "
                                                             "selftrials holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    return write_people(out, _walch_people(raw), lambda pid: person(raw, pid, dataset), say, only)
