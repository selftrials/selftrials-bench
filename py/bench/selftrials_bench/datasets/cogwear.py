"""CogWear (Grzeszczyk and colleagues, PhysioNet 2023, ODbL 1.0): young adults in Warsaw wearing an Empatica E4 and a
Samsung Galaxy Watch4 through a Stroop test and a 3-minute baseline of sitting still. The Stroop test is a cognitive
load more than a stress, and the pages say so.

Each phase is its own set of files, stamped in unix time row by row; the Stroop test came first, the baseline a minute
or two after it. A phase runs from the latest first row of the E4's files to their earliest last row, and each file's
rows more than a second outside its phase are dropped. Pilot people 0 to 10 came once; the
gamification people 11 to 24 came twice, two weeks apart, and only their first visit (pre) is read, so each person is
one recording. Person 20's baseline files are byte for byte its Stroop files, so it is left out; there is no 19. The
Muse headband's EEG and the gamified surveys are not read. Pilot 3 wore no watch, and pilot 3's Stroop skin
conductance file is named empatica_emda.csv. The watch writes its light in batches a little out of time order, so its
rows are sorted by their own stamps; pilots 1, 5 and 7's watch files stamp to the whole second and are left out."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from ..files import Refused
from . import describe, device, iso, place_on, write_people
from .hongn import Held as Pinned
from .labels import Rule

DATASET = "cogwear-2023"
BAND, WATCH, PROTOCOL = "empatica-e4", "samsung-galaxy-watch-4", "protocol"
PHASES = (("cognitive_load", "stress-task", "Stroop test"), ("baseline", "rest", "Baseline"))
PILOT, SURVEY = range(0, 11), (11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24)
E4_FILES = ("empatica_bvp.csv", "empatica_eda.csv", "empatica_emda.csv", "empatica_temp.csv")
WHOLE_SECONDS = (1, 5, 7)  # pilots whose watch stamps its light to the whole second, about 6 a second with gaps: left out
LABELS = {"stress": Rule("stress", f"{PROTOCOL}.phases", given=True, words=("rest", "task"))}
CONSENT = "Published by its authors on PhysioNet under ODbL 1.0; selftrials holds no consent of its own from this person."


class Held(Pinned):
    def people(self) -> list[str]:
        return [str(n) for n in (*PILOT, *SURVEY)]

    def rows(self, path: str, sort: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """A stamped file: each row's unix time in whole microseconds and its value, in time order. With `sort` the rows
        are put in time order first and a row repeating an earlier row's time is dropped (the watch writes in batches)."""
        table = list(csv.reader(io.StringIO(self.text(path))))
        head = [h.strip() for h in table[0]]
        if "time" not in head or len(head) != 2:
            raise Refused(f"{path}: the header is not a value and time")
        k = head.index("time")
        try:
            data = np.array([[float(r[1 - k]), float(r[k])] for r in table[1:] if r])
        except (ValueError, IndexError):
            raise Refused(f"{path}: a row is not two numbers") from None
        t = np.round(data[:, 1] * 1e6).astype(np.int64)
        if sort:
            order = np.argsort(t, kind="mergesort")
            t, data = t[order], data[order]
            first = np.concatenate([[True], np.diff(t) > 0])
            t, data = t[first], data[first]
        if len(t) < 2 or np.any(np.diff(t) <= 0) or not np.all(np.isfinite(data[:, 0])):
            raise Refused(f"{path}: its times are not in order or a value is not a number")
        return t, data[:, 0]


def folder(pid: str) -> str:
    return f"pilot/{pid}" if int(pid) in PILOT else f"survey_gamification/{pid}/pre"


def joined(held: Held, pid: str, names: tuple[str, ...], bounds: dict, sort: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """One signal over both phases, the first of `names` each phase holds, each phase's rows inside its `bounds` (the
    watch's Stroop file runs on past the Stroop); None where a phase holds none of them."""
    parts = []
    for phase, _, _ in PHASES:
        name = next((n for n in names if f"{folder(pid)}/{phase}/{n}" in held.pins), None)
        if name is None:
            return None
        t, v = held.rows(f"{folder(pid)}/{phase}/{name}", sort)
        inside = (t >= bounds[phase][0]) & (t <= bounds[phase][1])
        parts.append((t[inside], v[inside]))
    t, v = (np.concatenate(x) for x in zip(*parts))
    order = np.argsort(t, kind="mergesort")
    if np.any(np.diff(t[order]) <= 0):
        raise Refused(f"{pid}: its two phases overlap in time")
    return t[order], v[order]


def person(held: Held, pid: str, dataset: dict) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    held.read = []
    stamps = lambda v: recording.stamps(np.asarray(v, np.int64), "us")  # noqa: E731
    spans, bounds = [], {}
    for phase, cond, words in PHASES:
        ends = [held.rows(f"{folder(pid)}/{phase}/{n}")[0][[0, -1]] for n in E4_FILES if f"{folder(pid)}/{phase}/{n}" in held.pins]
        start, end = max(int(e[0]) for e in ends), min(int(e[1]) for e in ends)
        spans.append((words, cond, start, end))
        bounds[phase] = (start - 10 ** 6, end + 10 ** 6)
    spans.sort(key=lambda s: s[2])
    tables, streams = {}, []
    signals = [(BAND, "bvp", ("empatica_bvp.csv",), {"kind": "ppg", "unit": "channels", "rate_hz": 64, "sensor": "ppg",
                                                       "processing": "device-filtered", "channels": [{"name": "bvp", "unit": "relative", "light": None}],
                                                       "note": "The band's blood volume pulse, its own processing of its green and red light."}),
               (BAND, "eda", ("empatica_eda.csv", "empatica_emda.csv"), {"kind": "eda", "unit": "uS", "rate_hz": 4, "sensor": "eda"}),
               (BAND, "skin-temperature", ("empatica_temp.csv",), {"kind": "skin-temperature", "unit": "degC", "grain_s": 0.25, "stamp": "start"}),
               (WATCH, "ppg", ("samsung_bvp.csv",), {"kind": "ppg", "unit": "channels", "rate_hz": 25, "sensor": "ppg", "processing": "raw",
                                                     "channels": [{"name": "green", "unit": "raw", "light": "green"}],
                                                     "note": "The watch's raw green light, as Samsung's Health Sensor SDK gives it, about 25 a "
                                                             "second; some pilot visits have long gaps and far fewer rows."})]
    worn = set()
    for dev, name, files, entry in signals:
        got = joined(held, pid, files, bounds, sort=dev == WATCH)
        if got is None or dev == WATCH and int(pid) in WHOLE_SECONDS:
            continue
        t, v = got
        col = entry["channels"][0]["name"] if entry["kind"] == "ppg" else "value"
        tables[f"{dev}.{name}"] = pa.table({"t": stamps(t), col: v})
        streams.append({"id": f"{dev}.{name}", "device": dev, "made_by": {"kind": "as-sold"}, "clock": "unix", **entry})
        worn.add(dev)
    tables[f"{PROTOCOL}.phases"] = pa.table({"t": stamps([s for _, _, s, _ in spans]), "end": stamps([e for _, _, _, e in spans]),
                                             "condition": [c for _, c, _, _ in spans], "words": [w for w, _, _, _ in spans]})
    streams.append({"id": f"{PROTOCOL}.phases", "device": PROTOCOL, "kind": "condition", "made_by": {"kind": "reference"},
                    "unit": "condition", "clock": "unix",
                    "note": "Each phase from the latest first row of the E4's files to their earliest last row: the Stroop test (four keys for the ink's "
                            "colour, from PsyToolkit) as a stress task, then sitting still for about 3 minutes as rest."})
    devices = [device(PROTOCOL, "The study's protocol", "Grzeszczyk and colleagues, Sano Centre", "reference",
                      "not worn: the protocol's timeline", place_on("other", detail="one set of files for each phase"),
                      "annotation", "annotated", "the dataset's folder for each phase"),
               device(BAND, "Empatica E4", "Empatica", "device", "wrist, side not given", place_on("wrist"), "band",
                      "recorded on the band, exported as stamped CSV files", "E4",
                      [{"id": "ppg", "kind": "ppg"}, {"id": "eda", "kind": "eda"}, {"id": "temperature", "kind": "temperature"}])]
    if WATCH in worn:
        devices.append(device(WATCH, "Samsung Galaxy Watch4", "Samsung", "device", "wrist, side not given", place_on("wrist"),
                              "watch", "the study's own watch app, through Samsung's Health Sensor SDK", "Samsung Health Sensor SDK",
                              [{"id": "ppg", "kind": "ppg"}]))
    first = min(int(tb["t"].cast("int64").to_numpy()[0]) for tb in tables.values())
    last = max(int(tb["t"].cast("int64").to_numpy()[-1]) for tb in tables.values())
    clocks = [{"id": "unix", "kind": "device", "to_utc_ms": 0,
               "note": "Each row's unix time as the files give it. Some visits read years apart, so the dates may be the "
                       "devices' own and not the days anything happened on; within a visit the devices agree to a few seconds."}]
    session = {"kind": "session", "start": iso(first), "end": iso(last), "tz_offset_min": 0, "setting": "lab",
               "note": "One visit: the Stroop test, then the baseline, from the first row of any file to the last."}
    members = [held.pins[n] for n in dict.fromkeys(held.read)]
    return describe(dataset, pid, person={}, session=session, devices=devices, references={"stress": PROTOCOL}, clocks=clocks,
                    streams=streams, members=members, consent=CONSENT), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    held = Held(raw, dataset)
    return write_people(out, held.people(), lambda pid: person(held, pid, dataset), say, only)
