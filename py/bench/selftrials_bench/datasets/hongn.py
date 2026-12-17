"""Hongn and colleagues' wearable stress set (PhysioNet, "Wearable Device Dataset from Induced Stress and Structured
Exercise Sessions", 1.0.1, ODC-By): 36 people aged 18 to 31 in Buenos Aires with an Empatica E4 on the non-dominant
wrist through a stress protocol. Only its STRESS sessions are converted; the exercise sessions are not.

Two versions of the protocol ran. V1 (S01 to S18): a 3-minute baseline, a Stroop test, a 5-minute rest, the Trier
Mental Challenge Test (sums against the clock, aloud, with an annoying sound), a second rest, then three 30-second
tasks: arguing one's real opinion, arguing the opposite, and counting back from 1022 in 13s. V2 (f01 to f18) drops
the Stroop test, moves the second rest before the counting, lengthens the rests and shows a relaxing video in them.
The phases come from the band's button presses (tags.csv) as the authors' notebook and protocol figures lay them out;
V2's baseline has no press of its own and is the 3 minutes before its first. Each phase's spoken stress rating (0 to
10) is in Stress_Level_v1.csv or Stress_Level_v2.csv, one per phase.

Left as the authors' data_constraints.txt says: S02's export repeats its signals from a given row, and everything
from that row on is dropped; f07 kept the band's cover on, so its light and temperature are left out; f14 lost the
band mid-session, and only its second file (the whole protocol after the baseline) is read."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..files import Refused, safe_path, sha256_file
from . import describe, device, iso, place_on, write_people
from .labels import Rule

DATASET = "hongn-2025"
ROOT = "Wearable_Dataset/STRESS"
BAND, PROTOCOL = "empatica-e4", "protocol"
BASELINE_S = 180  # V2's baseline: the protocol's 3 minutes, ending at the first press
V1 = (("Baseline", "rest", 0, 1), ("Stroop", "stress-task", 2, 3), ("First Rest", "rest", 3, 4), ("TMCT", "stress-task", 4, 5),
      ("Second Rest", "rest", 5, 6), ("Real Opinion", "stress-task", 6, 7), ("Opposite Opinion", "stress-task", 8, 9),
      ("Subtract", "stress-task", 10, 11))
V2 = (("Baseline", "rest", None, 0), ("TMCT", "stress-task", 1, 2), ("First Rest", "rest", 2, 3),
      ("Real Opinion", "stress-task", 3, 4), ("Opposite Opinion", "stress-task", 5, 6), ("Second Rest", "rest", 6, 7),
      ("Subtract", "stress-task", 7, 8))
PRESSES = {"V1": 13, "V2": 9}
FOLDER = {"f14": "f14_b"}  # f14's baseline is in an unmarked first file; its second holds the rest of the protocol
DUPLICATED = {"S02": {"ACC.csv": 49545, "BVP.csv": 99091, "EDA.csv": 6195, "TEMP.csv": 6195}}  # data_constraints.txt's lines
COVERED = {"f07"}  # the band's cover stayed on: light and temperature are not valid
LABELS = {"stress": Rule("stress", f"{PROTOCOL}.phases", given=True, words=("rest", "task"), rating=f"{PROTOCOL}.ratings")}
CONSENT = "Published by its authors on PhysioNet under ODC-By 1.0; selftrials holds no consent of its own from this person."


def wall(text: str) -> int:
    """A time as the files write it (UTC, to the second) in microseconds since 1970."""
    return round(datetime.strptime(text.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() * 1e6)


def e4_file(text: str, name: str, cut: int | None = None) -> tuple[int, float, np.ndarray]:
    """One of Empatica's files as this dataset exports it: the start as a UTC date and time, the rate, then rows of
    numbers. `cut` is the file line (from 1) where a repeat of the signal begins; it and every row after are dropped."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    try:
        start, rate = wall(lines[0].split(",")[0]), float(lines[1].split(",")[0])
        values = np.array([[float(v) for v in ln.split(",")] for ln in lines[2:]])
    except (ValueError, IndexError):
        raise Refused(f"{name} is not a start time, a rate and rows of numbers") from None
    if cut is not None:
        if not np.array_equal(values[cut - 3], values[0]):
            raise Refused(f"{name}: line {cut} does not repeat the first row, as data_constraints.txt says it does")
        values = values[: cut - 3]
    if rate <= 0 or not np.all(np.isfinite(values)):
        raise Refused(f"{name}: its rate or a value is not a number")
    return start, rate, values


class Held:
    """The dataset's files, each checked against its pin as it is read."""

    def __init__(self, raw: Path, dataset: dict):
        self.raw, self.pins, self.read = raw, {f["path"]: f for f in dataset["files"]}, []

    def text(self, path: str) -> str:
        pin = self.pins.get(path)
        if pin is None:
            raise Refused(f"{path} is not a file the dataset pins")
        p = safe_path(self.raw, path)
        if sha256_file(p) != pin["sha256"]:
            raise Refused(f"{path} does not match its pinned sha256")
        self.read.append(path)
        return p.read_bytes().decode("utf-8-sig")

    def table(self, path: str) -> list[list[str]]:
        return [r for r in csv.reader(io.StringIO(self.text(path))) if any(c.strip() for c in r)]

    def people(self) -> list[str]:
        return [r[0].strip() for r in self.table("subject-info.csv")[1:] if r[0].strip()[:1] in ("S", "f") and len(r[0].strip()) == 3]


def phases(version: str, presses: list[int], start_us: int) -> list[tuple[str, str, int, int]]:
    """Each phase as (the dataset's name, condition, start, end); V2's baseline only where the band was on for it."""
    out = []
    for name, cond, a, b in V1 if version == "V1" else V2:
        s = presses[b] - BASELINE_S * 10 ** 6 if a is None else presses[a]
        if s >= start_us:
            out.append((name, cond, s, presses[b]))
    return out


def ratings(held: Held, version: str, pid: str) -> dict[str, float]:
    rows = held.table(f"Stress_Level_{version.lower()}.csv")
    head, mine = rows[0], next((r for r in rows[1:] if r[0].strip() == pid), None)
    if mine is None:
        raise Refused(f"{pid}: no row in Stress_Level_{version.lower()}.csv")
    return {h.strip(): float(v) for h, v in zip(head[1:], mine[1:])}


def person(held: Held, pid: str, dataset: dict, say=print) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    held.read = []
    info = next(r for r in held.table("subject-info.csv")[1:] if r[0].strip() == pid)
    version = info[6].strip()
    folder = f"{ROOT}/{FOLDER.get(pid, pid)}"
    presses = [wall(ln) for ln in held.text(f"{folder}/tags.csv").splitlines() if ln.strip()]
    if len(presses) != PRESSES[version]:
        raise Refused(f"{pid}: {len(presses)} button presses, protocol {version} has {PRESSES[version]}")
    cut = DUPLICATED.get(pid, {})
    stamps = lambda v: recording.stamps(np.asarray(v, np.int64), "us")  # noqa: E731
    at = lambda t0, rate, n: t0 + np.round(np.arange(n) * (1e6 / rate)).astype(np.int64)  # noqa: E731
    tables, streams, ends = {}, [], []

    def add(sid: str, entry: dict, cols: dict) -> None:
        tables[sid] = pa.table({k: stamps(v) if k == "t" else v for k, v in cols.items()})
        streams.append({"id": sid, "device": BAND, "made_by": {"kind": "as-sold"}, "clock": "e4", **entry})
        ends.append(int(cols["t"][-1]))

    t0, rate, acc = e4_file(held.text(f"{folder}/ACC.csv"), "ACC.csv", cut.get("ACC.csv"))
    start = t0
    add(f"{BAND}.motion", {"kind": "motion", "unit": "g/64", "rate_hz": rate, "sensor": "imu", "range_g": 2},
        {"t": at(t0, rate, len(acc)), "x": acc[:, 0], "y": acc[:, 1], "z": acc[:, 2]})
    t0, rate, eda = e4_file(held.text(f"{folder}/EDA.csv"), "EDA.csv", cut.get("EDA.csv"))
    add(f"{BAND}.eda", {"kind": "eda", "unit": "uS", "rate_hz": rate, "sensor": "eda"}, {"t": at(t0, rate, len(eda)), "value": eda[:, 0]})
    if pid not in COVERED:
        t0, rate, bvp = e4_file(held.text(f"{folder}/BVP.csv"), "BVP.csv", cut.get("BVP.csv"))
        add(f"{BAND}.bvp", {"kind": "ppg", "unit": "channels", "rate_hz": rate, "sensor": "ppg", "processing": "device-filtered",
                            "channels": [{"name": "bvp", "unit": "relative", "light": None}],
                            "note": "The band's blood volume pulse, its own processing of its green and red light."},
            {"t": at(t0, rate, len(bvp)), "bvp": bvp[:, 0]})
        t0, rate, temp = e4_file(held.text(f"{folder}/TEMP.csv"), "TEMP.csv", cut.get("TEMP.csv"))
        add(f"{BAND}.skin-temperature", {"kind": "skin-temperature", "unit": "degC", "grain_s": 1 / rate, "stamp": "start"},
            {"t": at(t0, rate, len(temp)), "value": temp[:, 0]})
    else:
        say(f"  {pid}: light and temperature left out, the band's cover was on")
    spans = phases(version, presses, start)
    if len(spans) < len(V1 if version == "V1" else V2):
        say(f"  {pid}: the baseline is left out, the band was not on for the 3 minutes before the first press")
    said = ratings(held, version, pid)
    tables[f"{PROTOCOL}.phases"] = pa.table({"t": stamps([s for _, _, s, _ in spans]), "end": stamps([e for _, _, _, e in spans]),
                                             "condition": [c for _, c, _, _ in spans], "words": [n for n, _, _, _ in spans]})
    tables[f"{PROTOCOL}.ratings"] = pa.table({"t": stamps([s for _, _, s, _ in spans]), "value": [said[n] for n, _, _, _ in spans]})
    streams += [
        {"id": f"{PROTOCOL}.phases", "device": PROTOCOL, "kind": "condition", "made_by": {"kind": "reference"}, "unit": "condition",
         "clock": "e4", "note": "The protocol's phases between the band's button presses, named as the authors name them; the "
                                "Stroop test, the sums, the two opinions and the counting are stress tasks, the baseline and "
                                "the rests are rest. The moments between a task and the next press are in no phase."},
        {"id": f"{PROTOCOL}.ratings", "device": PROTOCOL, "kind": "rating", "made_by": {"kind": "reference"}, "unit": "level",
         "clock": "e4", "question": "How stressed do you feel, from 1 to 10? (asked aloud, before and after each phase)",
         "scale": {"min": 0, "max": 10},
         "note": "The rating the authors' Stress_Level file gives for each phase, one each, stamped at the phase's start: the "
                 "file does not say whether it was the rating spoken before the phase or after it. Some are 0 or halves."}]
    devices = [device(PROTOCOL, "The study's protocol", "Hongn and colleagues, ITBA", "reference", "not worn: the protocol's timeline",
                      place_on("other", detail="the phases marked by button presses on the band, and the ratings spoken aloud"),
                      "annotation", "annotated", "the authors' tags.csv and Stress_Level files"),
               device(BAND, "Empatica E4", "Empatica", "device", "non-dominant wrist", place_on("wrist", None, False), "band",
                      "recorded on the band, exported from E4 connect as Empatica's CSV files", "E4 connect",
                      [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}, {"id": "eda", "kind": "eda"},
                       {"id": "temperature", "kind": "temperature"}])]
    clocks = [{"id": "e4", "kind": "device", "to_utc_ms": 0,
               "note": "The band's clock in UTC, as the files give it; the authors moved every date by the same random number "
                       "of days, over a year, so the dates are not the days anything happened on."}]
    end = max(ends)
    session = {"kind": "session", "start": iso(start), "end": iso(end), "tz_offset_min": 0, "setting": "lab" if version == "V1" else "home",
               "note": f"Protocol {version}, from the band's first sample to its last. "
                       + ("In a lab at ITBA, Buenos Aires." if version == "V1" else "Run remotely, the person at home, which the "
                                                                                   "authors say made the rests more relaxed.")}
    sex = {"m": "male", "f": "female"}.get(info[1].strip())
    age = info[2].strip()
    members = [held.pins[n] for n in dict.fromkeys(held.read)]
    return describe(dataset, pid, person={"sex": sex, "age_band": f"{int(age) // 5 * 5}-{int(age) // 5 * 5 + 4}" if age.isdigit() else None,
                                          "mass_kg": float(info[4]) if info[4].strip().replace(".", "").isdigit() else None},
                    session=session, devices=devices, references={"stress": PROTOCOL}, clocks=clocks, streams=streams,
                    members=members, consent=CONSENT), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    held = Held(raw, dataset)
    return write_people(out, held.people(), lambda pid: person(held, pid, dataset, say), say, only)
