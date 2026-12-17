"""LifeSnaps (Zenodo 7229547, version 4, CC BY 4.0): 71 adults in Greece, Cyprus, Italy and Sweden who wore a Fitbit
Sense for about four months in 2021 and early 2022 and answered a phone check-in three times a day. Only the authors'
two CSV files are read, the daily and the hourly ones: Fitbit's daily values and each check-in's answer. The minute data
(fitbit.bson, 9.7 GB unpacked) is not fetched.

The Context and Mood check-in asked how the person felt right now, one of seven words. The hourly file gives each answer
as a one in that word's column on the hour it was given; the daily file gives Fitbit's Stress Management Score (1 to
100, higher for fewer signs of stress, 0 where none was worked out) and resting heart rate. Dates and hours are the
person's own; no time zone is given, so they are stored as if UTC. Only people with an answered check-in are converted."""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..files import Refused, safe_path, sha256_file
from . import EPOCH, describe, device, iso, place_on, write_people
from .labels import Rule

DATASET = "lifesnaps-2022"
DAILY, HOURLY = "daily_fitbit_sema_df_unprocessed.csv", "hourly_fitbit_sema_df_unprocessed.csv"
WATCH, CHECKINS = "fitbit-sense", "checkins"
MOODS = ("ALERT", "HAPPY", "NEUTRAL", "RESTED/RELAXED", "SAD", "TENSE/ANXIOUS", "TIRED")
TENSE = "TENSE/ANXIOUS"
DAY_US, HOUR_US = 86_400 * 10 ** 6, 3_600 * 10 ** 6
LABELS = {"stress": Rule("stress", f"{CHECKINS}.days", given=True, words=("rest", "task", "day"), rating=f"{CHECKINS}.tense")}
CONSENT = "Published by its authors on Zenodo under CC BY 4.0; selftrials holds no consent of its own from this person."
QUESTION = "How do you feel right now? (one of: alert, happy, neutral, rested/relaxed, sad, tense/anxious, tired)"


def day_us(d: str) -> int:
    return int((datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc) - EPOCH) / timedelta(microseconds=1))


def number(v: str) -> float | None:
    v = v.strip()
    return float(v) if v else None


class Held:
    """The two CSV files, each checked against its pin as it is read, and kept read."""

    def __init__(self, raw: Path, dataset: dict):
        self.pins = {f["path"]: f for f in dataset["files"]}
        self.tables = {}
        for name in (DAILY, HOURLY):
            p = safe_path(raw, name)
            if sha256_file(p) != self.pins[name]["sha256"]:
                raise Refused(f"{name} does not match its pinned sha256")
            self.tables[name] = list(csv.DictReader(io.StringIO(p.read_text("utf-8"))))
        self.days: dict[str, dict[str, dict]] = {}
        for r in self.tables[DAILY]:
            if r["date"] in self.days.setdefault(r["id"], {}):
                raise Refused(f"{DAILY}: {r['id']} has two rows for {r['date']}")
            self.days[r["id"]][r["date"]] = r
        self.answers: dict[str, list[tuple[str, int, str]]] = {}
        for r in self.tables[HOURLY]:
            said = [m for m in MOODS if r[m].strip()]
            if not said:
                continue
            ones = [m for m in MOODS if r[m].strip() not in ("0.0", "")]
            if len(said) != len(MOODS) or len(ones) != 1 or float(r[ones[0]]) != 1.0:
                raise Refused(f"{HOURLY}: {r['id']} on {r['date']} at hour {r['hour']} is not one word marked 1 among the seven")
            self.answers.setdefault(r["id"], []).append((r["date"], int(float(r["hour"])), ones[0]))

    def people(self) -> list[str]:
        return sorted(self.answers)


def person(held: Held, pid: str, dataset: dict) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    stamps = lambda v: recording.stamps(np.asarray(v, np.int64), "us")  # noqa: E731
    answers = sorted(held.answers[pid])
    days = held.days.get(pid, {})
    said: dict[str, list[str]] = {}
    for d, _, mood in answers:
        said.setdefault(d, []).append(mood)
    rated = sorted(said)
    tables = {
        f"{CHECKINS}.mood": pa.table({"t": stamps([day_us(d) + h * HOUR_US for d, h, _ in answers]),
                                      "end": stamps([day_us(d) + (h + 1) * HOUR_US for d, h, _ in answers]),
                                      "label": [m for _, _, m in answers]}),
        f"{CHECKINS}.days": pa.table({"t": stamps([day_us(d) for d in rated]), "end": stamps([day_us(d) + DAY_US for d in rated]),
                                      "condition": ["free-living"] * len(rated), "words": ["day"] * len(rated)}),
        f"{CHECKINS}.tense": pa.table({"t": stamps([day_us(d) for d in rated]),
                                       "value": [said[d].count(TENSE) / len(said[d]) for d in rated]}),
    }
    rows = []
    for d, r in sorted(days.items()):
        score, rest = number(r["stress_score"]), number(r["resting_hr"])
        if score:
            rows.append((d, "stress.fitbit", score, "score"))
        if rest:
            rows.append((d, "hr.resting", rest, "bpm"))
    n = len(rows)
    tables[f"{WATCH}.daily"] = pa.table({
        "t": stamps([day_us(d) for d, _, _, _ in rows]), "end": pa.nulls(n, recording.STAMP),
        "date": pa.array([date.fromisoformat(d) for d, _, _, _ in rows], pa.date32()), "type": [k for _, k, _, _ in rows],
        "value": [float(v) for _, _, v, _ in rows], "unit": [u for _, _, _, u in rows], "attrs": pa.nulls(n, pa.string())})
    streams = [
        {"id": f"{CHECKINS}.mood", "device": CHECKINS, "kind": "label", "made_by": {"kind": "reference"}, "unit": "label", "clock": "local",
         "vocabulary": "LifeSnaps' Context and Mood check-in: ALERT, HAPPY, NEUTRAL, RESTED/RELAXED, SAD, TENSE/ANXIOUS, TIRED",
         "note": f"Each answered check-in, as the hour it was given; the hourly file keeps one answer an hour. {QUESTION}"},
        {"id": f"{CHECKINS}.days", "device": CHECKINS, "kind": "condition", "made_by": {"kind": "reference"}, "unit": "condition",
         "clock": "local", "note": "Each calendar day on which the person answered at least one check-in."},
        {"id": f"{CHECKINS}.tense", "device": CHECKINS, "kind": "rating", "made_by": {"kind": "reference"}, "unit": "level",
         "clock": "local", "question": QUESTION, "scale": {"min": 0, "max": 1},
         "note": "Worked out by selftrials, not asked: the share of the day's answered check-ins that said tense or anxious, "
                 "stamped at the day's start."},
        {"id": f"{WATCH}.daily", "device": WATCH, "kind": "record", "made_by": {"kind": "as-sold"}, "unit": "record", "clock": "local",
         "note": "Fitbit's own daily values as the authors exported them: the Stress Management Score (1 to 100, higher for "
                 "fewer signs of stress; the file's 0s, days with no score, are left out) and resting heart rate. Each row is "
                 "stamped at its day's start; the file does not say when in the day Fitbit gave it."},
    ]
    devices = [device(CHECKINS, "LifeSnaps' phone check-ins", "the LifeSnaps authors (RAIS project)", "reference",
                      "not worn: answered on the person's phone", place_on("other", detail="a phone survey three times a day"),
                      "annotation", "annotated", "the authors' hourly CSV"),
               device(WATCH, "Fitbit Sense", "Fitbit (Google)", "device", "wrist, side not given", place_on("wrist"), "watch",
                      "Fitbit's own export, gathered by the authors", "the authors' daily CSV",
                      [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}, {"id": "eda", "kind": "eda"},
                       {"id": "temperature", "kind": "temperature"}])]
    clocks = [{"id": "local", "kind": "device", "to_utc_ms": 0,
               "note": "The person's own dates and hours, as the files give them. No time zone is given, so they are stored "
                       "as if UTC; participants lived in Greece, Cyprus, Italy and Sweden."}]
    every = sorted({*days, *said})
    session = {"kind": "session", "start": iso(day_us(every[0])), "end": iso(day_us(every[-1]) + DAY_US), "tz_offset_min": 0,
               "setting": "free-living", "note": "From the first day the person has a Fitbit value or a check-in to the last."}
    first = next(iter(days.values()), {})
    sex = {"MALE": "male", "FEMALE": "female"}.get(first.get("gender", "").strip())
    members = [held.pins[DAILY], held.pins[HOURLY]]
    return describe(dataset, pid, person={"sex": sex, "age_band": None}, session=session, devices=devices,
                    references={"stress": CHECKINS}, clocks=clocks, streams=streams, members=members, consent=CONSENT), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    held = Held(raw, dataset)
    return write_people(out, held.people(), lambda pid: person(held, pid, dataset), say, only)


def morning(rec) -> dict[str, tuple[str, str]]:
    """Each day's first answered check-in stamped before 13:00, as {date: (hour, word)}, for the usefulness pilot."""
    t = rec.table(f"{CHECKINS}.mood").to_pydict()
    out: dict[str, tuple[str, str]] = {}
    for when, word in sorted(zip(t["t"], t["label"])):
        if when.hour < 13:
            out.setdefault(when.date().isoformat(), (when.strftime("%H:%M"), word))
    return out


def daily(rec, kind: str) -> dict[str, float]:
    t = rec.table(f"{WATCH}.daily").to_pydict()
    return {d.isoformat(): v for d, k, v in zip(t["date"], t["type"], t["value"]) if k == kind}


def tense_share(rec) -> dict[str, float]:
    t = rec.table(f"{CHECKINS}.tense").to_pydict()
    return {when.date().isoformat(): v for when, v in zip(t["t"], t["value"])}

