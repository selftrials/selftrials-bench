"""HAbitsLab's wrist energy dataset (Zenodo 14858226): 26 adults with obesity doing twelve 5-minute activities in a
lab, each followed by 5 minutes of rest, with a Fossil Sport smartwatch on the dominant wrist (acceleration at 20 a
second), an ActiGraph GT3X+ on the other hip (60 a second) and a Vmax Encore metabolic cart breath by breath.

The reference is energy per minute from the cart's oxygen uptake and carbon dioxide output by Weir's equation, over
the last three whole minutes of each activity the authors kept (they drop the first two while uptake settles). The
watch's Google Fit calories, read off at each activity's start and stop by the staff, are kept as the watch's own
answer. The archive is read in place and never unpacked; every member is checked against its pin."""

from __future__ import annotations

import io
import re
import sqlite3
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from bodydata.measures import ACTIVITIES

from ..files import Refused, read_member
from . import describe, device, iso, place_on, write_people
from .labels import Keep, Rule

DATASET = "habitslab-2025"
ARCHIVE = "Phase 2 - Data.zip"
ROOT = "Phase 2 - Data/"
CART, WATCH, HIP = "vmax-encore", "fossil-sport-gen-4", "actigraph-gt3x-plus"
LAB_TZ = ZoneInfo("America/Chicago")
STEADY_S, BOUT_S, MINUTE_S = 120, 300, 60  # the first two minutes of a bout are dropped, as the authors drop them
MAX_BREATH_S = 20  # a minute is scored only where no two breaths the cart kept are further apart than this
MAX_KCAL_MIN = 25.0  # a Google Fit reading over this many kcal a minute is a misread digit, not energy
WEIR_O2, WEIR_CO2 = 3.941, 1.106  # Weir 1949, kcal per litre of oxygen taken up and of carbon dioxide breathed out
MOTION = (Keep(f"{WATCH}.motion", "gaps", "watch motion missing"), Keep(f"{HIP}.motion", "gaps", "hip motion missing"))
LABELS = {"energy": Rule("energy", f"{CART}.energy", given=True, keep=MOTION),
          "activity": Rule("activity", f"{CART}.activities", keep=MOTION, words=ACTIVITIES),
          "active-minutes": Rule("active-minutes", f"{CART}.energy", given=True, keep=MOTION, digits=0,
                                 within=f"{CART}.activities")}
CONDITIONS = (("typing", "sedentary"), ("reading", "sedentary"), ("standing", "sedentary"), ("lying", "rest"),
              ("walking", "walk"), ("running", "run"), ("sweeping", "household"), ("step test", "stairs"))
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
BREATH = re.compile(r"^(\d\d):(\d\d):(\d\d)\d\d:\d\d:\d\d")
CONSENT = "Published by its authors under CC BY 4.0; selftrials holds no consent of its own from this person."


@dataclass(frozen=True)
class Bout:
    words: str
    start_us: int
    end_us: int
    full: bool  # ran its whole 5 minutes, with no stop time written early
    fit_kcal: float | None


def weir(vo2_l_min: np.ndarray, vco2_l_min: np.ndarray) -> np.ndarray:
    """Energy in kcal a minute from oxygen uptake and carbon dioxide output in litres a minute (Weir, J Physiol 1949;
    109:1-9, without the urinary nitrogen term)."""
    return WEIR_O2 * np.asarray(vo2_l_min, float) + WEIR_CO2 * np.asarray(vco2_l_min, float)


def per_minute(t_us: np.ndarray, rate: np.ndarray, starts: np.ndarray, gap_s: float = MAX_BREATH_S) -> np.ndarray:
    """kcal over each minute from `starts`, each breath's rate held from the breath before it to its own stamp (breaths
    stamped in the same second are averaged); NaN where the breaths do not cover the minute or leave a longer gap."""
    u, inv = np.unique(t_us, return_inverse=True)
    r = np.bincount(inv, rate) / np.bincount(inv)
    out = np.full(len(starts), np.nan)
    for k, a in enumerate(starts.tolist()):
        b = a + MINUTE_S * 10 ** 6
        j0, j1 = np.searchsorted(u, a, "right") - 1, np.searchsorted(u, b, "left")
        if j0 < 0 or j1 >= len(u) or np.any(np.diff(u[j0:j1 + 1]) > gap_s * 1e6):
            continue
        lo, hi = np.maximum(u[j0:j1], a), np.minimum(u[j0 + 1:j1 + 1], b)
        out[k] = float(np.sum(r[j0 + 1:j1 + 1] * (hi - lo)) / 6e7)
    return out


def steady_minutes(bouts: list[Bout]) -> np.ndarray:
    """The start of each scored minute: the third to fifth whole minutes of every kept bout, ending by its stop."""
    out = [b.start_us + s * 10 ** 6 for b in bouts for s in range(STEADY_S, BOUT_S, MINUTE_S)
           if b.start_us + (s + MINUTE_S) * 10 ** 6 <= b.end_us]
    return np.array(sorted(out), np.int64)


def condition(words: str) -> str:
    low = words.lower()
    return next((c for w, c in CONDITIONS if w in low or w.replace(" ", "") in low), "other")


class Held:
    def __init__(self, raw: Path, dataset: dict):
        self.zip = zipfile.ZipFile(raw / ARCHIVE)
        self.names = self.zip.namelist()
        self.pins = {m["path"]: m for m in dataset.get("members", [])}
        self.read: list[str] = []

    def bytes(self, name: str) -> bytes:
        self.read.append(name)
        return read_member(self.zip, name, self.pins.get(name))

    def find(self, pid: str, pattern: str) -> list[str]:
        return sorted(n for n in self.names if n.startswith(f"{ROOT}{pid}/") and re.search(pattern, n[len(ROOT) + len(pid) + 1:]))

    def one(self, pid: str, pattern: str, what: str) -> str:
        got = self.find(pid, pattern)
        if len(got) != 1:
            raise Refused(f"{pid}: {len(got) or 'no'} {what} files in the archive, where one is expected")
        return got[0]

    def people(self) -> list[str]:
        return sorted({n[len(ROOT):].split("/")[0] for n in self.names if re.match(rf"{re.escape(ROOT)}P\d{{4}}/", n)})


def cart(held: Held, pid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cart's breaths: each one's local clock time in microseconds after midnight, in time order, and its oxygen
    uptake and carbon dioxide output in litres a minute. Rows with a blank field are left out. The file's own date is
    not used: for P1019 and P1020 it is days before the visit the watch and the ActiGraph both record."""
    text = held.bytes(held.one(pid, r"^Metcart/[^/]*\(raw\)$", "metabolic cart (raw)")).decode("latin-1")
    t, vo2, vco2 = [], [], []
    for line in text.splitlines():
        m = BREATH.match(line)
        if not m or len(line) < 56:
            continue
        try:
            o2, co2 = float(line[24:32]), float(line[40:48])
        except ValueError:
            continue
        t.append(((int(m[1]) * 60 + int(m[2])) * 60 + int(m[3])) * 10 ** 6)
        vo2.append(o2)
        vco2.append(co2)
    if len(t) < 100:
        raise Refused(f"{pid}: the cart's file holds too few breaths")
    order = np.argsort(np.array(t, np.int64), kind="stable")  # P1016's export has one breath a second out of order
    return np.array(t, np.int64)[order], np.array(vo2)[order], np.array(vco2)[order]


def sheet(data: bytes) -> list[dict[str, str]]:
    """The activity log's first sheet as rows of {column letter: cell text}."""
    x = zipfile.ZipFile(io.BytesIO(data))
    words = ["".join(t.text or "" for t in si.iter(f"{SHEET}t")) for si in ET.fromstring(x.read("xl/sharedStrings.xml")).iter(f"{SHEET}si")]
    rows = []
    for r in ET.fromstring(x.read("xl/worksheets/sheet1.xml")).iter(f"{SHEET}row"):
        cells = {}
        for c in r.iter(f"{SHEET}c"):
            v = c.find(f"{SHEET}v")
            text = v.text if v is not None and v.text else ""
            cells[re.match(r"[A-Z]+", c.get("r")).group()] = words[int(text)] if c.get("t") == "s" and text else text
        rows.append(cells)
    return rows


def bouts(held: Held, pid: str, day: date) -> tuple[list[Bout], list[str]]:
    """Each activity the log keeps (its Include column 1, or every one where the log has no such column), and why
    others were left out. Start times are the log's local clock times on the cart's date."""
    rows = sheet(held.bytes(held.one(pid, r"^Calorie Harmony Phase 2 Activity Log\.xlsx$", "activity log")))
    head = next((r for r in rows if r.get("C", "").strip() == "Start Time"), None)
    if head is None:
        raise Refused(f"{pid}: the activity log has no Start Time column")
    include = next((k for k, v in head.items() if v.strip() == "Include"), None)
    midnight = datetime(day.year, day.month, day.day, tzinfo=LAB_TZ)
    to_us = lambda frac: round((midnight + timedelta(days=float(frac))).astimezone(timezone.utc).timestamp() * 1e6)  # noqa: E731
    out, left = [], []
    for r in rows[rows.index(head) + 1:]:
        words, start = r.get("A", "").strip(), r.get("C", "").strip()
        if not words or words == "Rest" or not re.fullmatch(r"0\.\d+", start):
            continue
        if include and r.get(include, "").strip() == "0":
            left.append(f"{words}: the log's Include column leaves it out")
            continue
        stop = r.get("D", "").strip()
        s = to_us(start)
        e = to_us(stop) if re.fullmatch(r"0\.\d+", stop) else s + BOUT_S * 10 ** 6
        fit = None
        if re.fullmatch(r"\d+", r.get("B", "").strip()) and re.fullmatch(r"\d+", r.get("E", "").strip()):
            fit = float(int(r["E"]) - int(r["B"]))
        out.append(Bout(words, s, min(e, s + BOUT_S * 10 ** 6), e >= s + BOUT_S * 10 ** 6, fit))
    return out, left


def subject(held: Held, pid: str) -> dict:
    """The ActiGraph file's subject settings: sex, age, mass in kg, and which side and hand the hip unit sat on."""
    data = held.bytes(held.one(pid, r"^Actigraph/[^/]*60sec\.agd$", "ActiGraph AGD"))
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "a.agd"
        p.write_bytes(data)
        con = sqlite3.connect(p)
        try:
            return dict(con.execute("select settingName, settingValue from settings").fetchall())
        finally:
            con.close()


def hip_motion(held: Held, pid: str) -> tuple[date, int, float, np.ndarray]:
    """The ActiGraph's raw file: the visit's date, its start in microseconds since 1970, its rate and the rows of x,
    y and z in g."""
    text = held.bytes(held.one(pid, r"^Actigraph/[^/]*RAW\.csv$", "ActiGraph RAW")).decode("latin-1")
    head, _, body = text.partition("Accelerometer X,Accelerometer Y,Accelerometer Z")
    rate = re.search(r"at (\d+) Hz", head)
    clock = re.search(r"Start Time (\d+):(\d+):(\d+)", head)
    when = re.search(r"Start Date (\d+)/(\d+)/(\d+)", head)
    if not (rate and clock and when and body):
        raise Refused(f"{pid}: the ActiGraph file's header does not give its rate, start time and date")
    xyz = np.array(body.replace("\r", "").replace("\n", ",").strip(",").split(","), float).reshape(-1, 3)
    start = datetime(int(when[3]), int(when[1]), int(when[2]), int(clock[1]), int(clock[2]), int(clock[3]), tzinfo=LAB_TZ)
    return start.date(), round(start.astimezone(timezone.utc).timestamp() * 1e6), float(rate[1]), xyz


def watch_motion(held: Held, pid: str, a_us: int, b_us: int) -> np.ndarray:
    """The watch's own acceleration files (each named by its first stamp in milliseconds) that fall in the session,
    as rows of stamp in microseconds, x, y and z in m/s2, in time order with repeated stamps dropped."""
    names = [n for n in held.find(pid, r"^Wrist [Dd]ata/Clean/Original/Accelerometer/\d+\.csv$")
             if a_us - 600 * 10 ** 6 <= int(n.rsplit("/", 1)[1][:-4]) * 1000 <= b_us]
    parts = []
    for n in names:
        lines = held.bytes(n).decode().splitlines()
        if not lines or lines[0].strip() != "datetime,Time,accX,accY,accZ":
            raise Refused(f"{n}: its columns are not datetime,Time,accX,accY,accZ")
        parts.append(np.array([ln.split(",")[1:] for ln in lines[1:] if ln.strip()], float).reshape(-1, 4))
    if not parts:
        raise Refused(f"{pid}: no watch acceleration falls in the session")
    rows = np.concatenate(parts)
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    rows = rows[np.concatenate([[True], np.diff(rows[:, 0]) > 0])]
    rows[:, 0] = np.round(rows[:, 0] * 1000)
    return rows[(rows[:, 0] >= a_us) & (rows[:, 0] <= b_us)]


def person(held: Held, pid: str, dataset: dict, say=print) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    held.read = []
    day, h0, rate, xyz = hip_motion(held, pid)
    clock_us, vo2, vco2 = cart(held, pid)
    midnight = round(datetime(day.year, day.month, day.day, tzinfo=LAB_TZ).astimezone(timezone.utc).timestamp() * 1e6)
    t = midnight + clock_us
    kept, left = bouts(held, pid, day)
    a_us, b_us = int(t[0]), int(t[-1])
    kept = [b for b in kept if b.end_us > a_us and b.start_us < b_us]  # a minute the cart doesn't cover is left out below
    if not kept:
        raise Refused(f"{pid}: no activity the log keeps falls inside the cart's recording")
    minutes = steady_minutes(kept)
    kcal = per_minute(t, weir(vo2, vco2), minutes)
    minutes, kcal = minutes[np.isfinite(kcal)], kcal[np.isfinite(kcal)]
    about = subject(held, pid)
    hip_side = (about.get("side") or "").lower() or None
    watch_side = {"left": "right", "right": "left"}.get(hip_side) if about.get("dominance") == "Non-Dominant" else None
    ht = h0 + np.round(np.arange(len(xyz)) * (1e6 / rate)).astype(np.int64)
    inside = (ht >= a_us) & (ht <= b_us)
    w = watch_motion(held, pid, a_us, b_us)
    stamps = lambda v: recording.stamps(np.asarray(v, np.int64), "us")  # noqa: E731
    tables = {
        f"{CART}.gas-exchange": pa.table({"t": stamps(t), "vo2": vo2 * 1000, "vco2": vco2 * 1000}),
        f"{CART}.energy": pa.table({"t": stamps(minutes), "value": np.round(kcal, 6)}),
        f"{CART}.activities": pa.table({"t": stamps([max(b.start_us, a_us) for b in kept]), "end": stamps([min(b.end_us, b_us) for b in kept]),
                                        "condition": [condition(b.words) for b in kept], "words": [b.words for b in kept]}),
        f"{HIP}.motion": pa.table({"t": stamps(ht[inside]), "x": xyz[inside, 0], "y": xyz[inside, 1], "z": xyz[inside, 2]}),
        f"{WATCH}.motion": pa.table({"t": stamps(w[:, 0]), "x": w[:, 1], "y": w[:, 2], "z": w[:, 3]}),
    }
    streams = [
        {"id": f"{CART}.gas-exchange", "device": CART, "kind": "gas-exchange", "made_by": {"kind": "reference"}, "unit": "mL/min",
         "clock": "lab", "note": "The cart's breath-by-breath oxygen uptake and carbon dioxide output, each row stamped at its "
                                 "breath to the second; rows the export leaves blank are left out."},
        {"id": f"{CART}.energy", "device": CART, "kind": "energy", "part": "total", "unit": "kcal", "clock": "lab", "grain_s": MINUTE_S,
         "stamp": "start", "made_by": {"kind": "algorithm", "name": "Weir 1949 per breath, held to each breath", "version": "1",
                                        "from": [f"{CART}.gas-exchange"]},
         "note": "Energy over each scored minute: the third, fourth and fifth whole minutes of each activity the log keeps, by "
                 "Weir's equation (3.941 VO2 + 1.106 VCO2, litres a minute) on each breath, held from the breath before it. "
                 f"A minute with two breaths more than {MAX_BREATH_S} s apart is left out."},
        {"id": f"{CART}.activities", "device": CART, "kind": "condition", "made_by": {"kind": "reference"}, "unit": "condition",
         "clock": "lab", "note": "Each activity the log keeps, from its start time to 5 minutes later or the stop time the "
                                 "staff wrote, in the log's own words."},
        {"id": f"{HIP}.motion", "device": HIP, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "g", "clock": "lab",
         "rate_hz": rate, "sensor": "imu", "range_g": 8,
         "note": "The ActiGraph's raw acceleration from ActiLife's RAW export, row i at its start plus i / rate seconds."},
        {"id": f"{WATCH}.motion", "device": WATCH, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "m/s2", "clock": "watch",
         "rate_hz": 20, "sensor": "imu", "note": "The watch's own acceleration files as the authors' app stamped them, about "
                                                  "20 a second; a stamp repeated across two files is kept once."},
    ]
    fit = [b for b in kept if b.full and b.fit_kcal is not None and 0 <= b.fit_kcal <= MAX_KCAL_MIN * BOUT_S / 60]
    if fit:
        tables[f"{WATCH}.energy"] = pa.table({"t": stamps([b.start_us for b in fit]), "value": [b.fit_kcal for b in fit]})
        streams.append({"id": f"{WATCH}.energy", "device": WATCH, "kind": "energy", "part": "total", "unit": "kcal",
                        "clock": "lab", "grain_s": BOUT_S, "stamp": "start", "made_by": {"kind": "as-sold"},
                        "note": "Google Fit's calories over each 5-minute activity: the day's total the staff read off at the "
                                "activity's start, taken from the one read at its stop. Google Fit had each person's own sex, "
                                "age, height and weight. An activity stopped early, missing a reading, or reading below zero or "
                                f"over {MAX_KCAL_MIN:g} kcal a minute (a misread digit) is left out."})
    devices = [
        device(CART, "Vmax Encore 29n", "Vyaire Medical", "reference", "face mask", place_on("head", detail="face mask"),
               "research-logger", "the cart's own breath-by-breath export", "Vmax", [{"id": "gas", "kind": "gas-analyser"}]),
        device(WATCH, "Fossil Sport (Gen 4), Wear OS with Google Fit", "Fossil", "device", "dominant wrist",
               place_on("wrist", watch_side, True), "watch", "the authors' own recording app on the watch", "Datagather",
               [{"id": "imu", "kind": "imu"}]),
        device(HIP, "ActiGraph GT3X+", "ActiGraph", "device", "hip, non-dominant side", place_on("hip", hip_side, False),
               "research-logger", "ActiLife's RAW export", "ActiLife", [{"id": "imu", "kind": "imu"}]),
    ]
    offset = int(datetime(day.year, day.month, day.day, 12, tzinfo=LAB_TZ).utcoffset().total_seconds() // 60)
    clocks = [{"id": "lab", "kind": "logger", "to_utc_ms": -offset * 60_000,
               "note": f"The cart, the activity log and the ActiGraph stamp Chicago wall time; {-offset} minutes are added."},
              {"id": "watch", "kind": "device", "to_utc_ms": 0, "note": "The watch's app stamps UTC in milliseconds."}]
    session = {"kind": "session", "start": iso(a_us), "end": iso(b_us), "tz_offset_min": offset, "setting": "lab",
               "note": "From the cart's first breath to its last. Twelve activities of 5 minutes, each followed by 5 "
                       "minutes of rest; only the last three minutes of each kept activity are scored."}
    for why in left:
        say(f"  {pid}: {why}")
    age = about.get("age", "")
    members = [held.pins[n] for n in dict.fromkeys(held.read)]
    return describe(dataset, pid, person={"sex": {"Female": "female", "Male": "male"}.get(about.get("sex")),
                                          "age_band": f"{int(age) // 5 * 5}-{int(age) // 5 * 5 + 4}" if age.isdigit() else None,
                                          "mass_kg": round(float(about["mass"]), 1) if about.get("mass") else None,
                                          "dominant_hand": watch_side},
                    session=session, devices=devices, references={"energy": CART}, clocks=clocks, streams=streams,
                    members=members, consent=CONSENT), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    held = Held(raw, dataset)
    people = [p for p in held.people() if held.find(p, r"^Metcart/[^/]*\(raw\)$")]
    for p in sorted(set(held.people()) - set(people)):
        say(f"  {p}: left out, the archive holds no metabolic cart file for this person")
    return write_people(out, people, lambda pid: person(held, pid, dataset, say), say, only)
