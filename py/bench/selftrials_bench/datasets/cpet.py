"""Lab VO2max: a watch's own VO2max estimate beside the VO2max a metabolic cart measured in a maximal treadmill test,
one pair per person. Lambe 2025 (Apple Watch, seven models), Lambe 2026 (Apple Watch Series 10) and Carrier 2025
(Garmin fēnix 6) publish only those numbers, so only the watches' own answers are scored on them.

Each dataset gives no times, so a person's recording is one second on a stand-in clock holding two rows: the cart's
VO2max and the watch's, both stamped at its start. The cart's value is the highest 30-second average of oxygen uptake;
Carrier's other averaging windows are kept in a second stream for reference and never scored."""

from __future__ import annotations

import csv
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from ..files import Refused, read_member
from . import NO_CLOCK, describe, device, iso, place_on, write_people
from .labels import Rule

CPET, RECORD, UNIT = "cpet", "vo2max", "ml_kg_min"
LABELS = {"vo2max": Rule("vo2max", f"{CPET}.vo2max", digits=None, record=RECORD)}
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
SHEET_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
CELL = re.compile(r"^([A-Z]{1,3})([1-9]\d*)$")


@dataclass(frozen=True)
class Study:
    """How one dataset is read: its file, the watch's device file and model, the cart and its route."""

    file: str
    device: str
    maker: str
    cart: tuple[str, str]
    protocol: str
    route: str


@dataclass
class Pair:
    pid: str
    model: str
    watch: float
    cart: float
    sex: str | None = None
    windows: dict[str, float] = field(default_factory=dict)


COSMED = ("COSMED Quark CPET", "COSMED")
LAMBE_PROTOCOL = "a maximal treadmill test on a modified Åstrand protocol"
STUDIES = {
    "lambe-2025": Study("series9/vo2max_data.csv", "apple-watch-mixed-models", "Apple", COSMED, LAMBE_PROTOCOL,
                        "Apple Health on the wearer's iPhone, read by the researchers within a week of the lab test"),
    "lambe-2026": Study("series10/vo2max_data.csv", "apple-watch-series-10", "Apple", COSMED, LAMBE_PROTOCOL,
                        "Apple Health on the wearer's iPhone, read by the researchers within a week of the lab test"),
    "carrier-2025": Study("Sensors VO2max+Pulse Ox Data.xlsx", "garmin-fenix-6", "Garmin",
                          ("ParvoMedics TrueOne 2400", "ParvoMedics"), "a graded treadmill test, speed and grade rising to exhaustion",
                          "the watch's own VO2max screen after a 10 to 15 minute outdoor run, read by the researchers"),
}
SERIES_9 = ("participant_id", "applewatch_model", "VO2max attained?", "include_vo2", "cosmed_vo2max", "applewatch_vo2max")
SERIES_10 = ("participant_id", "sex", "applewatch_model", "vo2max_attained", "include_vo2", "cosmed_vo2max",
             "applewatch_vo2max", "cosmed_crf_percentile_friend")
MODELS = {"S10": "Series 10"}
SEXES = {"m": "male", "f": "female"}
CARRIER_SHEET = "VO2max Data"
CARRIER_HEADER = ("Participant", "Fenix VO2max After 10-15 min Run",
                  "Fenix VO2max After Graded Exercise Test (Lactate Threshold Test)", "Lab VO2max - 4 breath avg",
                  "Lab VO2max - 15 sec avg", "Lab VO2max - 30 sec avg", "Lab VO2max - 1 min avg", "VO2max Percentile")
# The lab windows kept beside the 30-second one, which is the reference: the window Lambe's carts report too.
CARRIER_WINDOWS = {"4 breaths": 3, "15 s": 4, "1 min": 6}


def number(text: str, where: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise Refused(f"{where}: {text!r} is not a VO2max") from None
    if not 10 <= v <= 100:
        raise Refused(f"{where}: {v} ml/kg/min is outside 10 to 100, no adult's VO2max")
    return v


def pid_of(text: str, where: str) -> str:
    """P and the two digits of the authors' id; their ids misspell participant twice (partcipant19, particapant38)."""
    got = re.fullmatch(r"\s*[a-z]*?(\d{1,2})\s*", text)
    if not got:
        raise Refused(f"{where}: {text!r} is not a participant id")
    return f"P{int(got.group(1)):02d}"


def lambe_pairs(raw: Path, study: Study) -> tuple[list[Pair], list[str]]:
    """The people the authors include (include_vo2 yes), and a line for each one they leave out."""
    text = (raw / study.file).read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    header = tuple(rows[0]) if rows else ()
    if header not in (SERIES_9, SERIES_10):
        raise Refused(f"{study.file}: the header is not the one the dataset was read with")
    pairs, out, seen = [], [], set()
    for n, row in enumerate(rows[1:], start=2):
        if not any(row):
            continue
        r = dict(zip(header, row))
        where = f"{study.file} row {n}"
        pid = pid_of(r["participant_id"], where)
        if pid in seen:
            raise Refused(f"{where}: {pid} is given twice")
        seen.add(pid)
        attained = (r.get("VO2max attained?") or r.get("vo2max_attained") or "").strip().lower()[:1]
        if r["include_vo2"] not in ("yes", "no") or attained not in ("y", "n"):
            raise Refused(f"{where}: the inclusion flags are not yes or no")
        if r["include_vo2"] == "no":
            why = "did not reach VO2max in the lab test" if attained == "n" else f"no watch estimate ({r['applewatch_vo2max']})"
            out.append(f"{pid}: left out by the authors, {why}")
            continue
        if attained != "y":
            raise Refused(f"{where}: included, though the lab test did not reach VO2max")
        model = r["applewatch_model"].strip()
        pairs.append(Pair(pid, f"Apple Watch {MODELS.get(model, model)}", number(r["applewatch_vo2max"], where),
                          number(r["cosmed_vo2max"], where), SEXES.get(r.get("sex", "").strip())))
    return pairs, out


def sheet_rows(raw: Path, study: Study, dataset: dict, name: str) -> list[dict[int, str]]:
    """One sheet of the pinned workbook as rows of {column: cell text}, read straight out of its pinned members."""
    pins = {m["path"]: m for m in dataset.get("members", [])}
    z = zipfile.ZipFile(raw / study.file)

    def xml(member: str) -> ET.Element:
        return ET.fromstring(read_member(z, member, pins.get(member)))

    sheets = {s.get("name"): s.get(SHEET_REL) for s in xml("xl/workbook.xml").iter(f"{SHEET}sheet")}
    targets = {r.get("Id"): r.get("Target") for r in xml("xl/_rels/workbook.xml.rels").iter(f"{RELS}Relationship")}
    if targets.get(sheets.get(name)) is None:
        raise Refused(f"{study.file}: the workbook has no sheet {name}")
    words = ["".join(t.text or "" for t in si.iter(f"{SHEET}t")) for si in xml("xl/sharedStrings.xml").iter(f"{SHEET}si")]
    rows = []
    for row in xml(f"xl/{targets[sheets[name]]}").iter(f"{SHEET}row"):
        cells = {}
        for c in row.iter(f"{SHEET}c"):
            where, kind, v = CELL.match(c.get("r") or ""), c.get("t"), c.find(f"{SHEET}v")
            if not where or kind not in (None, "n", "s"):
                raise Refused(f"{study.file}: cell {c.get('r')!r} is not a number or a word, as the sheet's cells are")
            text = (v.text or "") if v is not None else ""
            if kind == "s" and text and not (text.isdigit() and int(text) < len(words)):
                raise Refused(f"{study.file}: cell {c.get('r')} names shared string {text!r}, which the workbook does not hold")
            col = sum(26 ** k * (ord(ch) - 64) for k, ch in enumerate(reversed(where.group(1)))) - 1
            cells[col] = words[int(text)] if kind == "s" and text else text
        rows.append(cells)
    return rows


def carrier_pairs(raw: Path, study: Study, dataset: dict) -> tuple[list[Pair], list[str]]:
    """Everyone with both the watch's estimate after the outdoor run and the lab's 30-second VO2max."""
    rows = sheet_rows(raw, study, dataset, CARRIER_SHEET)
    if not rows or tuple(rows[0].get(i, "") for i in range(len(CARRIER_HEADER))) != CARRIER_HEADER or max(rows[0]) >= len(CARRIER_HEADER):
        raise Refused(f"{study.file}: {CARRIER_SHEET}'s header is not the one the dataset was read with")
    pairs, out, seen = [], [], set()
    for n, row in enumerate(rows[1:], start=2):
        cells = [row.get(i, "").strip() for i in range(len(CARRIER_HEADER))]
        if not any(cells):
            continue
        where = f"{CARRIER_SHEET} row {n}"
        if not cells[0].isdigit() or (pid := f"P{int(cells[0]):02d}") in seen:
            raise Refused(f"{where}: {cells[0]!r} is no participant's number, or one given twice")
        seen.add(pid)
        if not cells[1] or not cells[5]:
            out.append(f"{pid}: left out, no {'lab VO2max' if cells[1] else 'outdoor-run estimate'} in the sheet")
            continue
        pairs.append(Pair(pid, "Garmin fēnix 6", number(cells[1], where), number(cells[5], where),
                          windows={w: number(cells[i], where) for w, i in CARRIER_WINDOWS.items()}))
    return pairs, out


def pairs_of(raw: Path, dataset: dict) -> tuple[list[Pair], list[str]]:
    if dataset["id"] not in STUDIES:
        raise Refused(f"{dataset['id']} is not a lab VO2max dataset")
    study = STUDIES[dataset["id"]]
    return carrier_pairs(raw, study, dataset) if study.file.endswith(".xlsx") else lambe_pairs(raw, study)


def person(p: Pair, dataset: dict) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    study = STUDIES[dataset["id"]]

    def records(values: list[float], attrs: list[dict | None]) -> pa.Table:
        n = len(values)
        return pa.table({"t": recording.stamps([0] * n, "us"), "end": pa.nulls(n, recording.STAMP), "date": pa.nulls(n, pa.date32()),
                         "type": [RECORD] * n, "value": values, "unit": [UNIT] * n,
                         "attrs": [json.dumps(a) if a else None for a in attrs]})

    cart, maker = study.cart
    tables = {f"{CPET}.vo2max": records([p.cart], [{"averaging": "highest 30 s"}]),
              f"{study.device}.vo2max": records([p.watch], [None])}
    streams = [{"id": f"{CPET}.vo2max", "device": CPET, "kind": "record", "made_by": {"kind": "reference"}, "unit": "record",
                "clock": "study", "note": f"The highest 30-second average of oxygen uptake in {study.protocol}, per kilogram."},
               {"id": f"{study.device}.vo2max", "device": study.device, "kind": "record", "made_by": {"kind": "as-sold"},
                "unit": "record", "clock": "study", "note": f"The watch's own VO2max estimate, from {study.route}."}]
    if p.windows:
        tables[f"{CPET}.vo2max-windows"] = records(list(p.windows.values()), [{"averaging": w} for w in p.windows])
        streams.append({"id": f"{CPET}.vo2max-windows", "device": CPET, "kind": "record", "made_by": {"kind": "reference"},
                        "unit": "record", "clock": "study",
                        "note": "The same test's highest oxygen uptake averaged over other windows, kept for reference, never scored."})
    devices = [device(CPET, cart, maker, "reference", "face mask", place_on("head", detail="a mask over mouth and nose"),
                      "research-logger", "the authors' sheet", "the authors' sheet", [{"id": "gas", "kind": "gas-analyser"}]),
               device(study.device, p.model, study.maker, "device", "wrist, side not given", place_on("wrist"), "watch",
                      study.route, "the authors' sheet", [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}])]
    session = {"kind": "session", "start": iso(0), "end": iso(10 ** 6), "tz_offset_min": 0, "setting": "lab",
               "note": "One lab test and the watch's estimate from the days around it, each one number with no time given."}
    clocks = [{"id": "study", "kind": "logger", "to_utc_ms": 0, "note": NO_CLOCK + " Both values sit at its start."}]
    members = dataset.get("members") or [f for f in dataset.get("files", []) if f["path"] == study.file]
    return describe(dataset, p.pid, person={"sex": p.sex} if p.sex else {}, session=session, devices=devices,
                    references={"vo2max": CPET}, clocks=clocks, streams=streams, members=members,
                    consent="Published by its authors under the dataset's licence; selftrials holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    pairs, left = pairs_of(raw, dataset)
    for line in left:
        say(f"  {line}")
    held = {p.pid: p for p in pairs}
    return write_people(out, sorted(held), lambda pid: person(held[pid], dataset), say, only)
