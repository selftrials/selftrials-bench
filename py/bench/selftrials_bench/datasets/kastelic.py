"""Kastelic 2021: three watches' own step totals and the steps counted on video, in one pinned workbook. The labels
are the video counts summed per person; a watch's answer is its totals summed over the same tasks, by the rule
bench/README.md fixes: a task counts for a watch when it has both the watch's total and the video count."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ..files import Refused, read_member
from . import NO_CLOCK, describe, device, iso, place_on, write_people
from .labels import Rule

KASTELIC_FILE = "RawData_ValidityActivityTrackersOlderAdults_2021.xlsx"
KASTELIC_SHEET = "Data_controled"
KASTELIC_TASKS = ("prefwalk", "slowwalk", "dish", "cards")
KASTELIC_HEADER = ("ID", *(f"POLAR_{t} (steps)" for t in KASTELIC_TASKS), "GARgrey_prefwalk (steps)",
                   *(f"GARMINvivoactive_{t} (steps)" for t in KASTELIC_TASKS[1:]), *(f"GARMINvivosport_{t} (steps)" for t in KASTELIC_TASKS),
                   *(f"VIDEO_{t} (steps)" for t in KASTELIC_TASKS))
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
SHEET_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
CELL = re.compile(r"^([A-Z]{1,3})[1-9]\d*$")


def kastelic_sheet(raw: Path, dataset: dict) -> dict[str, dict[str, str]]:
    """The workbook's Data_controled sheet as {person: {column: cell text}}. Its XML is read straight out of the pinned
    members, each checked as it is read, so nothing in the workbook is run; any header but the expected one is refused."""
    pins = {m["path"]: m for m in dataset.get("members", [])}
    z = zipfile.ZipFile(raw / KASTELIC_FILE)

    def xml(name: str) -> ET.Element:
        return ET.fromstring(read_member(z, name, pins.get(name)))

    sheets = {s.get("name"): s.get(SHEET_REL) for s in xml("xl/workbook.xml").iter(f"{SHEET}sheet")}
    targets = {r.get("Id"): r.get("Target") for r in xml("xl/_rels/workbook.xml.rels").iter(f"{RELS}Relationship")}
    if targets.get(sheets.get(KASTELIC_SHEET)) is None:
        raise Refused(f"kastelic-2021: the workbook has no sheet {KASTELIC_SHEET}")
    words = ["".join(t.text or "" for t in si.iter(f"{SHEET}t")) for si in xml("xl/sharedStrings.xml").iter(f"{SHEET}si")]
    grid = []
    for row in xml(f"xl/{targets[sheets[KASTELIC_SHEET]]}").iter(f"{SHEET}row"):
        cells = {}
        for c in row.iter(f"{SHEET}c"):
            where, kind, v = CELL.match(c.get("r") or ""), c.get("t"), c.find(f"{SHEET}v")
            if not where or kind not in (None, "n", "s"):
                raise Refused(f"kastelic-2021: cell {c.get('r')!r} is not a number or a word, as the sheet's cells are")
            text = (v.text or "") if v is not None else ""
            col = sum(26 ** k * (ord(ch) - 64) for k, ch in enumerate(reversed(where.group(1)))) - 1
            if kind == "s" and text and not (re.fullmatch(r"\d+", text) and int(text) < len(words)):
                raise Refused(f"kastelic-2021: cell {c.get('r')} names shared string {text!r}, which the workbook does not hold")
            cells[col] = words[int(text)] if kind == "s" and text else text
        if any(text for col, text in cells.items() if col >= len(KASTELIC_HEADER)):
            raise Refused(f"kastelic-2021: {KASTELIC_SHEET} has a value beyond its {len(KASTELIC_HEADER)} columns")
        grid.append([cells.get(col, "") for col in range(len(KASTELIC_HEADER))])
    if not grid or tuple(grid[0]) != KASTELIC_HEADER:
        raise Refused(f"kastelic-2021: {KASTELIC_SHEET}'s header is not the {len(KASTELIC_HEADER)} columns the dataset was read with")
    people = {}
    for row in grid[1:]:
        if not any(row):
            continue
        if not re.fullmatch(r"S\d{2}", row[0]) or row[0] in people:
            raise Refused(f"kastelic-2021: a row's ID is {row[0]!r}, which is no person's or is a second row for one")
        people[row[0]] = dict(zip(KASTELIC_HEADER, row))
    return people


def kastelic_count(text: str, where: str) -> int | None:
    """A step count: a whole number of zero or more. A blank cell or NA is no count, and any other text is refused."""
    t = text.strip()
    if t in ("", "NA"):
        return None
    if not re.fullmatch(r"\d+", t):
        raise Refused(f"kastelic-2021 {where}: {t!r} is not a whole number of steps")
    return int(t)


# One column per task, in KASTELIC_TASKS's order. The Vivosport has its own prefwalk column, so GARgrey is the Vivoactive 4S's.
COLUMNS = {
    "polar-vantage-m": tuple(f"POLAR_{t} (steps)" for t in KASTELIC_TASKS),
    "garmin-vivoactive-4s": ("GARgrey_prefwalk (steps)", *(f"GARMINvivoactive_{t} (steps)" for t in KASTELIC_TASKS[1:])),
    "garmin-vivosport": tuple(f"GARMINvivosport_{t} (steps)" for t in KASTELIC_TASKS),
}


# ---- the recording ----

VIDEO, TASK_S = "video", 300
LABELS = {"steps": Rule("steps", f"{VIDEO}.steps", digits=0)}
CONDITIONS = {"prefwalk": ("walk", "walking at their own pace"), "slowwalk": ("walk", "walking slowly"),
              "dish": ("household", "tidying dishes"), "cards": ("sedentary", "playing cards")}
MODELS = {"polar-vantage-m": ("Polar Vantage M", "Polar"), "garmin-vivoactive-4s": ("Garmin Vivoactive 4S", "Garmin"),
          "garmin-vivosport": ("Garmin Vivosport", "Garmin")}


def person(pid: str, row: dict[str, str], dataset: dict, members: list[dict]) -> tuple[dict, dict]:
    """One person's four five-minute tasks laid end to end in the sheet's order on a made-up clock, each count stamped
    at its task's end: the video's, and each watch's own total. A blank or NA cell is no row."""
    import pyarrow as pa
    from bodydata import recording

    ends = [(i + 1) * TASK_S * 10 ** 6 for i in range(len(KASTELIC_TASKS))]

    def counts(columns: tuple[str, ...]) -> pa.Table:
        got = [(e, kastelic_count(row[c], f"{pid} {c}")) for e, c in zip(ends, columns)]
        got = [(e, n) for e, n in got if n is not None]
        return pa.table({"t": recording.stamps([e for e, _ in got], "us"), "value": [float(n) for _, n in got]})

    tables = {f"{VIDEO}.steps": counts(tuple(f"VIDEO_{t} (steps)" for t in KASTELIC_TASKS)),
              f"{VIDEO}.tasks": pa.table({"t": recording.stamps([e - TASK_S * 10 ** 6 for e in ends], "us"),
                                          "end": recording.stamps(ends, "us"),
                                          "condition": [CONDITIONS[t][0] for t in KASTELIC_TASKS],
                                          "words": [f"{t}: {CONDITIONS[t][1]}" for t in KASTELIC_TASKS]})}
    streams = [
        {"id": f"{VIDEO}.steps", "device": VIDEO, "kind": "steps", "made_by": {"kind": "reference"}, "unit": "count", "clock": "tasks",
         "grain_s": TASK_S, "stamp": "end", "note": "Steps a researcher counted on video over each five-minute task."},
        {"id": f"{VIDEO}.tasks", "device": VIDEO, "kind": "condition", "made_by": {"kind": "reference"}, "unit": "condition",
         "clock": "tasks", "note": "The four tasks of the study's controlled part, in the sheet's column order."},
    ]
    for dev, columns in COLUMNS.items():
        tables[f"{dev}.steps"] = counts(columns)
        streams.append({"id": f"{dev}.steps", "device": dev, "kind": "steps", "made_by": {"kind": "as-sold"}, "unit": "count",
                        "clock": "tasks", "grain_s": TASK_S, "stamp": "end", "note": "The watch's own step total over each task, "
                                                                                    "as the researchers read it off the watch."})
    worn = place_on("wrist", dominant=False, detail="all three watches together")
    devices = [device(VIDEO, "Video, steps counted by a researcher", "the dataset's authors", "reference", "not worn", None,
                      "annotation", "annotated", "the authors' video count")]
    devices += [device(dev, model, maker, "device", "non-dominant wrist", worn, "watch", "read off the watch by a researcher",
                       "the authors' sheet") for dev, (model, maker) in MODELS.items()]
    session = {"kind": "session", "start": iso(0), "end": iso(ends[-1]), "tz_offset_min": 0, "setting": "lab",
               "note": "The controlled part of the study: four five-minute tasks. The sheet gives counts per task, no times."}
    clocks = [{"id": "tasks", "kind": "logger", "to_utc_ms": 0, "note": NO_CLOCK + " The tasks are laid end to end, five minutes each."}]
    return describe(dataset, pid, person={"dominant_hand": None}, session=session, devices=devices, references={"steps": VIDEO},
                    clocks=clocks, streams=streams, members=members,
                    consent="Published by its authors under the dataset's licence; selftrials holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    sheet = kastelic_sheet(raw, dataset)
    members = dataset.get("members", [])
    return write_people(out, sorted(sheet), lambda pid: person(pid, sheet[pid], dataset, members), say, only)
