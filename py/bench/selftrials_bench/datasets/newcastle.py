"""Newcastle PSG and accelerometer study (van Hees and colleagues, 2015; released 2018): one night in the Freeman
Hospital sleep clinic for 28 patients, a GENEActiv on each wrist, beside the clinic's polysomnography exported from
RemLogic in 30-second stages. Everything is read out of the one Zenodo archive, member by member, without unpacking."""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..files import Refused, read_member
from . import describe, device, iso, place_on, write_people
from .labels import Rule

ARCHIVE = "dataset_psgnewcastle2015_v1.0.zip"
ROOT = "dataset_psgnewcastle2015_v1.0/"
LOCAL = ZoneInfo("Europe/London")  # both the clinic's scoring and the loggers' clocks are Newcastle wall time
EPOCH_US = 30_000_000
BEFORE_US = 12 * 3600 * 10 ** 6  # motion kept from this long before the first scored stretch, as for Walch
PAGE = 300  # samples in one GENEActiv page
PSG, SIDES = "psg", ("left", "right")
STAGES = {"W": "wake", "N1": "n1", "N2": "n2", "N3": "n3", "R": "rem", "Unscored": "unknown"}
LABELS = {"sleep-wake": Rule("sleep-wake", f"{PSG}.stages", digits=0)}
DATE_FIX_DAYS = {"MECSLEEP29": -1}  # the export's date is a day after both loggers' whole 24 hours
DATE_FIX_WHY = ("The export dates this night 7 February 2014, a day after both wrist loggers' whole recording (6 February "
                "18:00 to 7 February 17:59), so it is read one day earlier, as the authors' own matching code shifts it.")


def wrist(side: str) -> str:
    return f"geneactiv-{side}"


# ---- the GENEActiv binary file (a text file of hex pages; the maker's manual, page 27) ----

_NIBBLE = np.full(256, 255, np.uint8)
for _i, _c in enumerate(b"0123456789ABCDEF"):
    _NIBBLE[_c] = _NIBBLE[_c + 32 if _c >= 65 else _c] = _i


def _stamp(text: str) -> datetime:
    """A GENEActiv time, 2013-06-10 19:30:00:500, the last field milliseconds."""
    day, ms = text.strip().rsplit(":", 1)
    return datetime.strptime(day, "%Y-%m-%d %H:%M:%S") + timedelta(milliseconds=int(ms))


def read_bin(data: bytes, name: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """The header's fields, each page's local start time in whole microseconds (naive wall time), and every sample's
    x, y, z in g by the file's own calibration, (raw * 100 - offset) / gain, one row of 300 per page."""
    lines = data.decode("latin-1").replace("\r", "").split("\n")
    first = lines.index("Recorded Data")
    header = {}
    for ln in lines[:first]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            header.setdefault(k.strip(), v.strip())
    body = [ln for ln in lines[first:] if ln.strip()]
    if len(body) % 10 or any(body[i] != "Recorded Data" for i in range(0, len(body), 10)):
        raise Refused(f"newcastle-2015 {name}: its pages are not ten lines each")
    pages = len(body) // 10
    if pages != int(header["Number of Pages"]):
        raise Refused(f"newcastle-2015 {name}: {pages} pages, its header says {header['Number of Pages']}")
    if [int(body[i + 2].split(":", 1)[1]) for i in range(0, len(body), 10)] != list(range(pages)):
        raise Refused(f"newcastle-2015 {name}: its pages are not numbered 0 to {pages - 1} in order")
    t0 = _stamp(body[3].split(":", 1)[1])
    starts = np.array([int((_stamp(body[i + 3].split(":", 1)[1]) - t0) / timedelta(microseconds=1)) for i in range(0, len(body), 10)])
    hexes = "".join(body[i + 9] for i in range(0, len(body), 10)).encode("ascii")
    if len(hexes) != pages * PAGE * 12:
        raise Refused(f"newcastle-2015 {name}: a page's data is not {PAGE} samples of 12 hex digits")
    nib = _NIBBLE[np.frombuffer(hexes, np.uint8)]
    if (nib == 255).any():
        raise Refused(f"newcastle-2015 {name}: a page's data holds a character that is not hex")
    nib = nib.reshape(-1, 12).astype(np.int32)
    xyz = []
    for k, axis in enumerate("xyz"):
        raw = (nib[:, 3 * k] << 8) | (nib[:, 3 * k + 1] << 4) | nib[:, 3 * k + 2]
        raw = np.where(raw >= 2048, raw - 4096, raw)  # 12-bit two's complement
        xyz.append((raw * 100.0 - int(header[f"{axis} offset"])) / int(header[f"{axis} gain"]))
    header["_t0"] = t0
    return header, starts, np.column_stack(xyz)


def sample_times(t0: datetime, starts_us: np.ndarray) -> tuple[np.ndarray, float]:
    """Each sample's local wall time in whole microseconds, from its page's start and the page's own spacing (a page is
    3.5 s, so 600/7 a second, which the header rounds to 85.7), and that rate."""
    step = np.diff(starts_us)
    if not len(step) or np.any(step != step[0]):
        raise Refused("newcastle-2015: pages are not evenly spaced")
    local0 = int((t0 - datetime(1970, 1, 1)) / timedelta(microseconds=1))
    within = np.round(np.arange(PAGE) * step[0] / PAGE).astype(np.int64)
    return (local0 + starts_us[:, None] + within[None, :]).ravel(), PAGE * 10 ** 6 / float(step[0])


# ---- the clinic's scoring (a RemLogic event export) ----

def read_psg(text: str, name: str) -> tuple[np.ndarray, list[str]]:
    """Each stretch's local start in whole microseconds (naive wall time) and its stage. The export gives the night's
    date once and a clock time per stretch; each stretch is 30 seconds after the last, across midnight."""
    lines = text.replace("\r", "").split("\n")
    date = next(ln.split("\t")[1] for ln in lines if ln.startswith("Recording Date:"))
    head = next(i for i, ln in enumerate(lines) if ln.startswith("Sleep Stage\t"))
    cols = lines[head].split("\t")
    rows = [dict(zip(cols, ln.split("\t"))) for ln in lines[head + 1:] if ln.strip()]
    if any(r["Duration[s]"] != "30" or r["Event"] != r["Sleep Stage"] for r in rows):
        raise Refused(f"newcastle-2015 {name}: a row is not one 30-second stage")
    if strange := sorted({r["Sleep Stage"] for r in rows} - set(STAGES)):
        raise Refused(f"newcastle-2015 {name}: stage {strange[0]!r}, which the export does not list")
    start = datetime.strptime(f"{date} {rows[0]['Time [hh:mm:ss]']}", "%d/%m/%Y %H:%M:%S")
    t = int((start - datetime(1970, 1, 1)) / timedelta(microseconds=1)) + EPOCH_US * np.arange(len(rows), dtype=np.int64)
    clock = [(datetime(1970, 1, 1) + timedelta(microseconds=int(v))).strftime("%H:%M:%S") for v in t]
    if clock != [r["Time [hh:mm:ss]"] for r in rows]:
        raise Refused(f"newcastle-2015 {name}: the stretches are not every 30 seconds")
    return t, [STAGES[r["Sleep Stage"]] for r in rows]


def utc_us(local_us: int | np.ndarray, at: datetime) -> tuple[int | np.ndarray, int]:
    """Newcastle wall time to UTC by the offset in force at `at`, and that offset in minutes."""
    offset = int(at.replace(tzinfo=LOCAL).utcoffset().total_seconds())
    return local_us - offset * 10 ** 6, offset // 60


def _local(us: int) -> datetime:
    return datetime(1970, 1, 1) + timedelta(microseconds=int(us))


# ---- the recording ----

def _files(z: zipfile.ZipFile) -> dict[str, dict]:
    """Each person's members by their bench id, MECSLEEP01: the scores, and the wrist files by side."""
    out: dict[str, dict] = {}
    for n in z.namelist():
        base = n.removeprefix(ROOT)
        if base.startswith("psg/") and base.endswith("_psg.txt"):
            out.setdefault(Path(base).name.split("_")[0].upper(), {})["psg"] = n
        elif base.startswith("acc/") and base.endswith(".bin"):
            pid, where = Path(base).name.split("_")[:2]
            side = where.removesuffix(" wrist")
            if side not in SIDES:
                raise Refused(f"newcastle-2015 {base}: worn at {where!r}, not a left or right wrist")
            out.setdefault(pid.upper(), {})[side] = n
    return out


def _people(z: zipfile.ZipFile, pins: dict) -> dict[str, dict]:
    """participants_info.csv by bench id: sex and a five-year age band. The diagnosis is left in the archive."""
    name = ROOT + "participants_info.csv"
    out = {}
    for r in csv.DictReader(io.StringIO(read_member(z, name, pins.get(name)).decode("utf-8-sig"))):
        age = int(r["Age"])
        out[f"MECSLEEP{int(r['id']):02d}"] = {"sex": r["Sex"].strip(), "age_band": f"{age // 5 * 5}-{age // 5 * 5 + 4}"}
    return out


def person(z: zipfile.ZipFile, pid: str, names: dict, who: dict, pins: dict, dataset: dict) -> tuple[dict, dict]:
    """One person's night: the clinic's stages, and each wrist's motion from 12 hours before the first stretch (or the
    logger's start) to the session's end, on UTC. The session runs from the first scored stretch to the end of the
    last one every logger recorded through."""
    import pyarrow as pa
    from bodydata import recording

    psg_local, stages = read_psg(read_member(z, names["psg"], pins.get(names["psg"])).decode("latin-1"), names["psg"])
    psg_local = psg_local + DATE_FIX_DAYS.get(pid, 0) * 86_400 * 10 ** 6
    a_local = int(psg_local[0])
    start, tz = utc_us(a_local, _local(a_local))
    shift = a_local - start
    loggers = {}
    for side in [s for s in SIDES if s in names]:
        header, starts, xyz = read_bin(read_member(z, names[side], pins.get(names[side])), names[side])
        local, rate = sample_times(header["_t0"], starts)
        zone = header.get("Time Zone", "").replace("GMT", "").replace(" ", "")
        if zone != f"{'+' if tz >= 0 else '-'}{abs(tz) // 60:02d}:{abs(tz) % 60:02d}":
            raise Refused(f"newcastle-2015 {pid}: the {side} logger's clock says GMT {zone}, Newcastle was {tz:+d} minutes")
        if local[0] > a_local:
            raise Refused(f"newcastle-2015 {pid}: the {side} logger started after the first scored stretch")
        loggers[side] = (local, rate, xyz, zone)
    last = min(lg[0][-1] for lg in loggers.values())
    scored = psg_local + EPOCH_US <= last
    b_local = int(psg_local[scored][-1]) + EPOCH_US
    end, tz_end = utc_us(b_local, _local(b_local))
    if tz != tz_end:
        raise Refused(f"newcastle-2015 {pid}: the clocks changed during the night")
    psg_t = psg_local - shift
    tables = {f"{PSG}.stages": pa.table({"t": recording.stamps(psg_t, "us"), "end": recording.stamps(psg_t + EPOCH_US, "us"),
                                         "stage": stages})}
    fixed = f" {DATE_FIX_WHY}" if pid in DATE_FIX_DAYS else ""
    streams = [{"id": f"{PSG}.stages", "device": PSG, "kind": "sleep-stage", "made_by": {"kind": "reference"}, "unit": "stage",
                "clock": "clinic", "scored_by": {"kind": "psg"},
                "note": "The clinic's scoring in 30-second stretches as exported from RemLogic, whose export names its scorer "
                        "'Sleep Scoring Assistant'; the paper says only that stages were scored to standard criteria. "
                        "Lights out and lights on are not in the export." + fixed}]
    devices = [device(PSG, "Polysomnography (Embletta)", "Freeman Hospital sleep clinic, Newcastle upon Tyne", "reference",
                      "head and body, as a sleep clinic wires it", place_on("head", detail="polysomnography scored by the clinic"),
                      "research-logger", "the clinic's own scoring", "RemLogic event export")]
    clocks = [{"id": "clinic", "kind": "logger", "to_utc_ms": -tz * 60_000,
               "note": "The export's Newcastle wall time, moved to UTC; the authors matched it to the loggers by wall time too."}]
    members = [pins[names["psg"]], pins[ROOT + "participants_info.csv"]]
    for side, (local, rate, xyz, zone) in loggers.items():
        keep = (local >= a_local - BEFORE_US) & (local < b_local)
        sid = f"{wrist(side)}.motion"
        tables[sid] = pa.table({"t": recording.stamps(local[keep] - shift, "us"), **{c: xyz[keep, j] for j, c in enumerate("xyz")}})
        streams.append({"id": sid, "device": wrist(side), "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "g",
                        "clock": wrist(side), "rate_hz": rate, "sensor": "imu", "range_g": 8,
                        "note": "The logger's raw acceleration on its own axes, by its own calibration. Each page of 300 samples "
                                "is stamped at its start and pages are 3.5 s apart, so samples are 1/300 of that apart "
                                "(600/7 a second, which the logger's header rounds to 85.7), rounded to the microsecond. "
                                "Its light, button and temperature readings are not converted."})
        devices.append(device(wrist(side), "GENEActiv", "Activinsights", "device", f"{side} wrist",
                              place_on("wrist", side=side, detail="handedness was not recorded"), "research-logger",
                              "the logger's own memory", "GENEActiv binary file", [{"id": "imu", "kind": "imu"}]))
        clocks.append({"id": wrist(side), "kind": "logger", "to_utc_ms": -tz * 60_000,
                       "note": f"The logger's Newcastle wall time (its header says GMT {zone}), moved to UTC."})
        members.append(pins[names[side]])
    cut = int((~scored).sum())
    session = {"kind": "night", "start": iso(start), "end": iso(end), "tz_offset_min": tz, "setting": "lab",
               "note": "A night in the Freeman Hospital sleep clinic, from the first scored stretch to the end of the last"
                       + (f" the loggers recorded through: they were set to stop after 12 hours, so the clinic's last {cut} "
                          f"stretches have no motion and fall outside the session." if cut else ".")}
    return describe(dataset, pid, person={**who, "dominant_hand": None}, session=session, devices=devices,
                    references={"sleep-wake": PSG, "sleep-stages": PSG}, clocks=clocks, streams=streams, members=members,
                    consent="Published by its authors on Zenodo under CC BY 4.0; selftrials holds no consent of its own "
                            "from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    pins = {m["path"]: m for m in dataset.get("members", [])}
    z = zipfile.ZipFile(raw / ARCHIVE)
    found, who = _files(z), _people(z, pins)
    if stray := sorted(set(found) ^ set(who)):
        raise Refused(f"newcastle-2015 {stray[0]}: in the scores or the loggers but not in participants_info.csv, or the reverse")
    return write_people(out, sorted(found), lambda pid: person(z, pid, found[pid], who[pid], pins, dataset), say, only)
