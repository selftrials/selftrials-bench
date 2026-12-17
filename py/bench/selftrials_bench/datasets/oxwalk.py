"""OxWalk (Small et al. 2022): Axivity AX3 acceleration from the dominant wrist and the dominant-side hip at 100 a
second, synchronised by the authors, with every step marked by hand from video recorded at the same time."""

from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..files import Refused, read_member
from . import describe, device, iso, place_on, write_people
from .labels import Rule

VIDEO, WRIST, HIP = "video", "axivity-ax3", "axivity-ax3-hip"
WALKING = 60  # steps a minute: Tudor-Locke et al. 2018's slow-walking band starts here; slower is not walking
LABELS = {"steps": Rule("steps", f"{VIDEO}.steps", digits=0),
          "cadence": Rule("cadence", f"{VIDEO}.steps", digits=0, least=WALKING)}
WRIST_FILES, HIP_FILES = "OxWalk_Dec2022/Wrist_100Hz/", "OxWalk_Dec2022/Hip_100Hz/"
LOCAL = ZoneInfo("Europe/London")  # recorded in Oxford; the files give local clock time
TICK_US = 10_000  # one sample at 100 a second


def read_ax3(z: zipfile.ZipFile, name: str, pin: dict | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A logger file's local stamps (datetime64[ns]), x, y and z in g as float32, and its 0-or-1 annotations."""
    lines = read_member(z, name, pin).decode().splitlines()
    if lines[0].strip() != "timestamp,x,y,z,annotation":
        raise Refused(f"oxwalk-2022 {name}: the columns are {lines[0]!r}")
    rows = [ln.split(",") for ln in lines[1:] if ln.strip()]
    t = np.array([r[0] for r in rows], dtype="datetime64[ns]")
    xyz = np.array([r[1:4] for r in rows], dtype=np.float32)
    steps = np.array([r[4] for r in rows], dtype=float)
    if np.any(np.diff(t) <= np.timedelta64(0, "ns")) or not np.all(np.isin(steps, (0.0, 1.0))):
        raise Refused(f"oxwalk-2022 {name}: times out of order or an annotation that is not 0 or 1")
    return t, xyz, steps


def utc_us(t: np.ndarray, offset_s: int, pid: str) -> np.ndarray:
    if np.any(t.astype(np.int64) % 1000):
        raise Refused(f"oxwalk-2022 {pid}: a time finer than a microsecond")
    return t.astype("datetime64[us]").astype(np.int64) - offset_s * 10 ** 6


def motion(dev: str, utc: np.ndarray, xyz: np.ndarray, note: str) -> tuple[dict, object]:
    import pyarrow as pa
    from bodydata import recording

    table = pa.table({"t": recording.stamps(utc, "us"), **{c: xyz[:, j].astype(float) for j, c in enumerate("xyz")}})
    return ({"id": f"{dev}.motion", "device": dev, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "g", "clock": "ax3",
             "rate_hz": 100, "sensor": "imu", "note": note}, table)


def hip_motion(z: zipfile.ZipFile, name: str, pin: dict | None, pid: str, offset_s: int, steps_marked: int,
               start: int, end: int) -> tuple[dict, object]:
    """The hip file on the wrist's clock, kept inside the wrist's session. The authors marked the same steps on it; a
    file whose count of marks differs is refused, since it would not be the same walk."""
    t, xyz, steps = read_ax3(z, name, pin)
    if int(steps.sum()) != steps_marked:
        raise Refused(f"oxwalk-2022 {pid}: the hip file marks {int(steps.sum())} steps, the wrist file {steps_marked}")
    utc = utc_us(t, offset_s, pid)
    inside = (utc >= start) & (utc < end)
    return motion(HIP, utc[inside], xyz[inside],
                  f"The hip file at 100 a second, read as the wrist's is. Readings before the wrist's first or after its last "
                  f"({int((~inside).sum())} here) are left out, so both lie in one session; the hip file's own step marks, the "
                  f"same steps 0 to 4 samples apart, are left unread.")


def person(z: zipfile.ZipFile, name: str, pin: dict | None, dataset: dict, hip: tuple[str, dict | None] | None) -> tuple[dict, dict]:
    """One person's recording, moved from Oxford's clock to UTC, and the steps marked on video as moments. The session
    runs from the wrist's first reading to one sample after its last, so every wrist reading and step falls inside it."""
    import pyarrow as pa
    from bodydata import recording

    t, xyz, steps = read_ax3(z, name, pin)
    pid = Path(name).name.split("_")[0]
    first, last = (datetime.fromisoformat(str(v.astype("datetime64[us]"))).replace(tzinfo=LOCAL) for v in (t[0], t[-1]))
    offset = first.utcoffset()
    if last.utcoffset() != offset:
        raise Refused(f"oxwalk-2022 {pid}: the clocks changed during the recording")
    utc = utc_us(t, int(offset.total_seconds()), pid)
    start, end = int(utc[0]), int(utc[-1]) + TICK_US
    wrist_stream, wrist_table = motion(WRIST, utc, xyz, "The wrist file at 100 a second, read as float32 as the bench always has. "
                                       "The 25-a-second copy is left unread.")
    tables = {f"{WRIST}.motion": wrist_table, f"{VIDEO}.steps": pa.table({"t": recording.stamps(utc[steps == 1], "us")})}
    streams = [
        wrist_stream,
        {"id": f"{VIDEO}.steps", "device": VIDEO, "kind": "step-events", "made_by": {"kind": "reference"}, "unit": "step", "clock": "ax3",
         "note": "Each reading of the wrist file the authors annotated 1: a step they saw on the video recorded at the same time."},
    ]
    devices = [
        device(VIDEO, "Video, steps marked by hand", "the dataset's authors", "reference", "not worn", None, "annotation",
               "annotated", "the authors' video annotation"),
        device(WRIST, "Axivity AX3", "Axivity", "device", "dominant wrist", place_on("wrist", dominant=True), "research-logger",
               "the logger's own memory", "the authors' export", [{"id": "imu", "kind": "imu"}]),
    ]
    members = [pin] if pin else []
    if hip is not None:
        hip_stream, tables[f"{HIP}.motion"] = hip_motion(z, *hip, pid, int(offset.total_seconds()), int(steps.sum()), start, end)
        streams.insert(1, hip_stream)
        devices.append(device(HIP, "Axivity AX3", "Axivity", "device", "dominant-side hip, clipped at the beltline",
                              place_on("hip", dominant=True, detail="clipped at the beltline above the dominant leg, +x up"),
                              "research-logger", "the logger's own memory", "the authors' export", [{"id": "imu", "kind": "imu"}]))
        members += [hip[1]] if hip[1] else []
    session = {"kind": "session", "start": iso(start), "end": iso(end),
               "tz_offset_min": int(offset.total_seconds() // 60), "setting": "free-living",
               "note": "About an hour of each person's day in and around Oxford, filmed at the same time."}
    clocks = [{"id": "ax3", "kind": "logger", "to_utc_ms": -int(offset.total_seconds() * 1000),
               "note": "The loggers' local clock time in the files, Oxford's, moved to UTC; the authors synchronised them."}]
    return describe(dataset, pid, person={"dominant_hand": None}, session=session, devices=devices, references={"steps": VIDEO},
                    clocks=clocks, streams=streams, members=members,
                    consent="Published by its authors under the dataset's licence; selftrials holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    pins = {m["path"]: m for m in dataset.get("members", [])}
    z = zipfile.ZipFile(raw / "OxWalk_Dec2022.zip")

    def files(prefix: str, tail: str) -> dict[str, str]:
        return {Path(n).name.split("_")[0]: n for n in z.namelist() if n.startswith(prefix) and n.endswith(tail)}

    names, hips = files(WRIST_FILES, "_wrist100.csv"), files(HIP_FILES, "_hip100.csv")
    return write_people(out, sorted(names), lambda pid: person(z, names[pid], pins.get(names[pid]), dataset,
                                                               (hips[pid], pins.get(hips[pid])) if pid in hips else None), say, only)
