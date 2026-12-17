"""OSASUD (Bernardini et al., Scientific Data 2022, figshare, CC0): one night each of 30 patients in the stroke unit of
Udine University Hospital, recorded at once by the ward's Mindray bedside monitor and an Embletta MPR polygraph. A
sleep physician scored apneas and hypopneas on the polygraph's flow, belts and oximeter by the AASM rules, to the
second. The monitor gives SpO2 once a second and the light signal of its finger probe at 80 a second, which an open
method reads; the polygraph's own SpO2 is not in the file, so nothing here is a reference for blood oxygen.

The whole dataset is one pandas DataFrame pickled with pandas 1.3, a row a second, the waveforms as arrays in each row.
It is read without pandas: the unpickler builds numpy values and inert stand-ins for the dozen pandas names the file
holds, and the columns are taken from those, so no code named in the file is ever run."""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from numpy._core import multiarray

from ..files import Refused, fetch_for_convert
from . import describe, device, iso, place_on, write_people
from .labels import Rule

PICKLE = "dataset_OSAS.pickle"
MONITOR, POLYGRAPH = "mindray-oximeter", "embletta-mpr"
ZONE = ZoneInfo("Europe/Rome")
RATE = {"signal_pleth": 80, "PSG_Flow": 20, "PSG_Thorax": 10, "PSG_Abdomen": 10}
EVENTS = {"HYPOPNEA": "hypopnea", "APNEA-CENTRAL": "apnea-central", "APNEA-OBSTRUCTIVE": "apnea-obstructive",
          "APNEA-MIXED": "apnea-mixed"}
LABELS = {"apnea": Rule("apnea", f"{POLYGRAPH}.events", digits=2)}
CONSENT = ("Published by the authors on figshare under CC0, with the patients' informed consent and the approval of the "
           "Friuli Venezia Giulia regional ethics committee; selftrials holds no consent of its own from these patients.")


class _Inert:
    """What the pickle's pandas names become: the arguments and state it gives them, kept and never acted on."""

    def __new__(cls, *args, **kw):
        o = object.__new__(cls)
        o.args, o.kw, o.state = args, kw, None
        return o

    def __init__(self, *args, **kw):
        pass

    def __setstate__(self, state):
        self.state = state

    def __call__(self, *args, **kw):
        out = _Inert(*args, **kw)
        out.fn = self
        return out


PANDAS = {("functools", "partial"), ("builtins", "slice"), ("pandas.core.frame", "DataFrame"),
          ("pandas.core.internals.managers", "BlockManager"), ("pandas.core.internals.blocks", "new_block"),
          ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
          ("pandas.core.indexes.numeric", "Int64Index"), ("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked"),
          ("pandas.core.arrays.datetimes", "DatetimeArray"), ("pandas.core.arrays.boolean", "BooleanArray"),
          ("pandas.core.arrays.boolean", "BooleanDtype")}


class FrameOnly(pickle.Unpickler):
    """numpy's three types are built for real, as PPG-DaLiA's reader does; each pandas name the file holds becomes a
    stand-in of its own class; any other name is refused before anything in the file runs."""

    NUMPY = {("numpy.core.multiarray", "_reconstruct"): multiarray._reconstruct, ("numpy", "ndarray"): np.ndarray,
             ("numpy", "dtype"): np.dtype}

    def find_class(self, module, name):
        if (module, name) in self.NUMPY:
            return self.NUMPY[(module, name)]
        if (module, name) in PANDAS:
            return type(name, (_Inert,), {"name": f"{module}.{name}"})
        raise Refused(f"the pickle names {module}.{name}, which is not one of the types OSASUD's file holds; nothing in it was run")

    def persistent_load(self, pid):
        raise Refused("the pickle asks for an outside object, which OSASUD's file never does")


def _placement(p, n: int) -> list[int]:
    if isinstance(p, np.ndarray):
        return [int(i) for i in p]
    if isinstance(p, _Inert) and p.name == "builtins.slice" and all(isinstance(a, int) for a in p.args):
        return list(range(*p.args))[:n]
    raise Refused("a block of the frame is placed in a way OSASUD's file never places one")


def _values(v) -> np.ndarray:
    """A block's values as a 2-D numpy array: as pickled, or out of pandas' datetime or nullable boolean arrays."""
    if isinstance(v, np.ndarray):
        return v if v.ndim == 2 else v[None, :]
    name = getattr(v, "name", "")
    if name == "pandas._libs.arrays.__pyx_unpickle_NDArrayBacked" and isinstance(v.state, tuple):
        return np.asarray(v.state[1]).reshape(1, -1)
    if name == "pandas.core.arrays.boolean.BooleanArray" and isinstance(v.state, dict):
        return np.where(v.state["_mask"], False, v.state["_data"]).reshape(1, -1)
    raise Refused(f"a block of the frame holds {name or type(v).__name__}, which OSASUD's file never holds")


def columns(path: Path) -> dict[str, np.ndarray]:
    """Every column of the pickled frame by name, each one numpy array a row long."""
    with open(path, "rb") as f:
        return frame_columns(FrameOnly(f).load(), path.name)


def frame_columns(frame, name: str = PICKLE) -> dict[str, np.ndarray]:
    """The columns out of the stand-ins: the frame's block manager holds each block's values and the columns it fills."""
    try:
        blocks, axes = frame.state["_mgr"].args
        names = [str(c) for c in axes[0].args[1]["data"]]
        out: dict[str, np.ndarray] = {}
        for b in blocks:
            values, placement = b.args
            values = _values(values)
            for row, at in zip(values, _placement(placement, len(values))):
                out[names[at]] = row
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as e:
        raise Refused(f"{name} is not laid out as OSASUD's frame is ({type(e).__name__})") from None
    if len(out) != len(names):
        raise Refused(f"{name}: {len(out)} of the frame's {len(names)} columns were found in its blocks")
    return out


def pid_of(patient: str) -> str:
    if not patient.isdigit():
        raise Refused(f"patient {patient!r} is not one of OSASUD's numbered patients")
    return f"P{int(patient):02d}"


def spans(codes: np.ndarray) -> list[tuple[int, int, str]]:
    """Each run of seconds holding one scored event, as (first second, seconds after the last, event); a second scored
    NONE ends a run, and so does one of another event."""
    if stray := sorted(set(codes.tolist()) - set(EVENTS) - {"NONE"}):
        raise Refused(f"the event column holds {stray[0]!r}, which OSASUD's paper does not list")
    start = np.flatnonzero((codes != "NONE") & np.concatenate([[True], codes[1:] != codes[:-1]]))
    stop = np.flatnonzero((codes != "NONE") & np.concatenate([codes[1:] != codes[:-1], [True]])) + 1
    return [(int(a), int(b), EVENTS[codes[a]]) for a, b in zip(start, stop)]


def waveform(rows: np.ndarray, rate: int, column: str, pid: str) -> np.ndarray:
    """A column of per-second arrays as one array, refused unless every second holds `rate` samples."""
    if any(len(x) != rate for x in rows):
        raise Refused(f"{pid}: {column} does not hold {rate} samples in every second")
    return np.concatenate(rows).astype(float)


def kept(t_us: np.ndarray, values: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Samples where every channel holds a value: the dataset blanks what it cleaned out, and a blank is not a reading."""
    ok = np.all([np.isfinite(v) for v in values.values()], axis=0)
    return t_us[ok], {k: v[ok] for k, v in values.items()}


def person(cols: dict[str, np.ndarray], rows: np.ndarray, pid: str, dataset: dict) -> tuple[dict, dict]:
    """One patient's night: the polygraph's scored events and breathing signals, the monitor's SpO2 and finger light
    signal, and its ECG heart rate, all on the monitor's clock, to which the authors aligned the polygraph."""
    import pyarrow as pa
    from bodydata import recording

    stamps = cols["timestamp_datetime"][rows]
    if np.any(np.diff(stamps) != np.timedelta64(1, "s")):
        raise Refused(f"{pid}: the rows are not one a second without a break")
    local = datetime.fromisoformat(str(stamps[0].astype("datetime64[s]")))
    offset = int(local.replace(tzinfo=ZONE).utcoffset().total_seconds() // 60)
    t0, n = int(local.replace(tzinfo=ZONE).timestamp()) * 10 ** 6, len(rows)
    sec = t0 + np.arange(n, dtype=np.int64) * 10 ** 6
    streams, tables = [], {}

    def add(entry: dict, table: dict) -> None:
        streams.append({"clock": "monitor", **entry})
        tables[entry["id"]] = pa.table(table)

    def signal(column: str) -> tuple[np.ndarray, np.ndarray]:
        rate = RATE[column]
        x = waveform(cols[column][rows], rate, column, pid)
        return t0 + np.round(np.arange(len(x)) * (10 ** 6 / rate)).astype(np.int64), x

    events = spans(cols["event"][rows])
    add({"id": f"{POLYGRAPH}.events", "device": POLYGRAPH, "kind": "respiratory-event", "made_by": {"kind": "reference"},
         "unit": "event", "note": "Apneas (obstructive, central or mixed) and hypopneas a sleep physician scored to the second on "
                                  "the polygraph's nasal flow, belts and oximeter by the AASM rules (Berry et al. 2012), in "
                                  "Embla RemLogic. The hypopnea's desaturation rule, 3% or 4%, is not given. With no EEG, "
                                  "arousals were not scored. Each run of seconds the dataset marks with one event is one event."},
        {"t": recording.stamps(np.array([sec[a] for a, _, _ in events], np.int64), "us"),
         "end": recording.stamps(np.array([t0 + b * 10 ** 6 for _, b, _ in events], np.int64), "us"),
         "event": [e for _, _, e in events]})
    t, flow = signal("PSG_Flow")
    t, flow = kept(t, {"flow": flow})
    add({"id": f"{POLYGRAPH}.flow", "device": POLYGRAPH, "kind": "breathing", "made_by": {"kind": "reference"},
         "unit": "channels", "rate_hz": RATE["PSG_Flow"], "sensor": "respiration", "processing": "device-filtered",
         "channels": [{"name": "flow", "unit": "z-score"}],
         "note": "PSG_Flow: nasal pressure from the polygraph's cannula, standardised per patient by the authors (mean 0, "
                 "standard deviation 1 over the night), so it has no physical unit."}, {"t": recording.stamps(t, "us"), **flow})
    tt, thor = signal("PSG_Thorax")
    _, abd = signal("PSG_Abdomen")
    tt, belts = kept(tt, {"thoracic": thor, "abdominal": abd})
    add({"id": f"{POLYGRAPH}.belts", "device": POLYGRAPH, "kind": "breathing", "made_by": {"kind": "reference"},
         "unit": "channels", "rate_hz": RATE["PSG_Thorax"], "sensor": "respiration", "processing": "device-filtered",
         "channels": [{"name": "thoracic", "unit": "z-score"}, {"name": "abdominal", "unit": "z-score"}],
         "note": "PSG_Thorax and PSG_Abdomen: the polygraph's two inductance belts, each standardised per patient by the "
                 "authors, so neither has a physical unit."}, {"t": recording.stamps(tt, "us"), **belts})
    hr = cols["HR(bpm)"][rows].astype(float)
    ok = np.isfinite(hr)
    add({"id": "mindray-ecg.heart-rate", "device": "mindray-ecg", "kind": "heart-rate", "made_by": {"kind": "reference"},
         "unit": "bpm", "grain_s": 1, "stamp": "start",
         "note": "HR(bpm): the bedside monitor's heart rate from its ECG leads, once a second. The authors blanked values "
                 "outside 20 to 200, and blanks are left out."}, {"t": recording.stamps(sec[ok], "us"), "value": hr[ok]})
    spo2 = cols["SpO2(%)"][rows].astype(float)
    ok = np.isfinite(spo2)
    add({"id": f"{MONITOR}.spo2", "device": MONITOR, "kind": "spo2", "made_by": {"kind": "as-sold"}, "unit": "%",
         "grain_s": 1, "stamp": "start",
         "note": "SpO2(%): the bedside monitor's own blood oxygen from its finger probe, once a second. The authors blanked "
                 "values under 50 or over 100, and blanks are left out. The polygraph's own oximeter, which the scorer "
                 "read, is not in the dataset."}, {"t": recording.stamps(sec[ok], "us"), "value": spo2[ok]})
    t, pleth = signal("signal_pleth")
    t, pleth = kept(t, {"pleth": pleth})
    add({"id": f"{MONITOR}.ppg", "device": MONITOR, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels",
         "rate_hz": RATE["signal_pleth"], "sensor": "ppg", "processing": "unknown",
         "channels": [{"name": "pleth", "unit": "relative", "light": None}],
         "note": "signal_pleth: the monitor's finger probe light signal at 80 a second, as the authors exported it with no "
                 "unit. Its wavelength is not given. Blank samples are left out."}, {"t": recording.stamps(t, "us"), **pleth})

    ward = "a finger, as a stroke unit's monitor probe is clipped on; which finger is not given"
    devices = [
        device(POLYGRAPH, "Embletta MPR", "Natus Medical", "reference", "nose, chest and belly, as a polygraph is wired",
               place_on("chest", detail="level 3 polygraphy: nasal cannula, thoracic and abdominal belts, finger oximeter, "
                                        "position sensor; no EEG"), "research-logger",
               "Embla RemLogic 3.4 export, aligned to the monitor by the authors", "the authors' pandas frame",
               [{"id": "respiration", "kind": "respiration"}, {"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}]),
        device("mindray-ecg", "iMec15 bedside monitor, ECG", "Mindray", "reference", "chest, as a ward monitor's ECG leads are placed",
               place_on("chest", detail="three-lead ECG of the bedside monitor"), "bedside",
               "Mindray BeneVision CMS II central station export", "the authors' pandas frame", [{"id": "ecg", "kind": "ecg"}]),
        device(MONITOR, "iMec15 bedside monitor, SpO2 probe", "Mindray", "device", ward,
               place_on("finger", detail="the bedside monitor's clip-on SpO2 probe; it stands in for a ring's finger site"),
               "clip", "Mindray BeneVision CMS II central station export", "the authors' pandas frame", [{"id": "ppg", "kind": "ppg"}]),
    ]
    session = {"kind": "night", "start": iso(t0), "end": iso(t0 + n * 10 ** 6), "tz_offset_min": offset, "setting": "lab",
               "note": "A night on the stroke unit of Udine University Hospital in the first days after a suspected stroke, "
                       "from the first second both recorders held to the last; a hospital ward, not a sleep lab. Stamps "
                       "are read as Udine's wall time."}
    clocks = [{"id": "monitor", "kind": "logger", "to_utc_ms": -offset * 60_000,
               "note": f"The monitor's clock in Udine's wall time; {offset} minutes are taken off, Europe/Rome's offset that "
                       "night. The authors moved the polygraph onto it by cross-correlating its heart rate and SpO2 with the "
                       "monitor's, then by hand."}]
    return describe(dataset, pid, person={}, session=session, devices=devices,
                    references={"apnea": POLYGRAPH, "heart-rate": "mindray-ecg"}, clocks=clocks, streams=streams,
                    members=[f for f in dataset.get("files", []) if f["path"] == PICKLE], consent=CONSENT), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    """Every patient written from the one pickle, fetched just before and removed after: 3.3 GB never stays on disk."""
    pin = next((f for f in dataset.get("files", []) if f["path"] == PICKLE), None)
    if pin is None:
        raise Refused(f"{dataset['id']} pins no {PICKLE}")
    try:
        cols = columns(fetch_for_convert(raw, pin) if pin.get("after") == "convert" else raw / PICKLE)
        patients = cols["patient"].astype(str)
        rows = {pid_of(p): np.flatnonzero(patients == p) for p in dict.fromkeys(patients.tolist())}
        return write_people(out, sorted(rows), lambda pid: person(cols, rows[pid], pid, dataset), say, only)
    finally:
        if pin.get("after") == "convert":
            (raw / PICKLE).unlink(missing_ok=True)
