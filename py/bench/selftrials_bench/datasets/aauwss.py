"""AAUWSS (Djanian, Nielsen, Nielsen and Bruun, 2025): one night in a sleep lab for each of 13 healthy adults, with a
Nox A1 polysomnograph (its one ECG channel at 200 a second, scored by one rater in 30-second stretches) and an Empatica
E4 band on the wrist. `convert` reads the published ZIP in place, every member checked against its pin as it is read,
and writes each person as one paired recording: the band's files as Empatica exports them, as sold; the PSG's ECG, the
R-peaks NeuroKit2 finds in it, and three references worked out from those beats.

The PSG and its scoring are stamped in Danish wall time, the band in UTC. The authors' alignment script
(github.com/sdjanian/sf_sleep, preprocessing/aauwss_sleep_dataset_alignment.py) moves the band to UTC+1 for subjects 1
to 3 and UTC+2 for the rest; here the PSG is moved to UTC instead, by the offset Europe/Copenhagen had on the night,
which gives the same split (summer time began on 26 March 2023, between those nights)."""

from __future__ import annotations

import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..files import Refused, read_member
from . import describe, device, iso, place_on, write_people
from .labels import Built, FEW_BEATS, Keep, Rule, hr_from_beats, rows

ARCHIVE = "AAUWSS.zip"
LAB_TZ = ZoneInfo("Europe/Copenhagen")
EPOCH_S, ECG_LABEL, PSG_HR_LABEL = 30, "ECG", "Heart Rate"
DETECTOR = "neurokit"
HRV_WIDTH_S, MINUTE_S, SUSTAINED_MIN = 300, 60, 5
RR_MIN_MS, RR_MAX_MS, NN_SPREAD, NN_SHARE = 300, 2000, 0.20, 0.95
ADJACENT_US = 10_000  # a skipped beat moves the gap by 300 ms or more; retiming a band's stamps, by a few ms
STAGES = {"Wake": "wake", "N1": "n1", "N2": "n2", "N3": "n3", "REM": "rem", "Missing": "unknown"}
PSG, BAND = "psg", "empatica-e4"
CONSENT = "Published by its authors under CC BY 4.0; selftrials holds no consent of its own from this person."

LABELS = {
    "heart-rate": Rule("heart-rate", f"{PSG}.r-peaks", keep=(
        Keep(f"{PSG}.ecg", "gaps", "ECG missing"), Keep(f"{BAND}.bvp", "gaps", "band signal missing"))),
    "hrv": Rule("hrv", f"{PSG}.rmssd", keep=(
        Keep(f"{PSG}.ecg", "gaps", "ECG missing"), Keep(f"{BAND}.bvp", "gaps", "band signal missing"))),
    "resting-hr": Rule("resting-hr", f"{PSG}.resting-hr", digits=2),
    "sleep-wake": Rule("sleep-wake", f"{PSG}.stages", given=True, digits=0),
}


class Held:
    """The archive, read in place: every member checked against its pin as it is read."""

    def __init__(self, raw: Path, dataset: dict):
        self.zip = zipfile.ZipFile(raw / ARCHIVE)
        self.pins = {m["path"]: m for m in dataset.get("members", [])}

    def read(self, name: str) -> bytes:
        return read_member(self.zip, name, self.pins.get(name))

    def edfs(self, pid: str) -> list[str]:
        """The person's PSG files in recording order: subjects 12 and 13's PSG restarted, so theirs come in parts."""
        n = int(pid[1:])
        one = f"edfs/subject_{n:02d}.edf"
        parts = sorted(m for m in self.zip.namelist() if re.fullmatch(rf"edfs/subject_{n:02d}_\d\.edf", m))
        return [one] if one in self.zip.namelist() else parts

    def people(self) -> list[str]:
        return sorted(f"S{int(m.group(1)):02d}" for n in self.zip.namelist() if (m := re.fullmatch(r"annotations/subject_(\d+)_manual_annotation\.xlsx", n)))


# ---- the PSG's EDF files, read record by record without unpacking them ----

def edf_channels(z: zipfile.ZipFile, name: str, pin: dict | None, wanted: tuple[str, ...]) -> tuple[datetime, dict[str, tuple[float, np.ndarray]]]:
    """An EDF(+C) file's start (its own wall clock) and, for each wanted label, its rate and its physical values. The
    member is hashed as it streams, and nothing is returned unless it matches its pin."""
    if not pin:
        raise Refused(f"{name} has no pin in the dataset file's members")
    h, size = hashlib.sha256(), 0
    with z.open(name) as f:
        def take(n: int) -> bytes:
            nonlocal size
            b = f.read(n)
            h.update(b)
            size += len(b)
            return b

        head = take(256)
        ns = int(head[252:256])
        sig = take(256 * ns)
        field = lambda off, width: [sig[off * ns + i * width: off * ns + (i + 1) * width].decode("ascii").strip() for i in range(ns)]  # noqa: E731
        labels = field(0, 16)
        cuts = np.cumsum([0, 16, 80, 8, 8, 8, 8, 8, 80])
        pmin, pmax, dmin, dmax = (np.array([float(v or "nan") for v in field(cuts[k], 8)]) for k in (3, 4, 5, 6))
        nsamp = np.array([int(v) for v in field(cuts[8], 8)])
        records, seconds = int(head[236:244]), float(head[244:252])
        if missing := [w for w in wanted if labels.count(w) != 1]:
            raise Refused(f"{name}: {missing[0]!r} is not exactly one of its channels")
        idx = {w: labels.index(w) for w in wanted}
        start = np.concatenate([[0], np.cumsum(nsamp)])
        got = {w: [] for w in wanted}
        for _ in range(records):
            block = np.frombuffer(take(int(start[-1]) * 2), "<i2")
            if len(block) != start[-1]:
                raise Refused(f"{name}: a data record is cut short")
            for w, i in idx.items():
                got[w].append(block[start[i]:start[i + 1]])
        if take(1):
            raise Refused(f"{name}: there are bytes after its last data record")
    if h.hexdigest() != pin["sha256"] or size != pin["bytes"]:
        raise Refused(f"{name} does not match its pinned sha256 and size")
    day, clock = head[168:176].decode(), head[176:184].decode()
    started = datetime.strptime(f"{day} {clock}", "%d.%m.%y %H.%M.%S")
    out = {}
    for w, i in idx.items():
        digital = np.concatenate(got[w]).astype(np.float64)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        out[w] = (nsamp[i] / seconds, (digital - dmin[i]) * gain + pmin[i])
    return started, out


def to_utc_us(wall: datetime) -> tuple[int, int]:
    """A Danish wall time as whole microseconds since 1970 in UTC, and the offset in minutes it was read with."""
    offset = wall.replace(tzinfo=LAB_TZ).utcoffset()
    utc = (wall - offset).replace(tzinfo=timezone.utc)
    return (utc - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(microseconds=1), int(offset.total_seconds() // 60)


# ---- the scoring sheet ----

SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
HEADER = ("Event Start Time", "Sleep Stage", "Epoch Number", "Subject")
EXCEL_DAY0 = datetime(1899, 12, 30)


def stages_sheet(data: bytes, name: str) -> list[tuple[datetime, str]]:
    """The rater's stretches as (start in wall time, stage), read from the workbook's XML; nothing in it is run."""
    z = zipfile.ZipFile(io.BytesIO(data))
    shared = ET.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{SHEET}si") if "xl/sharedStrings.xml" in z.namelist() else []
    words = ["".join(t.text or "" for t in si.iter(f"{SHEET}t")) for si in shared]
    grid = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{SHEET}row"):
        cells = {}
        for c in row.iter(f"{SHEET}c"):
            v, kind = c.find(f"{SHEET}v"), c.get("t")
            text = v.text if v is not None and v.text is not None else ""
            if kind == "inlineStr":
                text = "".join(t.text or "" for t in c.iter(f"{SHEET}t"))
            elif kind == "s":
                text = words[int(text)]
            cells[re.sub(r"\d", "", c.get("r") or "")] = text
        grid.append(cells)
    if tuple(grid[0].get(k, "") for k in "BCDE") != HEADER:
        raise Refused(f"{name}: the columns are not {', '.join(HEADER)}, as the dataset's description gives them")
    out = []
    for cells in grid[1:]:
        stage = cells.get("C", "")
        if stage not in STAGES:
            raise Refused(f"{name}: stage {stage!r}, which the dataset's description does not give")
        when = EXCEL_DAY0 + timedelta(milliseconds=round(float(cells["B"]) * 86_400_000))
        out.append((when.replace(microsecond=0) + timedelta(seconds=round(when.microsecond / 1e6)), STAGES[stage]))
    return out


# ---- Empatica's export ----

def e4_rate_file(text: str, name: str) -> tuple[int, float, np.ndarray]:
    """One of Empatica's rate files: the unix time of its first row, how many rows a second, then the rows."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    try:
        start, rate = float(lines[0].split(",")[0]), float(lines[1].split(",")[0])
        values = np.array([[float(v) for v in ln.split(",")] for ln in lines[2:]])
    except (ValueError, IndexError):
        raise Refused(f"{name} is not a start time, a rate and rows of numbers, as Empatica writes it") from None
    if rate <= 0 or not np.all(np.isfinite(values)):
        raise Refused(f"{name}: its rate or a value is not a number")
    return round(start * 1e6), rate, values


def e4_stamps(start_us: int, rate: float, n: int) -> np.ndarray:
    """Row i at the start plus i / rate seconds, in whole microseconds."""
    return start_us + np.round(np.arange(n) * (1e6 / rate)).astype(np.int64)


def e4_beats(text: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """IBI.csv: each interval's closing beat in microseconds since 1970 and its length in milliseconds."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    head = [v.strip() for v in lines[0].split(",")]
    if len(head) != 2 or head[1] != "IBI":
        raise Refused(f"{name}: the first row is not the start time and IBI, as Empatica writes it")
    try:
        rows_ = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]]).reshape(-1, 2)
    except ValueError:
        raise Refused(f"{name}: a row is not two numbers") from None
    t = round(float(head[0]) * 1e6) + np.round(rows_[:, 0] * 1e6).astype(np.int64)
    if np.any(np.diff(t) <= 0):
        raise Refused(f"{name}: the beats are not in order")
    return t, rows_[:, 1] * 1000.0



CLOCK_PASSES = ((120, 150), (600, 5))
CLOCK_BIN_US = 20_000
CLOCK_CLEAR = 2.5


def _shifts(ref: np.ndarray, band: np.ndarray, origin: int, stretch_s: int, search_s: int) -> tuple[list[float], list[float]]:
    """Per stretch: its middle (s from the origin) and the shift (µs) landing the most band beats within 30 ms of an
    R-peak, kept only where that shift stands clear of chance."""
    edges = np.arange(-search_s * 10**6, search_s * 10**6 + CLOCK_BIN_US, CLOCK_BIN_US)
    xs, ys = [], []
    for a in range(int(band[0]), int(band[-1]), stretch_s * 10**6):
        sel = band[(band >= a) & (band < a + stretch_s * 10**6)]
        if len(sel) < stretch_s // 4:
            continue
        lo, hi = np.searchsorted(ref, sel - search_s * 10**6), np.searchsorted(ref, sel + search_s * 10**6)
        n, _ = np.histogram(np.concatenate([b - ref[i:j] for b, i, j in zip(sel, lo, hi)]), edges)
        n3 = np.convolve(n, np.ones(3, int), "same")
        k = int(np.argmax(n3))
        if n3[k] >= CLOCK_CLEAR * max(np.median(n3), 1):
            xs.append((np.median(sel) - origin) / 1e6)
            ys.append(edges[k] + CLOCK_BIN_US / 2)
    return xs, ys


def band_clock(ref: np.ndarray, band: np.ndarray, origin: int) -> tuple[float, float, int, float]:
    """How far the band's clock runs from the PSG's, as a line: its lag behind the R-peaks at the origin (µs) and how much
    that lag grows per second (ppm). A Theil-Sen line through 2-minute stretches' shifts, then again through 10-minute
    stretches' searched near it; also the stretches used last and their median miss from the line (ms)."""
    at0, slope = 0.0, 0.0
    for stretch_s, search_s in CLOCK_PASSES:
        xs, ys = _shifts(ref, retime(band, at0, slope, origin), origin, stretch_s, search_s)
        if len(xs) < 6:
            raise Refused(f"the band's beats land clear of chance on the R-peaks in only {len(xs)} {stretch_s // 60}-minute stretches")
        b, a = theil_sen(np.asarray(xs), np.asarray(ys))
        at0, slope = at0 + a, slope + b
        miss = float(np.median(np.abs(np.asarray(ys) - (a + b * np.asarray(xs)))) / 1000)
    return float(at0), float(slope), len(xs), miss


def theil_sen(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and intercept as scipy's theilslopes gives them: the median of every pair's slope, then the median of y
    less the slope times the median of x."""
    i, j = np.triu_indices(len(x), 1)
    keep = x[j] != x[i]
    slope = float(np.median((y[j] - y[i])[keep] / (x[j] - x[i])[keep]))
    return slope, float(np.median(y) - slope * np.median(x))


def retime(t: np.ndarray, at0: float, slope: float, origin: int) -> np.ndarray:
    """Band stamps moved onto the PSG's clock by band_clock's line."""
    return t - np.round(at0 + slope * (t - origin) / 1e6).astype(np.int64)

# ---- references worked out from the PSG's ECG ----

def r_peaks(ecg: np.ndarray, rate: float) -> np.ndarray:
    """R-peak sample indices by NeuroKit2's own default detector, after its ecg_clean for that method (galaxyppg.py)."""
    import neurokit2 as nk

    cleaned = nk.ecg_clean(ecg, sampling_rate=rate, method=DETECTOR)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=rate, method=DETECTOR, correct_artifacts=False)
    return np.unique(np.asarray(info["ECG_R_Peaks"], np.int64))


def normal(rr: np.ndarray) -> np.ndarray:
    """Which intervals are normal: inside RR_MIN_MS to RR_MAX_MS and within NN_SPREAD of the stretch's median."""
    inside = (rr >= RR_MIN_MS) & (rr <= RR_MAX_MS)
    med = np.median(rr[inside]) if inside.any() else np.nan
    return inside & (np.abs(rr - med) <= NN_SPREAD * med)


def rmssd(beats_us: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per window, RMSSD of an unbroken run of beats (rmssd_of_intervals)."""
    return rmssd_of_intervals(beats_us[1:], np.diff(beats_us) / 1000.0, starts, ends)


def rmssd_of_intervals(closes: np.ndarray, rr: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per window, RMSSD (Task Force of the ESC and NASPE, 1996) of the intervals that close inside it: the root mean
    square of the differences between neighbouring intervals, both normal and sharing a beat (stamps within
    ADJACENT_US of the interval). Left out: under NN_SHARE of the intervals normal, or fewer than 30 such neighbours."""
    sq, n, why = successive_squares(closes, rr, starts, ends)
    return np.where(n > 0, np.sqrt(sq / np.maximum(n, 1)), np.nan), why


def successive_squares(closes: np.ndarray, rr: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
    """Per window, the sum of squared differences rmssd_of_intervals averages and how many there are (0 if left out)."""
    sq, n, why = np.zeros(len(starts)), np.zeros(len(starts), int), [None] * len(starts)
    for k, (a, b) in enumerate(zip(np.searchsorted(closes, starts, "left"), np.searchsorted(closes, ends, "left"))):
        iv, at = rr[a:b], closes[a:b]
        ok = normal(iv) if len(iv) else np.zeros(0, bool)
        pair = ok[1:] & ok[:-1] & (np.abs(np.diff(at) - iv[1:] * 1000) <= ADJACENT_US) if len(iv) > 1 else np.zeros(0, bool)
        if pair.sum() < 30:
            why[k] = FEW_BEATS
        elif ok.mean() < NN_SHARE:
            why[k] = "an irregular interval"
        else:
            sq[k], n[k] = float(np.sum(np.diff(iv)[pair] ** 2)), int(pair.sum())
    return sq, n, why


def lowest_sustained(minute_hr: np.ndarray, run: int = SUSTAINED_MIN) -> float:
    """The night's lowest sustained heart rate: the lowest mean of `run` consecutive minutes that each have a heart
    rate. NaN when no such run exists."""
    best = np.nan
    for i in range(len(minute_hr) - run + 1):
        block = minute_hr[i:i + run]
        if np.all(np.isfinite(block)):
            best = np.nanmin([best, block.mean()])
    return float(best)


def minutes(origin_us: int, end_us: int) -> tuple[np.ndarray, np.ndarray]:
    starts = origin_us + np.arange((end_us - origin_us) // (MINUTE_S * 10**6)) * MINUTE_S * 10**6
    return starts, starts + MINUTE_S * 10**6


def maker_rules(beats_us: np.ndarray, origin_us: int, end_us: int) -> dict:
    """The reference night worked out by each maker's published rule, for scoring a device by its own maker's rule
    later: Oura's 10-minute samples (types.yaml hr.resting and hr.lowest.nightly), Garmin's lowest 30-minute mean, and
    RMSSD as Oura's mean of 5-minute values and over the whole night: every pair the 5-minute windows keep, pooled. An
    Oura 10-minute sample needs 5 of its minutes, not 5 in a row, so it can come in under the fixed 5-minute rule."""
    a, b = minutes(origin_us, end_us)
    per_min, _ = hr_from_beats(beats_us, a, b)
    tens = [per_min[i:i + 10] for i in range(0, len(per_min) - 9, 10)]
    tens = np.array([np.nanmean(t) if np.isfinite(t).sum() >= 5 else np.nan for t in tens])
    w = origin_us + np.arange((end_us - origin_us) // (HRV_WIDTH_S * 10**6)) * HRV_WIDTH_S * 10**6
    sq, n, _ = successive_squares(beats_us[1:], np.diff(beats_us) / 1000.0, w, w + HRV_WIDTH_S * 10**6)
    five = np.where(n > 0, np.sqrt(sq / np.maximum(n, 1)), np.nan)
    whole = np.sqrt(sq.sum() / n.sum()) if n.sum() else np.nan
    r = lambda v: None if not np.isfinite(v) else round(float(v), 2)  # noqa: E731
    return {"fixed_lowest_5min_bpm": r(lowest_sustained(per_min)),
            "oura_resting_mean_of_10min_bpm": r(np.nanmean(tens)) if np.isfinite(tens).any() else None,
            "oura_lowest_10min_bpm": r(np.nanmin(tens)) if np.isfinite(tens).any() else None,
            "garmin_lowest_30min_bpm": r(lowest_sustained(per_min, 30)),
            "rmssd_whole_night_ms": r(whole),
            "rmssd_mean_of_5min_ms": r(np.nanmean(five)) if np.isfinite(five).any() else None,
            "rmssd_5min_windows": int(np.isfinite(five).sum())}


# ---- the recording ----

def participants(held: Held) -> dict[str, dict[str, str]]:
    text = held.read("Sleep_Study_Participant_info.csv").decode("utf-8-sig")
    lines = [ln.split(",") for ln in text.splitlines() if ln.strip()]
    if lines[0][:5] != ["Age", "Gender", "Epworth Sleepiness Scale", "Date", "Subject_ID"]:
        raise Refused("Sleep_Study_Participant_info.csv: its columns are not the ones the dataset was read with")
    return {f"S{int(r[4]):02d}": {"age": r[0], "sex": r[1], "date": r[3]} for r in lines[1:] if r[4].strip()}


def age_band(age: str) -> str | None:
    if not age.isdigit():
        return None
    low = int(age) // 5 * 5
    return f"{low}-{low + 4}"


def person(held: Held, pid: str, about: dict, dataset: dict, detect=None) -> tuple[dict, dict]:
    """One person's description and tables. The band's rows are stamped from its own start time and rate, in UTC; the
    PSG's from each file's start in Danish wall time, moved to UTC. The session is the rater's scored stretches, from
    the first one's start to the last one's end."""
    import pyarrow as pa
    from bodydata import recording

    n = int(pid[1:])
    tables: dict = {}
    streams: list[dict] = []

    def add(entry: dict, table: dict) -> None:
        streams.append(entry)
        tables[entry["id"]] = pa.table(table)

    def us(t: np.ndarray):
        return recording.stamps(t, "us")

    sheet = stages_sheet(held.read(f"annotations/subject_{n:02d}_manual_annotation.xlsx"), pid)
    first_us, offset = to_utc_us(sheet[0][0])
    st = np.array([to_utc_us(w)[0] for w, _ in sheet], np.int64)
    step = np.diff(st)
    if np.any(step <= 0) or np.any(step % (EPOCH_S * 10**6)):
        raise Refused(f"{pid}: the rater's stretches do not fall on one 30-second grid, in order")
    origin, end = int(st[0]), int(st[-1] + EPOCH_S * 10**6)
    add({"id": f"{PSG}.stages", "device": PSG, "kind": "sleep-stage", "made_by": {"kind": "reference"}, "unit": "stage", "clock": "psg",
         "scored_by": {"kind": "psg", "raters": 1, "rules": "AASM"},
         "note": "One rater's AASM scoring in 30-second stretches. A stretch the sheet calls Missing is stored as unknown; a "
                 "stretch the sheet skips (once for subject 11, four times for subject 13) has no row."},
        {"t": us(st), "end": us(st + EPOCH_S * 10**6), "stage": [s for _, s in sheet]})

    ecg_t, ecg_v, hr_t, hr_v, beats = [], [], [], [], []
    for name in held.edfs(pid):
        wall, ch = edf_channels(held.zip, name, held.pins.get(name), (ECG_LABEL, PSG_HR_LABEL))
        t0, off = to_utc_us(wall)
        if off != offset:
            raise Refused(f"{pid}: {name} and the scoring sheet were read at different offsets from UTC")
        rate, ecg = ch[ECG_LABEL]
        t = e4_stamps(t0, rate, len(ecg))
        ecg_t.append(t)
        ecg_v.append(ecg * 1000.0)
        peaks = (detect or r_peaks)(ecg, rate)
        beats.append(t[peaks])
        hrate, hr = ch[PSG_HR_LABEL]
        hr_t.append(e4_stamps(t0, hrate, len(hr)))
        hr_v.append(hr)
    ecg_t, ecg_v, hr_t, hr_v = (np.concatenate(x) for x in (ecg_t, ecg_v, hr_t, hr_v))
    if np.any(np.diff(ecg_t) <= 0):
        raise Refused(f"{pid}: the PSG's files overlap in time")
    add({"id": f"{PSG}.ecg", "device": PSG, "kind": "ecg", "made_by": {"kind": "reference"}, "unit": "mV", "clock": "psg",
         "rate_hz": float(rate), "sensor": "ecg", "processing": "raw", "channels": [{"name": "ecg", "unit": "mV"}],
         "note": "The PSG's one channel labelled ECG, as recorded; the files do not say which lead. Where the PSG restarted "
                 "(subjects 12 and 13), its files follow one another with a gap between them."},
        {"t": us(ecg_t), "ecg": ecg_v})
    add({"id": f"{PSG}.hr", "device": PSG, "kind": "heart-rate", "made_by": {"kind": "reference"}, "unit": "bpm", "clock": "psg",
         "grain_s": 1 / hrate, "stamp": "end", "note": "The Nox A1's own Heart Rate channel. How it is worked out is not given; it is kept to check the reference beats against."},
        {"t": us(hr_t), "value": hr_v})
    seg_beats = beats
    beats = np.concatenate(beats)
    rr_ms = [np.diff(b) / 1000.0 for b in seg_beats]
    add({"id": f"{PSG}.r-peaks", "device": PSG, "kind": "beat-intervals", "unit": "ms", "clock": "psg",
         "made_by": {"kind": "algorithm", "name": f"neurokit2 ecg_peaks, method {DETECTOR}", "version": _version("neurokit2"), "from": [f"{PSG}.ecg"]},
         "note": "R-peaks found in the PSG's ECG by NeuroKit2's own default detector, after its ecg_clean for that method, each "
                 "stamped at the ECG sample it falls on; the first peak of each PSG file opens the first interval and has no row of its own."},
        {"t": us(np.concatenate([b[1:] for b in seg_beats])), "ms": np.concatenate(rr_ms)})
    w = origin + np.arange((end - origin) // (HRV_WIDTH_S * 10**6)) * HRV_WIDTH_S * 10**6
    hrv = np.full(len(w), np.nan)
    for b in seg_beats:
        got, _ = rmssd(b, w, w + HRV_WIDTH_S * 10**6)
        hrv = np.where(np.isfinite(got), got, hrv)
    keep = np.isfinite(hrv)
    add({"id": f"{PSG}.rmssd", "device": PSG, "kind": "hrv-rmssd", "unit": "ms", "clock": "psg", "grain_s": HRV_WIDTH_S, "stamp": "start",
         "made_by": {"kind": "algorithm", "name": "selftrials rmssd", "version": "1", "from": [f"{PSG}.r-peaks"]},
         "note": f"RMSSD in each 5-minute window from the session's start, from the reference beats: the root mean square of the "
                 f"differences between neighbouring intervals, both normal ({RR_MIN_MS} to {RR_MAX_MS} ms and within "
                 f"{round(NN_SPREAD * 100)}% of the window's median). A window is left out where under {round(NN_SHARE * 100)}% of its "
                 f"intervals are normal, or under 30 neighbouring pairs are."},
        {"t": us(w[keep]), "value": hrv[keep]})
    a, b = minutes(origin, end)
    per_min = np.full(len(a), np.nan)
    for seg in seg_beats:
        got, _ = hr_from_beats(seg, a, b)
        per_min = np.where(np.isfinite(got), got, per_min)
    low = lowest_sustained(per_min)
    if not np.isfinite(low):
        raise Refused(f"{pid}: no {SUSTAINED_MIN} minutes in a row have a reference heart rate")
    add({"id": f"{PSG}.resting-hr", "device": PSG, "kind": "heart-rate", "unit": "bpm", "clock": "psg",
         "grain_s": (end - origin) / 1e6, "stamp": "start",
         "made_by": {"kind": "algorithm", "name": "selftrials lowest sustained heart rate", "version": "1", "from": [f"{PSG}.r-peaks"]},
         "note": f"One row for the whole night: its lowest sustained heart rate, the lowest mean of {SUSTAINED_MIN} minutes in a "
                 f"row, each minute's heart rate the labels' own rule on the reference beats (labels.hr_from_beats), minutes "
                 f"counted from the session's start. Its record type is hr.lowest.nightly."},
        {"t": us(np.array([origin])), "value": [low]})

    e4 = f"empatica/subject_{n:02d}"
    text = lambda f: held.read(f"{e4}/{f}").decode("ascii")  # noqa: E731
    bt, ms = e4_beats(text("IBI.csv"), "IBI.csv")
    try:
        at0, slope, used, miss = band_clock(np.sort(beats), bt, origin)
    except Refused as e:
        raise Refused(f"{pid}: {e}") from None
    on_psg = lambda t: retime(t, at0, slope, origin)  # noqa: E731
    t0, rate, bvp = e4_rate_file(text("BVP.csv"), "BVP.csv")
    add({"id": f"{BAND}.bvp", "device": BAND, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels", "clock": "e4",
         "rate_hz": rate, "sensor": "ppg", "processing": "device-filtered", "channels": [{"name": "bvp", "unit": "relative", "light": None}],
         "note": "The band's blood volume pulse: its own processing of its green and red light, combined, not the raw light. "
                 "Row i is stamped at the file's start plus i / 64 seconds."},
        {"t": us(on_psg(e4_stamps(t0, rate, len(bvp)))), "bvp": bvp[:, 0]})
    t0, rate, acc = e4_rate_file(text("ACC.csv"), "ACC.csv")
    add({"id": f"{BAND}.motion", "device": BAND, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "g/64", "clock": "e4",
         "rate_hz": rate, "sensor": "imu", "range_g": 2}, {"t": us(on_psg(e4_stamps(t0, rate, len(acc)))), "x": acc[:, 0], "y": acc[:, 1], "z": acc[:, 2]})
    t0, rate, hr = e4_rate_file(text("HR.csv"), "HR.csv")
    add({"id": f"{BAND}.hr", "device": BAND, "kind": "heart-rate", "made_by": {"kind": "as-sold"}, "unit": "bpm", "clock": "e4",
         "grain_s": 1 / rate, "stamp": "end", "note": "The band's own average heart rate, once a second, as Empatica's export gives it; "
                                                      "its first row comes 10 seconds after the band's other files start."},
        {"t": us(on_psg(e4_stamps(t0, rate, len(hr)))), "value": hr[:, 0]})
    add({"id": f"{BAND}.ibi", "device": BAND, "kind": "beat-intervals", "made_by": {"kind": "as-sold"}, "unit": "ms", "clock": "e4",
         "note": "The band's own beat intervals, stamped at the beat that closes each. The band leaves out beats it cannot find, "
                 "so two rows in a row need not share a beat. Lengths are the band's own, not rescaled to the PSG's clock."},
        {"t": us(on_psg(bt)), "ms": ms})
    t0, rate, eda = e4_rate_file(text("EDA.csv"), "EDA.csv")
    add({"id": f"{BAND}.eda", "device": BAND, "kind": "eda", "made_by": {"kind": "as-sold"}, "unit": "uS", "clock": "e4", "rate_hz": rate},
        {"t": us(on_psg(e4_stamps(t0, rate, len(eda)))), "value": eda[:, 0]})
    t0, rate, temp = e4_rate_file(text("TEMP.csv"), "TEMP.csv")
    add({"id": f"{BAND}.skin-temperature", "device": BAND, "kind": "skin-temperature", "made_by": {"kind": "as-sold"}, "unit": "degC",
         "clock": "e4", "grain_s": 1 / rate, "stamp": "start"}, {"t": us(on_psg(e4_stamps(t0, rate, len(temp)))), "value": temp[:, 0]})

    devices = [
        device(PSG, "Nox A1", "Nox Medical", "reference", "head and body, as a sleep lab wires it",
               place_on("chest", detail="polysomnography: EEG, eye, chin, leg and ECG leads, scored by one rater"), "research-logger",
               "the lab's EDF export", "Noxturnal", [{"id": "ecg", "kind": "ecg"}]),
        device(BAND, "Empatica E4", "Empatica", "device", "wrist, side not given", place_on("wrist"), "band",
               "recorded on the band, exported as Empatica's CSV files", "E4 connect",
               [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}, {"id": "eda", "kind": "eda"}, {"id": "temperature", "kind": "temperature"}]),
    ]
    clocks = [
        {"id": "psg", "kind": "device", "to_utc_ms": -offset * 60_000,
         "note": f"The PSG and the scoring sheet stamp Danish wall time; {offset} minutes are taken off, Europe/Copenhagen's offset that night."},
        {"id": "e4", "kind": "device", "to_utc_ms": 0, "fit": {"lag_at_start_s": round(at0 / 1e6, 3), "drift_ppm": round(slope, 1),
                                                                "stretches": used, "median_miss_ms": round(miss)},
         "note": f"The band's own clock runs apart from the PSG's: its beats lag the R-peaks by {at0 / 1e6:.2f} s at the session's "
                 f"start and {slope:.0f} µs more each second. Every band stamp here is moved back by that line (band_clock, from "
                 f"{used} 10-minute stretches), so it reads on the PSG's clock; the pulse's travel to the wrist goes with it."},
    ]
    session = {"kind": "night", "start": iso(origin), "end": iso(end), "tz_offset_min": offset, "setting": "lab",
               "note": "A night in the sleep lab at Aarhus University Hospital, from the start of the rater's first scored stretch to the end of the last."}
    p = f"subject_{n:02d}"
    members = [m for path, m in held.pins.items() if p in path and not path.startswith("aligned_") or path == "Sleep_Study_Participant_info.csv"]
    return describe(dataset, pid, person={"sex": about.get("sex", "").lower() or None, "age_band": age_band(about.get("age", ""))},
                    session=session, devices=devices,
                    references={"heart-rate": PSG, "hrv": PSG, "resting-hr": PSG, "sleep-wake": PSG, "sleep-stages": PSG},
                    clocks=clocks, streams=streams, members=members, consent=CONSENT), tables


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None, detect=None) -> list[Path]:
    """Every person, as data/bench/recordings/aauwss-2025/S01 to S13."""
    held = Held(raw, dataset)
    about = participants(held)
    return write_people(out, held.people(), lambda pid: person(held, pid, about.get(pid, {}), dataset, detect), say, only)


def about_labels(labels: Path, built: list[Built], recs: dict, dataset: dict) -> None:
    """reference.json: why entries were left out, each night by each maker's rule, how the band's clock was fitted to the
    PSG's, and on a per-minute grid the PSG's own heart rate against the reference."""
    left, agree, nights, clocks = {}, [], {}, {}
    for b in built:
        for why, k in b.reasons().items():
            left[why] = left.get(why, 0) + k
        rec = recs[b.pid]
        nights[b.pid] = maker_rules(reference_beats(rec), *_session(rec))
        clocks[b.pid] = next(c for c in rec.description["clocks"] if c["id"] == "e4")["fit"]
        if len(b.t_us) and b.end_us[0] - b.t_us[0] == MINUTE_S * 10**6:
            t, cols, _ = rows(rec, f"{PSG}.hr")
            keep = b.scored
            lo, hi = np.searchsorted(t, b.t_us[keep], "right"), np.searchsorted(t, b.end_us[keep], "right")
            sums = np.concatenate([[0.0], np.cumsum(cols["value"])])
            psg = np.where(hi > lo, (sums[hi] - sums[lo]) / np.maximum(hi - lo, 1), np.nan)
            agree.append(np.abs(psg - b.value[keep])[np.isfinite(psg)])
    out = {"detector": f"neurokit2 {DETECTOR}", "left_out": left, "nights": nights, "band_clock": clocks}
    if agree:
        gaps = np.concatenate(agree)
        out["psg_hr_agreement"] = {"windows": int(len(gaps)), "mae_bpm": round(float(gaps.mean()), 4),
                                   "within_5_bpm": round(float(np.mean(gaps <= 5)), 4)}
    (labels / "reference.json").write_text(json.dumps(out, indent=2))


def reference_beats(rec) -> np.ndarray:
    """Every R-peak, in microseconds: each interval's closing beat and the beat that opens it."""
    t, cols, _ = rows(rec, f"{PSG}.r-peaks")
    return np.unique(np.concatenate([t, t - np.round(cols["ms"] * 1000).astype(np.int64)]))


def _session(rec) -> tuple[int, int]:
    from .labels import us

    return us(rec.description["session"]["start"]), us(rec.description["session"]["end"])
