"""Adapter: breathing disturbances an hour from a finger oximeter's SpO2, each night, two ways.

ODI[3] and ODI[4] are the bench's own oxygen desaturation index, written to the AASM scoring manual's numbers (Berry et
al., AASM Manual for the Scoring of Sleep and Associated Events, version 2.6, 2020): a desaturation is SpO2 held at
least 3% (the manual's recommended hypopnea rule, 1A) or 4% (its acceptable rule, 1B) below the baseline for at least
10 seconds, the shortest event the manual scores. The manual gives no baseline for an index from oximetry alone, so the
bench fixes one: the highest valid SpO2 in the 120 seconds before (at least 30 seconds of readings), held from the
moment SpO2 falls to the line until it climbs back above it. A mean over those 120 seconds was tried first and dropped:
in a night of dips every minute it sinks into the dips and misses them. The index is desaturations per hour of valid
SpO2 (50 to 100%).

LUNA runs Luna's DESAT (Purcell, luna-base, GPL-3.0) at its defaults on the same SpO2, written once a second to an EDF
with each second the oximeter gave no value written as 0, which Luna counts as artefact. Its index is DESAT's N over
its T_VALID hours. Both answer nothing for a night with under an hour of valid SpO2."""

import os
import shutil
import subprocess
import tempfile

import numpy as np

LOW, HIGH, BASELINE_S, MIN_BASELINE_S, MIN_EVENT_S, MIN_HOURS = 50.0, 100.0, 120.0, 30.0, 10.0, 1.0
LUNA = "/bench/src/luna"


def spo2(view, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """The night's SpO2 readings inside [a, b): seconds from the view's origin and percent, out-of-range ones dropped."""
    if not view.has("spo2"):
        raise ValueError("this device gives no SpO2")
    t, cols = view.stamped("spo2")
    x = cols["value"]
    keep = (t >= a) & (t < b) & np.isfinite(x) & (x >= LOW) & (x <= HIGH)
    return t[keep], x[keep]


def desaturations(t: np.ndarray, x: np.ndarray, drop: float) -> int:
    """How many times SpO2 stays at least `drop` below the highest reading of the BASELINE_S before for MIN_EVENT_S or
    longer, the line held from the fall until SpO2 climbs back above it (the module's rule)."""
    lo = np.searchsorted(t, t - BASELINE_S, "left")
    n = np.arange(len(t)) - lo
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    base = np.array([x[a:i].max() if k * step >= MIN_BASELINE_S else np.nan for i, (a, k) in enumerate(zip(lo, n))])
    events, i = 0, 0
    while i < len(t):
        if not (np.isfinite(base[i]) and x[i] <= base[i] - drop):
            i += 1
            continue
        line, k = base[i] - drop, i
        while k + 1 < len(t) and t[k + 1] - t[k] <= 1.5 * step and x[k + 1] <= line:
            k += 1
        events += (t[k] - t[i] + step) >= MIN_EVENT_S
        i = k + 1
    return events


def odi(view, at, drop: float) -> list[float]:
    out = []
    for a, b in zip(np.asarray(at.t), np.asarray(at.end)):
        t, x = spo2(view, a, b)
        hours = len(t) * (float(np.median(np.diff(t))) if len(t) > 1 else 1.0) / 3600
        out.append(desaturations(t, x, drop) / hours if hours >= MIN_HOURS else float("nan"))
    print(f"{sum(np.isnan(out))} of {len(out)} nights unanswered: under {MIN_HOURS:g} hour of valid SpO2")
    return out


def odi_at(drop: float):
    def index(view, at) -> list[float]:
        return odi(view, at, drop)
    index.__name__ = f"odi_{drop:g}"
    return index


ODI = {"3": odi_at(3.0), "4": odi_at(4.0)}


def edf(path: str, x: np.ndarray) -> None:
    """One SpO2 signal at 1 a second as an EDF, a second a record, percent mapped 0 to 100 onto 16-bit samples."""
    n = len(x)
    digital = np.round(np.clip(x, 0, 100) / 100 * 65535 - 32768).astype("<i2")

    def field(v, width: int) -> bytes:
        return str(v).ljust(width)[:width].encode("ascii")

    head = (field(0, 8) + field("X X X X", 80) + field("Startdate X X X X", 80) + field("01.01.00", 8) + field("00.00.00", 8)
            + field(512, 8) + field("", 44) + field(n, 8) + field(1, 8) + field(1, 4))
    head += (field("SpO2", 16) + field("finger oximeter", 80) + field("%", 8) + field(0, 8) + field(100, 8) + field(-32768, 8)
             + field(32767, 8) + field("", 80) + field(1, 8) + field("", 32))
    with open(path, "wb") as f:
        f.write(head)
        f.write(digital.tobytes())


def luna_desat(view, at) -> list[float]:
    out = []
    for a, b in zip(np.asarray(at.t), np.asarray(at.end)):
        t, x = spo2(view, a, b)
        sec = np.zeros(int(np.floor(b - a)))
        idx = np.floor(t - a).astype(int)
        sec[idx[idx < len(sec)]] = x[idx < len(sec)]
        folder = tempfile.mkdtemp(dir="/tmp" if os.path.isdir("/tmp") else None)
        try:
            edf(os.path.join(folder, "night.edf"), sec)
            got = subprocess.run([LUNA, os.path.join(folder, "night.edf"), "-o", os.path.join(folder, "out.db"), "-s", "DESAT sig=SpO2"],
                                 capture_output=True, text=True)
            print(got.stderr[-2000:])
            if got.returncode != 0:
                raise RuntimeError(f"luna exited {got.returncode}")
            n, valid = luna_values(folder)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        out.append(n / (valid / 3600) if valid / 3600 >= MIN_HOURS else float("nan"))
    return out


def luna_values(folder: str) -> tuple[float, float]:
    """DESAT's N and T_VALID (seconds) from the result database Luna wrote."""
    import sqlite3

    con = sqlite3.connect(os.path.join(folder, "out.db"))
    rows = con.execute("select v.variable_name, d.value from datapoints d join variables v on d.variable_id = v.variable_id"
                       " where v.command_name = 'DESAT' and v.variable_name in ('N', 'T_VALID')").fetchall()
    got = dict(rows)
    if len(rows) != 2 or set(got) != {"N", "T_VALID"}:
        raise RuntimeError(f"Luna's DESAT should give one N and one T_VALID, not {rows}")
    return float(got["N"]), float(got["T_VALID"])


def o2ring_odi(view, at, drop: float) -> list[float]:
    """o2ring-analyzer's own clean() then compute_metrics() at every default, on each night's SpO2 readings as the view
    gives them (no pulse), and its odi<drop>: its events over its valid hours, the readings' count by their median step."""
    import pandas as pd
    from o2ring_analyzer.cleaning import clean
    from o2ring_analyzer.metrics import compute_metrics

    out = []
    for a, b in zip(np.asarray(at.t), np.asarray(at.end)):
        t, x = spo2(view, a, b)
        hours = len(t) * (float(np.median(np.diff(t))) if len(t) > 1 else 1.0) / 3600
        if hours < MIN_HOURS:
            out.append(float("nan"))
            continue
        frame = pd.DataFrame({"time": pd.to_datetime(np.round(t * 1e6).astype(np.int64), unit="us"), "spo2": x,
                              "pulse": np.full(len(x), np.nan)})
        got = compute_metrics(clean(frame), "view", odi_drops=(drop,))
        out.append(float(got.odi[f"odi{int(drop)}"]))
    return out


def o2ring_at(drop: float):
    def index(view, at) -> list[float]:
        return o2ring_odi(view, at, drop)
    index.__name__ = f"o2ring_odi_{drop:g}"
    return index


O2RING = {"3": o2ring_at(3.0), "4": o2ring_at(4.0)}
