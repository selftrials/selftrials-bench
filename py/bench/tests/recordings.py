"""Small recordings for the bench's tests, written as a converter writes them under data/recordings/<dataset>/<person>/:
a chest strap as the reference, and one worn device with PPG, motion in g and, when asked, its own as-sold answers.
The reference and as-sold values are sentinels, so a test can look for them anywhere an algorithm could reach."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
from bodydata import recording

REF_SENTINEL, ANSWER_SENTINEL = 4321.5, 987.25
T0_MS = 1_765_752_000_000  # 2025-12-14T22:40:00Z
START = "2025-12-14T22:40:00Z"


def _iso(ms: int) -> str:
    return np.datetime_as_string(np.datetime64(ms, "ms"), unit="s") + "Z"


def _stream(sid: str, kind: str, made: str = "as-sold", **kw) -> dict:
    return {"id": sid, "device": sid.split(".")[0], "kind": kind, "made_by": {"kind": made}, "clock": sid.split(".")[0], **kw}


def write_person(folder: Path, dataset: dict, pid: str, *, seconds: int = 120, device: str = "watch", site: str = "wrist",
                 ppg_hz: int = 25, accel_hz: int = 25, motion: np.ndarray | None = None, hr: list | None = None,
                 steps: list | None = None, stages: list | None = None, kind: str = "session", side: str | None = "left",
                 dominant: bool | None = False, also: tuple = ()) -> Path:
    """One person's recording, its source pinned to the dataset's first file. `motion` is (n, 3) in g at accel_hz
    (a gentle swing when not given); `hr` is (t_s, bpm) pairs, `steps` (start_s, grain_s, count) and `stages`
    (start_s, end_s, stage), each the device's as-sold stream when given. `also` adds more worn devices, each
    (id, site, side, dominant, gain) with the same PPG and its motion scaled by gain."""
    end = T0_MS + seconds * 1000
    n_ppg, n_acc = seconds * ppg_hz, seconds * accel_hz
    t_ppg = T0_MS + (np.arange(n_ppg) * 1000) // ppg_hz
    t_acc = T0_MS + (np.arange(n_acc) * 1000) // accel_hz
    if motion is None:
        swing = np.sin(2 * np.pi * 1.8 * np.arange(n_acc) / accel_hz)
        motion = np.column_stack([0.1 * swing, 0.05 * swing, np.full(n_acc, -1.0)])
    pulse = np.sin(2 * np.pi * 1.2 * np.arange(n_ppg) / ppg_hz)
    streams = [_stream(f"{device}.ppg", "ppg", unit="channels", rate_hz=ppg_hz, channels=[{"name": "green", "unit": "adc", "light": "green"}]),
               _stream(f"{device}.motion", "motion", unit="g", rate_hz=accel_hz),
               _stream("strap.ecg", "ecg", "reference", unit="uV", rate_hz=130, channels=[{"name": "ecg", "unit": "uV"}]),
               _stream("strap.hr", "heart-rate", "reference", unit="bpm", grain_s=1, stamp="end")]
    tables = {f"{device}.ppg": pa.table({"t": recording.stamps(t_ppg), "green": pulse}),
              f"{device}.motion": pa.table({"t": recording.stamps(t_acc), **{k: motion[:, i] for i, k in enumerate("xyz")}}),
              "strap.ecg": pa.table({"t": recording.stamps(T0_MS + (np.arange(130 * seconds) * 1000) // 130),
                                     "ecg": np.full(130 * seconds, REF_SENTINEL)}),
              "strap.hr": pa.table({"t": recording.stamps(T0_MS + 1000 * np.arange(1, seconds + 1)), "value": np.full(seconds, REF_SENTINEL)})}
    if hr is not None:
        streams.append(_stream(f"{device}.hr", "heart-rate", unit="bpm", grain_s=1, stamp="end"))
        tables[f"{device}.hr"] = pa.table({"t": recording.stamps([T0_MS + round(t * 1000) for t, _ in hr]),
                                           "value": np.array([v for _, v in hr], float)})
    if steps is not None:
        streams.append(_stream(f"{device}.steps", "steps", unit="count", grain_s=steps[0][1], stamp="start"))
        tables[f"{device}.steps"] = pa.table({"t": recording.stamps([T0_MS + round(a * 1000) for a, _, _ in steps]),
                                              "value": np.array([c for _, _, c in steps], float)})
    if stages is not None:
        streams.append(_stream(f"{device}.stages", "sleep-stage", unit="stage"))
        tables[f"{device}.stages"] = pa.table({"t": recording.stamps([T0_MS + round(a * 1000) for a, _, _ in stages]),
                                               "end": recording.stamps([T0_MS + round(b * 1000) for _, b, _ in stages]),
                                               "stage": [s for _, _, s in stages]})
    worn = [(device, site, side, dominant)]
    for other, o_site, o_side, o_dom, gain in also:
        streams += [_stream(f"{other}.ppg", "ppg", unit="channels", rate_hz=ppg_hz, channels=[{"name": "green", "unit": "adc", "light": "green"}]),
                    _stream(f"{other}.motion", "motion", unit="g", rate_hz=accel_hz)]
        tables[f"{other}.ppg"] = tables[f"{device}.ppg"]
        tables[f"{other}.motion"] = pa.table({"t": recording.stamps(t_acc), **{k: motion[:, i] * gain for i, k in enumerate("xyz")}})
        worn.append((other, o_site, o_side, o_dom))
    first = dataset["files"][0]
    description = {
        "format_version": "0.2.0", "id": f"{dataset['id']}-{pid}".lower(),
        "person": {"pseudonym": pid, "sex": None, "age_band": None},
        "session": {"kind": kind, "start": START, "end": _iso(end), "tz_offset_min": 0},
        "devices": [{"id": "strap", "model": "A chest strap", "firmware": None, "worn": "chest", "role": "reference",
                     "route": {"name": "Bluetooth", "tool": "a logger", "tool_version": None}},
                    *[{"id": d, "model": "A test device", "firmware": None, "worn": at, "role": "device",
                       "placement": {"site": at, "side": sd, "dominant": dom}, "form_factor": "watch" if at == "wrist" else "band",
                       "route": {"name": "the dataset's files", "tool": "a converter", "tool_version": None}} for d, at, sd, dom in worn]],
        "reference": "strap",
        "clocks": [{"id": "strap", "kind": "logger", "to_utc_ms": 0}, *[{"id": d, "kind": "device", "to_utc_ms": 0} for d, *_ in worn]],
        "consent": {"public": True, "basis": "dataset-licence"},
        "source": {"dataset": dataset["id"], "originals": [{k: first[k] for k in ("path", "sha256", "bytes")}]},
        "streams": streams,
    }
    return recording.write(folder / dataset["id"] / pid, description, tables, writer={"name": "bench-tests", "version": "0"})
