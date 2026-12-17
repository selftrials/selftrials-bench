"""Read a closed device's own answers out of a held dataset's recordings, into the layout a run leaves for scoring.

Nothing of the device is run: its answers are the as-sold streams the dataset's converter wrote. They are put on the
task's grid by the measure's rule, fixed before any score was seen: for heart rate the latest value stamped at or before
each window's end, for steps the sum of the counts that fall inside the span, for sleep the stage at the epoch's middle.
A person whose device gives no answer for some unit is left out, never filled in.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np

from .files import Place, Refused, load_device, load_task, time_key
from .runner import RUNNER_VERSION, _source_pinned, grid_of, people_of
from .training_load import device as trimp_of_minutes

ASLEEP = {"light", "deep", "rem", "asleep"}  # after bodydata.recording.collapse: n1 and n2 are light, n3 deep


def _us(rec) -> int:
    from bodydata.measures import _us as us

    return us(rec.description["session"]["start"])


def _rows(rec, entry: dict) -> tuple[np.ndarray, dict]:
    """A stream's stamps in microseconds from the session's start and its columns, rows a bad status marks left out."""
    import pyarrow as pa

    table, origin = rec.table(entry["id"]), _us(rec)
    cols = {c: table[c].cast("int64").to_numpy() - origin if pa.types.is_timestamp(table[c].type) else table[c].to_numpy(zero_copy_only=False)
            for c in table.column_names}
    keep = np.isin(cols["status"], entry["status_ok"]) if "status_ok" in entry and "status" in cols else np.ones(table.num_rows, bool)
    return cols["t"][keep], {c: v[keep] for c, v in cols.items() if c != "t"}


def latest(t: np.ndarray, cols: dict, grid, entry: dict) -> list:
    """Per window, the latest value stamped at or before its end (ties: the last written); None before the first."""
    order = np.argsort(t, kind="stable")
    ends = np.round(np.asarray(grid.end) * 1e6).astype(np.int64)
    k = np.searchsorted(t[order], ends, "right") - 1
    values = cols["value"].astype(float)
    return [None if i < 0 else float(values[order[i]]) for i in k]


def _grains(t: np.ndarray, entry: dict) -> np.ndarray:
    grain = round(float(entry.get("grain_s") or 0) * 1e6)
    start = t - grain if entry.get("stamp", "end") == "end" else t
    return np.column_stack([start, start + grain])


def summed(t: np.ndarray, cols: dict, grid, entry: dict) -> list:
    """Per span, the counts whose grain lies wholly inside it; None where none does."""
    start, end = _grains(t, entry).T
    out = []
    for a, b in zip(np.round(np.asarray(grid.t) * 1e6), np.round(np.asarray(grid.end) * 1e6)):
        inside = (start >= a) & (end <= b)
        out.append(float(cols["value"][inside].sum()) if inside.any() else None)
    return out


def paired(pid: str, device: str, t: np.ndarray, cols: dict, grid, entry: dict, ref: tuple) -> list:
    """Per span, the device's counts over the stretches the reference counted, as the labels sum them. A stretch the
    reference counted and the device did not is refused, since its label would hold steps the answer cannot."""
    mine = {tuple(g): float(v) for g, v in zip(_grains(t, entry).tolist(), cols["value"])}
    theirs = _grains(ref[0], ref[2])
    out = []
    for a, b in zip(np.round(np.asarray(grid.t) * 1e6), np.round(np.asarray(grid.end) * 1e6)):
        inside = [tuple(g) for g in theirs.tolist() if g[0] >= a and g[1] <= b]
        if blank := [g for g in inside if g not in mine]:
            raise Refused(f"{pid}: the {device} gives no steps for {blank[0][0] / 1e6:g} to {blank[0][1] / 1e6:g} s, where the "
                          f"reference counted; nothing is filled in")
        out.append(sum(mine[g] for g in inside) if inside else None)
    return out


def _counted_reference(rec, kind: str) -> tuple | None:
    """The reference's own counts of `kind` over stretches of a set length, as (stamps, columns, entry); None without."""
    ref = (rec.description.get("references") or {}).get(kind)
    found = [s for s in rec.streams(device=ref, kind=kind) if (s.get("made_by") or {}).get("kind") == "reference"] if ref else []
    return (*_rows(rec, found[0]), found[0]) if len(found) == 1 and found[0].get("grain_s") else None


def staged(t: np.ndarray, cols: dict, grid, entry: dict) -> list:
    """Per epoch, the stage of the span holding its middle, collapsed to wake, light, deep or rem; None where none does."""
    from bodydata.recording import collapse

    end = cols["end"]
    mids = np.round((np.asarray(grid.t) + np.asarray(grid.end)) * 5e5).astype(np.int64)
    out = []
    for m in mids:
        hit = np.flatnonzero((t <= m) & (m < end))
        stage = collapse(str(cols["stage"][hit[-1]])) if len(hit) else None
        out.append(None if stage in (None, "unknown") else stage)
    return out


def carried(got: list) -> tuple[list, int]:
    """Each epoch a device left unscored given the stage it gave last (its first, before any), and how many there were."""
    seen = [v for v in got if v is not None]
    if not seen:
        return got, 0
    out, last = [], seen[0]
    for v in got:
        last = last if v is None else v
        out.append(last)
    return out, got.count(None)


def rmssd_windows(t: np.ndarray, cols: dict, grid, entry: dict) -> list:
    """Per window, RMSSD of the device's own intervals closing inside it by the reference's rule (datasets.aauwss),
    counting only neighbours that share a beat; NaN where too few do. Never None: a band that finds no beats for five
    minutes still answers the rest of the night."""
    from .datasets.aauwss import rmssd_of_intervals

    a, b = np.round(np.asarray(grid.t) * 1e6).astype(np.int64), np.round(np.asarray(grid.end) * 1e6).astype(np.int64)
    got, _ = rmssd_of_intervals(t.astype(np.int64), cols["ms"].astype(float), a, b)
    return [float(v) for v in got]


def lowest_of_minutes(t: np.ndarray, cols: dict, grid, entry: dict) -> list:
    """Per night, the reference's lowest-sustained rule on the device's own heart rate: each minute the mean of the
    values stamped in it, the night the lowest mean of five minutes in a row that all have one; None where none do."""
    from .datasets.aauwss import MINUTE_S, lowest_sustained

    out = []
    for a, b in zip(np.round(np.asarray(grid.t) * 1e6), np.round(np.asarray(grid.end) * 1e6)):
        edges = a + np.arange(int((b - a) // (MINUTE_S * 1e6)) + 1) * MINUTE_S * 1e6
        idx = np.searchsorted(edges, t, "right") - 1
        keep = (idx >= 0) & (idx < len(edges) - 1)
        sums = np.bincount(idx[keep], cols["value"][keep].astype(float), len(edges) - 1)
        n = np.bincount(idx[keep], minlength=len(edges) - 1)
        low = lowest_sustained(np.where(n > 0, sums / np.maximum(n, 1), np.nan))
        out.append(float(low) if np.isfinite(low) else None)
    return out


def latest_record(t: np.ndarray, cols: dict, grid, entry: dict, record: str) -> list:
    """Per span, the value of the latest row of the record type stamped inside it, the estimate the device showed
    then; None where none is."""
    t, values = t[cols["type"] == record], cols["value"][cols["type"] == record].astype(float)
    out = []
    for a, b in zip(np.round(np.asarray(grid.t) * 1e6), np.round(np.asarray(grid.end) * 1e6)):
        inside = np.flatnonzero((t >= a) & (t < b))
        out.append(float(values[inside[np.argmax(t[inside])]]) if len(inside) else None)
    return out


def daily_record(t: np.ndarray, cols: dict, grid, entry: dict, record: str) -> list:
    """Per day, the one row of the record type stamped inside it; NaN, never None, where there is none, since a watch
    that gave no score one day still answers the others. Two in one day are refused."""
    t, values = t[cols["type"] == record], cols["value"][cols["type"] == record].astype(float)
    out = []
    for a, b in zip(np.round(np.asarray(grid.t) * 1e6), np.round(np.asarray(grid.end) * 1e6)):
        inside = np.flatnonzero((t >= a) & (t < b))
        if len(inside) > 1:
            raise Refused(f"two {record} rows in the day from {a / 1e6:g} s")
        out.append(float(values[inside[0]]) if len(inside) else float("nan"))
    return out


def prorated(t: np.ndarray, cols: dict, grid, entry: dict) -> list:
    """Per window, the share of the one reading whose grain holds it wholly: its value times the window's length over
    the grain's. NaN, never None, where none does: a device that skips one bout still answers the others."""
    start, end = _grains(t, entry).T
    out = []
    for a, b in zip(np.round(np.asarray(grid.t) * 1e6), np.round(np.asarray(grid.end) * 1e6)):
        hit = np.flatnonzero((start <= a) & (end >= b))
        out.append(float(cols["value"][hit[0]] * (b - a) / (end[hit[0]] - start[hit[0]])) if len(hit) == 1 else float("nan"))
    return out


# The measure's own answer kind in a recording, the rule that puts it on the grid, and how an answer is written.
RULES = {
    "heart-rate": ("heart-rate", latest, lambda v: v),
    "steps": ("steps", summed, lambda v: v),
    "sleep-wake": ("sleep-stage", staged, lambda v: int(v in ASLEEP)),
    "sleep-stages": ("sleep-stage", staged, lambda v: v),
    "hrv": ("beat-intervals", rmssd_windows, lambda v: round(v, 4)),
    "resting-hr": ("heart-rate", lowest_of_minutes, lambda v: round(v, 4)),
    "vo2max": ("record", partial(latest_record, record="vo2max"), lambda v: v),
    "energy": ("energy", prorated, lambda v: round(v, 4)),
    "training-load": ("heart-rate", trimp_of_minutes, lambda v: round(v, 4)),
    "stress": ("record", partial(daily_record, record="stress.fitbit"), lambda v: 100.0 - v),  # Fitbit's runs higher for calmer
}


def _label_rule(task: dict, ds: dict):
    from .datasets import MODULES, module

    return module(ds["id"]).LABELS.get(task["measure"]) if ds["id"] in MODULES else None


def _labelled(place: Place, task: dict, ds: dict, pid: str) -> bool:
    """Whether the reference scores anything of the person's: training load leaves out a session whose chest covers too
    few of its minutes, and a person with none left has no label file, so the device is not asked about them."""
    rule = _label_rule(task, ds)
    labels = place.labels(task["id"], ds["id"])
    return rule is None or bool(rule.answers) or not labels.is_dir() or (labels / f"{pid}.csv").is_file()


def _keyed(rec, rule):
    """How a grid time, in seconds from the session's start, is written as a key, matching the dataset's labels."""
    from .datasets import labels

    shift = _us(rec) - labels.key_origin(rec, rule)
    return (lambda a: time_key(a)) if not shift else (lambda a: time_key((round(a * 1e6) + shift) / 1e6))


def _plain(v) -> str:
    return repr(v) if isinstance(v, float) else str(v)


def read_person(place: Place, task: dict, ds: dict, device: str, pid: str, folder: Path) -> dict:
    """One person's answers from the device's as-sold stream, or why they are left out."""
    from bodydata import measures, recording

    kind, rule, as_answer = RULES[task["measure"]]
    rec = recording.open(folder)
    _source_pinned(rec, ds)
    if device not in {d["id"] for d in rec.description.get("devices") or []}:
        return {"log": f"left out, the recording holds nothing from the {device}"}
    streams = [s for s in rec.streams(device=device, kind=kind) if (s.get("made_by") or {}).get("kind") == "as-sold"]
    if len(streams) != 1:
        return {"log": f"left out, the recording holds {len(streams) or 'no'} {kind} streams of the {device}'s own"}
    grid = grid_of(place, task, ds, rec, pid, device)
    t, cols = _rows(rec, streams[0])
    if task["measure"] in ("heart-rate", "steps", "resting-hr", "vo2max", "energy", "training-load") and np.any(~np.isfinite(cols["value"]) | (cols["value"] < 0)):
        raise Refused(f"{pid}: the {device}'s {kind} holds a value that is not {kind} (below zero or not a number)")
    labelled = _label_rule(task, ds)
    ref = _counted_reference(rec, kind) if task["measure"] == "steps" else None
    if task["measure"] == "training-load":
        rule = partial(rule, person=rec.description.get("person"))
    got = paired(pid, device, t, cols, grid, streams[0], ref) if ref else rule(t, cols, grid, streams[0])
    key, times = _keyed(rec, labelled), list(grid.t)
    if labelled is not None and labelled.answers:
        # the grid is the device's own rows; one it marks bad carries no label either
        times, got = [a for a, v in zip(times, got) if v is not None], [v for v in got if v is not None]
        if not got:
            return {"log": f"left out, the {device} marks every one of its own {kind} rows bad"}
    got, filled = carried(got) if rule is staged else (got, 0)
    if None in got:
        first = key(times[got.index(None)])
        return {"log": f"left out, the {device} gives no {kind} for the unit at t={first}"}
    values = [as_answer(v) for v in got]
    worn = next(d for d in rec.description["devices"] if d["id"] == device).get("placement") or {}
    return {"answers": {key(a): v for a, v in zip(times, values)}, "placement": worn.get("site"),
            "log": f"{len(values)} {measures.MEASURES[task['measure']].grid}, {filled} without an answer of their own"}


def extract(place: Place, device: str, say=print) -> list[dict]:
    """Every output the device file names, each written as data/bench/runs/<device>/<task>/<dataset>/ with out/,
    log.txt and run.json. Everyone is read and checked first, so a refusal leaves an earlier extract as it was."""
    dev = load_device(place, device)
    if not dev["outputs"]:
        raise Refused(f"{device} has no output in any held dataset; its rows are figures others measured")
    read = []
    for o in dev["outputs"]:
        task = load_task(place, o["task"])
        ds = next((d for d in task["datasets"] if d["id"] == o["dataset"]), None)
        if not ds or not ds.get("download"):
            raise Refused(f"{o['dataset']} is not a held dataset of {task['id']}")
        if task.get("measure") not in RULES:
            raise Refused(f"{task['id']} scores {task.get('measure')}, which no rule reads off a device's own stream yet")
        ran_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        began = time.monotonic()
        say(f"{ds['id']}: reading {device}'s own {RULES[task['measure']][0]} from its recordings")
        people = {pid: read_person(place, task, ds, device, pid, folder) for pid, folder in people_of(place, ds)
                  if _labelled(place, task, ds, pid)}
        if len(people) > ds["people"]:
            raise Refused(f"{ds['id']}: found {len(people)} people, the task file says {ds['people']}")
        if not any("answers" in p for p in people.values()):
            raise Refused(f"{ds['id']}: {device} answers for no one")
        for pid, p in people.items():
            say(f"  {pid}: {p['log']}")
        read.append((task, ds, people, ran_at, round(time.monotonic() - began, 1)))
    recs = []
    for task, ds, people, ran_at, seconds in read:
        rd = place.run_dir(device, ds["id"], task["id"])
        if rd.exists():
            shutil.rmtree(rd)
        (rd / "out").mkdir(parents=True)
        answered = [pid for pid, p in people.items() if "answers" in p]
        for pid in answered:
            (rd / "out" / f"{pid}.csv").write_text("t,value\n" + "".join(f"{t},{_plain(v)}\n" for t, v in people[pid]["answers"].items()))
        (rd / "log.txt").write_text("".join(f"{pid}: {p['log']}\n" for pid, p in people.items()))
        rec = {"task": task["id"], "device": device, "dataset": ds["id"], "digest": ds["digest"], "ran_at": ran_at, "runner": RUNNER_VERSION,
               "status": "ok", "error": None, "seconds": seconds, "people": answered,
               "placements": {pid: people[pid]["placement"] for pid in answered}}
        (rd / "run.json").write_text(json.dumps(rec, indent=2))
        say(f"{device}: {len(answered)} of {len(people)} people's answers written to {rd}")
        recs.append(rec)
    return recs
