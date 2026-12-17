"""A few whole recordings per task for the site's recording pages: what the trace draws, the true answers and each
algorithm's answers. Nothing is run or rewritten: the signal is the view the runs read, checked against the pinned raw
files, the true answers must equal the labels scoring reads, and the answers come from existing runs."""

from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from .files import Place, Refused, held, load_task, read_member, time_key, verify_held
from .datasets.dalia import DALIA_ACC, DALIA_PPG, DALIA_STEP, DALIA_WIDTH, dalia_inner, dalia_labels, dalia_member
from .datasets.walch import EPOCH, walch_labels, walch_person
from .runner import run_path
from .score import amount, binary, predictions, read_values

RATE = 100
SLEEP_BIN = 1  # seconds of movement under one lowest-and-highest pair on a night
MOTION_BIN = 0.5  # the same beside heart rate, where zooming goes down to single beats
PEOPLE = {
    # P28: the counters' widest spread for its true count; P30: the most steps; P34: the fewest.
    "steps-walk": ["P28", "P30", "P34"],
    # 2638030: the best average kappa, the methods mostly agreeing; 8530312: of the full nights, they disagree most;
    # 1066528: of the full nights, the most time awake in the lab.
    "sleep-wake-night": ["2638030", "8530312", "1066528"],
    # S7: the methods agree most and sit closest to the ECG; S9: they disagree most; S5: a calm recording both NeuroKit2 settings read worst.
    "heart-rate-activity": ["S7", "S9", "S5"],
}


def even(t: np.ndarray, xyz: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """The grid adapters/steps.py puts a recording on: from its first sample, every 1/rate seconds, by straight lines."""
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * rate)) + 1) / rate
    return grid, np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)])


def extremes(t: np.ndarray, values: np.ndarray, width: float, bins: int) -> np.ndarray:
    """The lowest and highest value in each bin [k * width, (k + 1) * width) for k below `bins`, as float32 pairs; NaN in
    a bin no value falls in. Values outside the bins are left out."""
    k = np.floor(t / width).astype(np.int64)
    inside = (k >= 0) & (k < bins)
    lo, hi = np.full(bins, np.nan), np.full(bins, np.nan)
    np.fmin.at(lo, k[inside], values[inside])
    np.fmax.at(hi, k[inside], values[inside])
    return np.column_stack([lo, hi]).astype("<f4")


def samples_dir(root: Path, task: str) -> Path:
    """Where the site serves a task's sample recordings from, inside the repository."""
    return root / "web" / "public" / "bench" / "samples" / task


def compact(xs) -> str:
    return json.dumps(xs, separators=(",", ":"))


def scored_methods(place: Place, task: str, dataset: str) -> list[str]:
    """Every algorithm or closed device whose committed result for the task is ok on this dataset."""
    out = []
    for f in sorted((place.bench / "results" / task).glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == "ok" and any(d.get("id") == dataset for d in r.get("datasets", [])):
            out.append(f.stem)
    return out


def ok_run(place: Place, task: str, algorithm: str, dataset: dict, device: str | None = None) -> Path:
    """The folder of an algorithm's ok run on exactly these files (on this device, where the entry lists several)."""
    rd = run_path(place, algorithm, dataset, task, device)
    if not (rd / "run.json").is_file():
        raise Refused(f"{algorithm} has not been run on {dataset['id']}")
    run = json.loads((rd / "run.json").read_text())
    if run.get("status") != "ok" or run.get("digest") != dataset["digest"]:
        raise Refused(f"{algorithm}: its run on {dataset['id']} is not an ok run on {dataset['digest']}")
    return rd


def answers(place: Place, task: str, algorithm: str, dataset: dict, pid: str, value, label: dict, device: str | None = None) -> dict:
    """One algorithm's answers for one person, read as scoring reads them, refused if a scored unit has none."""
    got = read_values(predictions(ok_run(place, task, algorithm, dataset, device) / "out", pid), value)
    missing = [t for t in label if t not in got]
    if missing:
        raise Refused(f"{algorithm} {pid}: {len(missing)} of {len(label)} scored units have no answer, first at t={missing[0]}")
    return got


def prepared(place: Place, task: str, dataset: dict) -> None:
    """The labels must come from the files the task pins now."""
    about = place.labels(task, dataset["id"]) / "about.json"
    if not about.is_file() or json.loads(about.read_text()).get("digest") != dataset["digest"]:
        raise Refused(f"{dataset['id']}: labels were not prepared from {dataset['digest']}; prepare again")


def views_of(place: Place, task: str, dataset: dict, people: list[str]) -> dict:
    """Each person's view of the task's measure, exactly as the runs read it."""
    from bodydata.measures import View

    from .runner import views_for

    built = views_for(place, load_task(place, task), dataset, say=lambda line: None)
    if built is None or any(not (built[0] / pid).is_dir() for pid in people):
        raise Refused(f"{task}: no view for every sample person in {dataset['id']}; convert its recordings first")
    return {pid: View.load(built[0] / pid) for pid in people}


def same_times(a: np.ndarray, b: np.ndarray) -> bool:
    """Times equal to the microsecond a recording stamps them to."""
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= 1e-6))


def oxwalk_marks(raw: Path, dataset: dict, pid: str) -> tuple[np.ndarray, np.ndarray]:
    """Every row's time in seconds since the first, as prepare computes it, and the times of the rows marked as a step."""
    pins = {m["path"]: m for m in dataset.get("members", [])}
    name = f"OxWalk_Dec2022/Wrist_100Hz/{pid}_wrist100.csv"
    with zipfile.ZipFile(raw / "OxWalk_Dec2022.zip") as z:
        if name not in z.namelist():
            raise Refused(f"oxwalk-2022: no wrist recording for {pid}")
        lines = read_member(z, name, pins.get(name)).decode().splitlines()
    if lines[0].strip() != "timestamp,x,y,z,annotation":
        raise Refused(f"oxwalk-2022 {name}: the columns are {lines[0]!r}")
    rows = [ln.split(",") for ln in lines[1:] if ln.strip()]
    t = np.array([r[0] for r in rows], dtype="datetime64[ns]")
    marked = np.array([r[4] for r in rows], dtype=float)
    if not np.all(np.isin(marked, (0.0, 1.0))):
        raise Refused(f"oxwalk-2022 {name}: an annotation that is not 0 or 1")
    seconds = (t - t[0]) / np.timedelta64(1, "s")
    return seconds, seconds[marked == 1.0]


def steps_files(place: Place, task: str, ds: dict, people: list[str], say) -> tuple[dict, dict[str, bytes]]:
    """The signal on an even grid, the steps marked from video and each counter's total."""
    raw = verify_held(place, ds)
    methods = scored_methods(place, task, ds["id"])
    views = views_of(place, task, ds, people)
    files, index = {}, []
    for pid in people:
        t, cols = views[pid].stamped("accel")
        xyz = np.column_stack([cols[c].astype(float) for c in "xyz"])
        seconds, marks = oxwalk_marks(raw, ds, pid)
        if not same_times(seconds, t):
            raise Refused(f"{pid}: the archive's times are not the recording's; convert again")
        label = read_values(place.labels(task, ds["id"]) / f"{pid}.csv", amount)
        if label != {time_key(0): float(len(marks))}:
            raise Refused(f"{pid}: {len(marks)} steps marked in the archive, the label scored against says {label}")
        _, grid = even(t, xyz, RATE)
        runs = {}
        for method in methods:
            got = answers(place, task, method, ds, pid, amount, label)
            if list(got) != ["0"]:
                raise Refused(f"{method} {pid}: expected one answer at t 0, found {len(got)}")
            runs[method] = {"steps": int(got["0"]), "times": None}
        files[f"{pid}.f32"] = grid.astype("<f4").tobytes()
        files[f"{pid}.steps.json"] = (compact([round(float(s), 3) for s in marks]) + "\n").encode()
        files[f"{pid}.runs.json"] = (json.dumps(runs, indent=2) + "\n").encode()
        index.append({"id": pid, "samples": len(grid), "seconds": len(grid) / RATE, "steps": len(marks)})
        say(f"  {pid}: {len(grid)} samples, {len(marks)} steps marked, {len(runs)} counters")
    return {"rate": RATE, "people": index}, files


def sleep_files(place: Place, task: str, ds: dict, people: list[str], say) -> tuple[dict, dict[str, bytes]]:
    """Per second of the lab night, the lowest and highest size of the wrist's acceleration; per 30-second stretch, the
    sleep lab's call and each method's, 1 asleep and 0 awake, null where there is none."""
    raw = verify_held(place, ds)
    prepared(place, task, ds)
    methods = scored_methods(place, task, ds["id"])
    views = views_of(place, task, ds, people)
    files, index = {}, []
    for pid in people:
        t, cols = views[pid].stamped("accel")
        xyz = np.column_stack([cols[c] for c in "xyz"]).astype(np.float32)
        acc, _, stages, _ = walch_person(raw, pid)
        if not (same_times(t, acc[:, 0]) and np.array_equal(xyz, acc[:, 1:4].astype(np.float32))):
            raise Refused(f"{pid}: the archive's acceleration is not the recording's; convert again")
        with open(place.views(task, ds["id"]) / "in" / pid / "at.csv", newline="") as f:
            epochs = [r["t"] for r in csv.DictReader(f)]
        if epochs != [time_key(t) for t in stages[:, 0]] or np.any(stages[:, 0] % EPOCH) or stages[0, 0] < 0:
            raise Refused(f"{pid}: the stretches to call are not the archive's; prepare again")
        label = read_values(place.labels(task, ds["id"]) / f"{pid}.csv", binary)
        if label != walch_labels(stages):
            raise Refused(f"{pid}: the labels scored against are not the sleep lab's scoring in the archive")
        stretches = int(stages[-1, 0] // EPOCH) + 1
        keys = [time_key(k * EPOCH) for k in range(stretches)]
        called = set(epochs)
        runs = {}
        for method in methods:
            got = answers(place, task, method, ds, pid, binary, label)
            runs[method] = [got.get(k) if k in called else None for k in keys]
        bins = int(stretches * EPOCH / SLEEP_BIN)
        mag = np.sqrt((xyz.astype(float) ** 2).sum(axis=1))
        files[f"{pid}.bins.f32"] = extremes(t, mag, SLEEP_BIN, bins).tobytes()
        files[f"{pid}.labels.json"] = (compact({"truth": [label.get(k) for k in keys], "runs": runs}) + "\n").encode()
        index.append({"id": pid, "seconds": int(stretches * EPOCH), "bins": bins, "stretches": stretches, "scored": len(label)})
        say(f"  {pid}: {stretches} stretches, {len(label)} scored, {len(runs)} methods")
    return {"bin": SLEEP_BIN, "step": int(EPOCH), "people": index}, files


def filled_windows(log: Path, pid: str) -> int | None:
    """How many of a person's windows the adapter gave no answer of its own for, as its run's log counts them."""
    text = log.read_text(errors="replace") if log.is_file() else ""
    m = re.search(rf"^{re.escape(pid)}: \d+ windows, (\d+) without an answer of their own", text, re.M)
    return int(m.group(1)) if m else None


def same_signals(view, ppg: np.ndarray, acc: np.ndarray) -> bool:
    """The view's PPG and acceleration are the archive's, the acceleration back in the archive's 1/64 g."""
    _, p, _ = view.even("ppg")
    _, a, _ = view.even("accel")
    scale = 64 if view.signals["accel"].get("from_unit") == "g/64" else 1
    xyz = np.column_stack([a[c] for c in "xyz"]).astype(np.float64) * scale
    return np.array_equal(next(iter(p.values())), ppg.astype(np.float32).ravel()) and np.array_equal(xyz, acc)


def heart_files(place: Place, task: str, ds: dict, people: list[str], say) -> tuple[dict, dict[str, bytes]]:
    """The wrist PPG as recorded, the size of the wrist's acceleration as lowest and highest per half second, and per
    window the chest ECG's heart rate and each method's."""
    raw = verify_held(place, ds)
    prepared(place, task, ds)
    methods = scored_methods(place, task, ds["id"])
    pins = {m["path"]: m for m in ds.get("members", [])}
    inner = dalia_inner(raw)
    views = views_of(place, task, ds, people)
    files, index = {}, []
    for pid in people:
        name = f"PPG_FieldStudy/{pid}/{pid}.pkl"
        if name not in inner.namelist():
            raise Refused(f"ppg-dalia-2019: no recording for {pid}")
        _, ppg, acc, hr = dalia_member(inner, name, pins)
        if not same_signals(views[pid], ppg, acc):
            raise Refused(f"{pid}: the archive's wrist signals are not the recording's; convert again")
        label = read_values(place.labels(task, ds["id"]) / f"{pid}.csv", amount)
        if label != dalia_labels(hr):
            raise Refused(f"{pid}: the labels scored against are not the chest ECG's heart rate in the archive")
        got = {method: answers(place, task, method, ds, pid, amount, label) for method in methods}
        runs = {method: [got[method][k] for k in label] for method in methods}
        filled = {method: filled_windows(run_path(place, method, ds, task) / "log.txt", pid) for method in methods}
        seconds = len(ppg) / DALIA_PPG
        mag = np.sqrt((acc.astype(float) ** 2).sum(axis=1))
        bins = int(np.ceil(seconds / MOTION_BIN))
        files[f"{pid}.ppg.f32"] = ppg.astype("<f4").tobytes()
        files[f"{pid}.motion.f32"] = extremes(np.arange(len(acc)) / DALIA_ACC, mag, MOTION_BIN, bins).tobytes()
        files[f"{pid}.hr.json"] = (compact({"truth": list(label.values()), "runs": runs, "filled": filled}) + "\n").encode()
        index.append({"id": pid, "samples": len(ppg), "seconds": seconds, "bins": bins, "windows": len(label)})
        say(f"  {pid}: {seconds / 60:.0f} minutes, {len(label)} windows, {len(runs)} methods")
    return {"rate": DALIA_PPG, "bin": MOTION_BIN, "step": DALIA_STEP, "width": DALIA_WIDTH, "people": index}, files


EXPORTS = {"oxwalk-2022": ("steps", steps_files), "walch-2019": ("sleep-wake", sleep_files), "ppg-dalia-2019": ("heart-rate", heart_files)}


def sample(place: Place, task: str, out: Path | None = None, people: list[str] | None = None, say=print) -> Path:
    spec = load_task(place, task)
    people = people if people is not None else PEOPLE.get(task)
    if not people:
        raise Refused(f"no sample people are chosen for {task}")
    exported = [ds for ds in held(spec) if ds["id"] in EXPORTS]
    if len(exported) != 1:
        raise Refused(f"{task}: samples are written for one held dataset with an export for it, and {len(exported)} have one")
    ds = exported[0]
    gives, export = EXPORTS[ds["id"]]
    shape, files = export(place, task, ds, people, say)
    # Every person is read and checked above, so a refusal leaves the folder as it was.
    out = out or samples_dir(place.root, task)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    for f in out.iterdir():
        if f.is_file() and f.name not in files and f.name != "index.json" and (f.suffix == ".f32" or f.name.endswith(".json")):
            f.unlink()
    index = {"task": task, "gives": gives, "dataset": ds["id"], **shape}
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    say(f"{task}: {len(people)} recordings written to {out}")
    return out


# ---- the playground: a few people's inputs as an image gets them, run in the browser by measures.py itself ----

TRY = {
    # The shortest recordings every committed method answered, so a page downloads megabytes, not hundreds.
    "heart-rate-activity": ("ppg-dalia-2019", ["S6", "S12", "S15"]),
    "heart-rate-night": ("aauwss-2025", ["S12"]),
    "hrv-night": ("aauwss-2025", ["S02", "S12", "S13"]),
    "sleep-wake-night": ("walch-2019", ["5383425", "8258170"]),
    "sleep-totals-night": ("walch-2019", ["5383425", "8258170"]),
    "sleep-stages-night": ("hmc-2021", ["SN033", "SN062", "SN130"]),
    "steps-walk": ("oxwalk-2022", ["P37", "P13", "P12"]),
    # A view-form measure gets its view whole, so these are picked for size and spread: P13 walks the most minutes of
    # the smallest views, P35 slowest; AF in a few, a third and most of a record; nights either side of 15 an hour.
    "cadence-walk": ("oxwalk-2022", ["P13", "P35"]),
    "active-minutes": ("habitslab-2025", ["P1009", "P1005", "P1018"]),
    "af-rr": ("mitbih-af-1983", ["04015", "08378", "08215"]),
    "apnea-screen": ("ucddb-2007", ["008", "022", "020", "002", "028"]),
}
SHARED = {"sleep-totals-night": "sleep-wake-night"}  # scores the same answers another way, so it reads that task's inputs
INPUTS = ("view.npz", "view.json", "at.csv")


def try_dir(root: Path, task: str | None = None) -> Path:
    top = root / "web" / "public" / "bench" / "try"
    return top / task if task else top


class _Seen(dict):
    """A view's arrays, noting each key the simple form looks up."""

    def __init__(self, arrays: dict):
        super().__init__(arrays)
        self.seen: set[str] = set()

    def __getitem__(self, k):
        self.seen.add(k)
        return super().__getitem__(k)

    def __contains__(self, k):
        self.seen.add(k)
        return super().__contains__(k)


def handed(measure: str, view, grid) -> tuple[list, dict]:
    """Every call the measure's simple form makes, as (args, kwargs), and the view's arrays it read to make them: all of
    them when the algorithm is handed the view itself, as a measure with no simple form always is."""
    from bodydata.measures import MEASURES, SIMPLE, View

    calls, seen = [], _Seen(view.arrays)

    def algorithm(*args, **kwargs):
        calls.append((args, kwargs))
        return 0 if MEASURES[measure].answer == "count" else None

    if measure not in SIMPLE:
        algorithm(View(view.about, seen), grid.t, grid.end)
    else:
        SIMPLE[measure](algorithm, View(view.about, seen), grid)
    whole = any(isinstance(a, View) for args, _ in calls for a in args)
    return calls, view.arrays if whole else {k: view.arrays[k] for k in sorted(seen.seen) if k in view.arrays}


def same(a, b) -> bool:
    """Equal to the byte and the type, arrays by dtype, shape and bytes, a view by every array."""
    from bodydata.measures import View

    if isinstance(a, View):
        return isinstance(b, View) and a.arrays.keys() == b.arrays.keys() and all(same(a.arrays[k], b.arrays[k]) for k in a.arrays)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def trimmed_inputs(folder: Path, measure: str) -> tuple[dict[str, bytes], int]:
    """One person's input folder with view.npz cut to the arrays the simple form reads, each array's bytes unchanged,
    refused unless the cut folder hands the algorithm exactly what the whole one does. Also the number of grid entries."""
    import tempfile

    from bodydata.measures import MEASURES, View, read_grid

    grid = read_grid(folder / "at.csv", MEASURES[measure].grid)
    if np.any(np.diff(grid.t) <= 0):
        raise Refused(f"{folder.name}: the grid is not in time order")
    calls, arrays = handed(measure, View.load(folder), grid)
    with tempfile.TemporaryDirectory() as tmp:
        cut = Path(tmp)
        np.savez_compressed(cut / "view.npz", **arrays)
        for name in INPUTS[1:]:
            (cut / name).write_bytes((folder / name).read_bytes())
        again, _ = handed(measure, View.load(cut), read_grid(cut / "at.csv", MEASURES[measure].grid))
        if not same(calls, again):
            raise Refused(f"{folder.name}: the cut view hands the algorithm something other than the whole view does")
        return {name: (cut / name).read_bytes() for name in INPUTS}, len(grid)


def rule_kind(task: dict) -> dict:
    """What the page's TypeScript twin of the task's score rule needs to know."""
    from bodydata.measures import MEASURES

    from .score import TOLERANCES, suffix

    from .score import SCREENS

    m = MEASURES[task["measure"]]
    epoch_min = float((task.get("at") or {}).get("width_s", 30) if isinstance(task.get("at"), dict) else 30) / 60
    if task.get("score") == "sleep-totals":
        return {"kind": "totals", "staged": m.answer == "label", "epoch_min": epoch_min}
    if m.id == "sleep-stages":
        return {"kind": "stages"}
    if m.id == "af":
        return {"kind": "af"}
    if m.answer == "number" and m.id in SCREENS:
        return {"kind": "screen", "suffix": suffix(m.unit), "tolerances": [list(t) for t in TOLERANCES.get(m.id, ())], "cuts": list(SCREENS[m.id])}
    if m.answer in ("binary", "count"):
        return {"kind": m.answer}
    if m.answer == "number":
        return {"kind": "number", "suffix": suffix(m.unit), "tolerances": [list(t) for t in TOLERANCES.get(m.id, ())]}
    raise Refused(f"{task['id']}: the playground has no score for {m.answer} answers yet")


def _plain(v, labels: tuple[str, ...] | None):
    """A label or answer as the page reads it: a stage as its word, NaN as null."""
    if labels is not None:
        return labels[v]
    return None if isinstance(v, float) and np.isnan(v) else v


def playground(place: Place, task: str, people: list[str] | None = None, say=print) -> Path:
    """Each sample person's input folder, cut to what the simple form reads (whole, for a measure called as fn(view, at));
    per grid entry the true answer and each committed method's; and each method's figures on these people alone, by the
    scorer's own rule. A dataset entry listing several devices is sampled on its ranked one."""
    from bodydata.measures import MEASURES

    from .score import SLEEP_STAGES, task_rule

    spec = load_task(place, task)
    measure = MEASURES[spec["measure"]]
    ds_id, chosen = TRY.get(task, (None, None))
    people = people or chosen
    ds = next((d for d in held(spec) if d["id"] == ds_id), None)
    if ds is None or not people:
        raise Refused(f"{task}: no playground dataset or people are chosen")
    prepared(place, task, ds)
    device = (ds.get("devices") or [None])[0]
    views = place.views(task, ds["id"]) / device if device else place.views(task, ds["id"])
    about = json.loads((views / "about.json").read_text()) if (views / "about.json").is_file() else {}
    shared = SHARED.get(task)
    if not shared and about.get("stamp", {}).get("digest") != ds["digest"]:
        raise Refused(f"{task}: the views were not built from {ds['digest']}; run or prepare again")
    rule, named = task_rule(spec)
    kind = rule_kind(spec)
    words = SLEEP_STAGES if measure.answer == "label" else None
    methods = scored_methods(place, task, ds["id"])
    files: dict[str, bytes] = {}
    index, rows = [], {m: [] for m in methods}
    for pid in people:
        if shared:
            inputs = {name: (try_dir(place.root, shared) / pid / name).read_bytes() for name in INPUTS if (try_dir(place.root, shared) / pid / name).is_file()}
            if len(inputs) != len(INPUTS):
                raise Refused(f"{task} reads {shared}'s inputs; write {shared}'s playground for {pid} first")
            entries = len((inputs["at.csv"].decode().splitlines())) - 1
        else:
            inputs, entries = trimmed_inputs(views / "in" / pid, measure.id)
            files.update({f"{pid}/{name}": data for name, data in inputs.items()})
        keys = [r.split(",")[0] for r in inputs["at.csv"].decode().splitlines()[1:]]
        label = read_values(place.labels(task, ds["id"]) / f"{pid}.csv", rule.read)
        if strays := [t for t in label if t not in set(keys)]:
            raise Refused(f"{pid}: a label at t={strays[0]} has no grid entry")
        ts = sorted(label, key=float)
        runs = {}
        for method in methods:
            got = answers(place, task, method, ds, pid, rule.read, label, device)
            runs[method] = [_plain(got[k], words) if k in got else None for k in keys]
            rows[method].append(rule.per(np.array([label[t] for t in ts]), np.array([got[t] for t in ts])))
        files[f"{pid}/labels.json"] = (compact({"truth": [_plain(label[k], words) if k in label else None for k in keys], "runs": runs}) + "\n").encode()
        size = sum(len(d) for d in inputs.values())
        view = json.loads(inputs["view.json"])
        index.append({"id": pid, "seconds": view["duration_s"], "entries": entries, "scored": len(label), "bytes": size})
        say(f"  {pid}: {entries} entries, {len(label)} scored, inputs {size / 1e6:.2f} MB, {len(runs)} methods")
    figures = {}
    for method in methods:
        with np.errstate(all="ignore"):
            got = rule.of(np.sum(rows[method], axis=0))
        figures[method] = {k: None if not np.isfinite(got[k]) else float(got[k]) for k in named if k in got}
    call = measure.simple or f"{measure.id.replace('-', '_')}(view, at)"
    head = {"task": task, "measure": measure.id, "dataset": ds["id"], "call": call, "grid": measure.grid,
            "answer": measure.answer, "unit": measure.unit, "labels": list(measure.labels) or None, "inputs": shared or task,
            "rule": kind, "metrics": named, "people": index, "methods": figures}
    out = try_dir(place.root, task)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).parent.mkdir(exist_ok=True)
        (out / name).write_bytes(data)
    for folder in out.iterdir():
        if folder.is_dir() and folder.name not in people and {f.name for f in folder.iterdir()} <= {*INPUTS, "labels.json"}:
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
    (out / "index.json").write_text(json.dumps(head, indent=1) + "\n")
    from bodydata import measures

    (try_dir(place.root) / "measures.py").write_bytes(Path(measures.__file__).read_bytes())
    total = sum(p["bytes"] for p in index)
    say(f"{task}: {len(people)} people, {total / 1e6:.2f} MB of inputs{f' (read from {shared})' if shared else ''}, written to {out}")
    return out
