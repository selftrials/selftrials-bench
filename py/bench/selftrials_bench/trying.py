"""`selftrials-bench try`: your own algorithm on a task's fetched public data, scored exactly as a bench run is, and
written as a result file shaped like ours under your own folder, marked unverified.

A Python file is run on this machine, outside any container, by the same loader every image runs, so give it only
your own code. An algorithm file is built from its pinned commit and run in Docker behind the bench's walls. Either
way the result says `"verified": false` and `"by": "selftrials-bench try"`, which the checkers refuse in
bench/results: only a maintainer's run is shown or ranked.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .files import Place, Refused, held, load_task, tasks_of
from .runner import RUNNER_VERSION, devices_of, run_loaded, run_path, views_for
from .score import _scored, _write

BY = "selftrials-bench try"


@dataclass(frozen=True)
class TryPlace(Place):
    """The bench's place, with runs and results moved to the contributor's own folders; views and labels are shared."""

    runs: Path = Path()
    results: Path = Path()

    def run_dir(self, name: str, dataset: str, task: str | None = None) -> Path:
        return self.runs / name / (task or "") / dataset

    def result(self, task: str, algorithm: str) -> Path:
        return self.results / task / f"{algorithm}.json"


def _measures():
    from bodydata import measures

    return measures


def simple_name(measure: str) -> str | None:
    """The function a measure's simple form calls, such as heart_rate or count_steps."""
    m = _measures().MEASURES[measure]
    return m.simple.split("(")[0] if m.simple else None


def view_name(measure: str) -> str:
    """The function name the view form looks for when none is given: the measure's id, as heart_rate or resting_hr."""
    return measure.replace("-", "_")


def tasks_for(place: Place, measure: str, task: str | None) -> list[dict]:
    """The tasks a measure is tried on: the one named, refused unless it scores that measure, or else every one."""
    measures = _measures()
    if measure not in measures.MEASURES:
        raise Refused(f"no measure {measure!r}; the measures are {', '.join(measures.MEASURES)}")
    mine = tasks_of(place, measure)
    every = sorted({t["measure"] for p in (place.bench / "tasks").glob("*.yaml") for t in [load_task(place, p.stem)]})
    if not mine:
        raise Refused(f"no task scores {measure} yet; the tasks score {', '.join(every)}")
    if task is None:
        return mine
    if not (place.bench / "tasks" / f"{task}.yaml").is_file():
        raise Refused(f"no task {task!r}; {measure} is scored on {', '.join(t['id'] for t in mine)}")
    if (t := load_task(place, task))["measure"] != measure:
        raise Refused(f"{task} scores {t['measure']}, not {measure}; {measure} is scored on {', '.join(x['id'] for x in mine)}")
    return [t]


def prepared(place: Place, tasks: list[dict], say) -> list[tuple[dict, list[dict]]]:
    """Each task with its held datasets whose labels are prepared here, a task with none left out; refused when no task
    has any, with the commands that prepare one."""
    out = []
    for task in tasks:
        ready = [ds for ds in held(task) if (place.labels(task["id"], ds["id"]) / "about.json").is_file()]
        for ds in held(task):
            if ds not in ready:
                say(f"{ds['id']} is not prepared here, so {task['id']} is tried without it")
        if ready:
            out.append((task, ready))
    if not out:
        t = tasks[0]["id"]
        raise Refused(f"no dataset of {', '.join(x['id'] for x in tasks)} is prepared here: run `selftrials-bench fetch {t}`, "
                      f"then `prepare {t}`")
    return out


def results_folder(place: Place, near: Path, out: str | None) -> Path:
    """Where try writes: --out, else a results folder beside your file, or data/bench/try for a file of this checkout."""
    if out:
        folder = Path(out).resolve()
    elif near.is_relative_to(place.root):
        folder = place.data / "try" / "results"
    else:
        folder = near / "results"
    if folder.is_relative_to((place.bench / "results").resolve()):
        raise Refused("try never writes in bench/results: only a maintainer's run goes there")
    return folder


def _module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:  # noqa: BLE001 - your file's own error, as one line
        raise Refused(f"{path.name} could not be loaded: {type(e).__name__}: {(str(e).splitlines() or [''])[0]}") from None
    return module


def how_called(path: Path, measure: str | None, form: str | None, function: str | None) -> tuple[str, str, str, int | None]:
    """The measure, form and function a file is called by, and its stage classes: each as given, or read off the names
    the file defines (a simple form's function first, then the measure's view function)."""
    measures = _measures()
    module = _module(path)
    has = lambda name: callable(getattr(module, name, None))  # noqa: E731
    if measure is None:
        found = [m for m in measures.SIMPLE if has(simple_name(m))] or [m for m in measures.MEASURES if has(view_name(m))]
        if len(found) != 1:
            names = ", ".join(f"{simple_name(m)} ({m})" for m in measures.SIMPLE) + ", or a measure's view function such as resting_hr"
            raise Refused(f"{path.name} defines {'none' if not found else 'more than one'} of {names}: say which measure with --measure")
        measure = found[0]
    if measure not in measures.MEASURES:
        raise Refused(f"no measure {measure!r}; the measures are {', '.join(measures.MEASURES)}")
    simple = measure in measures.SIMPLE
    if form == "simple" and not simple:
        raise Refused(f"{measure} has no simple form; it is called as {view_name(measure)}(view, at) with --form view")
    if form is None:
        form = "simple" if simple and (function is not None or has(simple_name(measure))) else "view"
    function = function or (simple_name(measure) if form == "simple" else view_name(measure))
    if not has(function):
        shape = measures.MEASURES[measure].simple if form == "simple" else f"{function}(view, at)"
        other = f", or {measures.MEASURES[measure].simple} with --form simple" if form == "view" and simple else ""
        raise Refused(f"{path.name} has no function {function}: {measure} in its {form} form is called as {shape}{other}")
    classes = getattr(module, "CLASSES", None)
    return measure, form, function, classes if classes in (3, 4) else None


def digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def slug(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-") or "my-algorithm"


def try_file(place: Place, file: str, measure: str | None = None, task: str | None = None, form: str | None = None,
             function: str | None = None, classes: int | None = None, out: str | None = None, say=print) -> list[dict]:
    """Your one Python file's function on every prepared dataset of the measure's tasks (or the one named), through
    the loader outside any container; one result per task, beside your file."""
    measures = _measures()
    path = Path(file).resolve()
    if not path.is_file() or path.suffix != ".py":
        raise Refused(f"{file} is not a Python file")
    if measure is not None:
        tasks_for(place, measure, task)  # a measure or task that can't be tried is refused before the file is opened
    measure, form, function, own_classes = how_called(path, measure, form, function)
    classes = classes or own_classes
    name = slug(path)
    folder = results_folder(place, path.parent, out)
    tp = TryPlace(place.root, place.data, runs=place.data / "try" / "runs", results=folder)
    algorithm = {"id": name, "file": path.name, "sha256": digest(path)}
    results = []
    for t, datasets in prepared(place, tasks_for(place, measure, task), say):
        for ds, device in [(ds, d) for ds in datasets for d in devices_of(ds)]:
            many = bool(ds.get("devices"))
            built = views_for(place, t, {**ds, "device": device} if many else ds, say)
            rd = run_path(tp, name, ds, t["id"], device)
            if rd.exists():
                shutil.rmtree(rd)
            (rd / "out").mkdir(parents=True)
            rec = {"task": t["id"], "measure": measure, "algorithm": name, "dataset": ds["id"], **({"device": device} if many else {}),
                   "digest": ds["digest"], "ran_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "runner": RUNNER_VERSION, "image": None}
            if built is None:
                rec |= {"status": "skipped", "error": f"its recordings hold nothing {measure} reads", "seconds": 0}
                say(f"{name} on {ds['id']}: skipped, {rec['error']}")
            else:
                say(f"{name}: {function} ({form} form) on {ds['id']} for {t['id']} ({len(built[1])} people), on this machine")
                started = time.monotonic()
                try:
                    measures.run(built[0], rd / "out", measure, f"{path.name}:{function}", form, path.parent,
                                 say=lambda line: None, classes=classes)
                    rec |= {"status": "ok", "error": None}
                except measures.Refused as e:
                    rec |= {"status": "failed", "error": str(e)}
                rec |= {"seconds": round(time.monotonic() - started, 1), "people": built[1],
                        **({"absent": [{"person": p, "reason": r} for p, r in sorted(built[2].items())]} if built[2] else {})}
            (rd / "run.json").write_text(json.dumps(rec, indent=2))
        results += _result(tp, t, name, algorithm, datasets, None, say)
    return _some(results, name)


def _result(tp: TryPlace, task: dict, name: str, algorithm: dict, datasets: list[dict], fits, say) -> list[dict]:
    """The task's result as ours is written, from the datasets that were run and not skipped; none when all were."""
    ran = [d for d in datasets if json.loads((run_path(tp, name, d, task["id"]) / "run.json").read_text())["status"] != "skipped"]
    if not ran:
        return []
    got = _scored(tp, name, task, ran, fits=fits)
    head = {"task": task["id"], "algorithm": algorithm, "by": BY, "verified": False}
    return [_write(tp, task, name, head, got, {"version": RUNNER_VERSION, "image": got["image"]}, say)]


def _some(results: list[dict], name: str) -> list[dict]:
    if not results:
        raise Refused(f"{name} reads nothing in any prepared dataset: their recordings hold none of what it reads")
    return results


def try_algorithm_file(place: Place, file: str, measure: str | None = None, task: str | None = None, out: str | None = None,
                       seconds: int | None = None, say=print) -> list[dict]:
    """Your algorithm file, built from the commit it pins and run in Docker behind the bench's walls on every prepared
    dataset of each task its measures name (or the one task or measure given); one result per task, beside the file."""
    from .check import _load, check_algorithm

    path = Path(file).resolve()
    if not path.is_file() or path.suffix not in (".yaml", ".yml"):
        raise Refused(f"{file} is not an algorithm file (.yaml)")
    loaded = _load(path)
    if "error" in loaded:
        raise Refused(f"{path.name} {loaded['error']}")
    problems = check_algorithm(loaded["raw"], path.stem)
    if isinstance(problems, list):
        raise Refused(f"{path.name} does not check out: " + "; ".join(problems))
    alg = loaded["raw"]
    if measure is not None and measure not in alg["measures"]:
        raise Refused(f"{path.name} answers {', '.join(alg['measures'])}, not {measure}")
    wanted = [m for m in alg["measures"] if measure in (None, m)]
    if task is not None:
        if not (place.bench / "tasks" / f"{task}.yaml").is_file():
            raise Refused(f"no task {task!r}; {path.name} answers {', '.join(wanted)}")
        tasks = [load_task(place, task)]
        if tasks[0]["measure"] not in wanted:
            raise Refused(f"{task} scores {tasks[0]['measure']}, and {path.name} answers {', '.join(wanted)}")
    else:
        tasks = [t for m in wanted for t in tasks_of(place, m)]
        if not tasks:
            raise Refused(f"no task scores {', '.join(wanted)} yet")
    runs = [(t["measure"], t, ds) for t, ds in prepared(place, tasks, say)]
    tp = TryPlace(place.root, place.data, runs=place.data / "try" / "runs", results=results_folder(place, path.parent, out))
    run_loaded(tp, alg, runs, seconds, say)
    fits = (alg.get("fits") or {}).get("placement")
    head = {"id": alg["id"], "repo": alg["repo"], "commit": alg["commit"]}
    return _some([r for _, t, ds in runs for r in _result(tp, t, alg["id"], head, ds, fits, say)], alg["id"])


def failed(results: list[dict]) -> bool:
    return any(r["status"] != "ok" or r.get("failed") for r in results)

