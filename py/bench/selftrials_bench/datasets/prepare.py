"""Turn a held dataset into the true labels scoring reads, kept apart from anything an algorithm sees.

`prepare <task>` converts every held dataset with no recordings yet, then writes each person's labels from their
recording by the generic rules in labels.py, and the grid of a dataset that fixes its own (`at: given`) beside them.
Algorithms read views of the recordings the runner builds, so nothing else is prepared. `compare <task> --before`
sets the labels beside a folder prepared earlier, file by file."""

from __future__ import annotations

import argparse
import filecmp
import json
import shutil
import sys
import tempfile
from pathlib import Path

from ..files import Place, Refused, find_place, load_task, verify_held
from . import convert, labels as L, module, recordings


def open_recordings(place: Place, ds: dict, say=print) -> dict:
    """Each held person's recording, converting the dataset first where none is written yet."""
    from bodydata import recording

    folder = recordings(place, ds["id"])
    if not folder.is_dir() or not any(p.is_dir() for p in folder.iterdir()):
        say(f"{ds['id']}: no recordings yet; converting into {folder}")
        convert(place, ds, say)
    return {p.name: recording.open(p) for p in sorted(folder.iterdir()) if p.is_dir() and not p.name.startswith(".")}


def write_given_grids(folder: Path, recs: dict, rule: L.Rule, people: list[str]) -> None:
    """at/<person>.csv in measures.write_grid's `t,end` shape: the grid the dataset fixes, as the runner reads it."""
    from bodydata.measures import write_grid

    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for pid in people:
        write_grid(folder / f"{pid}.csv", L.asked_grid(recs[pid], rule, "given"))


def labels_from_recordings(place: Place, spec: dict, ds: dict, folder: Path, say=print, at_folder: Path | None = None) -> dict:
    """The task's labels for one dataset, read off its recordings by the dataset's rule for the task's measure; with
    `at_folder`, also the grid of a dataset that fixes its own (Neudorfer's devices answer on their own rows instead)."""
    mod = module(ds["id"])
    rule = mod.LABELS.get(spec.get("measure") or spec.get("gives"))
    if rule is None:
        raise Refused(f"{ds['id']} has no reference for {spec.get('measure')}")
    at = ds.get("at", spec.get("at"))
    if (at == "given") != (rule.given or bool(rule.answers)):
        raise Refused(f"{spec['id']}: {ds['id']} {'says' if at == 'given' else 'does not say'} at: given, and its converter "
                      f"{'gives' if rule.given or rule.answers else 'gives no'} grid of its own")
    recs = open_recordings(place, ds, say)
    people, units, built = L.write_all(folder, recs, rule, at)
    if rule.measure == "training-load":
        from ..training_load import about_labels
        about_labels(folder, built)
    elif hasattr(mod, "about_labels"):
        mod.about_labels(folder, built, recs, ds)
    if at_folder is not None and rule.given:
        write_given_grids(at_folder, recs, rule, people)
    persons = {(recs[p].description.get("person") or {}).get("pseudonym") or p for p in people}
    return {"people": people, "units": units, "persons": len(persons)}


def prepare(place: Place, task: str, say=print) -> None:
    spec = load_task(place, task)
    for ds in spec["datasets"]:
        if not ds.get("download"):
            continue
        verify_held(place, ds)
        say(f"{ds['id']}: all {len(ds['files'])} files match their pins; preparing")
        labels = place.labels(task, ds["id"])
        if labels.exists():
            shutil.rmtree(labels)
        labels.mkdir(parents=True)
        got = labels_from_recordings(place, spec, ds, labels, say, at_folder=labels.parent / "at")
        if got["persons"] != ds["people"]:
            raise Refused(f"{ds['id']}: found {got['persons']} people, the task file says {ds['people']}")
        L.about(labels, {"task": task, "dataset": ds["id"], "digest": ds["digest"], "people": len(got["people"]), "units": got["units"]})
        say(f"{ds['id']}: {len(got['people'])} people, {got['units']} scored; labels in {labels}")


def compare(place: Place, task: str, before: Path, say=print) -> list[str]:
    """Every label file the recordings give for a task beside the one in `before` (a data/bench folder prepared earlier),
    file by file; returns the files that differ. about.json is compared with its task field set aside, and Neudorfer's
    rows, which the authors' files held out of time order, are compared as sorted lines."""
    spec = load_task(place, task)
    differ = []
    for ds in [d for d in spec["datasets"] if d.get("download")]:
        verify_held(place, ds)
        old = before / task / ds["id"] / "labels"
        with tempfile.TemporaryDirectory() as tmp:
            new = Path(tmp)
            got = labels_from_recordings(place, spec, ds, new, say)
            L.about(new, {"task": task, "dataset": ds["id"], "digest": ds["digest"], "people": len(got["people"]), "units": got["units"]})
            names = sorted({p.relative_to(old).as_posix() for p in old.rglob("*") if p.is_file()} |
                           {p.relative_to(new).as_posix() for p in new.rglob("*") if p.is_file()})
            bad = [f"{task}/{ds['id']}/labels/{n}" for n in names if not same(old / n, new / n, ds["id"])]
            say(f"{ds['id']}: {len(names)} label files, {len(bad)} differ")
            differ += bad
    return differ


def same(a: Path, b: Path, dataset: str) -> bool:
    if not a.is_file() or not b.is_file():
        return False
    if a.name == "about.json":
        x, y = json.loads(a.read_text()), json.loads(b.read_text())
        return {k: v for k, v in x.items() if k != "task"} == {k: v for k, v in y.items() if k != "task"}
    if dataset == "neudorfer-2024":
        return sorted(a.read_text().splitlines()) == sorted(b.read_text().splitlines()) and a.read_text().splitlines()[0] == "t,label"
    return filecmp.cmp(a, b, shallow=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m selftrials_bench.datasets.prepare", description=__doc__)
    ap.add_argument("--root")
    ap.add_argument("--data")
    act = ap.add_subparsers(dest="action", required=True)
    act.add_parser("prepare", help="labels and given grids from recordings").add_argument("task")
    conv = act.add_parser("convert", help="write a held dataset's recordings")
    conv.add_argument("dataset")
    conv.add_argument("--people", help="only these people, comma-separated")
    cmp = act.add_parser("compare", help="labels from recordings beside a folder prepared earlier")
    cmp.add_argument("task")
    cmp.add_argument("--before", required=True, help="a data/bench folder holding <task>/<dataset>/labels")
    args = ap.parse_args(argv)
    try:
        place = find_place(args.root, args.data)
        if args.action == "convert":
            from ..files import load_dataset
            ds = load_dataset(place.bench, args.dataset)
            verify_held(place, ds)
            convert(place, ds, only=args.people.split(",") if args.people else None)
        elif args.action == "compare":
            differ = compare(place, args.task, Path(args.before))
            print("\n".join(differ) or "every label file is the same")
            return 1 if differ else 0
        else:
            prepare(place, args.task)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
