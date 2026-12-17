"""selftrials-bench: fetch a task's or a dataset's data, prepare it, run an algorithm behind the walls or read a device's own answers, score them."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .files import Refused, fetch, find_place, is_device


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="selftrials-bench", description=__doc__)
    ap.add_argument("--root", help="the repository holding bench/ (default: found above the current folder)")
    ap.add_argument("--data", help="where downloads, recordings, labels and runs go (default: <root>/data/bench)")
    sub = ap.add_subparsers(dest="step", required=True)
    fetching = sub.add_parser("fetch", help="download a task's datasets, or one dataset, and check every file against its pin")
    fetching.add_argument("task", nargs="?")
    fetching.add_argument("--dataset", metavar="ID", help="fetch this one dataset instead of a task's")
    fetching.add_argument("--from", dest="from_dir", metavar="FOLDER", type=Path,
                          help="check a folder you downloaded under your own agreement against the same pins and use it, fetching nothing; for a task, one folder per dataset id inside it")
    sub.add_parser("prepare", help="convert the held datasets to recordings and write the true labels").add_argument("task")
    run = sub.add_parser("run", help="build the algorithm's image and run it with no network on every task and dataset its measures fit")
    run.add_argument("algorithm")
    run.add_argument("--seconds", type=int, help="time limit for the whole run (default: the algorithm file's, else 3600)")
    sub.add_parser("lock", help="build once letting pip resolve and print every package as an exact pin").add_argument("algorithm")
    sub.add_parser("extract", help="read a closed device's own answers out of a held dataset into a run's layout").add_argument("device")
    scoring = sub.add_parser("score", help="compare the run's predictions, or a device's answers, with the labels and write the result")
    scoring.add_argument("name", help="an algorithm's or a closed device's id")
    scoring.add_argument("--only", metavar="DATASET", help="score an algorithm's run on this dataset alone, keeping its other datasets' committed entries as they are")
    sampling = sub.add_parser("sample", help="export a few whole recordings, their marked steps and each counter's total for the site")
    sampling.add_argument("task")
    sampling.add_argument("--playground", action="store_true", help="instead, write a few people's inputs, labels and committed answers for the browser playground")
    sampling.add_argument("--people", nargs="+", metavar="ID", help="with --playground, these people instead of the chosen ones")
    trying = sub.add_parser("try", help="score your own algorithm on a task's fetched data and write an unverified result beside it: "
                            "a .py file runs on this machine outside any container, an algorithm .yaml in Docker behind the walls")
    trying.add_argument("file", help="your .py file, or your algorithm file (.yaml)")
    trying.add_argument("--measure", help="the measure it answers (default: read off the function the file defines)")
    trying.add_argument("--task", help="one task to try it on (default: every task scoring the measure that is prepared here)")
    trying.add_argument("--form", choices=("simple", "view"), help="a .py file's call: the measure's simple form, or fn(view, at)")
    trying.add_argument("--function", help="a .py file's function (default: the form's own name, such as heart_rate)")
    trying.add_argument("--classes", type=int, choices=(3, 4), help="sleep stages answered in 3 classes (wake, nrem, rem) or 4")
    trying.add_argument("--out", help="the folder results go in (default: results/ beside your file)")
    sub.add_parser("usefulness", help="carry out a task's pre-registered usefulness pilot for a composite card and write its figures").add_argument("task")
    sub.add_parser("check", help="check every task, algorithm and result file as the site reads them").add_argument("--json", action="store_true")
    sub.add_parser("compare", help="set each result beside the figure its authors report, and mark the gaps").add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        place = find_place(args.root, args.data)
        if args.step == "check":
            from .check import report
            return report(place.bench, args.json)
        if args.step == "compare":
            from .compare import report
            return report(place.bench, args.json)
        if args.step == "fetch":
            fetch(place, args.task, dataset=args.dataset, from_dir=args.from_dir)
        elif args.step == "prepare":
            from .datasets.prepare import prepare
            prepare(place, args.task)
        elif args.step == "run":
            from .runner import run_algorithm
            failed = [r for r in run_algorithm(place, args.algorithm, seconds=args.seconds) if r["status"] == "failed"]
            for r in failed:
                print(f"{args.algorithm} on {r['task']}/{r['dataset']}: run failed: {r['error']}", file=sys.stderr)
            if failed:
                return 1
        elif args.step == "lock":
            from .runner import lock
            print("\n".join(f'    - "{p}"' for p in lock(place, args.algorithm)))
        elif args.step == "sample":
            from .sample import playground, sample
            if args.people and not args.playground:
                raise Refused("--people goes with --playground")
            playground(place, args.task, args.people) if args.playground else sample(place, args.task)
        elif args.step == "try":
            from .trying import failed, try_algorithm_file, try_file
            if args.file.endswith((".yaml", ".yml")):
                if args.form or args.function or args.classes:
                    raise Refused("--form, --function and --classes are for a .py file; an algorithm file says them under measures")
                results = try_algorithm_file(place, args.file, args.measure, args.task, args.out)
            else:
                results = try_file(place, args.file, args.measure, args.task, args.form, args.function, args.classes, args.out)
            if failed(results):
                return 1
        elif args.step == "usefulness":
            from .usefulness import usefulness
            usefulness(place, args.task)
        elif args.step == "extract":
            from .extract import extract
            extract(place, args.device)
        elif args.step == "score":
            from .score import score, score_device
            if is_device(place, args.name):
                if args.only:
                    raise Refused("--only is for an algorithm; a device's answers are scored on every dataset it has")
                score_device(place, args.name)
            else:
                score(place, args.name, only=args.only)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
