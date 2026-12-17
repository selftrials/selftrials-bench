"""selftrials-bench compare: each result beside the figure its algorithm's own authors report, and every gap marked.

A published figure was almost always measured on other people, with other devices and often another way of scoring,
so a gap here is a question to look into, not a verdict on either number. Each row says what was compared."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .check import check_bench
from .files import Refused, with_datasets


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def rows(bench: Path) -> list[dict]:
    """One row per result and metric its authors report, or per result or algorithm with nothing to set beside."""
    if problems := check_bench(bench):
        raise Refused(f"{len(problems)} bench file{'' if len(problems) == 1 else 's'} don't check out; run `selftrials-bench check` first")
    tasks = {t["id"]: with_datasets(bench, t) for t in map(_yaml, sorted((bench / "tasks").glob("*.yaml")))}
    out = []
    pairs = [(task, alg) for alg in map(_yaml, (bench / "algorithms").glob("*.yaml")) for task in tasks.values()
             if task.get("measure") in (alg.get("measures") or {})]
    pairs.sort(key=lambda p: (p[0]["id"], p[1]["id"]))
    first = {}
    for task, alg in pairs:
        first.setdefault(alg["id"], task["id"])
    for task, alg in pairs:
        metrics = {m["id"]: m for m in [task["metric"], *(task.get("also") or [])]}
        scored = {m["id"] for t, a in pairs if a["id"] == alg["id"] for m in [t["metric"], *(t.get("also") or [])]}
        reported = [r for r in alg.get("reported") or [] if r.get("task", task["id"]) == task["id"]]
        base = {"task": task["id"], "algorithm": alg["id"], "not_ranked": []}
        for r in reported:
            if r["metric"] not in scored and (first[alg["id"]] == task["id"] or "task" in r):
                out.append({**base, "dataset": None, "metric": r["metric"], "theirs": r["value"], "on": r["on"], "url": r["url"],
                            "mark": f"they report {r['metric']}, which this task doesn't score"})
        path = bench / "results" / task["id"] / f"{alg['id']}.json"
        if not path.is_file():
            out.append({**base, "dataset": None, "metric": None, "mark": "not run"})
            continue
        result = json.loads(path.read_text())
        if result["status"] != "ok":
            out.append({**base, "dataset": None, "metric": None, "mark": f"run failed: {result['error']}"})
            continue
        datasets = {d["id"]: d for d in task["datasets"]}
        for d in result["datasets"]:
            ds = datasets[d["id"]]
            apart = [*(["input not fitted"] if alg.get("input_not_fitted") else []),
                     *([f"answered for {d['people']} of {d['total']} people"] if d["missed"] else [])]
            base = {"task": task["id"], "algorithm": alg["id"], "not_ranked": apart}
            note = f"; not ranked: {', '.join(apart)}" if apart else ""
            names = {ds["id"], ds["title"].lower()}
            trained = any(str(t).lower() in names for t in alg.get("trained_on") or [])
            here = [r for r in reported if r["metric"] in metrics]
            if not here:
                main = task["metric"]["id"]
                out.append({**base, "dataset": d["id"], "metric": main, "ours": d["metrics"][main], "trained": trained,
                            "mark": "no published figure" + note})
            for r in here:
                ours = d["metrics"][r["metric"]]
                inside = ours["low"] <= r["value"] <= ours["high"]
                gap = ours["value"] - r["value"]
                better = metrics[r["metric"]]["better"]
                nearer = abs(ours["value"]) - abs(r["value"]) if better == "zero" else gap
                side = "the same" if nearer == 0 else "better" if (nearer > 0) == (better == "higher") else "worse"
                out.append({**base, "dataset": d["id"], "metric": r["metric"], "ours": ours, "theirs": r["value"], "gap": gap,
                            "trained": trained, "on": r["on"], "url": r["url"],
                            "mark": f"theirs {'inside' if inside else 'outside'} our 95% interval; ours {side}{note}"})
    return out


def _nums(*vs: float) -> list[str]:
    """Numbers that sit side by side get one precision: three places for shares and kappas, one for larger units."""
    places = 3 if max(abs(v) for v in vs) < 10 else 1
    return [f"{v:.{places}f}" for v in vs]


def table(found: list[dict]) -> list[str]:
    """The rows as a fixed-width table, then a numbered note for each published figure saying what it was measured on."""
    head = ["task", "algorithm", "data", "metric", "ours (95% interval)", "theirs", "gap", "mark"]
    notes, body = [], []
    for r in found:
        ours = r.get("ours")
        mark = r["mark"] + ("; trained on this data, shown apart" if r.get("trained") else "")
        if "on" in r:
            notes.append(f"[{len(notes) + 1}] {r['algorithm']}, {r['metric']} {r['theirs']}: {r['on']}. {r['url']}")
            mark += f" [{len(notes)}]"
        v, lo, hi, theirs, gap = _nums(*(ours[k] for k in ("value", "low", "high")), r.get("theirs", 0), r.get("gap", 0)) if ours else [""] * 5
        body.append([r["task"], r["algorithm"], r["dataset"] or "-", r["metric"] or "-", f"{v} ({lo} to {hi})" if ours else "-",
                     theirs if "gap" in r else str(r["theirs"]) if "theirs" in r else "-",
                     ("+" if r["gap"] > 0 else "") + gap if "gap" in r else "-", mark])
    widths = [max(len(row[i]) for row in [head, *body]) for i in range(len(head) - 1)]
    line = lambda row: "  ".join(c.ljust(w) for c, w in zip(row, widths)) + "  " + row[-1]  # noqa: E731
    compared = [r for r in found if "gap" in r and not r["not_ranked"]]
    beside_apart = sum("gap" in r and bool(r["not_ranked"]) for r in found)
    outside = sum("theirs outside" in r["mark"] for r in compared)
    ran = {(r["task"], r["algorithm"]) for r in found if r.get("ours")}
    apart = {(r["task"], r["algorithm"]) for r in found if r.get("not_ranked")}
    failed = sum(r["mark"].startswith("run failed") for r in found)
    none = sum(r["mark"].startswith("no published figure") for r in found)
    n = lambda k, word: f"{k} {word}{'' if k == 1 else 's'}"  # noqa: E731
    also = f", and {n(beside_apart, 'figure')} beside results not ranked, which those don't fairly meet" if beside_apart else ""
    summary = (f"{n(len(ran), 'result')} scored, {len(apart)} not ranked, {failed} failed; "
               f"{n(len(compared), 'figure')} from their authors to set beside the ranked ones, {outside} outside our 95% interval{also}; "
               f"{n(none, 'result')} with none.")
    return [line(head), *map(line, body), "", summary, *([""] + notes if notes else [])]


def report(bench: Path, as_json: bool = False, say=print) -> int:
    found = rows(bench)
    if as_json:
        say(json.dumps(found, ensure_ascii=False, indent=1))
    else:
        for ln in table(found):
            say(ln)
    return 0
