"""Layer 4 of a composite card (design/bench-coverage-plan.md section 5): does a maker's score foretell an outcome
people report better than a one-line open baseline? The outcome, the baseline, the days, the metric and the rule that
decides were written into the task file's `usefulness:` and committed before this ran; this only carries them out.

For now it reads one pilot, Fitbit's daily stress score on LifeSnaps: a day's score against the next morning's check-in.
The figures go to bench/composites/usefulness/<card>.json, which the card's page reads."""

from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timedelta, timezone

import numpy as np

from .files import Place, Refused, load_task, verify_held
from .score import DRAWS, SEED, rank_auc

LEVEL = 0.95
TENSE = "TENSE/ANXIOUS"


def per_person(days: list[tuple[float, float, int]]) -> tuple[float, float] | None:
    """The score's and the comparator's AUROC for one person's (score, comparator, outcome) days, or None without both
    a tense and a calm morning."""
    a = np.array(days, float)
    pos, neg = a[a[:, 2] == 1], a[a[:, 2] == 0]
    if not len(pos) or not len(neg):
        return None
    return rank_auc(pos[:, 0], neg[:, 0]), rank_auc(pos[:, 1], neg[:, 1])


def interval(x: np.ndarray, picks: np.ndarray) -> dict:
    boot = x[picks].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2])
    return {"value": round(float(x.mean()), 4), "low": round(float(lo), 4), "high": round(float(hi), 4)}


def verdict(diff: dict) -> str:
    return "better" if diff["low"] > 0 else "worse" if diff["high"] < 0 else "no clear difference"


def compare(rows: dict[str, list[tuple[float, float, int]]], spec: dict) -> dict:
    """The pre-registered comparison over every person with a tense and a calm morning: each AUROC and their paired
    difference, each with an interval from resampling people."""
    got = {pid: r for pid, days in sorted(rows.items()) if days and (r := per_person(days)) is not None}
    if len(got) < 2:
        raise Refused(f"{spec['id']}: only {len(got)} people have both a tense and a calm morning")
    s, b = np.array([v[0] for v in got.values()]), np.array([v[1] for v in got.values()])
    picks = np.random.default_rng(SEED).integers(0, len(got), size=(DRAWS, len(got)))
    diff = interval(s - b, picks)
    days = [d for pid in got for d in rows[pid]]
    return {"baseline": spec["id"], "name": spec["name"], "rule": spec["rule"], "people": len(got),
            "people_with_days": sum(1 for v in rows.values() if v), "days": len(days),
            "tense_mornings": int(sum(d[2] for d in days)), "score": interval(s, picks), "comparator": interval(b, picks),
            "difference": diff, "verdict": verdict(diff)}


def next_day(d: str) -> str:
    return (date.fromisoformat(d) + timedelta(days=1)).isoformat()


def pilot_days(rec) -> tuple[list, list]:
    """One person's scored days for the main and the yesterday comparisons, as (score, comparator, outcome)."""
    from .datasets.lifesnaps import daily, morning, tense_share

    score, rest, said, mornings = daily(rec, "stress.fitbit"), daily(rec, "hr.resting"), tense_share(rec), morning(rec)
    main, yesterday = [], []
    for d, s in sorted(score.items()):
        m = mornings.get(next_day(d))
        if m is None:
            continue
        tense = int(m[1] == TENSE)
        if d in rest:
            main.append((100.0 - s, rest[d], tense))
            if d in said:
                yesterday.append((100.0 - s, said[d], tense))
    return main, yesterday


def registered_in(place: Place, task: str) -> str | None:
    """The commit that first added the task file, where its usefulness section was fixed."""
    try:
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h", "--", f"bench/tasks/{task}.yaml"],
                             cwd=place.bench.parent, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None
    return out[-1] if out else None


def usefulness(place: Place, task_id: str, say=print) -> dict:
    from bodydata import recording

    from .runner import people_of

    task = load_task(place, task_id)
    spec = task.get("usefulness")
    if not spec:
        raise Refused(f"{task_id} pre-registers no usefulness pilot")
    if spec["dataset"] != "lifesnaps-2022" or spec["card"] != "fitbit-stress-management":
        raise Refused("the only pilot this reads yet is Fitbit's stress score on LifeSnaps")
    ds = next(d for d in task["datasets"] if d["id"] == spec["dataset"])
    verify_held(place, ds)
    main, yesterday = {}, {}
    for pid, folder in people_of(place, ds):
        main[pid], yesterday[pid] = pilot_days(recording.open(folder))
    out = {"card": spec["card"], "task": task_id, "dataset": ds["id"], "digest": ds["digest"], "registered": str(spec["registered"]),
           "registered_in": registered_in(place, task_id), "question": spec["question"], "outcome": spec["outcome"],
           "score_reads": spec["score"], "metric": spec["metric"], "rule": spec["rule"],
           "scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "interval": {"method": "people resampled with replacement", "draws": DRAWS, "seed": SEED, "level": LEVEL},
           "comparisons": [compare(main, spec["baseline"]), compare(yesterday, spec["also"])]}
    path = place.bench / "composites" / "usefulness" / f"{spec['card']}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    for c in out["comparisons"]:
        say(f"{c['name']}: score {c['score']['value']} ({c['score']['low']} to {c['score']['high']}) against "
            f"{c['comparator']['value']} ({c['comparator']['low']} to {c['comparator']['high']}), difference "
            f"{c['difference']['value']} ({c['difference']['low']} to {c['difference']['high']}): {c['verdict']}; "
            f"{c['people']} people, {c['days']} days, {c['tense_mornings']} tense mornings")
    say(f"wrote {path.relative_to(place.bench.parent)}")
    return out
