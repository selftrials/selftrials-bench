"""Composite-score cards under bench/composites/, checked with the same rules and words as the site's web/lib/composites.ts.

Readiness, Recovery, Sleep Score and the like have no true answer, so they are never ranked for accuracy. Each card
states facts about how the score is built, and every fact names a source; one that was looked for and not found says
"not-published" with the date it was checked. `python -m selftrials_bench.composites` prints every refusal.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

import yaml

FAMILIES = ["readiness", "recovery", "sleep", "load", "stress", "energy", "activity", "health"]
FACTS = ["formula", "inputs", "weights", "baseline", "version", "validation"]
STATES = ["published", "partly", "not-published"]
BY = ["independent", "maker", "both", "none"]
PUBLIC_PAGES_ONLY = ["Oura", "WHOOP"]  # their API terms bar benchmarking, so their cards come from public pages alone
TAKEN_TASK = "composites"  # /benchmarks/composites is a page of its own

SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HTTPS = re.compile(r"^https://[^\s/]+\.[^\s]+$")


def _plain(x):
    """YAML 1.1 reads 2026-12-16 as a date where the site's YAML 1.2 reader keeps the text, so dates go back to text."""
    if isinstance(x, (dt.date, dt.datetime)):
        return x.isoformat()
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return x


def _text(x) -> str | None:
    return x.strip() if isinstance(x, str) and x.strip() else None


def _is_date(x) -> bool:
    return isinstance(x, str) and bool(DATE.match(x))


def _https(x) -> bool:
    return isinstance(x, str) and bool(HTTPS.match(x))


def _known_type(t: str, maker, types: set[str]) -> bool:
    return t in types or (maker == "selftrials" and t.endswith(".selftrials"))


def _cited(raw, at: str, defined: set[str], why: list[str]) -> list[str]:
    if not isinstance(raw, list) or not raw:
        why.append(f"{at} has no source")
        return []
    keys = [str(k) for k in raw]
    why.extend(f"{at} cites {k}, which sources doesn't define" for k in keys if k not in defined)
    return keys


def check_card(raw, name: str, types: set[str], tasks: set[str]) -> list[str]:
    """Every reason the card can't be shown; none when it can."""
    raw = _plain(raw)
    if not isinstance(raw, dict):
        return ["is not a mapping"]
    why: list[str] = []
    if raw.get("id") != name or not SLUG.match(name):
        why.append(f'id should be "{name}", the file\'s name')
    why.extend(f"{k} is missing" for k in ["maker", "name", "about", "scale"] if not _text(raw.get(k)))
    if raw.get("family") not in FAMILIES:
        why.append(f"family should be one of {', '.join(FAMILIES)}")
    t = raw.get("type", MISSING)
    if t is not None and not (isinstance(t, str) and _known_type(t, raw.get("maker"), types)):
        why.append(f"type {_js(t)} is not in schema/types.yaml")
    if not isinstance(raw.get("open"), bool):
        why.append("open should be true or false")
    code = raw.get("code", MISSING)
    if code is not None and not _https(code):
        why.append("code should be an https address or null")
    if raw.get("open") is True and code is None:
        why.append("an open score needs its code")
    licence = raw.get("licence", MISSING)
    if licence is not None and not _text(licence):
        why.append("licence should be a name or null")
    if raw.get("open") is True and licence is None:
        why.append("an open score needs its licence")
    if not _is_date(raw.get("checked")):
        why.append("checked should be a date like 2026-12-16")
    maker = _text(raw.get("maker"))
    if maker in PUBLIC_PAGES_ONLY and not _text(raw.get("terms")):
        why.append(f"terms is needed on every {maker} card: it says nothing came from {maker}'s API or devices")

    sources = raw.get("sources") if isinstance(raw.get("sources"), dict) else {}
    for key, s in sources.items():
        s = s if isinstance(s, dict) else {}
        if not _text(s.get("title")):
            why.append(f"source {key} needs a title")
        if not _https(s.get("url")):
            why.append(f"source {key} needs an https address")
        year = s.get("year", MISSING)
        if year is not MISSING and (isinstance(year, bool) or not isinstance(year, int)):
            why.append(f"source {key} has a year that is not a whole number")
    if not isinstance(raw.get("sources"), dict) or not sources:
        why.append("sources should name at least one source")
    defined = set(sources)
    used: set[str] = set()

    tr = raw.get("transparency") if isinstance(raw.get("transparency"), dict) else {}
    if not isinstance(raw.get("transparency"), dict):
        why.append("transparency is missing")
    why.extend(f"transparency.{k} is not one of the six facts" for k in tr if k not in FACTS)
    for k in FACTS:
        f = tr.get(k)
        if not isinstance(f, dict):
            why.append(f"transparency.{k} is missing")
            continue
        at = f"transparency.{k}"
        if f.get("state") not in STATES:
            why.append(f"{at}.state should be published, partly or not-published")
        if not _text(f.get("says")):
            why.append(f"{at}.says is missing")
        used.update(_cited(f.get("sources"), at, defined, why))
        if f.get("state") == "not-published" and not _is_date(f.get("checked")):
            why.append(f"{at} is not published, so it needs the date it was checked")
        if k == "validation":
            if f.get("by") not in BY:
                why.append(f"{at}.by should be independent, maker, both or none")
            if not _text(f.get("paid_by")):
                why.append(f"{at}.paid_by is missing")

    inputs = raw.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        why.append("inputs should list at least one input")
    for i, x in enumerate(inputs if isinstance(inputs, list) else []):
        x = x if isinstance(x, dict) else {}
        at = f"inputs[{i}]"
        if not _text(x.get("name")):
            why.append(f"{at}.name is missing")
        task = x.get("task")
        if task is not None and not (isinstance(task, str) and task in tasks):
            why.append(f"{at}.task {_js(task)} is not a bench task")
        typ = x.get("type")
        if typ is not None and not (isinstance(typ, str) and typ in types):
            why.append(f"{at}.type {_js(typ)} is not in schema/types.yaml")
        used.update(_cited(x.get("sources"), at, defined, why))
    why.extend(f"source {k} is never cited" for k in sources if k not in used)
    return why


MISSING = object()


def _figure3(x) -> bool:
    vals = [x.get(k) for k in ("value", "low", "high")] if isinstance(x, dict) else []
    ok = len(vals) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf") for v in vals)
    return ok and vals[1] <= vals[0] <= vals[2]


def verdict_of(d: dict) -> str:
    """The verdict a paired difference's interval gives: better only when it lies wholly above 0."""
    return "better" if d["low"] > 0 else "worse" if d["high"] < 0 else "no clear difference"


def check_pilot(raw, name: str, cards: set[str], tasks: set[str]) -> list[str]:
    """composites/usefulness/<name>.json, as the site's checkPilot checks it."""
    if not isinstance(raw, dict):
        return ["is not a mapping"]
    why = []
    if raw.get("card") != name:
        why.append(f'card should be "{name}", the file\'s name')
    if name not in cards:
        why.append(f"there is no card {name}")
    if not (isinstance(raw.get("task"), str) and raw["task"] in tasks):
        why.append(f"task {_js(raw.get('task', MISSING))} is not a bench task")
    why += [f"{k} is missing" for k in ("dataset", "question", "outcome", "score_reads", "metric", "rule") if not _text(raw.get(k))]
    if not _is_date(raw.get("registered")):
        why.append("registered should be a date like 2026-12-16")
    comparisons = raw.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        why.append("comparisons should list at least one comparison")
    for i, x in enumerate(comparisons if isinstance(comparisons, list) else []):
        o, at = x if isinstance(x, dict) else {}, f"comparisons[{i}]"
        why += [f"{at}.{k} is missing" for k in ("baseline", "name", "rule") if not _text(o.get(k))]
        why += [f"{at}.{k} should be a whole number" for k in ("people", "days", "tense_mornings")
                if not (isinstance(o.get(k), int) and not isinstance(o.get(k), bool) and o[k] >= 0)]
        why += [f"{at}.{k} should be a value with its low and high" for k in ("score", "comparator", "difference") if not _figure3(o.get(k))]
        if _figure3(o.get("difference")) and o.get("verdict") != (v := verdict_of(o["difference"])):
            why.append(f"{at}.verdict should be {v}, as its difference's interval says")
    return why


def _js(x) -> str:
    """A value as JavaScript's String() writes it, so both readers word a refusal alike."""
    if x is MISSING:
        return "undefined"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (dict, list)):
        return "[object Object]" if isinstance(x, dict) else ",".join(_js(v) for v in x)
    return str(x)


def check_all(bench: Path, types_file: Path) -> list[dict]:
    """Every file under bench/composites/ that can't be shown, each with its reasons, and a task that takes the page's id."""
    types = set((yaml.safe_load(types_file.read_text()) or {}).get("types", {}))
    tasks = {p.stem for p in (bench / "tasks").glob("*.yaml")}
    problems = [{"file": f"tasks/{TAKEN_TASK}.yaml", "reasons": [f"the id {TAKEN_TASK} is taken by /benchmarks/{TAKEN_TASK}"]}] if TAKEN_TASK in tasks else []
    passed = set()
    for p in sorted((bench / "composites").glob("*.yaml")):
        try:
            raw = yaml.safe_load(p.read_text())
        except yaml.YAMLError as e:
            problems.append({"file": f"composites/{p.name}", "reasons": [f"is not valid YAML: {str(e).splitlines()[0]}"]})
            continue
        reasons = check_card(raw, p.stem, types, tasks)
        if reasons:
            problems.append({"file": f"composites/{p.name}", "reasons": reasons})
        else:
            passed.add(p.stem)
    for p in sorted((bench / "composites" / "usefulness").glob("*.json")):
        try:
            raw = json.loads(p.read_text())
        except ValueError as e:
            problems.append({"file": f"composites/usefulness/{p.name}", "reasons": [f"is not valid JSON: {e}"]})
            continue
        if reasons := check_pilot(raw, p.stem, passed, tasks):
            problems.append({"file": f"composites/usefulness/{p.name}", "reasons": reasons})
    return problems


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    problems = check_all(root / "bench", root / "schema" / "types.yaml")
    if "--json" in sys.argv:
        print(json.dumps(problems, indent=2))
    for p in problems if "--json" not in sys.argv else []:
        print(p["file"])
        for r in p["reasons"]:
            print(f"  {r}")
    cards = len(list((root / "bench" / "composites").glob("*.yaml")))
    print(f"{cards} cards, {len(problems)} with problems", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
