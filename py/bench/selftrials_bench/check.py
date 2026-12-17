"""Every dataset, task, algorithm, device and result file under bench/, checked whole, with the same rules and words as the site's reader.

`selftrials-bench check` runs this. The selftrials site reads the same files with its own TypeScript twin, and a test
in selftrials' repository holds the two equal, file for file and reason for reason.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import yaml

VIEW_SIGNALS = ["ppg", "accel", "ecg", "gyro", "eda", "eeg", "resp", "temp", "beats", "hr", "spo2"]  # bodydata.measures' view names
SIGNALS = ["accel", "gyro", "ppg", "ecg", "eeg", "temp", "glucose", "beats", "heart-rate", "daily", "spo2", "eda"]
OUTPUTS = ["sleep-stages", "sleep-wake", "heart-rate", "resting-hr", "hrv", "steps", "activity", "spo2", "breathing", "blood-pressure",
           "glucose", "stress", "score", "vo2max", "apnea", "energy", "cadence", "af", "training-load", "active-minutes"]
CONDITIONS = ["night", "rest", "activity", "walk", "free-living", "day", "lab-test"]
SITES = ["finger", "wrist", "forearm", "upper-arm", "chest", "waist", "hip", "lower-back", "thigh", "ankle", "head", "ear", "other"]
GRIDS = ["windows", "epochs", "spans", "nights"]
BETTER = ["higher", "lower", "zero"]  # zero: nearer zero either way, as a bias or a limit of agreement
VIEWS = {"sleep-totals": ["sleep-wake", "sleep-stages"]}  # score.VIEWS: scoring views and the measures they take
FORMS = ["view", "simple"]
CLASSES_SAY = "should be 3 or 4, and only on sleep-stages: 3 answers wake, nrem or rem"
ACCESS = ["open", "credentialed"]
# Fields a dataset file holds; a task's entry for the dataset says only how the task uses it.
DATASET_KEYS = ["title", "url", "doi", "licence", "access", "cite", "version", "download", "sums", "digest", "files", "members"]

SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?Z$", re.ASCII)
URL = re.compile(r"^https://[^\s/]+\.[^\s]+$")
# What runner.py refuses at build time, refused here first so a file never reaches a run that cannot build.
PIN = re.compile(r"[A-Za-z0-9_.\-\[\],]+==[A-Za-z0-9_.+\-]+")
APT = re.compile(r"[a-z0-9][a-z0-9.+\-]*")
KEEP = re.compile(r"[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*")
GITHUB = re.compile(r"https://github\.com/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+?(?:\.git)?/?")
HANDLE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
# Ids the site's own pages take: /benchmarks/contribute, /benchmarks/coverage, /benchmarks/<task>/try and /recordings.
TAKEN_TASKS = ["contribute", "coverage", "composites"]
TAKEN_ALGORITHMS = ["try", "recordings", "coverage"]
PLAIN_ENTRY = "py/bench/adapters/steps_plain.py"  # a one-file step counter, whose measures call src/<file>:count_steps
CALL = re.compile(r"^[A-Za-z0-9_./\-]+:[A-Za-z_][A-Za-z0-9_]*(?:\[[A-Za-z0-9_.\-]+\])?$")
PLAIN_CALL = re.compile(r"^src/(.+\.py):count_steps$")
# The algorithm-file template in bench/CONTRIBUTING.md, refused as given so a copied template can't go in unchanged.
EXAMPLE = {"repo": "github.com/your-name/your-repo", "commit": "0123456789abcdef0123456789abcdef01234567", "handle": "your-github-name"}
# Python and JavaScript disagree on what whitespace is, so text is trimmed of these four alone and a control or zero-width
# character anywhere is refused, the same in bench.ts.
SPACE = " \t\r\n"
ODD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\U000000ad\U0000061c\U0000180e\U0000200b-\U0000200f\U00002028-\U0000202e\U00002060-\U0000206f\U0000feff]")
ODD_SAYS = "has a control or zero-width character"
SENTENCE = 300  # input_not_fitted and unanswered: one sentence each, shown under a row the pages don't rank
MISSING = object()


class _Yaml12(yaml.SafeLoader):
    """YAML 1.2's core schema, as the site's reader parses: no dates, no yes/no, no sexagesimal, duplicate keys refused."""


_Yaml12.yaml_implicit_resolvers = {}
for _tag, _re, _first in [
    ("tag:yaml.org,2002:null", r"^(?:~|null|Null|NULL|)$", ["~", "n", "N", ""]),
    ("tag:yaml.org,2002:bool", r"^(?:true|True|TRUE|false|False|FALSE)$", list("tTfF")),
    ("tag:yaml.org,2002:int", r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$", list("-+0123456789")),
    ("tag:yaml.org,2002:float", r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$",
     list("-+0123456789.")),
]:
    _Yaml12.add_implicit_resolver(_tag, re.compile(_re), _first)


def _int(loader, node):
    v = loader.construct_scalar(node)
    return int(v[2:], 8) if v.startswith("0o") else int(v[2:], 16) if v.startswith("0x") else int(v, 10)


def _float(loader, node):
    v = loader.construct_scalar(node).lower()
    return math.nan if v == ".nan" else -math.inf if v == "-.inf" else math.inf if v.endswith(".inf") else float(v)


def _mapping(loader, node):
    keys = [loader.construct_object(k, deep=True) for k, _ in node.value]
    if len(keys) != len(set(map(str, keys))):
        raise yaml.constructor.ConstructorError(None, None, "Map keys must be unique", node.start_mark)
    return {str(k): v for k, v in zip(keys, (loader.construct_object(v, deep=True) for _, v in node.value))}


_Yaml12.add_constructor("tag:yaml.org,2002:int", _int)
_Yaml12.add_constructor("tag:yaml.org,2002:float", _float)
_Yaml12.add_constructor("tag:yaml.org,2002:map", _mapping)
_Yaml12.add_constructor("tag:yaml.org,2002:timestamp", yaml.SafeLoader.construct_yaml_str)


def _no_constants(name: str):
    raise ValueError(f"{name} is not JSON")


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _js(n) -> str:
    return str(int(n)) if float(n).is_integer() else repr(n)


class Check:
    """Collects every problem in one file as "field: reason"; each getter returns a stand-in after a miss."""

    def __init__(self):
        self.errors: list[str] = []

    def bad(self, at: str, why: str):
        self.errors.append(f"{at} {why}")

    def miss(self, at: str, why: str, stand):
        self.bad(at, why)
        return stand

    def obj(self, v, at: str) -> dict:
        if isinstance(v, dict):
            return v
        self.bad(at, "is missing" if v is MISSING else "should be a mapping")
        return {}

    def text(self, o: dict, k: str, at: str, rule=None) -> str:
        v = o.get(k, MISSING)
        if v is MISSING or v is None:
            return self.miss(at, "is missing", "")
        if not isinstance(v, str):
            return self.miss(at, "should be quoted text" if _number(v) else "should be text", "")
        if not v.strip(SPACE):
            return self.miss(at, "is empty", "")
        if ODD.search(v):
            return self.miss(at, ODD_SAYS, "")
        if rule and not rule[0].search(v.strip(SPACE)):
            return self.miss(at, f"should be {rule[1]}", "")
        return v.strip(SPACE)

    def url(self, o: dict, k: str, at: str) -> str:
        return self.text(o, k, at, (URL, "an https address"))

    def num(self, o: dict, k: str, at: str, whole: bool = False, least: float = -math.inf) -> float:
        v = o.get(k, MISSING)
        if v is MISSING or v is None:
            return self.miss(at, "is missing", math.nan)
        if not _number(v) or not math.isfinite(v):
            return self.miss(at, "should be a number", math.nan)
        if whole and not float(v).is_integer():
            return self.miss(at, "should be a whole number", math.nan)
        if v < least:
            return self.miss(at, f"should be at least {_js(least)}", math.nan)
        return v

    def list(self, o: dict, k: str, at: str, empty: bool = False, optional: bool = False) -> list:
        v = o.get(k, MISSING)
        if v is MISSING and optional:
            return []
        if not isinstance(v, list):
            return self.miss(at, "is missing" if v is MISSING else "should be a list", [])
        if not empty and not v:
            return self.miss(at, "is empty", [])
        return v

    def texts(self, o: dict, k: str, at: str, rule=None, optional: bool = True) -> list[str]:
        """A list of non-empty text, each also passing `rule` (a test and what it says) when one is given."""
        out = []
        for i, v in enumerate(self.list(o, k, at, empty=True, optional=optional)):
            if not (isinstance(v, str) and v.strip(SPACE)):
                out.append(self.miss(f"{at}[{i}]", "should be text", ""))
            elif ODD.search(v):
                out.append(self.miss(f"{at}[{i}]", ODD_SAYS, ""))
            elif rule and not rule[0](v):
                out.append(self.miss(f"{at}[{i}]", f"should be {rule[1]}", ""))
            else:
                out.append(v.strip(SPACE))
        return out

    def sentence(self, o: dict, k: str, at: str) -> str:
        v = self.text(o, k, at)
        if v and (len(v) > SENTENCE or not v.endswith(".") or re.search(r"[\r\n]|[.!?][ \t]", v)):
            self.bad(at, f"should be one sentence of at most {SENTENCE} characters, ending in a full stop")
        return v

    def flag(self, o: dict, k: str, at: str) -> bool:
        v = o.get(k)
        if v is None or isinstance(v, bool):
            return bool(v)
        return self.miss(at, "should be true or false", False)

    def maybe(self, o: dict, k: str, get):
        return None if o.get(k) is None else get()

    def one_of(self, o: dict, k: str, at: str, allowed: list[str]) -> str:
        v = o.get(k, MISSING)
        if isinstance(v, str) and v in allowed:
            return v
        self.bad(at, "is missing" if v is MISSING else f"should be one of {', '.join(allowed)}")
        return allowed[0]

    def unique(self, ids: list[str], at: str):
        seen = set()
        for i in ids:
            if i and i in seen:
                self.bad(at, f"names {i} twice")
            else:
                seen.add(i)


def digest_of(files: list[dict]) -> str:
    return "sha256:" + hashlib.sha256("".join(sorted(f"{f['sha256']}  {f['path']}\n" for f in files)).encode()).hexdigest()


def _cut_short(c: Check, v, at: str):
    if isinstance(v, list):
        for i, x in enumerate(v):
            _cut_short(c, x, f"{at}[{i}]")
    elif isinstance(v, dict):
        for k, x in v.items():
            spaced = re.search(r"[ \t\r\n]", k) is not None
            here = f'{at + "." if at else ""}"{k}"' if spaced else f'{at + "." if at else ""}{k}'
            if spaced and (x is None or x == ""):
                c.bad(here, "has no value: text cut short at a comma inside { … }, so it needs quotes")
            else:
                _cut_short(c, x, here)


def _metric(c: Check, v, at: str, about_needed: bool) -> dict:
    o = c.obj(v, at)
    about = c.text(o, "about", f"{at}.about") if about_needed or "about" in o else None
    return {"id": c.text(o, "id", f"{at}.id", (SLUG, "a lower-case id")), "name": c.text(o, "name", f"{at}.name"),
            "better": c.one_of(o, "better", f"{at}.better", BETTER), "about": about}


def check_dataset(raw, name: str) -> dict | list[str]:
    """A dataset file: where the data comes from, on what terms, and every file's pin."""
    c = Check()
    o = c.obj(raw, "the file")
    did = c.text(o, "id", "id", (SLUG, "a lower-case id"))
    if did and did != name:
        c.bad("id", f"should be {name}, the file’s name")
    _cut_short(c, o, "")
    licence = c.obj(o.get("licence", MISSING), "licence")
    files = []
    for i, f in enumerate(c.list(o, "files", "files")):
        fo = c.obj(f, f"files[{i}]")
        files.append({"path": c.text(fo, "path", f"files[{i}].path"),
                      "sha256": c.text(fo, "sha256", f"files[{i}].sha256", (HEX64, "64 hex characters")),
                      "bytes": c.num(fo, "bytes", f"files[{i}].bytes", True, 0),
                      "url": c.maybe(fo, "url", lambda fo=fo, i=i: c.url(fo, "url", f"files[{i}].url"))})
        if "after" in fo and (fo["after"] != "convert" or not fo.get("url")):
            c.bad(f"files[{i}].after", "can only be convert, on a file with its own url, which the converter fetches and removes")
        if "member" in fo and not (isinstance(fo["member"], str) and fo["member"].strip() and fo.get("url")):
            c.bad(f"files[{i}].member", "should be the file's path inside the zip archive at its url")
    digest = c.text(o, "digest", "digest", (DIGEST, "sha256: and 64 hex characters"))
    if digest and files and all(f["path"] and f["sha256"] for f in files) and digest_of(files) != digest:
        c.bad("digest", "does not match its files")
    for i, m in enumerate(c.list(o, "members", "members", optional=True)):
        mo = c.obj(m, f"members[{i}]")
        c.text(mo, "path", f"members[{i}].path")
        c.text(mo, "sha256", f"members[{i}].sha256", (HEX64, "64 hex characters"))
        c.num(mo, "bytes", f"members[{i}].bytes", True, 0)
    out = {"id": did, "title": c.text(o, "title", "title"), "url": c.url(o, "url", "url")}
    c.text(licence, "name", "licence.name")
    c.url(licence, "url", "licence.url")
    out["access"] = c.one_of(o, "access", "access", ACCESS)
    c.text(o, "version", "version")
    for k in ("doi", "cite", "sums"):
        c.maybe(o, k, lambda k=k: c.text(o, k, k))
    out["download"] = c.url(o, "download", "download")  # for credentialed data, where each person gets it under their own agreement
    return c.errors or out


def _dataset(c: Check, v, at: str, held: dict) -> dict:
    """A task's entry for one dataset: which file it is, and how the task uses it."""
    o = c.obj(v, at)
    did = c.text(o, "id", f"{at}.id", (SLUG, "a lower-case id"))
    known = held.get(did)
    if did and not known:
        c.bad(f"{at}.id", f"names {did}, which has no dataset file that could be read")
    for k in DATASET_KEYS:
        if k in o:
            c.bad(f"{at}.{k}", f"belongs in datasets/{did or 'its id'}.yaml, not the task file")
    split = c.obj(o.get("split", MISSING), f"{at}.split")
    c.num(o, "people", f"{at}.people", True, 1)
    c.text(o, "reference", f"{at}.reference")
    c.text(split, "kind", f"{at}.split.kind")
    c.text(split, "note", f"{at}.split.note")
    if "devices_only" in o:
        c.bad(f"{at}.devices_only", "should be left out: an algorithm runs wherever a recording holds what its measures read")
    c.maybe(o, "unit", lambda: c.text(o, "unit", f"{at}.unit"))  # what one answer covers here, where it differs from the task's
    c.maybe(o, "device", lambda: c.text(o, "device", f"{at}.device", (SLUG, "a device id from the recordings")))
    devices = c.maybe(o, "devices", lambda: c.texts(o, "devices", f"{at}.devices", (SLUG.search, "a device id from the recordings"), optional=False)) or []
    if o.get("devices") is not None:
        if o.get("device") is not None:
            c.bad(f"{at}.devices", "takes the place of device: an entry names one or the other")
        if isinstance(o["devices"], list) and len(o["devices"]) < 2:
            c.bad(f"{at}.devices", "should list two devices or more: one alone goes in device")
        c.unique(devices, f"{at}.devices")
    if "at" in o:
        _grid(c, o["at"], f"{at}.at", given=True)
    return {"id": did, "download": known["download"] if known else None, "devices": devices}


def _grid(c: Check, v, at: str, given: bool) -> None:
    """A grid in bodydata.measures.grid_for's shape; a task's entry for one dataset may also say `given`."""
    if given and v == "given":
        return
    o = c.obj(v, at)
    if not isinstance(v, dict):
        return
    c.one_of(o, "kind", f"{at}.kind", GRIDS)
    kind = o.get("kind")
    if kind == "windows":
        c.num(o, "width_s", f"{at}.width_s", least=0.001)
    for k in ("step_s", "start_s") if kind == "windows" else ("width_s", "step_s", "start_s"):
        c.maybe(o, k, lambda k=k: c.num(o, k, f"{at}.{k}", least=0 if k == "start_s" else 0.001))
    c.maybe(o, "condition", lambda: c.text(o, "condition", f"{at}.condition"))


def _listed(c: Check, v, at: str) -> dict:
    o = c.obj(v, at)
    out = {"id": c.text(o, "id", f"{at}.id", (SLUG, "a lower-case id"))}
    c.text(o, "title", f"{at}.title")
    c.url(o, "url", f"{at}.url")

    def licence():
        lo = c.obj(o.get("licence", MISSING), f"{at}.licence")
        c.text(lo, "name", f"{at}.licence.name")
        c.url(lo, "url", f"{at}.licence.url")

    c.maybe(o, "licence", licence)
    c.maybe(o, "people", lambda: c.num(o, "people", f"{at}.people", True, 1))
    c.maybe(o, "reference", lambda: c.text(o, "reference", f"{at}.reference"))
    c.maybe(o, "doi", lambda: c.text(o, "doi", f"{at}.doi"))
    c.text(o, "why", f"{at}.why")
    return out


def check_task(raw, name: str, held: dict | None = None) -> dict | list[str]:
    """A task file; `held` maps each dataset id to its dataset file as check_dataset read it."""
    c = Check()
    o = c.obj(raw, "the file")
    tid = c.text(o, "id", "id", (SLUG, "a lower-case id"))
    if tid and tid != name:
        c.bad("id", f"should be {name}, the file’s name")
    if tid in TAKEN_TASKS:
        c.bad("id", f"is {tid}, which a page of the site already uses: choose another id and file name")
    _cut_short(c, o, "")
    for i, s in enumerate(c.list(o, "takes", "takes")):
        if not (isinstance(s, str) and s in SIGNALS):
            c.bad(f"takes[{i}]", f"should be one of {', '.join(SIGNALS)}")
    metric = _metric(c, o.get("metric", MISSING), "metric", True)
    if metric["better"] == "zero":
        c.bad("metric.better", "is zero, which can't rank: the task's metric is better higher or lower")
    also = [_metric(c, m, f"also[{i}]", False) for i, m in enumerate(c.list(o, "also", "also", empty=True, optional=True))]
    c.unique([metric["id"], *[m["id"] for m in also]], "metric and also")
    listed = [_listed(c, d, f"listed[{i}]") for i, d in enumerate(c.list(o, "listed", "listed", optional=True))]
    datasets = [_dataset(c, d, f"datasets[{i}]", held or {}) for i, d in enumerate(c.list(o, "datasets", "datasets", empty=bool(listed)))]
    c.unique([d["id"] for d in [*datasets, *listed]], "datasets and listed")
    c.text(o, "title", "title")
    c.text(o, "about", "about")
    c.one_of(o, "gives", "gives", OUTPUTS)
    c.one_of(o, "measure", "measure", OUTPUTS)
    if o.get("measure") in OUTPUTS and o.get("gives") in OUTPUTS and o["measure"] != o["gives"]:
        c.bad("measure", f"should be {o['gives']}, the same as gives")
    condition = c.one_of(o, "condition", "condition", CONDITIONS)
    if "score" in o and c.one_of(o, "score", "score", list(VIEWS)) == o["score"] and o.get("measure") not in VIEWS[o["score"]]:
        c.bad("score", f"is {o['score']}, which scores {' or '.join(VIEWS[o['score']])} answers, not {o.get('measure')}")
    if "at" in o:
        _grid(c, o["at"], "at", given=False)
    c.text(o, "unit", "unit")
    c.maybe(o, "status", lambda: c.text(o, "status", "status"))
    c.maybe(o, "note", lambda: c.text(o, "note", "note"))
    return c.errors or {"id": tid, "measure": o.get("measure"), "condition": condition, "metric": metric, "also": also,
                        "datasets": datasets, "listed": listed}


def check_algorithm(raw, name: str) -> dict | list[str]:
    c = Check()
    o = c.obj(raw, "the file")
    aid = c.text(o, "id", "id", (SLUG, "a lower-case id"))
    if aid and aid != name:
        c.bad("id", f"should be {name}, the file’s name")
    if aid in TAKEN_ALGORITHMS:
        c.bad("id", f"is {aid}, which a page of the site already uses: choose another id and file name")
    _cut_short(c, o, "")
    env = c.obj(o.get("env", MISSING), "env")
    debian = (APT.fullmatch, "a Debian package name")
    c.texts(env, "packages", "env.packages", (PIN.fullmatch, "an exact pin like numpy==2.5.5"), optional=False)
    c.texts(env, "apt", "env.apt", debian)
    c.texts(env, "runtime_apt", "env.runtime_apt", debian)
    c.texts(o, "trained_on", "trained_on", optional=False)
    for i, r in enumerate(c.list(o, "reported", "reported", empty=True)):
        ro = c.obj(r, f"reported[{i}]")
        c.text(ro, "metric", f"reported[{i}].metric")
        c.num(ro, "value", f"reported[{i}].value")
        c.text(ro, "on", f"reported[{i}].on")
        c.url(ro, "url", f"reported[{i}].url")
        if "task" in ro:
            c.text(ro, "task", f"reported[{i}].task")
    c.text(o, "title", "title")
    c.text(o, "about", "about")
    repo = c.url(o, "repo", "repo")
    commit = c.text(o, "commit", "commit", (HEX40, "a full 40-character commit"))
    c.text(o, "licence", "licence")
    for gone, why in (("task", "name what it answers under measures instead"), ("args", "the loader calls the function measures names")):
        if gone in o:
            c.bad(gone, f"has gone: {why}")
    measures = {}
    for k, v in c.obj(o.get("measures", MISSING), "measures").items():
        mo = c.obj(v, f"measures.{k}")
        if k not in OUTPUTS:
            c.bad(f"measures.{k}", f"is not a measure: it should be one of {', '.join(OUTPUTS)}")
        measures[k] = {"call": c.text(mo, "call", f"measures.{k}.call", (CALL, "module:function or file.py:function")),
                       "form": c.one_of(mo, "form", f"measures.{k}.form", FORMS)}
        if mo.get("classes") is not None and (k != "sleep-stages" or mo["classes"] not in (3, 4)):
            c.bad(f"measures.{k}.classes", CLASSES_SAY)
    if isinstance(o.get("measures"), dict) and not o["measures"]:
        c.bad("measures", "is empty: name a measure the algorithm answers")
    fits = c.maybe(o, "fits", lambda: c.obj(o.get("fits", MISSING), "fits")) or {}
    placement = c.texts(fits, "placement", "fits.placement", (lambda v: v in SITES, f"one of {', '.join(SITES)}"))
    c.maybe(fits, "rate_hz_min", lambda: c.num(fits, "rate_hz_min", "fits.rate_hz_min", least=0.001))
    c.texts(fits, "signals", "fits.signals", (lambda v: v in VIEW_SIGNALS, f"one of {', '.join(VIEW_SIGNALS)}"))
    c.text(o, "entry", "entry")
    c.text(env, "python", "env.python")
    build = c.texts(o, "build", "build", (lambda v: not re.search(r"[\r\n\\]", v), "a plain one-line command"))
    c.maybe(o, "version", lambda: c.text(o, "version", "version"))
    c.maybe(o, "counts", lambda: c.text(o, "counts", "counts"))
    fitted = c.maybe(o, "input_not_fitted", lambda: c.sentence(o, "input_not_fitted", "input_not_fitted"))
    unanswered = c.maybe(o, "unanswered", lambda: c.sentence(o, "unanswered", "unanswered"))
    handle = c.maybe(o, "submitted_by", lambda: c.text(o, "submitted_by", "submitted_by", (HANDLE, "a GitHub username, like octocat")))
    for k, v in (c.maybe(o, "limits", lambda: c.obj(o.get("limits", MISSING), "limits")) or {}).items():
        if not isinstance(v, (str, int, float)):
            c.bad(f"limits.{k}", "should be text or a number")
    if repo and repo_address(repo) == EXAMPLE["repo"]:
        c.bad("repo", "is the guide’s example address: give your own public repository")
    if commit == EXAMPLE["commit"]:
        c.bad("commit", "is the guide’s example commit: give the full hash of the commit you pushed")
    if handle == EXAMPLE["handle"]:
        c.bad("submitted_by", "is the guide’s example name: give your own GitHub username")
    c.maybe(o, "platform", lambda: c.one_of(o, "platform", "platform", ["linux/amd64", "linux/arm64"]))
    install = c.maybe(o, "install", lambda: c.one_of(o, "install", "install", ["repo", "pypi", "archive"])) or "repo"
    keep = c.texts(o, "keep", "keep", (lambda v: KEEP.fullmatch(v) and ".." not in v.split("/"), "a plain relative path"))
    fetched = c.texts(o, "fetch", "fetch", (lambda v: KEEP.fullmatch(v) and ".." not in v.split("/"), "a plain relative path"))
    if fetched and install != "archive":
        c.bad("fetch", "is only used by an archive install")
    if install == "archive":
        if repo and not GITHUB.fullmatch(repo):
            c.bad("repo", "should be a GitHub repository: an archive install needs one")
        if not keep:
            c.bad("keep", "should name the files to keep: an archive install copies only those")
    else:
        if build:
            c.bad("build", "is only run for an archive install")
        if keep:
            c.bad("keep", "is only used by an archive install")
    if o.get("entry") == PLAIN_ENTRY:
        named = PLAIN_CALL.match(measures.get("steps", {}).get("call") or "")
        if list(measures) != ["steps"] or not named or measures["steps"]["form"] != "simple":
            c.bad("measures", "should be steps: {call: src/<file>:count_steps, form: simple}, the file as keep names it")
        elif named[1] not in keep:
            c.bad("measures.steps.call", f"names {named[1]}, which keep doesn’t list: the run would find no such file")
    return c.errors or {"id": aid, "repo": repo, "measures": list(measures), "placement": placement, "input_not_fitted": fitted,
                        "unanswered": unanswered}


def check_device(raw, name: str, tasks: dict, algorithms: set[str], wearables: set[str] | None = None) -> dict | list[str]:
    """A closed device: where its own answer sits in a held dataset, and figures others measured, never ranked."""
    c = Check()
    o = c.obj(raw, "the file")
    did = c.text(o, "id", "id", (SLUG, "a lower-case id"))
    if did and did != name:
        c.bad("id", f"should be {name}, the file’s name")
    if did in TAKEN_ALGORITHMS:
        c.bad("id", f"is {did}, which a page of the site already uses: choose another id and file name")
    if did in algorithms:
        c.bad("id", f"is {did}, which an algorithm file already uses: choose another id and file name")
    _cut_short(c, o, "")
    for k in ("title", "maker", "about"):
        c.text(o, k, k)
    wearable = c.maybe(o, "wearable", lambda: c.text(o, "wearable", "wearable", (SLUG, "a wearable id")))
    if wearable and wearables is not None and wearable not in wearables:
        c.bad("wearable", f"names {wearable}, which has no wearables/{wearable}.yaml")

    def task_of(e: dict, at: str) -> str:
        t = c.text(e, "task", f"{at}.task", (SLUG, "a task id"))
        if t and t not in tasks:
            c.bad(f"{at}.task", f"names {t}, which has no task file that could be read")
        return t

    outputs = []
    for i, v in enumerate(c.list(o, "outputs", "outputs", empty=True)):
        at = f"outputs[{i}]"
        e = c.obj(v, at)
        task = task_of(e, at)
        dataset = c.text(e, "dataset", f"{at}.dataset")
        held = tasks.get(task)
        if held and dataset and (any(d["id"] == dataset and not d["download"] for d in held["datasets"]) or any(d["id"] == dataset for d in held["listed"])):
            c.bad(f"{at}.dataset", f"names {dataset}, which the task does not hold")
        elif held and dataset and not any(d["id"] == dataset for d in held["datasets"]):
            c.bad(f"{at}.dataset", f"names {dataset}, which is not one of the task’s datasets")
        for k in ("source", "made_by", "how"):
            c.text(e, k, f"{at}.{k}")
        c.flag(e, "trained_here", f"{at}.trained_here")
        outputs.append({"task": task, "dataset": dataset})
    c.unique([f"{x['task']} and {x['dataset']}" if x["task"] and x["dataset"] else "" for x in outputs], "outputs")
    measured = c.list(o, "measured", "measured", empty=True)
    studies = []
    for i, v in enumerate(measured):
        at = f"measured[{i}]"
        e = c.obj(v, at)
        task = task_of(e, at)
        held = tasks.get(task)
        model = c.text(e, "model", f"{at}.model")
        c.maybe(e, "placement", lambda e=e, at=at: c.one_of(e, "placement", f"{at}.placement", SITES))
        c.one_of(e, "condition", f"{at}.condition", CONDITIONS)
        c.num(e, "people", f"{at}.people", True, 20)
        for k in ("who", "reference", "obtained"):
            c.text(e, k, f"{at}.{k}")
        cite = c.text(e, "cite", f"{at}.cite")
        studies.append(f"{task}, {model} and {cite}" if task and model and cite else "")
        c.url(e, "url", f"{at}.url")
        for k in ("funded_by", "maker_ties"):
            c.text(e, k, f"{at}.{k}")
        metrics = []
        for j, f in enumerate(c.list(e, "figures", f"{at}.figures")):
            fo = c.obj(f, f"{at}.figures[{j}]")
            metric = c.text(fo, "metric", f"{at}.figures[{j}].metric")
            if held and metric and not any(m["id"] == metric for m in [held["metric"], *held["also"]]):
                c.bad(f"{at}.figures[{j}].metric", "is not a metric the task names")
            c.num(fo, "value", f"{at}.figures[{j}].value")
            metrics.append(metric)
        c.unique(metrics, f"{at}.figures")
        c.maybe(e, "note", lambda e=e, at=at: c.text(e, "note", f"{at}.note"))
    c.unique(studies, "measured")
    if isinstance(o.get("outputs"), list) and isinstance(o.get("measured"), list) and not outputs and not measured:
        c.bad("outputs and measured", "are both empty: a device needs one or the other")
    return c.errors or {"id": did, "outputs": outputs}


def repo_address(repo: str) -> str:
    a = re.sub(r"^www\.", "", re.sub(r"^https?://", "", repo.strip(SPACE).lower()))
    return re.sub(r"(\.git)?/*$", "", a)


def _real_time(t: str) -> bool:
    y, mo, d, h, mi, s = (int(x) for x in ISO.match(t).groups())
    return 1 <= mo <= 12 and 1 <= d <= 31 and h <= 24 and mi <= 59 and s <= 59 and (h < 24 or mi == s == 0)


def check_result(raw, task_id: str, name: str, task: dict | None, algorithm: dict | None, device: dict | None = None) -> dict | list[str]:
    """A result, checked as the algorithm's its name names, else as the device's."""
    c = Check()
    o = c.obj(raw, "the file")
    if not task:
        c.bad("its folder", f"names {task_id}, which has no task file that could be read")
    device = None if algorithm else device
    if not algorithm and not device:
        c.bad("its name", f"names {name}, which has no algorithm or device file that could be read")
    elif algorithm and task and task["measure"] not in algorithm["measures"]:
        c.bad("its folder", f"names {task_id}, whose measure {task['measure']} is none the algorithm’s measures name")
    elif device and not any(x["task"] == task_id for x in device["outputs"]):
        c.bad("its folder", f"names {task_id}, but the device has no output on that task")
    t = c.text(o, "task", "task")
    if t and t != task_id:
        c.bad("task", f"should be {task_id}, its folder’s name")
    if device:
        if "algorithm" in o:
            c.bad("algorithm", "should be left out: this result is a device’s")
        ran_id = c.text(c.obj(o.get("device", MISSING), "device"), "id", "device.id")
        if ran_id and ran_id != name:
            c.bad("device.id", f"should be {name}, the file’s name")
    else:
        a = c.obj(o.get("algorithm", MISSING), "algorithm")
        ran_id, ran_repo = c.text(a, "id", "algorithm.id"), c.url(a, "repo", "algorithm.repo")
        c.text(a, "commit", "algorithm.commit", (HEX40, "a full 40-character commit"))
        if ran_id and ran_id != name:
            c.bad("algorithm.id", f"should be {name}, the file’s name")
        if algorithm and ran_repo and repo_address(ran_repo) != repo_address(algorithm["repo"]):
            c.bad("algorithm.repo", f"should be {algorithm['repo']}, as the algorithm file says")
    if o.get("by") != "selftrials":
        c.bad("by", "should be selftrials: only runs selftrials made are shown")
    status = c.one_of(o, "status", "status", ["ok", "failed"])
    if status == "failed":
        if re.search(r"[\r\n]", c.text(o, "error", "error")):
            c.bad("error", "should be one line")
    elif o.get("error") is not None:
        c.bad("error", "should be null when status is ok")
    ran_at = c.text(o, "ran_at", "ran_at", (ISO, "a UTC time like 2026-12-06T21:00:00Z"))
    if ran_at and not _real_time(ran_at):
        c.bad("ran_at", "is not a real time")
    runner = c.obj(o.get("runner", MISSING), "runner")
    metrics = [task["metric"], *task["also"]] if task else []
    ids, misses = [], 0
    for i, d in enumerate(c.list(o, "datasets", "datasets", empty=True)):
        at = f"datasets[{i}]"
        do = c.obj(d, at)
        did = c.text(do, "id", f"{at}.id")
        ids.append(did)
        if task and did and not any(x["id"] == did for x in task["datasets"]):
            c.bad(f"{at}.id", f"names {did}, which is not one of the task’s datasets")
        elif device and did and not any(x["task"] == task_id and x["dataset"] == did for x in device["outputs"]):
            c.bad(f"{at}.id", f"names {did}, which the device file gives no output for")
        m = c.obj(do.get("metrics", MISSING), f"{at}.metrics")
        if task and task["metric"]["id"] not in m:
            c.bad(f"{at}.metrics.{task['metric']['id']}", "is missing: it is the task’s metric")
        for k, v in m.items():
            mat = f"{at}.metrics.{k}"
            if task and not any(x["id"] == k for x in metrics):
                c.bad(mat, "is not a metric the task names")
            iv = c.obj(v, mat)
            val, lo, hi = c.num(iv, "value", f"{mat}.value"), c.num(iv, "low", f"{mat}.low"), c.num(iv, "high", f"{mat}.high")
            if all(math.isfinite(x) for x in (lo, val, hi)) and not (lo <= val <= hi):
                c.bad(mat, "should have low ≤ value ≤ high")
        c.text(do, "digest", f"{at}.digest", (DIGEST, "sha256: and 64 hex characters"))
        people, total = c.num(do, "people", f"{at}.people", True, 1), c.num(do, "total", f"{at}.total", True, 1)
        missed = c.list(do, "missed", f"{at}.missed", empty=True)
        _missed(c, missed, f"{at}.missed")
        if device and missed:
            c.bad(f"{at}.missed", "should be empty: a device’s answer has to cover everyone scored")
        misses += len(missed)
        if math.isfinite(people) and math.isfinite(total) and people + len(missed) != total:
            c.bad(f"{at}.total", "should be the people scored and the people missed together")
        c.num(do, "units", f"{at}.units", True, 1)
        listed = next((x.get("devices") or [] for x in task["datasets"] if x["id"] == did), []) if task else []
        ranked = c.maybe(do, "device", lambda: c.text(do, "device", f"{at}.device"))
        if ranked and listed and ranked != listed[0]:
            c.bad(f"{at}.device", f"should be {listed[0]}, the first device the task’s entry lists")
        elif ranked and not listed and task:
            c.bad(f"{at}.device", "should be left out: the task’s entry lists no devices")
        elif not ranked and listed and algorithm:
            c.bad(f"{at}.device", f"is missing: the task’s entry lists devices, and {listed[0]} is ranked")
        split = do.get("splits") is not None
        if split:
            _splits(c, do["splits"], f"{at}.splits", metrics, algorithm, listed if ranked else None)
        worn = do.get("placement")
        if worn is not None and c.one_of(do, "placement", f"{at}.placement", [*SITES, "mixed"]) == worn:
            if ranked and worn == "mixed":
                c.bad(f"{at}.placement", "should be the ranked device’s placement: the entry names its device")
            elif not ranked and (worn == "mixed") != split:
                c.bad(f"{at}.placement", "should be mixed exactly when the entry has splits")
        elif worn is None and split and not ranked:
            c.bad(f"{at}.placement", "is missing: an entry with splits says placement mixed")
    c.unique(ids, "datasets")
    failed = []
    for i, f in enumerate(c.list(o, "failed", "failed", optional=True)):
        at = f"failed[{i}]"
        fo = c.obj(f, at)
        fid = c.text(fo, "id", f"{at}.id")
        failed.append(fid)
        if task and fid and not any(x["id"] == fid and x.get("download") for x in task["datasets"]):
            c.bad(f"{at}.id", f"names {fid}, which is not one of the task’s held datasets")
        elif fid and fid in ids:
            c.bad(f"{at}.id", f"names {fid}, which also has scores in datasets")
        if re.search(r"[\r\n]", c.text(fo, "error", f"{at}.error")):
            c.bad(f"{at}.error", "should be one line")
        c.maybe(fo, "image", lambda fo=fo, at=at: c.text(fo, "image", f"{at}.image", (DIGEST, "sha256: and 64 hex characters")))
    c.unique(failed, "failed")
    if device and "failed" in o:
        c.bad("failed", "should be left out: a device’s answer is read from the dataset, so it fails nowhere")
    elif status == "failed" and "failed" in o:
        c.bad("failed", "should be left out of a failed run, whose error says why")
    if algorithm and misses and not algorithm["unanswered"]:
        c.bad("datasets", "miss people, and the algorithm file has no unanswered sentence saying why")
    if algorithm and status == "ok" and not misses and algorithm["unanswered"]:
        c.bad("datasets", "miss no one, so the algorithm file’s unanswered sentence should go")
    if status == "failed" and ids:
        c.bad("datasets", "should be empty for a failed run")
    if status == "ok" and not ids:
        c.bad("datasets", "is empty for a run that finished")
    c.num(o, "seconds", "seconds", False, 0)
    c.text(runner, "version", "runner.version")
    if not device:
        c.text(runner, "image", "runner.image", (DIGEST, "sha256: and 64 hex characters"))
    elif "image" in runner:
        c.bad("runner.image", "should be left out: a device’s answer is read from the dataset, with no image")

    def interval():
        iv = c.obj(o.get("interval", MISSING), "interval")
        level = c.num(iv, "level", "interval.level")
        if math.isfinite(level) and level != 0.95:
            c.bad("interval.level", "should be 0.95: the pages show 95% intervals")
        c.text(iv, "method", "interval.method")
        c.num(iv, "draws", "interval.draws", True, 1)
        c.num(iv, "seed", "interval.seed", True)

    c.maybe(o, "interval", interval)
    return c.errors or {"status": status}


def _missed(c: Check, missed: list, at: str) -> None:
    people = []
    for j, mi in enumerate(missed):
        mo = c.obj(mi, f"{at}[{j}]")
        people.append(c.text(mo, "person", f"{at}[{j}].person"))
        if re.search(r"[\r\n]", c.text(mo, "reason", f"{at}[{j}].reason")):
            c.bad(f"{at}[{j}].reason", "should be one line")
    c.unique(people, at)


# The splits a result entry may carry, and the keys each takes; a placement split is keyed by site.
SPLITS = {"placement": None, "side": ("left", "right"), "dominant": ("yes", "no"), "devices": None}


def _splits(c: Check, v, at: str, metrics: list[dict], algorithm: dict | None, devices: list[str] | None) -> None:
    """A dataset's figure again per placement its devices were worn at, or, where the entry names its ranked device
    (`devices` is then the task entry's list), per side or hand, each pair with the difference over people who had both."""
    o = c.obj(v, at)
    for k in o:
        if k not in SPLITS:
            c.bad(f"{at}.{k}", "is not a split: the splits are placement, side, dominant and devices")
        elif k != "placement" and devices is None:
            c.bad(f"{at}.{k}", "should be left out: a split by side or hand needs the entry to name its device")
    if not any(k in o for k in SPLITS):
        c.bad(f"{at}.placement", "is missing")
    for kind, keys in SPLITS.items():
        if kind not in o:
            continue
        parts = c.obj(o[kind], f"{at}.{kind}")
        named = [k for k in parts if k != "paired"]
        if isinstance(o[kind], dict) and len(named) < 2:
            c.bad(f"{at}.{kind}", "should name two placements or more: a split appears only when the devices span more than one"
                  if kind == "placement" else "should name two devices" if kind == "devices" else f"should name both {keys[0]} and {keys[1]}")
        for key in named:
            sat = f"{at}.{kind}.{key}"
            if kind == "placement" and key not in SITES and key != "unknown":
                c.bad(sat, f"is not a placement: it should be one of {', '.join(SITES)} or unknown")
            elif kind == "devices" and devices is not None and key not in devices:
                c.bad(sat, "is not a device the task’s entry lists")
            elif keys is not None and key not in keys:
                c.bad(sat, f"is not a {kind} split: it should be {keys[0]} or {keys[1]}")
            _split_part(c, parts[key], sat, metrics, algorithm, devices, key if kind == "placement" else None, kind in ("side", "devices"))
        if "paired" in parts:
            _paired(c, parts["paired"], f"{at}.{kind}.paired", named, metrics)


def _split_part(c: Check, v, sat: str, metrics: list[dict], algorithm: dict | None, devices: list[str] | None,
                site: str | None, needs_device: bool) -> None:
    so = c.obj(v, sat)
    if "device" in so or needs_device:
        dev = c.text(so, "device", f"{sat}.device")
        if dev and devices is None:
            c.bad(f"{sat}.device", "should be left out: the entry names no device")
        elif dev and dev not in devices:
            c.bad(f"{sat}.device", f"names {dev}, which the task’s entry does not list")
    if "error" in so:
        if re.search(r"[\r\n]", c.text(so, "error", f"{sat}.error")):
            c.bad(f"{sat}.error", "should be one line")
        for k in ("people", "total", "missed", "metrics"):
            if k in so:
                c.bad(f"{sat}.{k}", "should be left out: a device whose run failed has no scores")
        return
    people, total = c.num(so, "people", f"{sat}.people", True, 0), c.num(so, "total", f"{sat}.total", True, 1)
    missed = c.list(so, "missed", f"{sat}.missed", empty=True)
    _missed(c, missed, f"{sat}.missed")
    if math.isfinite(people) and math.isfinite(total) and people + len(missed) != total:
        c.bad(f"{sat}.total", "should be the people scored and the people missed together")
    _named_intervals(c, so.get("metrics", MISSING), f"{sat}.metrics", metrics)
    if "outside_fits" in so:
        if so["outside_fits"] is not True:
            c.bad(f"{sat}.outside_fits", "should be true, or left out")
        elif site is None:
            c.bad(f"{sat}.outside_fits", "should be left out: only a placement can fall outside an algorithm’s fits")
        elif algorithm is None:
            c.bad(f"{sat}.outside_fits", "should be left out: a device has no fits")
        elif not algorithm["placement"]:
            c.bad(f"{sat}.outside_fits", "should be left out: the algorithm names no placement it fits")
        elif site in algorithm["placement"]:
            c.bad(f"{sat}.outside_fits", f"should be left out: the algorithm’s fits name {site}")


def _paired(c: Check, v, at: str, named: list[str], metrics: list[dict]) -> None:
    """The second of two figures less the first, on the people who had both: `of` says which, as "<b> - <a>"."""
    po = c.obj(v, at)
    of = c.text(po, "of", f"{at}.of")
    two = of.split(" - ") if of else []
    if of and not (len(two) == 2 and two[0] != two[1] and all(k in named for k in two)):
        c.bad(f"{at}.of", f"should be two of {', '.join(named)} as \"<b> - <a>\"")
    c.num(po, "people", f"{at}.people", True, 1)
    _named_intervals(c, po.get("metrics", MISSING), f"{at}.metrics", metrics)


def _named_intervals(c: Check, v, at: str, metrics: list[dict]) -> None:
    for k, mv in c.obj(v, at).items():
        if metrics and not any(x["id"] == k for x in metrics):
            c.bad(f"{at}.{k}", "is not a metric the task names")
        iv = c.obj(mv, f"{at}.{k}")
        val, lo, hi = (c.num(iv, x, f"{at}.{k}.{x}") for x in ("value", "low", "high"))
        if all(math.isfinite(x) for x in (lo, val, hi)) and not (lo <= val <= hi):
            c.bad(f"{at}.{k}", "should have low ≤ value ≤ high")


def _load(path: Path):
    try:
        text = path.read_text(encoding="utf-8")
        if ODD.search(text):
            return {"error": "could not be read: it holds a control or zero-width character, which YAML readers disagree on"}
        return {"raw": json.loads(text, parse_constant=_no_constants) if path.suffix == ".json" else yaml.load(text, Loader=_Yaml12)}
    except Exception as e:  # noqa: BLE001 - any unreadable file is a problem to report, never a crash
        return {"error": f"could not be read: {str(e).splitlines()[0] if str(e) else type(e).__name__}"}


def check_bench(bench: Path) -> list[dict]:
    """Every file left out of bench/ and every reason, in the order the site's reader lists them."""
    problems: list[dict] = []

    def read(sub: str, f: str, check):
        loaded = _load(bench / sub / f)
        r = [loaded["error"]] if "error" in loaded else check(loaded["raw"])
        if isinstance(r, list):
            problems.append({"file": f"{sub}/{f}", "reasons": r})
            return None
        return r

    def files(d: Path, ext: str) -> list[str]:
        return sorted(p.name for p in d.iterdir() if p.name.endswith(ext)) if d.is_dir() else []

    held = {}
    for f in files(bench / "datasets", ".yaml"):
        d = read("datasets", f, lambda raw, f=f: check_dataset(raw, f[:-5]))
        if d:
            held[d["id"]] = d
    tasks = {}
    for f in files(bench / "tasks", ".yaml"):
        t = read("tasks", f, lambda raw, f=f: check_task(raw, f[:-5], held))
        if t:
            tasks[t["id"]] = t
    algorithms = {}
    for f in files(bench / "algorithms", ".yaml"):
        a = read("algorithms", f, lambda raw, f=f: check_algorithm(raw, f[:-5]))
        if a:
            algorithms[a["id"]] = a
    devices = {}
    worn = {p.stem for p in (bench.parent / "wearables").glob("*.yaml")} if (bench.parent / "wearables").is_dir() else None
    for f in files(bench / "devices", ".yaml"):
        d = read("devices", f, lambda raw, f=f: check_device(raw, f[:-5], tasks, set(algorithms), worn))
        if d:
            devices[d["id"]] = d
    results = bench / "results"
    for task_id in sorted(d.name for d in results.iterdir() if d.is_dir()) if results.is_dir() else []:
        for f in files(results / task_id, ".json"):
            n = f[:-5]
            read(f"results/{task_id}", f, lambda raw, n=n, t=task_id: check_result(raw, t, n, tasks.get(t), algorithms.get(n), devices.get(n)))
    return problems


def report(bench: Path, as_json: bool = False, say=print) -> int:
    """Prints every problem (as JSON with `as_json`); 1 when any file was left out, else 0."""
    problems = check_bench(bench)
    if as_json:
        say(json.dumps(problems, ensure_ascii=False, indent=1))
    else:
        for p in problems:
            say(f"{p['file']}:")
            for r in p["reasons"]:
                say(f"  {r}")
        counts = {d: len(list((bench / d).glob("*.yaml"))) for d in ("datasets", "tasks", "algorithms", "devices")}
        results = len(list((bench / "results").glob("*/*.json")))
        devices = f"{counts['devices']} device{'' if counts['devices'] == 1 else 's'}"
        say(f"{counts['tasks']} tasks, {counts['datasets']} datasets, {counts['algorithms']} algorithms, {devices}, {results} results: "
            + (f"{len(problems)} file{'' if len(problems) == 1 else 's'} left out." if problems else "every file checks out."))
    return 1 if problems else 0
