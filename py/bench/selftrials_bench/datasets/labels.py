"""Labels from recordings: a task's measure read off each person's reference stream on the task's grid, and kept only
where the coverage rules the dataset fixed before any score was seen say the entry is covered. One builder serves every
dataset; what differs between them is data, a `Rule` beside each converter.

The grid is the task's (`at:` in the task file, built by bodydata.measures.grid_for) or, for a dataset that fixes its
own, the reference stream's rows (`at: given`): PPG-DaLiA's label windows, Walch's scored stretches, Neudorfer's
paired seconds. Times are whole microseconds throughout, so every comparison is exact."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..files import Refused, time_key

GAP_US = 500_000  # a longer stretch between two stamped samples is a gap
MIN_BEATS, RR_MIN_MS, RR_MAX_MS, RR_SPREAD = 4, 250, 2000, 0.30
FEW_BEATS, OUT_OF_RANGE, IRREGULAR = "too few beats", "an interval out of range", "an irregular interval"
NO_REFERENCE, UNSCORED = "no reference value", "unscored by the reference"
APNEAS = ("apnea-obstructive", "apnea-central", "apnea-mixed", "hypopnea")  # what an apnea-hypopnea index counts
UNDER_LEAST = "under the reference's least value"
CONTRASTED = {"rest": 0.0, "stress-task": 1.0, "free-living": 2.0}  # rest 0, task 1, an everyday day 2 (only rated)
NOT_CONTRASTED = "neither a stress task nor rest"
NOT_AN_ACTIVITY = "not one of the measure's activities"
MET_KCAL_KG_H = 1.0  # one MET as 1 kcal per kg per hour, the Compendium of Physical Activities' equivalence
ACTIVE_METS = 3.0  # moderate or harder from 3 METs (Ainsworth 2011)


@dataclass(frozen=True)
class Keep:
    """An entry is kept only where `stream` covers it. `gaps`: its good samples reach both ends of the entry with no
    gap over half a second touching it. `half-median`: the entry holds at least half the median count of samples per
    entry; an entry that fails it is taken off the grid itself, so no algorithm is asked about it. `spans`: the entry
    lies wholly inside one of the stream's spans. `when_held`: a recording without the stream is not held to it."""

    stream: str
    rule: str
    why: str
    when_held: bool = False


@dataclass(frozen=True)
class Rule:
    """How one dataset's labels for one measure are read. `reference` is the stream id the labels come from; `given`
    makes its rows the grid; `answers` names the as-sold kind whose rows are each device's own grid (labels then go in
    labels/<device>/); `digits` is how a number is written (None: as given); `keys` is `origin` (seconds from the
    session's start) or `unix` (seconds since 1970 on the recording's clock); `words` makes a sleep-stage reference
    give each stage as its index in `words`, written as the word, in place of asleep or awake; `record` is the
    types.yaml type a `record` reference's rows are read by; `least` leaves out an entry whose reference value is
    under it (OxWalk's cadence scores minutes of walking only, and the algorithm still answers every minute); `rating`
    is a rating stream whose row stamped inside an entry is written after its label (a stress task's own ratings);
    `asleep` is a sleep-stage stream whose scored stretches other than wake are the hours an event index is over."""

    measure: str
    reference: str
    given: bool = False
    keep: tuple[Keep, ...] = ()
    digits: int | None = 4
    keys: str = "origin"
    answers: str | None = None
    words: tuple[str, ...] | None = None
    record: str | None = None
    least: float | None = None
    rating: str | None = None
    within: str | None = None
    relabel: tuple[tuple[str, str], ...] = ()
    asleep: str | None = None


@dataclass
class Built:
    """One person's labels (one device's, for a rule with `answers`): every grid entry, its value where scored, and
    why each other entry was left out."""

    pid: str
    device: str | None
    t_us: np.ndarray
    end_us: np.ndarray
    keys: list[str]
    value: np.ndarray
    why: list[str | None]
    asked: np.ndarray = field(default=None)  # entries an algorithm answers (half-median takes some off the grid)
    rating: np.ndarray | None = None  # each entry's own rating, NaN where it has none, for a rule with `rating`

    @property
    def scored(self) -> np.ndarray:
        return np.array([w is None for w in self.why], bool)

    def reasons(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for w in self.why:
            if w is not None:
                out[w] = out.get(w, 0) + 1
        return out


def us(text: str) -> int:
    from bodydata.measures import _us

    return _us(text)


def rows(rec, sid: str, only_ok: bool = True) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """A stream's stamps (whole microseconds since 1970), its other columns, and which rows its status marks good."""
    entry, table = rec.entry(sid), rec.table(sid)
    t = table["t"].cast("int64").to_numpy()
    ok = np.isin(table["status"].to_numpy(), entry["status_ok"]) if "status_ok" in entry else np.ones(len(t), bool)
    cols = {c: table[c].to_numpy(zero_copy_only=False) for c in table.column_names if c not in ("t", "status")}
    if only_ok:
        return t[ok], {c: v[ok] for c, v in cols.items()}, ok[ok]
    return t, cols, ok


def spans_of(rec, sid: str, only_ok: bool = True) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """What each row of a stream covers: a span's own end, or a grain stamped at its start or its end."""
    entry = rec.entry(sid)
    t, cols, ok = rows(rec, sid, only_ok)
    if "end" in cols:
        return t, cols.pop("end").astype("datetime64[us]").astype(np.int64), cols, ok
    if entry.get("grain_s") is None:
        raise Refused(f"{rec.id}: {sid} has rows at moments, not spans, so it can't give a grid")
    g = int(round(float(entry["grain_s"]) * 1e6))
    return (t, t + g, cols, ok) if entry.get("stamp") == "start" else (t - g, t, cols, ok)


def grid(rec, rule: Rule, at: dict | str | None, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The grid's entries as [start, end) in whole microseconds since 1970."""
    if rule.answers:
        sid = next((s["id"] for s in rec.streams(device=device, kind=rule.answers) if s["made_by"]["kind"] == "as-sold"), None)
        a, b, _, _ = spans_of(rec, sid, only_ok=False)
        return a, b
    if rule.given and rule.within:
        return runs_within(rec, rule)
    if rule.given:
        a, b, _, _ = spans_of(rec, rule.reference)
        return a, b
    from bodydata.measures import grid_for

    if not isinstance(at, dict):
        raise Refused(f"{rec.id}: the task names no grid (at:) and the dataset gives none")
    g = grid_for(rec, at)
    origin = us(rec.description["session"]["start"])
    return origin + np.round(g.t * 1e6).astype(np.int64), origin + np.round(g.end * 1e6).astype(np.int64)


def runs_within(rec, rule: Rule) -> tuple[np.ndarray, np.ndarray]:
    """The reference's rows grouped into runs laid end to end inside one span of `rule.within`, each run one entry."""
    a, b, _, _ = spans_of(rec, rule.reference)
    sa, sb, _, _ = spans_of(rec, rule.within)
    held = [int(np.flatnonzero((sa <= x) & (sb >= y))[0]) if np.any((sa <= x) & (sb >= y)) else -1
            for x, y in zip(a.tolist(), b.tolist())]
    starts, ends, last = [], [], -1
    for x, y, h in sorted(zip(a.tolist(), b.tolist(), held)):
        if h < 0:
            continue
        if starts and ends[-1] == x and last == h:
            ends[-1] = y
        else:
            starts.append(x)
            ends.append(y)
        last = h
    return np.array(starts, np.int64), np.array(ends, np.int64)


def active_minutes(rec, rule: Rule, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per entry, its reference minutes at ACTIVE_METS or more for the person's own mass; refused without a mass."""
    mass = (rec.description.get("person") or {}).get("mass_kg")
    if not mass:
        raise Refused(f"{rec.id}: active minutes need the person's mass, which the recording doesn't give")
    a, b, cols, _ = spans_of(rec, rule.reference)
    per_min = cols["value"].astype(float) * 6e7 / (b - a)
    active = per_min >= ACTIVE_METS * MET_KCAL_KG_H * float(mass) / 60
    value = np.array([float(active[(a >= s) & (b <= e)].sum()) for s, e in zip(starts.tolist(), ends.tolist())])
    return value, [None] * len(starts)


def activity_labels(rec, rule: Rule, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per entry, the activity of the condition span wholly holding it, as its index in `rule.words`."""
    a, b, cols, _ = spans_of(rec, rule.reference)
    names = dict(rule.relabel)
    value, why = np.full(len(starts), np.nan), [NO_REFERENCE] * len(starts)
    for k, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        inside = np.flatnonzero((a <= s) & (b >= e))
        if len(inside):
            i = inside[0]
            c = names.get(str(cols["words"][i]), str(cols["condition"][i]))
            value[k], why[k] = (float(rule.words.index(c)), None) if c in rule.words else (np.nan, NOT_AN_ACTIVITY)
    return value, why


def hr_from_beats(beats: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per window: the mean of the instantaneous heart rates, 60 000 / RR in milliseconds, of the beats stamped inside
    it, each against the beat before it. Left out: fewer than MIN_BEATS such beats, an interval outside RR_MIN_MS to
    RR_MAX_MS, or one more than RR_SPREAD from the window's median interval."""
    hr, why = np.full(len(starts), np.nan), [None] * len(starts)
    rr = np.diff(beats) / 1000.0
    lo, hi = np.searchsorted(beats, starts, "left"), np.searchsorted(beats, ends, "left")
    for k, (a, b) in enumerate(zip(np.maximum(lo, 1), hi)):
        iv = rr[a - 1:b - 1] if b > a else rr[:0]
        if len(iv) < MIN_BEATS:
            why[k] = FEW_BEATS
        elif np.any((iv < RR_MIN_MS) | (iv > RR_MAX_MS)):
            why[k] = OUT_OF_RANGE
        elif np.any(np.abs(iv - np.median(iv)) > RR_SPREAD * np.median(iv)):
            why[k] = IRREGULAR
        else:
            hr[k] = np.mean(60000.0 / iv)
    return hr, why


def reference_values(rec, rule: Rule, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """The measure read off the reference stream on each entry, or why there is none, by the stream's kind."""
    from bodydata.recording import collapse

    if rule.measure == "training-load":
        from ..training_load import reference
        return reference(rec, rule, starts, ends)
    kind = rec.entry(rule.reference)["kind"]
    if kind == "beat-intervals":
        t, cols, _ = rows(rec, rule.reference)
        if not len(t):
            return np.full(len(starts), np.nan), [FEW_BEATS] * len(starts)
        beats = np.concatenate([[t[0] - int(round(cols["ms"][0] * 1000))], t])
        return hr_from_beats(beats, starts, ends)
    if kind == "record":
        return record_values(rec, rule, starts, ends)
    if kind == "respiratory-event":
        return event_rates(rec, rule, starts, ends)
    if kind == "rhythm":
        return af_windows(rec, rule, starts, ends)
    if kind == "condition" and rule.measure == "activity":
        return activity_labels(rec, rule, starts, ends)
    if kind == "condition":
        return contrast_values(rec, rule, starts, ends)
    if kind == "energy" and rule.measure == "active-minutes":
        return active_minutes(rec, rule, starts, ends)
    if kind == "step-events":
        t, _, _ = rows(rec, rule.reference)
        n = (np.searchsorted(t, ends, "left") - np.searchsorted(t, starts, "left")).astype(float)
        return (n * 60e6 / (ends - starts) if rule.measure == "cadence" else n), [None] * len(starts)
    a, b, cols, _ = spans_of(rec, rule.reference)
    value, why = np.full(len(starts), np.nan), [NO_REFERENCE] * len(starts)
    if kind == "steps":
        for k, (s, e) in enumerate(zip(starts, ends)):
            inside = (a >= s) & (b <= e)
            if inside.any():
                value[k], why[k] = cols["value"][inside].sum(), None
        return value, why
    at = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(a, b))}
    for k, span in enumerate(zip(starts.tolist(), ends.tolist())):
        i = at.get(span)
        if i is None:
            continue
        if kind == "sleep-stage" and rule.words:
            stage = collapse(cols["stage"][i])
            value[k], why[k] = (float(rule.words.index(stage)), None) if stage in rule.words else (np.nan, UNSCORED)
        elif kind == "sleep-stage":
            stage = collapse(cols["stage"][i])
            value[k], why[k] = (np.nan, UNSCORED) if stage == "unknown" else (float(stage != "wake"), None)
        else:
            value[k], why[k] = cols["value"][i], None
    return value, why


def record_values(rec, rule: Rule, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per entry, the one row of the rule's record type stamped inside it; two such rows in one entry are refused,
    since nothing says which the reference meant."""
    t, cols, _ = rows(rec, rule.reference)
    mine = cols["type"] == rule.record
    t, v = t[mine], cols["value"][mine].astype(float)
    value, why = np.full(len(starts), np.nan), [NO_REFERENCE] * len(starts)
    for k, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        inside = np.flatnonzero((t >= s) & (t < e))
        if len(inside) > 1:
            raise Refused(f"{rec.id}: {rule.reference} holds {len(inside)} {rule.record} rows in one entry")
        if len(inside):
            value[k], why[k] = v[inside[0]], None
    return value, why


def event_rates(rec, rule: Rule, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per entry, the apneas and hypopneas starting inside it per hour of it. With `asleep` the hours are the scored
    stretches of sleep inside it, as a polysomnogram's index is; with no EEG nothing says when the person slept, so the
    hours are the whole entry's, as a polygraphy's index over recording time is."""
    t, _, cols, _ = spans_of(rec, rule.reference)
    t = np.sort(t[np.isin(cols["event"], APNEAS)])
    n = np.searchsorted(t, ends, "left") - np.searchsorted(t, starts, "left")
    if not rule.asleep:
        return n / ((ends - starts) / 3.6e9), [None] * len(starts)
    from bodydata.recording import collapse

    a, b, sc, _ = spans_of(rec, rule.asleep)
    slept = np.array([collapse(x) not in ("wake", "unknown") for x in sc["stage"]], bool)
    hours = np.array([np.clip(np.minimum(b, e) - np.maximum(a, s), 0, None)[slept].sum() / 3.6e9 for s, e in zip(starts, ends)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hours > 0, n / hours, np.nan), [None if h > 0 else NO_REFERENCE for h in hours]


def af_windows(rec, rule: Rule, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per entry, 1 where the annotators' atrial fibrillation covers more than half of it, else 0. An entry of which
    half or less lies in a rhythm they named (not noise, not unknown, not before their first label) is unscored."""
    from bodydata.recording import RHYTHMS

    a, b, cols, _ = spans_of(rec, rule.reference)
    kind = np.array([RHYTHMS[r] for r in cols["rhythm"]])
    af, known = np.zeros(len(starts)), np.zeros(len(starts))
    for x, y, k in zip(a.tolist(), b.tolist(), kind):
        lo, hi = np.searchsorted(ends, x, "right"), np.searchsorted(starts, y, "left")
        part = np.clip(np.minimum(ends[lo:hi], y) - np.maximum(starts[lo:hi], x), 0, None)
        known[lo:hi] += part * (k != "unreadable")
        af[lo:hi] += part * (k == "af")
    width = ends - starts
    scored = 2 * known > width
    return np.where(scored, (2 * af > width).astype(float), np.nan), [None if s else UNSCORED for s in scored]


def contrast_values(rec, rule: Rule, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Per entry, 1 inside a stress-task span and 0 inside a rest span, from the condition span wholly holding it."""
    a, b, cols, _ = spans_of(rec, rule.reference)
    value, why = np.full(len(starts), np.nan), [NO_REFERENCE] * len(starts)
    for k, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        inside = np.flatnonzero((a <= s) & (b >= e))
        if len(inside):
            c = str(cols["condition"][inside[0]])
            value[k], why[k] = (CONTRASTED[c], None) if c in CONTRASTED else (np.nan, NOT_CONTRASTED)
    return value, why


def ratings(rec, rule: Rule, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Per entry, the one rating stamped inside it, NaN where there is none; two in one entry are refused."""
    t, cols, _ = rows(rec, rule.rating)
    out = np.full(len(starts), np.nan)
    for k, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        inside = np.flatnonzero((t >= s) & (t < e))
        if len(inside) > 1:
            raise Refused(f"{rec.id}: {rule.rating} holds {len(inside)} ratings in one entry")
        if len(inside):
            out[k] = float(cols["value"][inside[0]])
    return out


def covered(t: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Whether samples stamped at `t` cover each entry: from before its start to after its end, no gap over GAP_US."""
    if not len(t):
        return np.zeros(len(starts), bool)
    out = (starts >= t[0]) & (ends <= t[-1])
    for k in np.flatnonzero(np.diff(t) > GAP_US):
        out &= ~((t[k] < ends) & (t[k + 1] > starts))
    return out


def enough(t: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Whether each entry holds at least half the median count of samples per entry, among entries holding any."""
    if len(starts) > 1 and np.any(starts[1:] != ends[:-1]):
        raise Refused("half-median needs entries laid end to end")
    per = np.histogram(t, bins=np.append(starts, ends[-1]))[0]
    return per >= 0.5 * np.median(per[per > 0]) if np.any(per > 0) else np.zeros(len(starts), bool)


def key_origin(rec, rule: Rule | None) -> int:
    """The microsecond a label's key counts from: 1970 for unix keys, else the session's start."""
    return 0 if rule is not None and rule.keys == "unix" else us(rec.description["session"]["start"])


def build(rec, rule: Rule, at: dict | str | None, pid: str, device: str | None = None) -> Built:
    starts, ends = grid(rec, rule, at, device)
    value, why = reference_values(rec, rule, starts, ends)
    asked = np.ones(len(starts), bool)
    if rule.answers:
        sid = next(s["id"] for s in rec.streams(device=device, kind=rule.answers) if s["made_by"]["kind"] == "as-sold")
        _, _, ok = rows(rec, sid, only_ok=False)
        status = rec.table(sid)["status"].to_numpy() if "status_ok" in rec.entry(sid) else np.zeros(len(ok), int)
        why = [w if w is not None or good else f"status {code}" for w, good, code in zip(why, ok, status)]
    for keep in rule.keep:
        held = keep.stream in {s["id"] for s in rec.streams()}
        if keep.when_held and not held:
            continue
        t = rows(rec, keep.stream)[0] if held else np.zeros(0, np.int64)
        if keep.rule == "spans":
            a, b, _, _ = spans_of(rec, keep.stream) if held else (t, t, None, None)
            fine = np.array([bool(np.any((a <= s) & (b >= e))) for s, e in zip(starts.tolist(), ends.tolist())], bool)
        else:
            fine = covered(t, starts, ends) if keep.rule == "gaps" else enough(t, starts, ends)
        if keep.rule == "half-median":
            asked &= fine
        why = [w if f else keep.why for w, f in zip(why, fine)]
    if rule.least is not None:
        why = [w if w is not None or v >= rule.least else UNDER_LEAST for w, v in zip(why, value)]
    value = np.where([w is None for w in why], value, np.nan)
    origin = key_origin(rec, rule)
    keys = [time_key((s - origin) / 1e6) for s in starts.tolist()]
    rated = ratings(rec, rule, starts, ends) if rule.rating else None
    return Built(pid, device, starts, ends, keys, value, why, asked, rated)


GIVEN_KINDS = {"heart-rate": "windows", "sleep-wake": "epochs", "steps": "spans", "energy": "windows", "stress": "spans", "training-load": "spans",
               "active-minutes": "spans"}


def asked_grid(rec, rule: Rule, at: dict | str | None, device: str | None = None):
    """The grid an algorithm answers on, as a bodydata.measures.Grid in seconds from session.start: the task's `at:` or
    the dataset's own, less the entries a half-median keep takes off it. The runner gets `rule` from LABELS[measure]."""
    from bodydata.measures import Grid

    b = build(rec, rule, at, rec.id, device)
    origin = us(rec.description["session"]["start"])
    kind = at["kind"] if isinstance(at, dict) else GIVEN_KINDS[rule.measure]
    return Grid(kind, (b.t_us[b.asked] - origin) / 1e6, (b.end_us[b.asked] - origin) / 1e6)


def text(v: float, digits: int | None, words: tuple[str, ...] | None = None) -> str:
    if words:
        return words[int(v)]
    if digits is None:
        return repr(float(v))
    return str(int(v)) if digits == 0 else f"{v:.{digits}f}"


def write(folder: Path, built: Built, rule: Rule) -> int:
    """labels/<person>.csv: `t,label`, one row per scored entry, in time order. Returns how many rows."""
    keep = built.scored
    rated = [f" {r:g}" if np.isfinite(r) else "" for r in built.rating] if built.rating is not None else [""] * len(keep)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{built.pid}.csv").write_text("t,label\n" + "".join(
        f"{k},{text(v, rule.digits, rule.words)}{r}\n" for k, v, s, r in zip(built.keys, built.value, keep, rated) if s))
    return int(keep.sum())


def devices(rec, rule: Rule) -> list[str]:
    """The as-sold devices whose own rows are their grid under a rule with `answers`."""
    return [d["id"] for d in rec.description["devices"] if d.get("role") != "reference"
            and any(s["made_by"]["kind"] == "as-sold" for s in rec.streams(device=d["id"], kind=rule.answers))]


def write_all(labels: Path, recs: dict, rule: Rule, at: dict | str | None) -> tuple[list[str], int, list[Built]]:
    """Every person's label file; a person with no scored entry is left out. Returns the people written, the rows
    written and every person's Built, for the dataset's own notes beside the labels."""
    people, units, everyone = set(), 0, []
    for pid, rec in recs.items():
        if not any(s["id"] == rule.reference for s in rec.description["streams"]):
            continue  # a night recorded without this reference (BOAS's nights without belts) has nothing to score
        for dev in devices(rec, rule) if rule.answers else [None]:
            b = build(rec, rule, at, pid, dev)
            everyone.append(b)
            if b.scored.any():
                units += write(labels / dev if dev else labels, b, rule)
                people.add(pid)
    return sorted(people), units, everyone


def about(labels: Path, doc: dict) -> None:
    (labels / "about.json").write_text(json.dumps(doc, indent=2))
