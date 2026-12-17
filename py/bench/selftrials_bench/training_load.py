"""Training load's one rule, fixed for every row before any score was seen: Banister's training impulse (TRIMP) summed
over a span's whole minutes, each minute's heart rate the mean of the readings stamped in it. It is read off the chest's
heart rate for the labels and off a device's own heart rate for its row; adapters/ppg_hr.py runs the same rule inside
the images on each open method's heart rate, and tests/test_training_load.py holds the two copies equal.

TRIMP = sum over minutes of x · c · e^(b·x), x = (HR − rest) / (max − rest) held to 0..1, c and b Banister's (1991) for
men (0.64, 1.92) or women (0.86, 1.67) (Morton, Fitz-Clarke and Banister, J Appl Physiol 1990;69:1171-1177). Resting
heart rate is 60 for everyone and maximum heart rate Tanaka's 208 − 0.7 × age (J Am Coll Cardiol 2001;37:153-156), the
age the middle of the person's age band, 30 where none is given; the men's pair is used where sex is not given. The
anchors are the same for the reference and every row, so what moves the number is the heart rate alone."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REST_BPM, AGE_IF_UNKNOWN = 60.0, 30.0
MEN, WOMEN = (0.64, 1.92), (0.86, 1.67)
MINUTE_US, WINDOW_US, STEP_US = 60_000_000, 8_000_000, 2_000_000
REFERENCE_SHARE = 0.9  # a span is scored only where the chest gives a heart rate of its own in 90% of its minutes
DEVICE_SHARE = 0.5  # a device answers a span only where its own readings fall in half its minutes or more
TOO_LITTLE = "the chest gives a heart rate in under 90% of the span's minutes"


def anchors(person: dict | None) -> tuple[float, float, tuple[float, float]]:
    """Resting and maximum heart rate and Banister's (c, b) for the person, by the rule above."""
    p = person or {}
    lo, _, hi = str(p.get("age_band") or "").partition("-")
    age = (float(lo) + float(hi)) / 2 if lo.isdigit() and hi.isdigit() else AGE_IF_UNKNOWN
    return REST_BPM, 208.0 - 0.7 * age, WOMEN if p.get("sex") == "female" else MEN


def trimp(minute_hr: np.ndarray, person: dict | None) -> float:
    """Banister's TRIMP over minutes of one minute each, as OpenStrap's banisterTrimpAggregator sums them."""
    rest, top, (c, b) = anchors(person)
    x = np.clip((np.asarray(minute_hr, float) - rest) / (top - rest), 0.0, 1.0)
    return float(np.sum(x * c * np.exp(b * x)))


def filled(per: np.ndarray) -> np.ndarray:
    """Each minute without a value takes the nearest earlier minute's; minutes before the first take the first."""
    per = np.asarray(per, float).copy()
    ok = np.flatnonzero(np.isfinite(per))
    per[: ok[0]] = per[ok[0]]
    return per[np.maximum.accumulate(np.where(np.isfinite(per), np.arange(len(per)), 0))]


def minute_edges(a: int, b: int) -> np.ndarray:
    """The span's whole minutes from its start, as edges in microseconds; a last part-minute is left out."""
    return a + np.arange((b - a) // MINUTE_US + 1, dtype=np.int64) * MINUTE_US


def minute_means(t: np.ndarray, values: np.ndarray, a: int, b: int) -> np.ndarray:
    """Each whole minute's mean of the values stamped in it; NaN where none is."""
    edges = minute_edges(a, b)
    keep = np.isfinite(values) & (t >= edges[0]) & (t < edges[-1])
    idx = np.searchsorted(edges, t[keep], "right") - 1
    n = np.bincount(idx, minlength=len(edges) - 1)
    sums = np.bincount(idx, values[keep], minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, sums / np.maximum(n, 1), np.nan)


def minutes_from_beats(beats: np.ndarray, a: int, b: int) -> np.ndarray:
    """Each whole minute's mean of the 8-second windows, one every 2 seconds from the span's start, that start in it
    and pass the beat rule heart-rate-activity's labels use (labels.hr_from_beats); NaN where under half of them do."""
    from .datasets.labels import hr_from_beats

    starts = np.arange(a, b - WINDOW_US + 1, STEP_US, dtype=np.int64)
    hr, _ = hr_from_beats(beats, starts, starts + WINDOW_US)
    edges = minute_edges(a, b)
    out = np.full(len(edges) - 1, np.nan)
    for k, (s, e) in enumerate(zip(edges[:-1], edges[1:])):
        inside = hr[(starts >= s) & (starts < e)]
        if len(inside) and np.isfinite(inside).sum() >= len(inside) / 2:
            out[k] = np.nanmean(inside)
    return out


def _heart_rate_source(rec, rule) -> str:
    """The stream the chest's heart rate is read from: the rule's reference where it is heart rate or beats, else the
    recording's one reference heart-rate stream (Larcher's rule names its sessions, which make the grid)."""
    if rec.entry(rule.reference)["kind"] in ("heart-rate", "beat-intervals"):
        return rule.reference
    ref = (rec.description.get("references") or {}).get("heart-rate")
    return next(s["id"] for s in rec.streams(device=ref, kind="heart-rate") if s["made_by"]["kind"] == "reference")


def reference(rec, rule, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """The chest's TRIMP over each span (labels.reference_values for training-load), or why it is left out."""
    from .datasets.labels import rows

    sid = _heart_rate_source(rec, rule)
    t, cols, _ = rows(rec, sid)
    if rec.entry(sid)["kind"] == "beat-intervals":
        beats = np.concatenate([[t[0] - int(round(cols["ms"][0] * 1000))], t]) if len(t) else t
        per_span = [minutes_from_beats(beats, a, b) for a, b in zip(starts.tolist(), ends.tolist())]
    else:
        per_span = [minute_means(t, cols["value"].astype(float), a, b) for a, b in zip(starts.tolist(), ends.tolist())]
    person = rec.description.get("person")
    value, why = np.full(len(starts), np.nan), [None] * len(starts)
    for k, per in enumerate(per_span):
        if not len(per) or np.isfinite(per).mean() < REFERENCE_SHARE:
            why[k] = TOO_LITTLE
        else:
            value[k] = trimp(filled(per), person)
    return value, why


def device(t: np.ndarray, cols: dict, grid, entry: dict, person: dict | None = None) -> list:
    """Per span, the same rule on a device's own heart rate (extract.RULES); NaN, never None, where its readings fall
    in under half the span's minutes, so a watch that recorded only some of a person's sessions answers those."""
    out = []
    for a, b in zip(np.round(np.asarray(grid.t) * 1e6).astype(np.int64), np.round(np.asarray(grid.end) * 1e6).astype(np.int64)):
        per = minute_means(np.asarray(t, np.int64), cols["value"].astype(float), int(a), int(b))
        out.append(trimp(filled(per), person) if len(per) and np.isfinite(per).mean() >= DEVICE_SHARE else float("nan"))
    return out


def about_labels(labels: Path, built: list) -> None:
    """reference.json: sessions scored and left out, and the spread of the chest's TRIMP over those scored."""
    left: dict[str, int] = {}
    for b in built:
        for why, n in b.reasons().items():
            left[why] = left.get(why, 0) + n
    got = np.concatenate([b.value[b.scored] for b in built]) if built else np.zeros(0)
    spread = {"sessions": int(len(got))} | ({"median": round(float(np.median(got)), 2), "lowest": round(float(got.min()), 2),
                                             "highest": round(float(got.max()), 2)} if len(got) else {})
    (labels / "reference.json").write_text(json.dumps({"rule": "Banister TRIMP", "left_out": left, "trimp": spread}, indent=2))
