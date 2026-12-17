"""Compare a run's predictions with the true labels, outside the container, and write the result file."""

from __future__ import annotations

import csv
import json
import os
import re
import stat
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
from bodydata.measures import EPOCH_S, MEASURES, STAGES

from .files import Place, Refused, held, load_algorithm, load_device, load_task, tasks_of, time_key
from .runner import RUNNER_VERSION, devices_of, run_path

DRAWS = 2000
SEED = 20261206


def read_values(path: Path, value=None, many: bool = False) -> dict[str, Any]:
    """One file's value per unit, keyed as prepare wrote the times, or with `many` every row's value per unit; a link
    is never followed, even to read it."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise Refused(f"{path.name}: can't be opened as a plain file ({e.strerror})") from None
    with open(fd, newline="") as f:
        rows = list(csv.DictReader(f))
    col = "label" if rows and "label" in rows[0] else "value"
    value = value or binary
    says = getattr(value, "func", value).__doc__
    out = {}
    for r in rows:
        try:
            v = value(r[col])
            if many:
                out.setdefault(time_key(r["t"]), []).append(v)
            else:
                out[time_key(r["t"])] = v
        except (TypeError, ValueError):
            raise Refused(f"{path.name}: value {r[col]!r} at t={r['t']} is not {says}") from None
    return out


def binary(v: str) -> int:
    """0 or 1"""
    x = float(v)
    if x not in (0.0, 1.0):
        raise ValueError(v)
    return int(x)


def amount(v: str) -> float:
    """a number of zero or more"""
    x = float(v)
    if not np.isfinite(x) or x < 0:
        raise ValueError(v)
    return x


def amount_or_none(v: str) -> float:
    """a number of zero or more, or nan where there is no answer"""
    x = float(v)
    if np.isnan(x):
        return x
    if not np.isfinite(x) or x < 0:
        raise ValueError(v)
    return x


def label(v: str, labels: tuple[str, ...]) -> int:
    """one of the measure's labels"""
    return labels.index(v)


def beat_time(v: str) -> float:
    """a time in seconds"""
    x = float(v)
    if not np.isfinite(x):
        raise ValueError(v)
    return x


def predictions(out: Path, pid: str) -> Path:
    """A person's predictions, only as a plain file the run wrote directly in out/: never a link, a folder or a device."""
    pf = out / f"{pid}.csv"
    try:
        st = pf.lstat()
    except FileNotFoundError:
        raise Refused(f"no predictions for person {pid}") from None
    if stat.S_ISLNK(st.st_mode):
        raise Refused(f"person {pid}: the predictions file is a link, which scoring never follows")
    if not stat.S_ISREG(st.st_mode) or pf.resolve().parent != out.resolve():
        raise Refused(f"person {pid}: the predictions are not a plain file inside the output folder")
    return pf


def missed_people(out: Path) -> dict[str, str]:
    """The people the method's own code raised for, with why, from the missed.json an adapter leaves beside the
    predictions; a link is never followed. A person here is scored as missed, never as wrong."""
    pf = out / "missed.json"
    if not os.path.lexists(pf):
        return {}
    try:
        fd = os.open(pf, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise Refused(f"missed.json: can't be opened as a plain file ({e.strerror})") from None
    with open(fd) as f:
        try:
            rows = json.load(f)
        except ValueError:
            raise Refused("missed.json is not JSON") from None
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("person"), str) and isinstance(r.get("reason"), str) for r in rows):
        raise Refused("missed.json should be a list of {person, reason}")
    return {r["person"]: " ".join(r["reason"].split())[:300] or "no reason given" for r in rows}


def binary_counts(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """[asleep called asleep, asleep called awake, awake called asleep, awake called awake]."""
    return np.array([np.sum((truth == 1) & (pred == 1)), np.sum((truth == 1) & (pred == 0)),
                     np.sum((truth == 0) & (pred == 1)), np.sum((truth == 0) & (pred == 0))], float)


def metrics(c: np.ndarray) -> dict[str, float]:
    ss, sw, ws, ww = c
    n = c.sum()
    agree = (ss + ww) / n
    chance = ((ss + sw) * (ss + ws) + (ws + ww) * (sw + ww)) / n ** 2
    return {"cohen-kappa": (agree - chance) / (1 - chance) if chance < 1 else float("nan"),
            "accuracy": agree,
            "sleep-found": ss / (ss + sw) if ss + sw else float("nan"),
            "wake-found": ww / (ws + ww) if ws + ww else float("nan")}


def step_counts(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """[people, absolute error in steps, absolute error as a percent of the true steps], for one person's recording."""
    true, got = truth.sum(), pred.sum()
    if true <= 0:
        raise Refused("a recording with no true steps can't be scored as a percent")
    return np.array([1.0, abs(got - true), 100.0 * abs(got - true) / true])


def step_metrics(c: np.ndarray) -> dict[str, float]:
    people, abs_err, pct = c
    return {"mape": pct / people, "mae-steps": abs_err / people}


# Each number measure's "within" figures as (amount, unit); "pct" is a share of the reference value. Sources are in
# design/bench-foundation/b1-scorers-handoff.md: 5 bpm is ANSI/AAMI EC13's floor, 10 bpm the bench's first figure.
TOLERANCES = {"heart-rate": ((5, "bpm"), (10, "bpm")), "resting-hr": ((5, "bpm"),), "hrv": ((10, "pct"),),
              "breathing": ((2, "brpm"),), "vo2max": ((1, "met"),),
              "energy": ((20, "pct"),),
              "training-load": ((10, "pct"),),  # no standard sets one; fixed before any score was seen
              "cadence": ((10, "pct"),),
              "active-minutes": ((1, "min"),)}  # one whole minute: the smallest step a count of minutes can miss by  # CTA-2056's 10% bar for step counts, borrowed: no standard sets one for cadence
TOLERANCE_UNITS = {"met": 3.5}  # one MET is 3.5 ml/kg/min of oxygen, so within-1-met is within 3.5 ml/kg/min
SUFFIX = {"breaths/min": "brpm", "%": "pct"}
LOA_Z = 1.96
NAN = float("nan")


def suffix(unit: str) -> str:
    return SUFFIX.get(unit) or re.sub(r"[^a-z0-9]+", "-", unit.lower()).strip("-")


def number_counts(truth: np.ndarray, pred: np.ndarray, tolerances=()) -> np.ndarray:
    """[entries, entries answered, sum of |error|, sum of error, sum of error squared, entries within each tolerance],
    the error being the answer less the reference, then the night's mean over its answered entries as [1, error,
    |error|, error squared]. An entry left unanswered (NaN) is scored and never within; one label file is one night."""
    ok = np.isfinite(pred)
    ref, e = truth[ok], pred[ok] - truth[ok]
    err = np.abs(e)
    within = [np.sum(err <= (amt * np.abs(ref) / 100 if unit == "pct" else amt * TOLERANCE_UNITS.get(unit, 1)))
              for amt, unit in tolerances]
    night = [1.0, (d := pred[ok].mean() - ref.mean()), abs(d), d * d] if ok.any() else [0.0, 0.0, 0.0, 0.0]
    return np.array([len(truth), ok.sum(), err.sum(), e.sum(), (e * e).sum(), *within, *night], float)


def agreement(n: float, s1: float, s2: float) -> tuple[float, float, float]:
    """Mean difference and Bland-Altman 95% limits (mean ± 1.96 SD) from the differences' count, sum and sum of squares."""
    if n < 1:
        return NAN, NAN, NAN
    bias = s1 / n
    if n < 2:
        return bias, NAN, NAN
    sd = np.sqrt(max(s2 - s1 * s1 / n, 0.0) / (n - 1))
    return bias, bias - LOA_Z * sd, bias + LOA_Z * sd


def number_ids(sfx: str, tolerances=()) -> tuple[str, ...]:
    return (f"mae-{sfx}", *[f"within-{amt}-{unit}" for amt, unit in tolerances], f"bias-{sfx}", f"loa-low-{sfx}",
            f"loa-high-{sfx}", "answered", *[f"night-{k}-{sfx}" for k in ("mae", "bias", "loa-low", "loa-high")])


def number_metrics(c: np.ndarray, sfx: str = "bpm", tolerances=()) -> dict[str, float]:
    n, answered, abs_err, s1, s2 = c[:5]
    within, (nights, d1, dabs, d2) = c[5:5 + len(tolerances)], c[5 + len(tolerances):]
    bias, low, high = agreement(answered, s1, s2)
    night = agreement(nights, d1, d2)
    return dict(zip(number_ids(sfx, tolerances), [abs_err / answered if answered else NAN, *[k / n for k in within],
                                                  bias, low, high, answered / n, dabs / nights if nights else NAN, *night]))


# A night screens positive at or over this many events an hour: AASM's moderate sleep apnea, the cut Apple's and
# Samsung's clearances score. An unanswered night is never right: a positive one is missed, a negative one not cleared.
SCREENS = {"apnea": (15,)}


def screen_counts(truth: np.ndarray, pred: np.ndarray, tolerances=(), cuts=()) -> np.ndarray:
    """number_counts, then for each cut [positives found, positives, negatives cleared, negatives]."""
    ok = np.isfinite(pred)
    hits = [[np.sum((truth >= c) & ok & (pred >= c)), np.sum(truth >= c), np.sum((truth < c) & ok & (pred < c)),
             np.sum(truth < c)] for c in cuts]
    return np.concatenate([number_counts(truth, pred, tolerances), np.ravel(hits)])


def screen_ids(sfx: str, tolerances=(), cuts=()) -> tuple[str, ...]:
    return (*number_ids(sfx, tolerances), *[f"screen-{c}-{x}" for c in cuts for x in ("sensitivity", "specificity")])


def screen_metrics(c: np.ndarray, sfx: str, tolerances=(), cuts=()) -> dict[str, float]:
    k = len(c) - 4 * len(cuts)
    out = number_metrics(c[:k], sfx, tolerances)
    for cut, (found, pos, cleared, neg) in zip(cuts, c[k:].reshape(-1, 4)):
        out[f"screen-{cut}-sensitivity"] = found / pos if pos else NAN
        out[f"screen-{cut}-specificity"] = cleared / neg if neg else NAN
    return out


AF_IDS = ("af-balanced-accuracy", "af-sensitivity", "af-specificity", "af-f1", "af-precision", "af-episodes-found",
          "af-episode-precision", "answered")


def binary_or_none(v: str) -> float:
    """0 or 1, or nan where there is no answer"""
    x = float(v)
    if not (np.isnan(x) or x in (0.0, 1.0)):
        raise ValueError(v)
    return x


def runs(x: np.ndarray) -> list[tuple[int, int]]:
    """Each run of ones in x as [start, end) indices."""
    edges = np.diff(np.concatenate([[0], (x == 1).astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def af_counts(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """[AF found, AF, others cleared, others, AF calls, answered, windows, episodes, episodes found, alerts, alerts
    right]. An unanswered window is never right: missed if AF, not cleared if not; episodes are runs in time order."""
    ok, af, call = np.isfinite(pred), truth == 1, pred == 1
    eps, alerts = runs(truth), runs(np.where(ok, pred, 0))
    return np.array([np.sum(af & call), np.sum(af), np.sum(~af & ok & (pred == 0)), np.sum(~af), np.sum(call), np.sum(ok),
                     len(truth), len(eps), sum(bool(call[a:b].any()) for a, b in eps), len(alerts),
                     sum(bool(af[a:b].any()) for a, b in alerts)], float)


def af_metrics(c: np.ndarray) -> dict[str, float]:
    found, pos, cleared, neg, calls, answered, n, eps, eps_found, alerts, alerts_right = c
    sens, spec = found / pos if pos else NAN, cleared / neg if neg else NAN
    return dict(zip(AF_IDS, [(sens + spec) / 2, sens, spec, 2 * found / (pos + calls) if pos + calls else NAN,
                             found / calls if calls else NAN, eps_found / eps if eps else NAN,
                             alerts_right / alerts if alerts else NAN, answered / n if n else NAN]))


def stage_counts(truth: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    """The reference label (rows) against the answer (columns), as a k-by-k table flattened row by row."""
    return np.bincount(truth.astype(int) * k + pred.astype(int), minlength=k * k).astype(float)


def table_metrics(t: np.ndarray, names: tuple[str, ...], tail: str = "") -> dict[str, float]:
    """Kappa and accuracy over a table, then each label's share found (sensitivity) and share right when called (precision)."""
    n = t.sum()
    agree = np.trace(t) / n if n else NAN
    chance = (t.sum(axis=1) @ t.sum(axis=0)) / n ** 2 if n else NAN
    out = {f"cohen-kappa{tail}": (agree - chance) / (1 - chance) if chance < 1 else NAN, f"accuracy{tail}": agree}
    for i, name in enumerate(names):
        out[f"{name}-found"] = t[i, i] / t[i].sum() if t[i].sum() else NAN
        out[f"{name}-precision"] = t[i, i] / t[:, i].sum() if t[:, i].sum() else NAN
    return out


def label_ids(labels: tuple[str, ...]) -> tuple[str, ...]:
    return ("cohen-kappa", "accuracy", *[f"{s}-{x}" for s in labels for x in ("found", "precision")])


def label_metrics(c: np.ndarray, labels: tuple[str, ...]) -> dict[str, float]:
    return table_metrics(c.reshape(len(labels), len(labels)), labels)


# Sleep stages are answered in 4 classes or, by an algorithm whose entry says `classes: 3`, in 3 (light and deep as
# nrem). Every answer is scored on 3 classes; only a 4-class answer against a 4-class reference on 4.
SLEEP_STAGES = (*STAGES, "nrem")
THREE = ("wake", "nrem", "rem")
FOLD = np.zeros((3, len(SLEEP_STAGES)))
FOLD[[0, 1, 1, 2, 1], range(len(SLEEP_STAGES))] = 1
NREM = SLEEP_STAGES.index("nrem")
SLEEP_STAGE_IDS = ("cohen-kappa-3", "accuracy-3", *[f"{s}-{x}" for s in THREE for x in ("found", "precision")],
                   "cohen-kappa-4", "accuracy-4", *[f"{s}-{x}" for s in ("light", "deep") for x in ("found", "precision")])


def sleep_stage_counts(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """A 5-by-5 table over SLEEP_STAGES, refused where one person's answers mix nrem with light or deep."""
    if (pred == NREM).any() and np.isin(pred, (1, 2)).any():
        raise Refused("the answers mix nrem with light or deep; answer in 3 classes (wake, nrem, rem) or in 4")
    return stage_counts(truth, pred, len(SLEEP_STAGES))


def sleep_stage_metrics(c: np.ndarray) -> dict[str, float]:
    """Each 3-class figure, then the 4-class ones, which are NaN (left out of the result) where nrem was answered."""
    t = c.reshape(len(SLEEP_STAGES), len(SLEEP_STAGES))
    out = table_metrics(FOLD @ t @ FOLD.T, THREE, "-3")
    four = table_metrics(t[:NREM, :NREM], STAGES, "-4") if not t[NREM].any() and not t[:, NREM].any() else {}
    return {k: out.get(k, four.get(k, NAN)) for k in SLEEP_STAGE_IDS}


BEAT_TOLERANCE_S = 0.150  # ANSI/AAMI EC57's match window for a detected beat, which PPG beat benchmarks also use


def beat_counts(truth: list, pred: list) -> np.ndarray:
    """[reference beats matched, answers matching no beat, beats no answer matched], over every span: in time order,
    each answer matches at most one reference beat within BEAT_TOLERANCE_S of it."""
    tp = fp = fn = 0
    for ref, got in zip(truth, pred):
        ref, got = np.sort(np.asarray(ref, float)), np.sort(np.asarray(got, float))
        i = j = 0
        while i < len(ref) and j < len(got):
            if abs(got[j] - ref[i]) <= BEAT_TOLERANCE_S + 1e-9:
                tp, i, j = tp + 1, i + 1, j + 1
            elif got[j] < ref[i]:
                fp, j = fp + 1, j + 1
            else:
                fn, i = fn + 1, i + 1
        fn, fp = fn + len(ref) - i, fp + len(got) - j
    return np.array([tp, fp, fn], float)


def beat_metrics(c: np.ndarray) -> dict[str, float]:
    tp, fp, fn = c
    return {"beat-f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else NAN,
            "beats-found": tp / (tp + fn) if tp + fn else NAN, "beat-precision": tp / (tp + fp) if tp + fp else NAN}


# A night's totals from its scored epochs in time order (AASM's definitions over the scored stretch): name and unit.
TOTALS = (("tst", "min"), ("se", "pct"), ("sol", "min"), ("waso", "min"))
STAGE_TOTALS = (("light", "min"), ("deep", "min"), ("rem", "min"), ("nrem", "min"))


def night_totals(values: np.ndarray, staged: bool, epoch_min: float) -> list[float]:
    """Total sleep time, sleep efficiency, sleep onset latency and wake after sleep onset (the scored time less the
    latency and the sleep), then minutes of each stage where the answer is a stage: light and deep are NaN where the
    night is in 3 classes. A night with no sleep has a latency of the whole night and no wake after onset."""
    asleep = values != 0 if staged else values == 1
    n, sleep = len(values), np.flatnonzero(asleep)
    onset = sleep[0] if len(sleep) else n
    out = [len(sleep) * epoch_min, 100.0 * len(sleep) / n, onset * epoch_min, (n - onset - len(sleep)) * epoch_min]
    if not staged:
        return out
    three = (values == NREM).any()
    return out + [NAN if three else np.sum(values == 1) * epoch_min, NAN if three else np.sum(values == 2) * epoch_min,
                  np.sum(values == 3) * epoch_min, np.sum(np.isin(values, (1, 2, NREM))) * epoch_min]


def totals_counts(truth: np.ndarray, pred: np.ndarray, staged: bool = False, epoch_min: float = 0.5) -> np.ndarray:
    """[nights, then for each total: sum of error, sum of |error|, sum of error squared]; one label file is one night."""
    d = np.array(night_totals(pred, staged, epoch_min)) - np.array(night_totals(truth, staged, epoch_min))
    return np.concatenate([[1.0], np.column_stack([d, np.abs(d), d * d]).ravel()])


def totals_ids(staged: bool) -> tuple[str, ...]:
    return tuple(f"{name}-{x}-{unit}" for name, unit in TOTALS + (STAGE_TOTALS if staged else ())
                 for x in ("mae", "bias", "loa-low", "loa-high"))


def totals_metrics(c: np.ndarray, staged: bool = False) -> dict[str, float]:
    n, sums = c[0], c[1:].reshape(-1, 3)
    vals = []
    for s1, sabs, s2 in sums:
        bias, low, high = agreement(n, s1, s2)
        vals += [sabs / n if n else NAN, bias, low, high]
    return dict(zip(totals_ids(staged), vals))


# No stress answer has a physical truth (plan section 5), so it is scored only by how it ranks within each person: task
# spans against rest spans (AUROC), and against the person's own ratings (Spearman). Labels read "task", "rest" or
# "day", then the rating where one was given; an answer is any number, higher for more stress.
CONTRASTS = ("stress",)
SPAN_WORDS = {"rest": 0.0, "task": 1.0, "day": NAN}
MIN_RATED = 3


def span_word(v: str) -> tuple[float, float]:
    """rest, task or day with the rating given for it, or a number"""
    word, _, rating = v.strip().partition(" ")
    if word in SPAN_WORDS:
        r = float(rating) if rating else NAN
        if rating and not np.isfinite(r):
            raise ValueError(v)
        return SPAN_WORDS[word], r
    x = float(v)
    if np.isinf(x):
        raise ValueError(v)
    return x, NAN


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their mean rank."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    _, tie = np.unique(x, return_inverse=True)
    return (np.bincount(tie, r) / np.bincount(tie))[tie]


def rank_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """The chance a task span's answer is above a rest span's, ties counting half (Mann-Whitney U over both counts)."""
    r = ranks(np.concatenate([pos, neg]))[: len(pos)]
    return float((r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    a, b = ranks(x), ranks(y)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return NAN
    return float(np.corrcoef(a, b)[0, 1])


def contrast_counts(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """[1 if the person has an AUROC, it, 1 if a Spearman (MIN_RATED rated spans answered), it, spans, spans answered]."""
    cond, rating, got = truth[:, 0], truth[:, 1], pred[:, 0]
    ok = np.isfinite(got)
    task, rest = ok & (cond == 1), ok & (cond == 0)
    auc = rank_auc(got[task], got[rest]) if task.any() and rest.any() else NAN
    rated = ok & np.isfinite(rating)
    rho = spearman(got[rated], rating[rated]) if rated.sum() >= MIN_RATED else NAN
    return np.array([np.isfinite(auc), np.nan_to_num(auc), np.isfinite(rho), np.nan_to_num(rho), len(got), ok.sum()], float)


CONTRAST_IDS = ("task-auroc", "rating-spearman", "answered")


def contrast_metrics(c: np.ndarray) -> dict[str, float]:
    has_auc, auc, has_rho, rho, n, answered = c
    return dict(zip(CONTRAST_IDS, [auc / has_auc if has_auc else NAN, rho / has_rho if has_rho else NAN, answered / n if n else NAN]))


@dataclass(frozen=True)
class Rule:
    """How a task's answers are scored: `read` turns one cell of a labels or answers file into a value, `per` one
    person's values into sums that add over people, `of` pooled sums into the metrics named `ids`. `many` reads
    several rows per entry (beat times), and an entry with none is an empty answer."""

    read: Callable[[str], Any]
    per: Callable
    of: Callable[[np.ndarray], dict[str, float]]
    ids: tuple[str, ...]
    many: bool = False


VIEWS = {"sleep-totals": ("sleep-wake", "sleep-stages")}  # scoring views over a measure's answers, and the measures they take


def rule_for(measure: str, view: str | None = None, epoch_s: float = EPOCH_S) -> Rule:
    """The rule for a measure's answers, by its answer type and grid; a view scores the same answers another way."""
    m = MEASURES.get(measure)
    if m is None or m.answer == "binary" and m.id not in ("sleep-wake", "af") or m.answer == "label" and not m.labels:
        reads = [k for k, x in MEASURES.items() if x.answer != "binary" or k in ("sleep-wake", "af")]
        raise Refused(f"the task gives {measure}, which the scorer has no way to read yet; it reads {', '.join(reads)}")
    if view is not None:
        if measure not in VIEWS.get(view, ()):
            raise Refused(f"{view} is no way the scorer has of scoring {measure}; views: {', '.join(VIEWS)}")
        staged = m.answer == "label"
        return Rule(partial(label, labels=SLEEP_STAGES) if staged else binary,
                    partial(totals_counts, staged=staged, epoch_min=epoch_s / 60), partial(totals_metrics, staged=staged),
                    totals_ids(staged))
    if measure == "af":
        return Rule(binary_or_none, af_counts, af_metrics, AF_IDS)
    if m.answer == "binary":
        return Rule(binary, binary_counts, metrics, ("cohen-kappa", "accuracy", "sleep-found", "wake-found"))
    if m.answer == "count":
        return Rule(amount, step_counts, step_metrics, ("mape", "mae-steps"))
    if measure == "sleep-stages":
        return Rule(partial(label, labels=SLEEP_STAGES), sleep_stage_counts, sleep_stage_metrics, SLEEP_STAGE_IDS)
    if m.answer == "label":
        return Rule(partial(label, labels=m.labels), partial(stage_counts, k=len(m.labels)),
                    partial(label_metrics, labels=m.labels), label_ids(m.labels))
    if m.answer == "times":
        return Rule(beat_time, beat_counts, beat_metrics, ("beat-f1", "beats-found", "beat-precision"), many=True)
    if measure in CONTRASTS:
        return Rule(span_word, contrast_counts, contrast_metrics, CONTRAST_IDS)
    tol, sfx = TOLERANCES.get(measure, ()), suffix(m.unit)
    if cuts := SCREENS.get(measure):
        return Rule(amount_or_none, partial(screen_counts, tolerances=tol, cuts=cuts),
                    partial(screen_metrics, sfx=sfx, tolerances=tol, cuts=cuts), screen_ids(sfx, tol, cuts))
    return Rule(amount if m.missing != "nan" else amount_or_none, partial(number_counts, tolerances=tol),
                partial(number_metrics, sfx=sfx, tolerances=tol), number_ids(sfx, tol))


def task_rule(task: dict) -> tuple[Rule, list[str]]:
    """A task's rule and the metrics it names, refused when it names one the rule doesn't work out."""
    measure = task.get("measure") or task["gives"]
    at = task.get("at")
    rule = rule_for(measure, task.get("score"), float(at.get("width_s", EPOCH_S)) if isinstance(at, dict) else EPOCH_S)
    named = [task["metric"]["id"], *[m["id"] for m in task.get("also") or []]]
    if strays := [k for k in named if k not in rule.ids]:
        raise Refused(f"{task['id']} names {strays[0]}, which the scorer doesn't work out for {measure}; "
                      f"it works out {', '.join(rule.ids)}")
    return rule, named


def with_interval(per_person: np.ndarray, seed: int = SEED, draws: int = DRAWS, of=metrics,
                  keep: list[str] | None = None) -> dict[str, dict]:
    """Each metric over everyone's units pooled, with a 95% interval from resampling people with replacement. `keep`
    names the metrics written; one with no value over everyone (a stage never called, say) is left out."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        point = of(per_person.sum(axis=0))
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, len(per_person), size=(draws, len(per_person)))
        boot = [of(per_person[p].sum(axis=0)) for p in picks]
        return _intervals(point, boot, keep)


def _intervals(point: dict, boot: list[dict], keep: list[str] | None) -> dict[str, dict]:
    out = {}
    for k, v in point.items():
        if keep is not None and k not in keep or not np.isfinite(v):
            continue
        vals = np.array([b[k] for b in boot])
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        out[k] = {"value": round(float(v), 4), "low": round(float(lo), 4), "high": round(float(hi), 4)}
    return out


def _per_person(labels: Path, out: Path, rule: Rule, only: list[str] | None, absent: dict | None = None) -> tuple[dict, dict, int, dict]:
    """Each scored person's contribution, their scored units, everyone the method missed with why, and prepare's about.
    `absent` adds the people a run left out because their recording lacks its device."""
    about = json.loads((labels / "about.json").read_text())
    missed = {**missed_people(out), **(absent or {})}
    people = [lf.stem for lf in sorted(labels.glob("*.csv"))]
    if strays := sorted(set(missed) - set(people)):
        raise Refused(f"missed.json names {strays[0]}, who is not in the data")
    if only is not None and (strays := sorted(set(only) - set(people))):
        raise Refused(f"the device's answers name {strays[0]}, who is not in the data")
    rows, units = {}, {}
    for lf in sorted(labels.glob("*.csv")):
        if only is not None and lf.stem not in only:
            continue
        pid = lf.stem
        if pid in missed:
            if os.path.lexists(out / f"{pid}.csv"):
                raise Refused(f"person {pid} has predictions and is also listed as missed")
            continue
        pf = predictions(out, pid)
        truth, pred = read_values(lf, rule.read, rule.many), read_values(pf, rule.read, rule.many)
        missing = [] if rule.many else [t for t in truth if t not in pred]
        if missing:
            raise Refused(f"person {pid}: {len(missing)} of {len(truth)} scored stretches have no prediction, first at t={missing[0]}")
        ts = sorted(truth, key=float)
        try:
            rows[pid] = (rule.per([truth[t] for t in ts], [pred.get(t, []) for t in ts]) if rule.many
                         else rule.per(np.array([truth[t] for t in ts]), np.array([pred[t] for t in ts])))
        except Refused as e:
            raise Refused(f"person {pid}: {e}") from None
        units[pid] = len(ts)
    if only is None and len(rows) + len(missed) != about["people"]:
        raise Refused(f"found labels for {len(rows) + len(missed)} people, prepare wrote {about['people']}")
    if only is not None and len(rows) != len(only):
        raise Refused(f"the device answers for {len(only)} people, and {len(rows)} of them were scored")
    if not rows:
        raise Refused(f"the method's own code answered for no one; for {people[0]}: {missed[people[0]]}")
    return rows, units, missed, about


def score_dataset(labels: Path, out: Path, measure: str = "sleep-wake", only: list[str] | None = None,
                  view: str | None = None, keep: list[str] | None = None) -> tuple[dict, int, int, list[dict]]:
    """Each metric with its interval, the people scored, the stretches scored, and the people the method missed. `only`
    names the people a device's answer covers, which a device is scored on; `view` and `keep` are the task's."""
    rule = rule_for(measure, view)
    rows, units, missed, _ = _per_person(labels, out, rule, only)
    return (with_interval(np.array(list(rows.values())), of=rule.of, keep=keep), len(rows), sum(units.values()),
            [{"person": p, "reason": missed[p]} for p in sorted(missed)])


def splits(rows: dict, missed: dict, people: dict, rule: Rule, fits: list[str] | None, keep: list[str] | None = None) -> dict | None:
    """The dataset's figure again for each placement its devices were worn at, by the same metrics and bootstrap; only
    when they span more than one, and the entry then says placement "mixed". A placement `fits` leaves out is marked."""
    site = {pid: (p.get("placement") or "unknown") for pid, p in people.items()}
    if len(set(site.values())) < 2:
        return None
    out = {}
    for s in sorted(set(site.values())):
        mine = [pid for pid in rows if site.get(pid) == s]
        gone = sorted(pid for pid in missed if site.get(pid) == s)
        entry = {"people": len(mine), "total": len(mine) + len(gone), "missed": [{"person": p, "reason": missed[p]} for p in gone],
                 "metrics": with_interval(np.array([rows[p] for p in mine]), of=rule.of, keep=keep) if mine else {}}
        if fits and s not in fits:
            entry["outside_fits"] = True
        out[s] = entry
    return {"placement": out}


@dataclass
class Side:
    """One device's scoring on a dataset whose entry lists several: rows by person, people missed with why, what the
    run says each person wore, or the error its run or scoring stopped on."""

    rows: dict
    missed: dict
    worn: dict
    error: str | None = None


def _one_of(worn: dict, key: str):
    return next((p[key] for p in worn.values() if p.get(key) is not None), None)


def _part(rows: dict, missed: dict, rule: Rule, keep: list[str] | None, **head) -> dict:
    return {**head, "people": len(rows), "total": len(rows) + len(missed),
            "missed": [{"person": p, "reason": missed[p]} for p in sorted(missed)],
            "metrics": with_interval(np.array(list(rows.values())), of=rule.of, keep=keep) if rows else {}}


def paired(a: dict, b: dict, rule: Rule, keep: list[str] | None, of: str, seed: int = SEED, draws: int = DRAWS) -> dict | None:
    """b's metrics less a's on the people both scored, from one bootstrap that draws people once and scores both on the
    draw, so its interval says whether b differs from a where two overlapping intervals cannot."""
    common = [p for p in a if p in b]
    if not common:
        return None
    pa, pb = np.array([a[p] for p in common]), np.array([b[p] for p in common])

    def gap(x: np.ndarray, y: np.ndarray) -> dict:
        ox, oy = rule.of(x.sum(axis=0)), rule.of(y.sum(axis=0))
        return {k: oy[k] - ox[k] for k in ox}

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        point = gap(pa, pb)
        picks = np.random.default_rng(seed).integers(0, len(common), size=(draws, len(common)))
        boot = [gap(pa[p], pb[p]) for p in picks]
        return {"of": of, "people": len(common), "metrics": _intervals(point, boot, keep)}


def device_splits(devices: list[str], sides: dict[str, Side], rule: Rule, fits: list[str] | None, keep: list[str] | None) -> dict:
    """Each listed device's figure beside the ranked (first) one's: by placement where they sat in different places, by
    side where two sat at the ranked one's place, and by handedness where the recordings say it. Two figures also get
    the second less the first over the people who had both."""
    site = {d: _one_of(s.worn, "placement") for d, s in sides.items()}
    here = [d for d in sides if site[d] == site[devices[0]]]
    out = {}
    first = {}
    for d in sides:
        first.setdefault(site[d] or "unknown", d)
    if len(first) > 1:
        out["placement"] = _pair({k: _of_device(sides, d, rule, keep, **({"outside_fits": True} if fits and k not in fits else {}))
                                  for k, d in first.items()}, {k: sides[d] for k, d in first.items()}, rule, keep)
    by_side = {}
    for d in here:
        by_side.setdefault(_one_of(sides[d].worn, "side"), d)
    if "left" in by_side and "right" in by_side:
        two = {k: by_side[k] for k in ("left", "right")}
        out["side"] = _pair({k: _of_device(sides, d, rule, keep) for k, d in two.items()}, {k: sides[d] for k, d in two.items()}, rule, keep)
    elif len(here) > 1:
        out["devices"] = _pair({d: _of_device(sides, d, rule, keep) for d in here[:2]}, {d: sides[d] for d in here[:2]}, rule, keep)
    hands = {"yes": Side({}, {}, {}), "no": Side({}, {}, {})}
    for d in here:
        for pid, p in sides[d].worn.items():
            hand = hands["yes" if p.get("dominant") else "no"] if isinstance(p.get("dominant"), bool) and not sides[d].error else None
            if hand is not None and pid in sides[d].rows:
                hand.rows[pid] = sides[d].rows[pid]
            elif hand is not None and pid in sides[d].missed:
                hand.missed[pid] = sides[d].missed[pid]
    if all(h.rows or h.missed for h in hands.values()):
        hands = {k: Side(dict(sorted(h.rows.items())), h.missed, {}) for k, h in hands.items()}
        out["dominant"] = _pair({k: _part(h.rows, h.missed, rule, keep) for k, h in hands.items()}, hands, rule, keep)
    return out


def _of_device(sides: dict[str, Side], d: str, rule: Rule, keep: list[str] | None, **extra) -> dict:
    s = sides[d]
    return {"device": d, "error": s.error} if s.error else _part(s.rows, s.missed, rule, keep, device=d, **extra)


def _pair(parts: dict, by: dict[str, Side], rule: Rule, keep: list[str] | None) -> dict:
    """The split's figures, and where there are two that both scored, the second less the first as `paired`."""
    if len(parts) != 2 or any(s.error for s in by.values()):
        return parts
    a, b = parts
    pair = paired(by[a].rows, by[b].rows, rule, keep, f"{b} - {a}")
    return {**parts, **({"paired": pair} if pair else {})}


def by_person(rows: dict, who: dict) -> dict:
    """Each person's sums, adding the rows of a person recorded twice (one recording per light sensor), so the
    interval resamples people, not recordings. A person with one row keeps it as it is."""
    out: dict = {}
    for pid, row in rows.items():
        p = who.get(pid, pid)
        out[p] = row if p not in out else np.asarray(out[p]) + np.asarray(row)
    return out


def _labels(place: Place, task: dict, ds: dict, name: str, device: bool) -> Path:
    """Where a dataset's labels sit: a device's own folder when the dataset pairs each device on its own units."""
    base = place.labels(task["id"], ds["id"])
    return base / name if device and (base / name / "about.json").is_file() else base


def absent_of(run: dict) -> dict:
    """The people a run left out because their recording lacks its device, with why."""
    return {a["person"]: a["reason"] for a in run.get("absent") or []}


def _run(place: Place, name: str, task: dict, ds: dict, d: str | None, device: bool) -> tuple[Path, dict]:
    rd = place.run_dir(name, ds["id"], task["id"]) if device else run_path(place, name, ds, task["id"], d)
    if not (rd / "run.json").is_file():
        on = f"{ds['id']}'s {d}" if d else ds["id"]
        raise Refused(f"{name}'s answers have not been read out of {on}; run extract {name} first" if device
                      else f"{name} has not been run on {on}; run it first")
    return rd, json.loads((rd / "run.json").read_text())


def _side(labels: Path, rd: Path, run: dict, rule: Rule) -> Side | None:
    """A listed device other than the ranked one, scored as the ranked one is; None where its recordings hold nothing
    the measure reads."""
    if run["status"] == "skipped":
        return None
    worn = run.get("people") or {}
    if run["status"] != "ok":
        return Side({}, {}, worn, run["error"])
    try:
        rows, _, missed, _ = _per_person(labels, rd / "out", rule, None, absent_of(run))
    except Refused as e:
        return Side({}, {}, worn, f"scoring: {e}")
    return Side(by_person(rows, {pid: (worn.get(pid) or {}).get("person", pid) for pid in rows}), missed, worn)


def _scored(place: Place, name: str, task: dict, datasets: list[dict], device: bool = False, fits: list[str] | None = None) -> dict:
    """Every held dataset's run scored: the datasets, the ones a method's run failed on, each with the image it ran in,
    whether any went well, and the run's time, seconds and image. A device's answer fails as a whole, since it is read
    and not run."""
    rule, keep = task_rule(task)
    scored, failed, ran_at, seconds, image = [], [], None, 0.0, None
    for ds in datasets:
        devices = [None] if device else devices_of(ds)
        runs = {d: _run(place, name, task, ds, d, device) for d in devices}
        rd, run = runs[devices[0]]
        if run["status"] == "skipped":
            continue
        if stale := next((r["digest"] for _, r in runs.values() if r["digest"] != ds["digest"]), None):
            raise Refused(f"the run used {stale}, the task now pins {ds['digest']}; {'extract' if device else 'run'} it again")
        ran_at, image = ran_at or run["ran_at"], image or run.get("image")
        seconds += sum(r["seconds"] for _, r in runs.values())
        ran_in = {"image": run["image"]} if run.get("image") else {}
        if run["status"] != "ok":
            failed.append({"id": ds["id"], "error": run["error"], **ran_in})
            continue
        labels = _labels(place, task, ds, name, device)
        try:
            rows, units, missed, _ = _per_person(labels, rd / "out", rule, run.get("people") if device else None, absent_of(run))
        except Refused as e:
            failed.append({"id": ds["id"], "error": f"scoring {ds['id']}: {e}", **ran_in})
            continue
        with np.errstate(all="ignore"):  # pooled, as the main figure is: AF's needs both rhythms, which no one person has
            pooled = rule.of(np.sum([np.asarray(c) for c in rows.values()], axis=0)) if rows else {}
        if rows and not device and not np.isfinite(pooled.get(task["metric"]["id"], np.nan)):
            failed.append({"id": ds["id"], "error": f"it gave no answer for any of the {sum(units.values())} scored units", **ran_in})
            continue  # every answer missing: no main figure, so the site would refuse the file
        worn = {pid: {"placement": site} for pid, site in (run.get("placements") or {}).items()} if device else run.get("people") or {}
        who = {pid: (worn.get(pid) or {}).get("person", pid) for pid in [*rows, *missed]}
        each = by_person(rows, who)
        entry = {"id": ds["id"], **({"device": devices[0]} if len(devices) > 1 else {}), "digest": ds["digest"], "people": len(each),
                 "total": len(set(who.values())), "missed": [{"person": p, "reason": missed[p]} for p in sorted(missed)],
                 "units": sum(units.values()), "metrics": with_interval(np.array(list(each.values())), of=rule.of, keep=keep)}
        if len(devices) > 1:
            sides = {devices[0]: Side(each, missed, worn)}
            sides |= {d: s for d in devices[1:] if (s := _side(labels, *runs[d], rule)) is not None}
            if site := _one_of(worn, "placement"):
                entry["placement"] = site
            if split := device_splits(devices, sides, rule, fits, keep):
                entry["splits"] = split
        elif split := splits(rows, missed, worn, rule, fits, keep):
            entry["placement"], entry["splits"] = "mixed", split
        elif (site := next((worn[pid].get("placement") for pid in rows if pid in worn), None)) is not None:
            entry["placement"] = site
        scored.append(entry)
    if not scored and not failed:
        raise Refused(f"{name} reads nothing in any held dataset of {task['id']}")
    got = {"status": "ok", "error": None, "ran_at": ran_at, "seconds": round(seconds), "image": image, "datasets": scored}
    if failed and (device or not scored):
        return {**got, "status": "failed", "error": failed[0]["error"], "datasets": []}
    return {**got, "failed": failed} if failed else got


def _write(place: Place, task: dict, name: str, head: dict, got: dict, runner: dict, say) -> dict:
    result = {**head, "status": got["status"], "error": got["error"], "ran_at": got["ran_at"], "seconds": got["seconds"], "runner": runner,
              "interval": {"method": "people resampled with replacement", "draws": DRAWS, "seed": SEED, "level": 0.95},
              "datasets": got["datasets"], **({"failed": got["failed"]} if got.get("failed") else {})}
    path = place.result(task["id"], name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    if got["status"] == "ok":
        for d in got["datasets"]:
            say(summary(task, name, d))
        for f in got.get("failed", []):
            say(f"{name} on {f['id']}: failed: {f['error']}")
    else:
        say(f"{name}: recorded as failed: {got['error']}")
    say(f"wrote {os.path.relpath(path, place.root) if path.is_relative_to(place.root) else path}")
    return result


def ran_on(place: Place, name: str, task: dict) -> list[dict]:
    """The task's held datasets the algorithm was run on: each needs a run, and one marked skipped (its recordings
    hold nothing the measure reads) is left out."""
    out = []
    for ds in held(task):
        run = run_path(place, name, ds, task["id"]) / "run.json"
        if not run.is_file():
            raise Refused(f"{name} has not been run on {ds['id']} for {task['id']}; run it first")
        if json.loads(run.read_text())["status"] != "skipped":
            out.append(ds)
    return out


def score(place: Place, algorithm: str, say=print, only: str | None = None) -> list[dict]:
    """An algorithm's result on each task its measures name, from its runs' predictions. With `only`, that one dataset's
    run is scored and every other dataset's entry, its time, seconds and image are kept from the committed result as they
    are, never scored again; if no dataset is left scored, the result fails as a whole."""
    alg = load_algorithm(place, algorithm)
    results = []
    for measure in alg["measures"]:
        for task in tasks_of(place, measure):
            datasets = ran_on(place, algorithm, task)
            if datasets and (only is None or any(ds["id"] == only for ds in datasets)):
                results.append(score_task(place, alg, task, datasets, only, say))
    if not results:
        raise Refused(f"{only} is not a dataset {algorithm} is run on" if only else f"{algorithm} reads nothing in any held dataset")
    return results


def score_task(place: Place, alg: dict, task: dict, held: list[dict], only: str | None, say) -> dict:
    algorithm, fits = alg["id"], (alg.get("fits") or {}).get("placement")
    head = {"task": task["id"], "algorithm": {"id": alg["id"], "repo": alg["repo"], "commit": alg["commit"]}, "by": "selftrials"}
    if only is None:
        got = _scored(place, algorithm, task, held, fits=fits)
        return _write(place, task, algorithm, head, got, {"version": RUNNER_VERSION, "image": got["image"]}, say)
    path = place.result(task["id"], algorithm)
    if not path.is_file():
        raise Refused(f"{algorithm} has no committed result to keep the other datasets from; score it whole first")
    kept = json.loads(path.read_text())
    if kept["status"] != "ok":
        raise Refused(f"{algorithm}'s committed result failed, so there is no dataset to keep; score it whole")
    if kept["algorithm"]["commit"] != alg["commit"]:
        raise Refused(f"{algorithm}'s committed result ran commit {kept['algorithm']['commit']}, the algorithm file names "
                      f"{alg['commit']}; score it whole")
    pins = {ds["id"]: ds["digest"] for ds in held}
    if any(d["id"] != only and pins.get(d["id"]) != d["digest"] for d in kept["datasets"]):
        raise Refused(f"{algorithm}'s committed result scores a dataset whose pin has changed; score it whole")
    if gone := [f["id"] for f in kept.get("failed", []) if f["id"] not in pins]:
        raise Refused(f"{algorithm}'s committed result names {gone[0]} as failed, which the task no longer holds; score it whole")
    new = _scored(place, algorithm, task, [ds for ds in held if ds["id"] == only], fits=fits)
    order = [ds["id"] for ds in held]
    datasets = sorted([d for d in kept["datasets"] if d["id"] != only] + new["datasets"], key=lambda d: order.index(d["id"]))
    ran_in = {"image": new["image"]} if new["image"] else {}
    failed = sorted([f for f in kept.get("failed", []) if f["id"] != only] + new.get("failed", [])
                    + ([{"id": only, "error": new["error"], **ran_in}] if new["status"] == "failed" else []), key=lambda f: order.index(f["id"]))
    got = {"status": "ok", "error": None, "ran_at": kept["ran_at"], "seconds": kept["seconds"], "datasets": datasets,
           **({"failed": failed} if failed else {})}
    if not datasets:
        got = {**got, "status": "failed", "error": failed[0]["error"], "failed": []}
    return _write(place, task, algorithm, head, got, kept["runner"], say)


def score_device(place: Place, device: str, say=print) -> list[dict]:
    """The device's own answers, written by extract, scored exactly as a run's: one result per task, no image."""
    dev = load_device(place, device)
    results = []
    for task_id in dict.fromkeys(o["task"] for o in dev["outputs"]):
        task = load_task(place, task_id)
        named = [o["dataset"] for o in dev["outputs"] if o["task"] == task_id]
        held = [ds for ds in task["datasets"] if ds["id"] in named and ds.get("download")]
        if len(held) != len(named):
            raise Refused(f"{device}: an output names a dataset {task_id} does not hold")
        got = _scored(place, device, task, held, device=True)
        if any(d["missed"] for d in got["datasets"]):
            raise Refused(f"{device}: its answers leave people out, and a device's answer has to cover everyone scored")
        results.append(_write(place, task, device, {"task": task_id, "device": {"id": device}, "by": "selftrials"}, got,
                              {"version": RUNNER_VERSION}, say))
    if not results:
        raise Refused(f"{device} has no output in any held dataset; there is nothing of it to score")
    return results


def summary(task: dict, name: str, d: dict) -> str:
    k = d["metrics"][task["metric"]["id"]]
    also = ", ".join(f"{m['id']} {d['metrics'][m['id']]['value']}" for m in task.get("also") or [] if m["id"] in d["metrics"])
    of = f" of {d['total']}" if d.get("missed") else ""
    return (f"{name} on {d['id']}: {task['metric']['name']} {k['value']} (95% {k['low']} to {k['high']}), "
            f"{also}, {d['people']}{of} people, {d['units']} scored")

