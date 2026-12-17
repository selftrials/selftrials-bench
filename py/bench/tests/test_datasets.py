"""The datasets as recordings: the generic label rules on made-up recordings, and on the held data every converted
recording checked as format 0.2 and every label file compared with the one the readers prepared before recordings."""

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from bodydata import recording

from selftrials_bench.datasets import iso, labels as L, prepare as P
from selftrials_bench.datasets.dalia import on_dataset_time
from selftrials_bench.files import Place, load_task

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
BEFORE = Path(os.environ.get("SELFTRIALS_PREPARED", DATA))  # a data/bench folder the readers prepared, labels and all
TASKS = ("heart-rate-activity", "sleep-wake-night", "steps-walk")
S = 1_700_000_000 * 10 ** 6


def made_up(tmp: Path, ref: tuple[dict, pa.Table], dev: tuple[dict, pa.Table] | None = None, seconds: int = 60) -> recording.Recording:
    """A recording of a reference device and a watch beside it, each with the one stream given."""
    streams, tables = [], {}
    for name, pair in (("ref", ref), ("watch", dev)):
        if pair is not None:
            entry, table = pair
            streams.append({"id": f"{name}.{entry.pop('name')}", "device": name, "clock": "c", **entry,
                            "made_by": {"kind": "reference" if name == "ref" else "as-sold"}})
            tables[streams[-1]["id"]] = table
    d = {"format_version": "0.2.0", "id": "made-up", "person": {"pseudonym": "P01"},
         "session": {"kind": "session", "start": iso(S), "end": iso(S + seconds * 10 ** 6), "tz_offset_min": 0},
         "devices": [{"id": "ref", "model": "R", "firmware": None, "worn": "chest", "role": "reference", "route": {"name": "x", "tool": "x", "tool_version": None}},
                     {"id": "watch", "model": "W", "firmware": None, "worn": "left wrist", "role": "device", "route": {"name": "x", "tool": "x", "tool_version": None}}],
         "reference": "ref", "clocks": [{"id": "c", "kind": "device", "to_utc_ms": 0}], "consent": {"public": False, "basis": "own"},
         "streams": streams}
    return recording.open(recording.write(tmp / "rec", d, tables))


def us(values) -> pa.Array:
    return recording.stamps(np.asarray(values, np.int64), "us")


def test_heart_rate_from_beats_keeps_only_windows_the_watch_and_the_ecg_cover(tmp_path):
    beats = S + np.arange(-2, 62) * 10 ** 6
    ppg = np.array([*range(S, S + 20 * 10 ** 6, 40_000), *range(S + 21 * 10 ** 6, S + 61 * 10 ** 6, 40_000)])
    rec = made_up(tmp_path, ({"name": "beats", "kind": "beat-intervals", "unit": "ms"}, pa.table({"t": us(beats[1:]), "ms": np.diff(beats) / 1000.0})),
                  ({"name": "ppg", "kind": "ppg", "unit": "channels", "rate_hz": 25, "channels": [{"name": "g", "unit": "adc", "light": "green"}]},
                   pa.table({"t": us(ppg), "g": np.zeros(len(ppg))})))
    rule = L.Rule("heart-rate", "ref.beats", keep=(L.Keep("watch.ppg", "gaps", "watch signal missing"),))
    b = L.build(rec, rule, {"kind": "windows", "width_s": 8, "step_s": 2}, "P01")
    assert b.keys[:3] == ["0", "2", "4"] and len(b.keys) == 27
    assert [k for k, w in zip(b.keys, b.why) if w] == ["12", "14", "16", "18", "20"]  # each touches the second with no sample
    assert set(b.value[b.scored]) == {60.0}
    L.write(tmp_path / "labels", b, rule)
    assert (tmp_path / "labels" / "P01.csv").read_text().splitlines()[:2] == ["t,label", "0,60.0000"]


def test_a_given_grid_is_the_reference_streams_own_rows_and_half_median_takes_entries_off_it(tmp_path):
    stages = pa.table({"t": us(S + np.arange(4) * 30 * 10 ** 6), "end": us(S + np.arange(1, 5) * 30 * 10 ** 6),
                       "stage": ["wake", "n2", "unknown", "rem"]})
    accel = np.concatenate([S + np.arange(0, 60 * 10 ** 6, 100_000), S + np.arange(60, 90) * 10 ** 6, S + np.arange(90 * 10 ** 6, 120 * 10 ** 6, 100_000)])
    rec = made_up(tmp_path, ({"name": "stages", "kind": "sleep-stage", "unit": "stage", "scored_by": {"kind": "psg"}}, stages),
                  ({"name": "motion", "kind": "motion", "unit": "g", "rate_hz": 10}, pa.table({"t": us(accel), **{c: np.zeros(len(accel)) for c in "xyz"}})),
                  seconds=120)
    rule = L.Rule("sleep-wake", "ref.stages", given=True, digits=0, keep=(L.Keep("watch.motion", "half-median", "too few samples"),))
    b = L.build(rec, rule, "given", "P01")
    assert b.keys == ["0", "30", "60", "90"] and b.asked.tolist() == [True, True, False, True]
    assert b.why == [None, None, "too few samples", None] and b.value[[0, 1, 3]].tolist() == [0, 1, 1]
    g = L.asked_grid(rec, rule, "given")
    assert g.kind == "epochs" and g.t.tolist() == [0, 30, 90] and g.end.tolist() == [30, 60, 120]


def test_steps_are_counted_in_the_span_from_events_and_summed_from_counts(tmp_path):
    events = pa.table({"t": us(S + np.array([1, 2, 59_999_999]))})
    rec = made_up(tmp_path, ({"name": "steps", "kind": "step-events", "unit": "step"}, events))
    b = L.build(rec, L.Rule("steps", "ref.steps", digits=0), {"kind": "spans"}, "P01")
    assert b.keys == ["0"] and b.value.tolist() == [3.0]
    counts = pa.table({"t": us([S + 30 * 10 ** 6, S + 60 * 10 ** 6]), "value": [10.0, 12.0]})
    rec = made_up(tmp_path / "b", ({"name": "steps", "kind": "steps", "unit": "count", "grain_s": 30, "stamp": "end"}, counts))
    assert L.build(rec, L.Rule("steps", "ref.steps", digits=0), {"kind": "spans"}, "P01").value.tolist() == [22.0]


def test_each_device_answers_on_its_own_rows_with_unix_keys_and_its_status_says_why_one_is_not_scored(tmp_path):
    ecg = pa.table({"t": us(S + np.array([1, 2, 4]) * 10 ** 6), "value": [60.0, 61.0, 63.0]})
    dev = pa.table({"t": us(S + np.arange(1, 5) * 10 ** 6), "value": [70.0, 0.0, 71.0, 72.0], "status": np.array([0, 2, 0, 0], np.int32)})
    rec = made_up(tmp_path, ({"name": "hr", "kind": "heart-rate", "unit": "bpm", "grain_s": 1, "stamp": "end"}, ecg),
                  ({"name": "hr", "kind": "heart-rate", "unit": "bpm", "grain_s": 1, "stamp": "end", "status_ok": [0]}, dev))
    rule = L.Rule("heart-rate", "ref.hr", answers="heart-rate", digits=None, keys="unix")
    [b] = [L.build(rec, rule, "given", "P01", d) for d in L.devices(rec, rule)]
    assert b.keys[0] == "1700000000" and b.why == [None, "status 2", L.NO_REFERENCE, None]
    assert [L.text(v, None) for v in b.value[b.scored]] == ["60.0", "63.0"]


def test_the_bands_heart_rate_is_at_or_before_a_window_end_on_both_clocks_alike():
    from fractions import Fraction

    where = np.array([10, 11, 12, 14, 15, 16, 17], np.int64)  # sample 3 of BVP.csv was left out of the dataset
    stamps = on_dataset_time(where, Fraction(0), Fraction(9, 64), Fraction(64), 12)
    for j in range(1, len(where) + 1):
        watch_end = Fraction(int(where[j - 1]) + 1, 64)
        on_watch = [k for k in range(12) if Fraction(9, 64) + Fraction(k, 64) <= watch_end]
        on_dataset = [k for k in range(12) if stamps[k] <= j * 15_625]
        assert on_watch == on_dataset


def held(task: str) -> tuple[Place, list[dict]]:
    place = Place(ROOT, DATA)
    sets = [d for d in load_task(place, task)["datasets"] if d.get("download")]
    missing = [d["id"] for d in sets if not place.raw(d["id"]).is_dir() or not (BEFORE / task / d["id"] / "labels").is_dir()]
    if missing:
        pytest.skip(f"{task}: {', '.join(missing)} not held with labels the readers prepared (set SELFTRIALS_BENCH_DATA and SELFTRIALS_PREPARED)")
    return place, sets


@pytest.mark.parametrize("task", TASKS)
def test_every_label_file_is_the_one_the_readers_prepared(task):
    place, _ = held(task)
    assert P.compare(place, task, BEFORE, say=lambda *_: None) == []


@pytest.mark.parametrize("task", TASKS)
def test_every_held_recording_checks_as_format_0_2(task):
    place, sets = held(task)
    for ds in sets:
        folders = [p for p in sorted((place.data / "recordings" / ds["id"]).iterdir()) if p.is_dir()]
        assert len(folders) >= ds["people"]
        for f in folders:
            assert recording.check(f) == [], f
            assert recording.open(f).version == (0, 2, 0)
