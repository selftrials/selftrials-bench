"""Activity and active minutes: each minute's activity from the condition span holding it, a given grid of back-to-back
reference minutes grouped by activity, the 3-MET count for the person's own mass, the two adapters' minute counting,
and the held datasets' labels against the committed results."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from bodydata.measures import ACTIVITIES, MEASURES

from selftrials_bench.datasets import labels as L

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
S = 10 ** 6


def adapter(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "py" / "bench" / "adapters" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def streams(monkeypatch, table: dict, mass: float | None = 60.0):
    """A recording whose spans_of reads `table` (stream id to (starts, ends, columns)), for a person of `mass` kg."""
    monkeypatch.setattr(L, "spans_of", lambda rec, sid, only_ok=True: (*table[sid], None))
    return SimpleNamespace(id="P1", description={"person": {"mass_kg": mass} if mass else {}})


def test_runs_within_join_back_to_back_minutes_inside_one_activity_only(monkeypatch):
    mins = np.array([120, 180, 240, 420, 480, 600], np.int64) * S
    rec = streams(monkeypatch, {"cart.energy": (mins, mins + 60 * S, {}),
                                "cart.activities": (np.array([0, 400]) * S, np.array([300, 700]) * S, {})})
    a, b = L.runs_within(rec, L.Rule("active-minutes", "cart.energy", given=True, within="cart.activities"))
    assert (a // S).tolist() == [120, 420, 600] and (b // S).tolist() == [300, 540, 660]


def test_a_minute_is_active_from_3_kcal_per_kg_an_hour(monkeypatch):
    mins = np.array([0, 60, 120], np.int64) * S
    rec = streams(monkeypatch, {"e": (mins, mins + 60 * S, {"value": np.array([2.99, 3.0, 9.0])})})
    value, why = L.active_minutes(rec, L.Rule("active-minutes", "e"), np.array([0]), np.array([180 * S]))
    assert value.tolist() == [2.0] and why == [None]  # 60 kg: 3 kcal/min is 3 METs
    with pytest.raises(L.Refused):
        L.active_minutes(streams(monkeypatch, {"e": (mins, mins + 60 * S, {"value": np.ones(3)})}, mass=None),
                         L.Rule("active-minutes", "e"), np.array([0]), np.array([180 * S]))


def test_a_minute_takes_its_activity_from_the_span_wholly_holding_it(monkeypatch):
    cols = {"condition": np.array(["rest", "run", "other"]), "words": np.array(["Sit", "Run1", "squats"])}
    rec = streams(monkeypatch, {"c": (np.array([0, 300, 600]) * S, np.array([300, 600, 900]) * S, cols)})
    rule = L.Rule("activity", "c", words=ACTIVITIES, relabel=(("Sit", "sedentary"),))
    starts = np.array([0, 270, 360, 600]) * S
    value, why = L.activity_labels(rec, rule, starts, starts + 60 * S)
    assert [ACTIVITIES[int(v)] for v in value[:1]] == ["sedentary"] and ACTIVITIES[int(value[2])] == "run"
    assert why[1] == L.NO_REFERENCE and why[3] == L.NOT_AN_ACTIVITY


def test_active_minutes_carry_the_persons_body_as_energy_does():
    assert MEASURES["active-minutes"].person == MEASURES["energy"].person


def test_ggir_counts_5_second_epochs_at_or_over_its_threshold_as_minutes(monkeypatch):
    ggir = adapter("ggir_activity")
    enmo = np.array([150.0] * 12 + [99.0] * 12 + [100.0] * 6)
    monkeypatch.setattr(ggir, "enmo_mg", lambda rate, xyz: (enmo, 100.0))
    view = SimpleNamespace(even=lambda n: (10.0, {c: np.zeros(1500) for c in "xyz"}, None),
                           covered=lambda n, at: np.array([True, True, False]))
    at = SimpleNamespace(t=np.array([0.0, 60.0, 0.0]), end=np.array([150.0, 150.0, 60.0]))
    got = ggir.ggir(view, at)
    assert got[:2] == [1.5, 0.5] and np.isnan(got[2])


def test_accelee_counts_whole_minutes_at_3_mets(monkeypatch):
    energy = adapter("energy")
    per_s = {s: (0.06 if s < 60 else 0.04) for s in range(180)}
    monkeypatch.setattr(energy, "per_second", lambda method, view: per_s)
    view = SimpleNamespace(person={"mass_kg": 80}, placement="wrist", covered=lambda n, at: np.array([True, True]))
    at = SimpleNamespace(t=np.array([0.0, 60.0]), end=np.array([120.0, 180.0]))
    assert energy.ACTIVE["linear"](view, at) == [1.0, 0.0]


@pytest.mark.parametrize("task", ["activity-type", "active-minutes"])
def test_the_held_labels_give_the_committed_units(task):
    results = sorted((ROOT / "bench" / "results" / task).glob("*.json"))
    if not results or not (DATA / task / "habitslab-2025" / "labels").is_dir():
        pytest.skip(f"{task} has no result or is not prepared")
    for d in json.loads(results[0].read_text())["datasets"]:
        labels = DATA / task / d["id"] / "labels"
        assert sum(len(p.read_text().splitlines()) - 1 for p in labels.glob("*.csv")) == d["units"]
