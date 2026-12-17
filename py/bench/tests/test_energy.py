"""Energy each minute: the reference by Weir's equation from the cart's breaths and from the mask's seconds, the minutes
scored in each bout, the device-answer rule for a bout's own total, Keytel's heart rate equation, the accelEE adapter's
resampling, and the held datasets' labels against the committed results."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
from bodydata import measures as mio

from selftrials_bench import extract
from selftrials_bench.datasets import habitslab as H
from selftrials_bench.datasets import weee as W

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("energy", ROOT / "py" / "bench" / "adapters" / "energy.py")
energy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(energy)
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
S = 10 ** 6


def test_weir_is_3_941_per_litre_of_oxygen_and_1_106_per_litre_of_carbon_dioxide():
    assert H.weir(np.array([1.0]), np.array([0.85]))[0] == pytest.approx(3.941 + 1.106 * 0.85)
    assert W.KCAL_PER_L == pytest.approx(4.8811)


def test_each_breath_holds_its_rate_from_the_breath_before_and_same_second_breaths_are_averaged():
    t = np.array([0, 30, 30, 60, 90], np.int64) * S
    rate = np.array([1.0, 2.0, 4.0, 5.0, 9.0])
    got = H.per_minute(t, rate, np.array([0, 30 * S, 31 * S]), gap_s=40)
    assert got[0] == pytest.approx((30 * 3.0 + 30 * 5.0) / 60)
    assert got[1] == pytest.approx((30 * 5.0 + 30 * 9.0) / 60)
    assert np.isnan(got[2])  # its last second is after the last breath


def test_a_minute_with_breaths_further_apart_than_the_limit_has_no_value():
    t = np.array([0, 10, 45, 70], np.int64) * S
    assert np.isnan(H.per_minute(t, np.ones(4), np.array([0]), gap_s=20)[0])
    assert H.per_minute(t, np.ones(4), np.array([0]), gap_s=40)[0] == pytest.approx(1.0)


def test_only_the_third_to_fifth_minutes_of_a_bout_are_scored_and_never_past_its_stop():
    full = H.Bout("walk", 0, 300 * S, True, 30.0)
    short = H.Bout("run", 1000 * S, 1230 * S, False, None)
    assert (H.steady_minutes([full, short]) // S).tolist() == [120, 180, 240, 1120]


def test_a_weee_phase_starting_before_the_one_before_it_is_left_out():
    info = {"Start_Sit": "2021-12-01 15:20:00", "Start_Stand": "2021-12-01 15:25:00",
            **{f"Start_{p}": "2021-12-01 11:05:00" for p in ("Cycle1", "Cycle2", "Run1", "Run2")}}
    spans, minutes, left = W.phase_minutes(info)
    assert [s[0] for s in spans] == ["Sit", "Stand"] and len(left) == 4
    assert len(minutes) == 6 and spans[1][3] - spans[1][2] == 300 * S


def test_a_mask_minute_needs_54_of_its_seconds_and_averages_those_above_zero():
    t = np.arange(60, dtype=np.int64) * S
    vo2 = np.full(60, 1000.0)
    vo2[:6] = 0
    assert W.mask_minutes(t, vo2, [0])[0] == pytest.approx(W.KCAL_PER_L)
    vo2[6] = 0
    assert np.isnan(W.mask_minutes(t, vo2, [0])[0])


def test_a_bouts_own_total_is_shared_by_each_minute_it_wholly_holds():
    grid = mio.given("windows", [120.0, 180.0, 400.0], 60)
    entry = {"grain_s": 300, "stamp": "start"}
    got = extract.prorated(np.array([0], np.int64), {"value": np.array([25.0])}, grid, entry)
    assert got[:2] == [5.0, 5.0] and np.isnan(got[2]) and all(type(v) is float for v in got)


def view(person: dict, hr: np.ndarray | None = None, placement: str = "wrist") -> mio.View:
    about = {"person": person, "device": {"placement": {"site": placement}}, "signals": {}, "duration_s": 600}
    arrays = {}
    if hr is not None:
        about["signals"]["hr"] = {"channels": [{"name": "value"}]}
        arrays = {"hr.t": np.arange(1, len(hr) + 1, dtype=float), "hr.value": hr}
    return mio.View(about, arrays)


def test_keytel_is_the_papers_equation_for_each_sex_on_the_minutes_mean_heart_rate():
    at = mio.given("windows", [0.0], 60)
    man = view({"sex": "male", "age_band": "30-34", "mass_kg": 80.0}, np.full(60, 120.0))
    woman = view({"sex": "female", "age_band": "30-34", "mass_kg": 60.0}, np.full(60, 120.0))
    assert energy.keytel(man, at)[0] == pytest.approx((-55.0969 + 0.6309 * 120 + 0.1988 * 80 + 0.2017 * 32) / 4.184)
    assert energy.keytel(woman, at)[0] == pytest.approx((-20.4022 + 0.4472 * 120 - 0.1263 * 60 + 0.074 * 32) / 4.184)


def test_keytel_answers_nothing_without_the_persons_body_or_enough_heart_rate_and_never_below_zero():
    at = mio.given("windows", [0.0], 60)
    assert np.isnan(energy.keytel(view({"sex": "male", "age_band": "30-34"}, np.full(60, 120.0)), at)[0])
    assert np.isnan(energy.keytel(view({"sex": "male", "age_band": "30-34", "mass_kg": 80.0}, np.full(20, 120.0)), at)[0])
    assert energy.keytel(view({"sex": "male", "age_band": "20-24", "mass_kg": 50.0}, np.full(60, 40.0)), at)[0] == 0.0


def ppg_view(person: dict, seconds: int, rate: float = 64.0, gap: tuple[int, int] | None = None) -> mio.View:
    """A light signal pulsing twice a second, 120 beats a minute, on its even grid; `gap` marks grid points missing."""
    t = np.arange(int(seconds * rate)) / rate
    missing = np.zeros(len(t), bool)
    if gap:
        missing[int(gap[0] * rate):int(gap[1] * rate)] = True
    about = {"person": person, "device": {"placement": {"site": "wrist"}}, "duration_s": seconds,
             "signals": {"ppg": {"channels": [{"name": "green", "light": "green"}], "rate_hz": rate}}}
    light = np.sin(2 * np.pi * 2.0 * t) ** 3
    return mio.View(about, {"ppg.t": t, "ppg.green": light, "ppg.even.green": light, "ppg.even.gap": missing})


def test_keytel_finds_the_beats_in_the_light_signal_when_the_view_holds_no_heart_rate():
    at = mio.given("windows", [60.0], 60)
    man = {"sex": "male", "age_band": "30-34", "mass_kg": 80.0}
    assert energy.keytel(ppg_view(man, 180), at)[0] == pytest.approx((-55.0969 + 0.6309 * 120 + 0.1988 * 80 + 0.2017 * 32) / 4.184, rel=0.01)


def test_keytel_leaves_out_beat_intervals_across_a_gap_in_the_light():
    t, hr = energy.heart_rate(ppg_view({}, 180, gap=(70, 120)))
    assert not ((t > 70) & (t < 120)).any()
    assert hr == pytest.approx(np.full(len(hr), 120.0), rel=0.02)


def test_accelee_gets_a_multiple_of_ten_a_second():
    class Even:
        def __init__(self, rate):
            self.rate = rate

        def even(self, name):
            n = int(self.rate * 10)
            return self.rate, {c: np.linspace(0, 1, n) for c in "xyz"}, np.zeros(n, bool)

    assert energy.tens(Even(20.0))[0] == 20 and energy.tens(Even(20.0))[1].shape == (200, 3)
    rate, xyz = energy.tens(Even(32.0))
    assert rate == 30 and xyz.shape == (300, 3) and xyz[-1, 0] < 1.0


@pytest.mark.skipif(not (DATA / "energy-activity" / "habitslab-2025" / "labels").is_dir(), reason="habitslab-2025 is not prepared")
def test_the_held_labels_give_the_committed_units():
    result = json.loads((ROOT / "bench" / "results" / "energy-activity" / "accelee-hildebrand-linear.json").read_text())
    for d in result["datasets"]:
        labels = DATA / "energy-activity" / d["id"] / "labels"
        assert sum(len(p.read_text().splitlines()) - 1 for p in labels.glob("*.csv")) == d["units"]
