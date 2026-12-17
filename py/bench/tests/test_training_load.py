"""Training load: Banister's TRIMP and its anchors, the two copies of the rule (the bench's and the one inside the
images) held equal, the minutes a span is read in, and when the chest, a device or a method answers a span."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from selftrials_bench import training_load as T

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("ppg_hr", ROOT / "py" / "bench" / "adapters" / "ppg_hr.py")
ppg_hr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ppg_hr)
M = 60_000_000  # a minute in microseconds


def test_one_minute_halfway_between_rest_and_maximum_is_banisters_men_term():
    top = 208 - 0.7 * 30  # no age band: 30
    assert T.trimp(np.array([60 + 0.5 * (top - 60)]), None) == pytest.approx(0.5 * 0.64 * np.exp(1.92 * 0.5))


def test_women_take_their_own_pair_and_the_middle_of_their_age_band():
    rest, top, pair = T.anchors({"sex": "female", "age_band": "40-44"})
    assert (rest, top, pair) == (60.0, pytest.approx(208 - 0.7 * 42), (0.86, 1.67))
    assert T.anchors({"sex": None, "age_band": None})[1:] == (pytest.approx(187.0), (0.64, 1.92))


def test_heart_rate_below_rest_counts_nothing_and_above_maximum_counts_as_maximum():
    assert T.trimp(np.array([40.0, 59.0]), None) == 0.0
    assert T.trimp(np.array([240.0]), None) == pytest.approx(0.64 * np.exp(1.92))


@pytest.mark.parametrize("person", [None, {"sex": "female", "age_band": "25-29"}, {"sex": "male", "age_band": "60-64"},
                                    {"sex": "male", "age_band": "85+"}])
def test_the_images_copy_of_trimp_gives_the_same_number_as_the_bench(person):
    hr = np.random.default_rng(7).uniform(40, 210, 90)
    assert ppg_hr.trimp(hr, person) == T.trimp(hr, person)
    assert (ppg_hr.REST_BPM, ppg_hr.AGE_IF_UNKNOWN, ppg_hr.MEN, ppg_hr.WOMEN) == (T.REST_BPM, T.AGE_IF_UNKNOWN, T.MEN, T.WOMEN)


def test_a_minute_without_a_value_takes_the_one_before_and_leading_ones_take_the_first():
    got = T.filled(np.array([np.nan, 90.0, np.nan, np.nan, 120.0, np.nan]))
    assert got.tolist() == [90.0, 90.0, 90.0, 90.0, 120.0, 120.0]


def test_minutes_are_counted_from_the_span_start_and_a_last_part_minute_is_left_out():
    t = np.array([0, 30, 130, 185], np.int64) * 1_000_000
    got = T.minute_means(t, np.array([80.0, 100.0, 140.0, 999.0]), 0, 3 * M + 10_000_000)
    assert got[0] == 90.0 and np.isnan(got[1]) and got[2] == 140.0 and len(got) == 3  # 185 s is in the part-minute


def test_a_device_answers_a_span_only_where_its_readings_fall_in_half_its_minutes():
    grid = SimpleNamespace(t=np.array([0.0, 600.0]), end=np.array([240.0, 840.0]))
    t = np.array([10, 70, 610], np.int64) * 1_000_000  # two of the first span's four minutes, one of the second's
    got = T.device(t, {"value": np.array([100.0, 110.0, 130.0])}, grid, {})
    assert got[0] == pytest.approx(T.trimp(np.array([100.0, 110.0, 110.0, 110.0]), None)) and np.isnan(got[1])


def test_a_method_answers_a_minute_from_the_windows_that_start_in_it_as_the_reference_does():
    starts = np.arange(0.0, 240.0 - 8 + 1e-9, 2.0)
    hr = np.where(starts < 120, 100.0, 140.0)
    hr[(starts >= 120) & (starts < 180) & (starts % 4 == 0)] = np.nan  # half the third minute's windows, still kept
    assert ppg_hr.load_of(hr, starts, 0.0, 240.0) == pytest.approx(T.trimp(np.array([100.0, 100.0, 140.0, 140.0]), None))
    hr[starts < 180] = np.nan
    assert np.isnan(ppg_hr.load_of(hr, starts, 0.0, 240.0))  # one minute of four
