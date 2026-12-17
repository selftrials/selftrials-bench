"""Each scoring rule on made-up numbers small enough to work out by hand."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from selftrials_bench import score
from selftrials_bench.files import Refused


def files(tmp_path: Path, labels: dict[str, str], answers: dict[str, str]) -> tuple[Path, Path]:
    lab, out = tmp_path / "labels", tmp_path / "out"
    lab.mkdir()
    out.mkdir()
    (lab / "about.json").write_text(json.dumps({"people": len(labels)}))
    for pid, text in labels.items():
        (lab / f"{pid}.csv").write_text("t,label\n" + text)
    for pid, text in answers.items():
        (out / f"{pid}.csv").write_text("t,value\n" + text)
    return lab, out


def test_numbers_give_error_bias_limits_and_tolerance():
    rule = score.rule_for("hrv")
    assert rule.ids == ("mae-ms", "within-10-pct", "bias-ms", "loa-low-ms", "loa-high-ms", "answered",
                        "night-mae-ms", "night-bias-ms", "night-loa-low-ms", "night-loa-high-ms")
    m = rule.of(rule.per(np.array([50.0, 40.0, 30.0, 20.0]), np.array([55.0, 38.0, np.nan, 20.5])))
    d = np.array([5.0, -2.0, 0.5])
    assert m["mae-ms"] == pytest.approx(2.5) and m["bias-ms"] == pytest.approx(d.mean())
    assert m["loa-low-ms"] == pytest.approx(d.mean() - 1.96 * d.std(ddof=1))
    assert m["loa-high-ms"] == pytest.approx(d.mean() + 1.96 * d.std(ddof=1))
    assert m["within-10-pct"] == 0.75 and m["answered"] == 0.75  # 5 ms of 50 is within 10%; the unanswered one never is


def test_each_wave_one_number_names_its_tolerances():
    assert score.rule_for("heart-rate").ids[:3] == ("mae-bpm", "within-5-bpm", "within-10-bpm")
    assert score.rule_for("resting-hr").ids[:2] == ("mae-bpm", "within-5-bpm")
    assert score.rule_for("breathing").ids[:2] == ("mae-brpm", "within-2-brpm")
    assert score.rule_for("vo2max").ids[:2] == ("mae-ml-kg-min", "within-1-met")


def test_a_measure_that_keeps_unanswered_nights_is_scored_on_the_rest(tmp_path):
    lab, out = files(tmp_path, {"a": "0,52\n86400,55\n", "b": "0,60\n"}, {"a": "0,50\n86400,nan\n", "b": "0,63\n"})
    m, people, units, _ = score.score_dataset(lab, out, "resting-hr")
    assert (people, units) == (2, 3)
    assert m["mae-bpm"]["value"] == 2.5 and m["bias-bpm"]["value"] == 0.5 and m["answered"]["value"] == pytest.approx(0.6667)
    (out / "b.csv").write_text("t,value\n0,-3\n")
    with pytest.raises(Refused, match="is not a number of zero or more, or nan"):
        score.score_dataset(lab, out, "resting-hr")


def test_a_nights_mean_over_its_answered_windows_is_scored_on_both_sides():
    rule = score.rule_for("hrv")
    a = rule.per(np.array([50.0, 40.0, 30.0]), np.array([56.0, 40.0, np.nan]))  # night means 48 against 45
    b = rule.per(np.array([20.0, 30.0]), np.array([20.0, 28.0]))  # 24 against 25
    c = rule.per(np.array([20.0]), np.array([np.nan]))  # no answer: not a night
    m = rule.of(a + b + c)
    d = np.array([3.0, -1.0])
    assert (m["night-mae-ms"], m["night-bias-ms"]) == (2.0, 1.0)
    assert m["night-loa-high-ms"] == pytest.approx(d.mean() + 1.96 * d.std(ddof=1))


def test_heart_rate_scores_exactly_as_the_old_three_column_rule():
    rng = np.random.default_rng(7)
    people = [(rng.uniform(50, 150, n), rng.uniform(50, 150, n)) for n in rng.integers(20, 200, 25)]
    old = np.array([[len(t), np.abs(p - t).sum(), np.sum(np.abs(p - t) <= 10.0)] for t, p in people], float)
    was = score.with_interval(old, of=lambda c: {"mae-bpm": c[1] / c[0], "within-10-bpm": c[2] / c[0]})
    rule = score.rule_for("heart-rate")
    now = score.with_interval(np.array([rule.per(t, p) for t, p in people]), of=rule.of, keep=["mae-bpm", "within-10-bpm"])
    assert json.dumps(now) == json.dumps(was)


def test_stages_give_kappa_per_stage_and_three_classes():
    w, li, de, re_, nrem = 0, 1, 2, 3, 4
    rule = score.rule_for("sleep-stages")
    truth = np.array([w, li, li, de, re_, re_])
    m = rule.of(rule.per(truth, np.array([w, li, de, de, re_, li])))
    assert m["accuracy-4"] == pytest.approx(4 / 6) and m["cohen-kappa-4"] == pytest.approx((4 / 6 - 9 / 36) / (1 - 9 / 36))
    assert (m["light-found"], m["light-precision"], m["deep-found"], m["deep-precision"]) == (0.5, 0.5, 1.0, 0.5)
    assert (m["rem-found"], m["rem-precision"], m["wake-found"]) == (0.5, 1.0, 1.0)
    assert m["accuracy-3"] == pytest.approx(5 / 6) and (m["nrem-found"], m["nrem-precision"]) == (1.0, 0.75)
    chance3 = (1 * 1 + 3 * 4 + 2 * 1) / 36
    assert m["cohen-kappa-3"] == pytest.approx((5 / 6 - chance3) / (1 - chance3))
    three = rule.of(rule.per(truth, np.array([w, nrem, nrem, nrem, re_, nrem])))  # the same calls, in 3 classes
    assert {k: three[k] for k in ("accuracy-3", "cohen-kappa-3", "nrem-precision")} == {k: m[k] for k in ("accuracy-3", "cohen-kappa-3", "nrem-precision")}
    assert all(np.isnan(three[k]) for k in ("cohen-kappa-4", "accuracy-4", "light-found", "deep-precision"))
    with pytest.raises(Refused, match="mix nrem with light or deep"):
        rule.per(truth, np.array([w, nrem, de, de, re_, re_]))


def test_a_three_class_algorithm_has_no_four_class_figures_in_its_result(tmp_path):
    lab, out = files(tmp_path, {"a": "0,wake\n30,light\n60,deep\n90,rem\n"}, {"a": "0,wake\n30,nrem\n60,nrem\n90,wake\n"})
    m, _, _, _ = score.score_dataset(lab, out, "sleep-stages")
    assert sorted(m) == sorted(["cohen-kappa-3", "accuracy-3", "wake-found", "wake-precision", "nrem-found", "nrem-precision", "rem-found"])
    assert m["accuracy-3"]["value"] == 0.75


def test_stage_files_are_read_as_words_and_a_stage_never_called_has_no_precision(tmp_path):
    lab, out = files(tmp_path, {"a": "0,wake\n30,deep\n60,rem\n"}, {"a": "0,wake\n30,light\n60,rem\n"})
    m, _, units, _ = score.score_dataset(lab, out, "sleep-stages")
    assert units == 3 and m["accuracy-4"]["value"] == pytest.approx(0.6667)
    assert "deep-precision" not in m and m["deep-found"]["value"] == 0.0
    (out / "a.csv").write_text("t,value\n0,wake\n30,n2\n60,rem\n")
    with pytest.raises(Refused, match="'n2' at t=30 is not one of the measure's labels"):
        score.score_dataset(lab, out, "sleep-stages")


def test_beats_match_within_150_ms_each_answer_once():
    assert score.beat_counts([[1.0, 2.0, 3.0]], [[1.1, 2.2, 2.9, 4.0]]).tolist() == [2, 2, 1]
    assert score.beat_counts([[0.0]], [[0.15]]).tolist() == [1, 0, 0]
    assert score.beat_counts([[1.0]], [[0.95, 1.05]]).tolist() == [1, 1, 0]
    m = score.beat_metrics(np.array([2.0, 2.0, 1.0]))
    assert (m["beat-f1"], m["beats-found"], m["beat-precision"]) == (pytest.approx(4 / 7), pytest.approx(2 / 3), 0.5)


def test_beat_files_hold_a_row_per_beat_and_a_span_with_none_found_misses_them_all(tmp_path):
    lab, out = files(tmp_path, {"a": "0,0.5\n0,1.5\n60,60.4\n"}, {"a": "0,0.52\n0,1.49\n0,1.9\n"})
    m, _, units, _ = score.score_dataset(lab, out, "beats")
    assert units == 2 and m["beats-found"]["value"] == pytest.approx(0.6667) and m["beat-precision"]["value"] == pytest.approx(0.6667)


def test_a_nights_totals_follow_the_scoring_manual():
    truth = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    assert score.night_totals(truth, False, 0.5) == [2.0, 50.0, 1.0, 1.0]  # tst, efficiency, latency, wake after onset
    assert score.night_totals(np.zeros(6, int), False, 0.5) == [0.0, 0.0, 3.0, 0.0]
    staged = score.night_totals(np.array([0, 1, 2, 2, 0, 3]), True, 0.5)
    assert staged == [2.0, pytest.approx(100 * 4 / 6), 0.5, 0.5, 0.5, 1.0, 0.5, 1.5]  # then light, deep, rem, nrem
    three = score.night_totals(np.array([0, 4, 4, 4, 0, 3]), True, 0.5)
    assert three[:4] == staged[:4] and np.isnan(three[4]) and np.isnan(three[5]) and three[6:] == [0.5, 1.5]


def test_totals_give_bias_and_limits_over_nights(tmp_path):
    lab, out = files(tmp_path, {"a": "0,0\n30,0\n60,1\n90,1\n120,0\n150,1\n180,1\n210,0\n", "b": "0,0\n30,1\n60,1\n90,1\n"},
                     {"a": "0,0\n30,1\n60,1\n90,1\n120,1\n150,1\n180,0\n210,0\n", "b": "0,0\n30,1\n60,1\n90,1\n"})
    m, people, units, _ = score.score_dataset(lab, out, "sleep-wake", view="sleep-totals")
    assert (people, units) == (2, 12)
    d = np.array([0.5, 0.0])  # a: 2.5 against 2 minutes asleep; b: the same
    assert m["tst-bias-min"]["value"] == 0.25 and m["tst-mae-min"]["value"] == 0.25
    assert m["tst-loa-high-min"]["value"] == pytest.approx(d.mean() + 1.96 * d.std(ddof=1), abs=1e-4)
    assert m["se-bias-pct"]["value"] == 6.25 and m["sol-bias-min"]["value"] == -0.25 and m["waso-bias-min"]["value"] == 0.0
    assert "deep-bias-min" not in m


def test_a_task_names_only_metrics_its_rule_works_out_and_gets_only_those():
    task = {"id": "t", "measure": "heart-rate", "metric": {"id": "mae-bpm"}, "also": [{"id": "within-10-bpm"}]}
    rule, keep = score.task_rule(task)
    assert keep == ["mae-bpm", "within-10-bpm"]
    assert score.task_rule({**task, "also": [{"id": "bias-bpm"}, {"id": "loa-low-bpm"}]})[1] == ["mae-bpm", "bias-bpm", "loa-low-bpm"]
    with pytest.raises(Refused, match="t names kappa, which the scorer doesn't work out for heart-rate"):
        score.task_rule({**task, "also": [{"id": "kappa"}]})
    totals = {"id": "n", "measure": "sleep-wake", "score": "sleep-totals", "metric": {"id": "tst-mae-min"}, "at": {"kind": "epochs"}}
    assert score.task_rule(totals)[0].ids[0] == "tst-mae-min"


def test_measures_and_views_the_scorer_cannot_read_are_refused():
    with pytest.raises(Refused, match="gives pulse, which the scorer has no way to read"):
        score.rule_for("pulse")
    with pytest.raises(Refused, match="sleep-totals is no way the scorer has of scoring heart-rate"):
        score.rule_for("heart-rate", "sleep-totals")



def test_af_windows_give_sensitivity_specificity_and_episodes():
    rule = score.rule_for("af")
    assert rule.ids[0] == "af-balanced-accuracy" and "answered" in rule.ids
    truth = np.array([0, 1, 1, 1, 0, 0, 1, 0, 0, 1], float)
    pred = np.array([0, 1, np.nan, 0, 1, 1, 0, 0, np.nan, 1])
    c = rule.per(truth, pred)
    assert list(c) == [2, 5, 2, 5, 4, 8, 10, 3, 2, 3, 2]  # the unanswered AF window is missed, the other not cleared
    m = rule.of(c)
    assert m["af-sensitivity"] == 0.4 and m["af-specificity"] == 0.4 and m["af-balanced-accuracy"] == 0.4
    assert m["af-precision"] == 0.5 and m["af-f1"] == pytest.approx(2 * 2 / (5 + 4))
    assert m["af-episodes-found"] == pytest.approx(2 / 3) and m["af-episode-precision"] == pytest.approx(2 / 3)
    assert m["answered"] == 0.8
    assert score.binary_or_none("nan") != score.binary_or_none("nan") and score.binary_or_none("1") == 1.0
    with pytest.raises(ValueError):
        score.binary_or_none("0.5")


def test_af_pools_people_with_and_without_af(tmp_path: Path):
    lab, out = files(tmp_path, {"A": "0,0\n30,0\n", "B": "0,1\n30,0\n"}, {"A": "0,0\n30,1\n", "B": "0,1\n30,nan\n"})
    got, people, units, missed = score.score_dataset(lab, out, "af", keep=list(score.AF_IDS))
    assert people == 2 and units == 4 and missed == []
    assert got["af-sensitivity"]["value"] == 1.0 and got["af-specificity"]["value"] == pytest.approx(1 / 3, abs=1e-4)


WAVE_ONE = [("sleep-wake", None), ("steps", None), ("heart-rate", None), ("resting-hr", None), ("hrv", None),
            ("breathing", None), ("sleep-stages", None), ("beats", None), ("sleep-wake", "sleep-totals"),
            ("sleep-stages", "sleep-totals"), ("vo2max", None), ("apnea", None), ("energy", None), ("cadence", None), ("af", None),
            ("stress", None), ("training-load", None), ("activity", None), ("active-minutes", None)]


def test_the_site_knows_every_metric_the_rules_work_out():
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("node is not installed")
    ts = Path(__file__).resolve().parents[3] / "web" / "lib" / "bench-measures.ts"
    if not ts.is_file():
        pytest.skip("the site is not in the exported bench")
    got = subprocess.run(["node", "--experimental-strip-types", "--no-warnings", "-e",
                          f"import({json.dumps(str(ts))}).then(m => console.log(JSON.stringify(m.METRICS)))"],
                         capture_output=True, text=True, check=True)
    site = json.loads(got.stdout)
    ours = {k for m, v in WAVE_ONE for k in score.rule_for(m, v).ids}
    assert sorted(ours - set(site)) == [] and sorted(set(site) - ours) == []
    assert all(site[k]["better"] == "zero" for k in ours if re.match(r"(\w+-)?(bias|loa-low|loa-high)-", k))
