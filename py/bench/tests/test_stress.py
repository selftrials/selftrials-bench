"""Stress spans: the scorer's per-person AUROC and rating Spearman, the protocols' phases, Baevsky's index, the split by
device where two devices sat at one site, and the prepared datasets against the committed results."""

import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from selftrials_bench import score
from selftrials_bench.check import check_bench
from selftrials_bench.datasets import hongn

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("stress", ROOT / "py" / "bench" / "adapters" / "stress.py")
stress = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stress)
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
S = 10 ** 6


def test_a_span_is_rest_or_task_with_its_rating_and_an_answer_is_a_number():
    assert score.span_word("rest 3") == (0.0, 3.0)
    assert score.span_word("task 4.5") == (1.0, 4.5)
    word, rating = score.span_word("task")
    assert word == 1.0 and np.isnan(rating)
    assert score.span_word("12.40")[0] == 12.4
    for bad in ("inf", "task nan", "walk"):
        with pytest.raises(ValueError):
            score.span_word(bad)


def test_auroc_is_the_share_of_task_and_rest_pairs_ordered_right_ties_counting_half():
    pos, neg = np.array([3.0, 5.0, 2.0]), np.array([1.0, 2.0, 4.0, 0.5])
    brute = np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg])
    assert score.rank_auc(pos, neg) == pytest.approx(brute)
    assert score.rank_auc(np.array([2.0]), np.array([1.0])) == 1.0
    assert score.rank_auc(np.array([1.0]), np.array([2.0])) == 0.0
    assert score.rank_auc(np.array([1.0]), np.array([1.0])) == 0.5


def test_spearman_is_the_correlation_of_ranks_and_nothing_where_either_side_is_flat():
    x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 30.0, 20.0, 40.0])
    assert score.spearman(x, y) == pytest.approx(0.8)
    assert np.isnan(score.spearman(x, np.ones(4)))


def test_a_person_counts_toward_the_auroc_and_the_spearman_only_where_they_have_both_sides():
    truth = np.array([[0, 2], [1, 6], [0, 3], [1, 7], [1, np.nan]], float)
    pred = np.array([[1.0], [5.0], [2.0], [np.nan], [4.0]])
    has_auc, auc, has_rho, rho, n, answered = score.contrast_counts(truth, pred)
    assert (has_auc, auc, n, answered) == (1, 1.0, 5, 4)
    assert has_rho == 1 and rho == pytest.approx(1.0)
    only_rest = score.contrast_counts(np.array([[0, np.nan], [0, np.nan]]), np.array([[1.0], [2.0]]))
    assert only_rest[0] == 0 and only_rest[2] == 0
    pooled = score.contrast_counts(truth, pred) + only_rest + score.contrast_counts(truth, -pred)
    m = score.contrast_metrics(pooled)
    assert m["task-auroc"] == pytest.approx(0.5) and m["rating-spearman"] == pytest.approx(0.0)
    assert m["answered"] == pytest.approx(10 / 12)
    assert score.rule_for("stress", None).ids == ("task-auroc", "rating-spearman", "answered")


def test_the_protocols_phases_follow_the_presses_and_a_baseline_needs_the_band_on():
    v1 = hongn.phases("V1", [k * 100 * S for k in range(13)], 0)
    assert [p[:2] for p in v1][:3] == [("Baseline", "rest"), ("Stroop", "stress-task"), ("First Rest", "rest")]
    assert (v1[1][2], v1[1][3]) == (200 * S, 300 * S)
    presses = [1000 * S + k * 100 * S for k in range(9)]
    assert hongn.phases("V2", presses, 0)[0] == ("Baseline", "rest", 1000 * S - hongn.BASELINE_S * S, 1000 * S)
    assert hongn.phases("V2", presses, 900 * S)[0][0] == "TMCT"


class _View:
    def covered(self, name, at):
        return np.ones(len(at.t), bool)


class _Grid:
    t, end = np.array([0.0, 100.0]), np.array([100.0, 101.0])


def test_baevsky_is_the_modal_share_over_twice_the_mode_times_the_range(monkeypatch):
    rr = [80] * 8 + [90] * 2
    peaks = np.concatenate([[100], 100 + np.cumsum(rr)])
    monkeypatch.setattr(stress, "_beats", lambda view: (None, peaks, 100.0))
    got = stress.baevsky(_View(), _Grid())
    assert got[0] == pytest.approx(100 * 0.8 / (2 * 0.825 * 0.1))
    assert np.isnan(got[1])


def test_two_devices_at_one_site_with_no_side_are_set_beside_each_other(tmp_path):
    result = json.loads((ROOT / "bench" / "results" / "stress-task" / "neurokit2-ppg-hr-stress.json").read_text())
    cog = next(d for d in result["datasets"] if d["id"] == "cogwear-2023")
    split = cog["splits"]["devices"]
    assert set(split) == {"empatica-e4", "samsung-galaxy-watch-4", "paired"}
    assert split["paired"]["of"] == "samsung-galaxy-watch-4 - empatica-e4"
    assert split["empatica-e4"]["metrics"] == cog["metrics"]
    bench = tmp_path / "bench"
    shutil.copytree(ROOT / "bench", bench)
    path = bench / "results" / "stress-task" / "neurokit2-ppg-hr-stress.json"
    cog["splits"]["devices"]["fitbit-charge-6"] = cog["splits"]["devices"].pop("samsung-galaxy-watch-4")
    path.write_text(json.dumps(result))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}["results/stress-task/neurokit2-ppg-hr-stress.json"]
    assert any(r.endswith("devices.fitbit-charge-6 is not a device the task’s entry lists") for r in reasons), reasons


@pytest.mark.skipif(not (DATA / "stress-task" / "hongn-2025" / "labels").is_dir(), reason="hongn-2025 is not prepared")
def test_the_prepared_spans_match_the_committed_results():
    labels = {ds: sorted((DATA / "stress-task" / ds / "labels").glob("*.csv")) for ds in ("hongn-2025", "cogwear-2023")}
    assert len(labels["hongn-2025"]) == 36 and len(labels["cogwear-2023"]) == 23
    s01 = (DATA / "stress-task" / "hongn-2025" / "labels" / "S01.csv").read_text().splitlines()
    assert s01[:3] == ["t,label", "371,rest 3", "793,task 4.5"]
    for f in labels["cogwear-2023"]:
        assert [ln.split(",")[1] for ln in f.read_text().splitlines()[1:]] == ["task", "rest"], f.name
    units = {ds: sum(len(f.read_text().splitlines()) - 1 for f in fs) for ds, fs in labels.items()}
    result = json.loads((ROOT / "bench" / "results" / "stress-task" / "neurokit2-eda-scr.json").read_text())
    assert {d["id"]: d["units"] for d in result["datasets"]} == units == {"hongn-2025": 269, "cogwear-2023": 46}
