"""selftrials-bench compare: every result beside its authors' figure, and each kind of gap marked."""

import json
import re
import shutil
from pathlib import Path

import pytest
import yaml

from selftrials_bench import cli
from selftrials_bench.compare import rows, table
from selftrials_bench.files import Refused

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    out = tmp_path / "bench"
    shutil.copytree(ROOT / "bench", out)
    return out


def edit(path: Path, change):
    raw = yaml.safe_load(path.read_text())
    change(raw)
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))


def test_every_algorithm_has_a_row_and_every_reported_figure_its_own():
    found = rows(ROOT / "bench")
    algorithms = {p.stem for p in (ROOT / "bench" / "algorithms").glob("*.yaml")}
    assert {r["algorithm"] for r in found} == algorithms
    reported = sum(len(yaml.safe_load(p.read_text()).get("reported") or []) for p in (ROOT / "bench" / "algorithms").glob("*.yaml"))
    assert len({(r["algorithm"], r["metric"], r["on"], r["theirs"]) for r in found if "theirs" in r}) == reported
    for r in found:
        if "gap" in r:
            assert r["gap"] == pytest.approx(r["ours"]["value"] - r["theirs"])


def test_marks_inside_outside_unscored_trained_failed_and_not_run(bench: Path):
    oak = json.loads((bench / "results/steps-walk/oak-forest.json").read_text())["datasets"][0]["metrics"]["mape"]
    figure = {"metric": "mape", "value": oak["low"] + 1, "on": "their own walks", "url": "https://example.org/oak"}
    edit(bench / "algorithms/oak-forest.yaml", lambda a: a.update(
        reported=[figure, {**figure, "metric": "f1", "value": 0.9}], trained_on=["OxWalk: Wrist and hip-based activity tracker dataset for free-living step detection and gait recognition"]))
    edit(bench / "algorithms/kraepelin.yaml", lambda a: a.update(reported=[{**figure, "value": 1.0}]))
    (bench / "results/steps-walk/verisense-steps.json").unlink()
    systole = bench / "results/heart-rate-activity/systole-ppg.json"
    systole.write_text(json.dumps({**json.loads(systole.read_text()), "status": "failed", "error": "exit code 1: boom", "datasets": []}))
    by = {(r["algorithm"], r["metric"]): r for r in rows(bench) if r["task"] in {"steps-walk", "cadence-walk", "sleep-wake-night", "heart-rate-activity"}}
    assert by[("oak-forest", "mape")]["mark"] == "theirs inside our 95% interval; ours worse"
    assert by[("oak-forest", "mape")]["trained"] is True
    assert by[("oak-forest", "f1")]["mark"] == "they report f1, which this task doesn't score"
    assert by[("kraepelin", "mape")]["mark"] == "theirs outside our 95% interval; ours worse"
    assert {r["task"] for r in rows(bench) if r["algorithm"] == "kraepelin"} == {"cadence-walk", "steps-walk", "sleep-wake-night", "sleep-totals-night"}
    assert by[("verisense-steps", None)]["mark"] == "not run"
    assert by[("systole-ppg", None)]["mark"] == "run failed: exit code 1: boom"
    lines = table(rows(bench))
    assert any(re.search(r"^\d+ results scored, 15 not ranked, 3 failed; ", ln) for ln in lines)
    assert by[("espruino-bangle-steps", "mape")]["mark"] == "no published figure"


def test_the_table_notes_what_each_figure_was_measured_on():
    lines = table(rows(ROOT / "bench"))
    assert lines[0].split()[:4] == ["task", "algorithm", "data", "metric"]
    notes = [ln for ln in lines if ln.startswith("[")]
    assert len(notes) == sum(bool(re.search(r" \[\d+\]$", ln)) for ln in lines[1:] if not ln.startswith("["))
    assert all("https://" in n for n in notes)
    assert any(ln.endswith("results with none.") for ln in lines)
    [summary] = [ln for ln in lines if " results scored, " in ln]
    compared = [r for r in rows(ROOT / "bench") if "gap" in r]
    ranked = [r for r in compared if not r["not_ranked"]]
    assert f"; {len(ranked)} figures from their authors to set beside the ranked ones, {sum('outside' in r['mark'] for r in ranked)} outside" in summary
    assert f", and {len(compared) - len(ranked)} figures beside results not ranked" in summary


def test_a_result_scored_but_not_ranked_says_why_in_its_mark():
    by = {(r["algorithm"], r["metric"]): r for r in rows(ROOT / "bench") if r["dataset"] in ("walch-2019", None)}
    for alg, metric in [("cole-kripke-pyactigraphy", "accuracy"), ("scripps-pyactigraphy", "cohen-kappa")]:
        assert by[(alg, metric)]["mark"].endswith("; not ranked: input not fitted")
    assert by[("nimbalwear-sleep", "cohen-kappa")]["mark"] == "no published figure; not ranked: answered for 30 of 31 people"
    assert by[("oakley-pyactigraphy", "cohen-kappa")]["mark"] == "no published figure; not ranked: input not fitted"
    assert by[("sadeh-pyactigraphy", "accuracy")]["not_ranked"] == []


def test_cli_compare_as_json_and_refuses_a_bench_that_does_not_check_out(bench: Path, capsys):
    assert cli.main(["--root", str(bench.parent), "compare", "--json"]) == 0
    answered = {m for a in (bench / "algorithms").glob("*.yaml") for m in yaml.safe_load(a.read_text())["measures"]}
    with_algorithms = {p.stem for p in (bench / "tasks").glob("*.yaml") if yaml.safe_load(p.read_text())["measure"] in answered}
    assert {r["task"] for r in json.loads(capsys.readouterr().out)} == with_algorithms and "vo2max-lab-test" not in with_algorithms
    (bench / "tasks" / "broken.yaml").write_text("id: [unclosed\n")
    with pytest.raises(Refused, match="run `selftrials-bench check` first"):
        rows(bench)
    assert cli.main(["--root", str(bench.parent), "compare"]) == 2
