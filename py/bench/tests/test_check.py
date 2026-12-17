"""selftrials-bench check: the committed bench passes, and broken copies are refused for the reasons the site gives."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from selftrials_bench import cli
from selftrials_bench.check import check_algorithm, check_bench, check_dataset, check_task, report

ROOT = Path(__file__).resolve().parents[3]
SITES_SAY = "finger, wrist, forearm, upper-arm, chest, waist, hip, lower-back, thigh, ankle, head, ear, other"
CONDITIONS_SAY = "night, rest, activity, walk, free-living, day, lab-test"


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    out = tmp_path / "bench"
    shutil.copytree(ROOT / "bench", out)
    return out


def edit_yaml(path: Path, change):
    raw = yaml.safe_load(path.read_text())
    change(raw)
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))


def first_result(bench: Path) -> Path:
    return sorted((bench / "results").glob("*/*.json"))[0]


def test_committed_bench_checks_out():
    assert check_bench(ROOT / "bench") == []


def test_cli_check_reports_and_exits(bench: Path, capsys):
    assert cli.main(["--root", str(bench.parent), "check"]) == 0
    assert "every file checks out" in capsys.readouterr().out
    (bench / "tasks" / "broken.yaml").write_text("id: [unclosed\n")
    assert cli.main(["--root", str(bench.parent), "check", "--json"]) == 1
    problems = json.loads(capsys.readouterr().out)
    assert problems[0]["file"] == "tasks/broken.yaml"
    assert problems[0]["reasons"][0].startswith("could not be read:")


def says(bench: Path, sub: str, name: str, change) -> list[str]:
    """The reasons one file is refused for after `change`, with the file put back as it was."""
    path = bench / sub / f"{name}.yaml"
    before = path.read_text()
    edit_yaml(path, change)
    try:
        return {p["file"]: p["reasons"] for p in check_bench(bench)}.get(f"{sub}/{name}.yaml", [])
    finally:
        path.write_text(before)


def test_an_algorithms_task_and_args_have_gone(bench: Path):
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(task="heart-rate-activity", args=["--window", "8"])) == [
        "task has gone: name what it answers under measures instead", "args has gone: the loader calls the function measures names"]


def test_an_algorithm_names_each_measure_it_answers_with_a_call_and_a_form(bench: Path):
    hr = {"call": "adapter:METHODS[heartpy]", "form": "simple"}
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.pop("measures")) == ["measures is missing"]
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(measures=["heart-rate"])) == ["measures should be a mapping"]
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(measures={})) == ["measures is empty: name a measure the algorithm answers"]
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(measures={"heart-rate": "adapter:run"})) == [
        "measures.heart-rate should be a mapping", "measures.heart-rate.call is missing", "measures.heart-rate.form is missing"]
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(measures={"pulse": hr})) == [
        "measures.pulse is not a measure: it should be one of sleep-stages, sleep-wake, heart-rate, resting-hr, hrv, steps, activity, spo2, breathing, "
        "blood-pressure, glucose, stress, score, vo2max, apnea, energy, cadence, af, training-load, active-minutes"]
    for call in ("adapter.run", "adapter:run()", "adapter:METHODS[]", "adapter:2run", "adapter:METHODS[heart py]"):
        assert says(bench, "algorithms", "heartpy-ppg", lambda a, call=call: a.update(measures={"heart-rate": {**hr, "call": call}})) == [
            "measures.heart-rate.call should be module:function or file.py:function"], call
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(measures={"heart-rate": {**hr, "form": "fast"}})) == [
        "measures.heart-rate.form should be one of view, simple"]
    for k, n in (("heart-rate", 3), ("sleep-stages", 5), ("sleep-stages", "3")):
        assert says(bench, "algorithms", "heartpy-ppg", lambda a, k=k, n=n: a.update(measures={k: {**hr, "classes": n}})) == [
            f"measures.{k}.classes should be 3 or 4, and only on sleep-stages: 3 answers wake, nrem or rem"], (k, n)
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(measures={"sleep-stages": {**hr, "classes": 3}})) == []
    for call in ("adapter:run", "src/my_counter.py:count", "pkg.sub:fn", "adapter:TABLE[a-b.c_d]"):
        assert says(bench, "algorithms", "heartpy-ppg", lambda a, call=call: a.update(measures={"heart-rate": {**hr, "call": call}})) == [], call


def test_a_reported_figure_may_name_the_one_task_it_belongs_to(bench: Path):
    assert says(bench, "algorithms", "beliefppg", lambda a: a["reported"][0].update(task="heart-rate-night")) == []
    assert says(bench, "algorithms", "beliefppg", lambda a: a["reported"][0].update(task=3)) == ["reported[0].task should be quoted text"]


def test_what_an_algorithm_fits_is_a_list_of_placements_and_a_lowest_rate(bench: Path):
    ok = says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(fits={"placement": ["wrist", "upper-arm"], "rate_hz_min": 25}))
    assert ok == []
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(fits="wrist")) == ["fits should be a mapping"]
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(fits={"placement": "wrist"})) == ["fits.placement should be a list"]
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(fits={"placement": ["wrist", "pocket"], "rate_hz_min": 0})) == [
        f"fits.placement[1] should be one of {SITES_SAY}", "fits.rate_hz_min should be at least 0.001"]
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(fits={"rate_hz_min": "fast"})) == ["fits.rate_hz_min should be a number"]
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(platform="linux/amd64")) == []
    assert says(bench, "algorithms", "heartpy-ppg", lambda a: a.update(platform="windows/386")) == [
        "platform should be one of linux/amd64, linux/arm64"]


def test_check_algorithm_gives_its_measures_and_placements():
    raw = yaml.safe_load((ROOT / "bench" / "algorithms" / "kraepelin.yaml").read_text())
    got = check_algorithm(raw, "kraepelin")
    assert got["measures"] == ["steps", "sleep-wake", "cadence"] and got["placement"] == []
    assert check_algorithm({**raw, "fits": {"placement": ["wrist"], "rate_hz_min": 25}}, "kraepelin")["placement"] == ["wrist"]


def test_a_one_file_step_counter_calls_count_steps_in_the_file_keep_names(bench: Path):
    plain = {"entry": "py/bench/adapters/steps_plain.py", "keep": ["count_steps.py"]}
    steps = {"call": "src/count_steps.py:count_steps", "form": "simple"}
    shape = "measures should be steps: {call: src/<file>:count_steps, form: simple}, the file as keep names it"
    assert says(bench, "algorithms", "espruino-bangle-steps", lambda a: a.update(plain, measures={"steps": steps})) == []
    for bad in ({"steps": {**steps, "form": "view"}}, {"steps": {**steps, "call": "adapter:count_steps"}},
                {"steps": {**steps, "call": "src/count_steps.py:steps"}}, {"steps": steps, "activity": steps},
                {"activity": {**steps, "call": "src/count_steps.py:count_steps"}}):
        assert says(bench, "algorithms", "espruino-bangle-steps", lambda a, bad=bad: a.update(plain, measures=bad)) == [shape], bad
    assert says(bench, "algorithms", "espruino-bangle-steps", lambda a: a.update(plain, keep=["stepcount.so"], measures={"steps": steps})) == [
        "measures.steps.call names count_steps.py, which keep doesn’t list: the run would find no such file"]


def test_algorithm_id_must_match_its_file_name(bench: Path):
    path = sorted((bench / "algorithms").glob("*.yaml"))[0]
    edit_yaml(path, lambda a: a.update(id="something-else"))
    problems = {p["file"]: p["reasons"] for p in check_bench(bench)}
    assert any(r.endswith(f"should be {path.stem}, the file’s name") for r in problems[f"algorithms/{path.name}"])


def test_result_missing_a_field_is_refused(bench: Path):
    path = first_result(bench)
    raw = json.loads(path.read_text())
    raw.pop(next(iter(raw)))
    path.write_text(json.dumps(raw))
    assert [p["file"] for p in check_bench(bench)] == [f"results/{path.parent.name}/{path.name}"]


def test_yaml_duplicate_keys_and_json_constants_are_unreadable(bench: Path):
    task = sorted((bench / "tasks").glob("*.yaml"))[0]
    task.write_text(task.read_text() + "\nid: again\n")
    result = first_result(bench)
    result.write_text(result.read_text().replace("{", '{"nan": NaN, ', 1))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}
    assert reasons[f"tasks/{task.name}"][0].startswith("could not be read:")
    assert reasons[f"results/{result.parent.name}/{result.name}"][0].startswith("could not be read:")


def test_report_counts_every_file(bench: Path):
    said: list[str] = []
    assert report(bench, say=said.append) == 0
    assert said[-1].endswith("every file checks out.")
    assert said[-1].startswith(f"{len(list((bench / 'tasks').glob('*.yaml')))} tasks")


def test_what_the_runner_would_refuse_is_refused_first(bench: Path):
    def alg(a):
        a["repo"] = "https://gitlab.com/espruino/Espruino"
        a["keep"] = ["../../etc/passwd", "stepcount.so"]
        a["build"] = ["make \\\n  all", "gcc -O2 -o a a.c"]
        a["env"].update(packages=["numpy>=2"], apt=["gcc", "Bad_Name"])
    edit_yaml(bench / "algorithms" / "espruino-bangle-steps.yaml", alg)
    edit_yaml(bench / "algorithms" / "sadeh-pyactigraphy.yaml", lambda a: a.update(install="wheel", build=["make"]))
    edit_yaml(bench / "datasets" / "ppg-dalia-2019.yaml", lambda d: d["members"][0].update(sha256="abc"))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}
    assert reasons["algorithms/espruino-bangle-steps.yaml"] == [
        "env.packages[0] should be an exact pin like numpy==2.5.5", "env.apt[1] should be a Debian package name",
        "build[0] should be a plain one-line command", "keep[0] should be a plain relative path",
        "repo should be a GitHub repository: an archive install needs one"]
    assert reasons["algorithms/sadeh-pyactigraphy.yaml"] == ["install should be one of repo, pypi, archive", "build is only run for an archive install"]
    assert reasons["datasets/ppg-dalia-2019.yaml"] == ["members[0].sha256 should be 64 hex characters"]


def test_submitted_by_is_a_github_username(bench: Path):
    edit_yaml(bench / "algorithms" / "espruino-bangle-steps.yaml", lambda a: a.update(submitted_by="octo-cat"))
    edit_yaml(bench / "algorithms" / "kraepelin.yaml", lambda a: a.update(submitted_by="@octo-cat"))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}
    assert reasons["algorithms/kraepelin.yaml"] == ["submitted_by should be a GitHub username, like octocat"]
    assert "algorithms/espruino-bangle-steps.yaml" not in reasons


def test_ids_the_sites_own_pages_take_are_refused(bench: Path):
    taken = (("algorithms", "espruino-bangle-steps", "try"), ("algorithms", "kraepelin", "recordings"), ("algorithms", "heartpy-ppg", "coverage"),
             ("tasks", "steps-walk", "contribute"), ("tasks", "sleep-wake-night", "coverage"))
    for sub, src, id_ in taken:
        raw = yaml.safe_load((bench / sub / f"{src}.yaml").read_text())
        (bench / sub / f"{id_}.yaml").write_text(yaml.safe_dump({**raw, "id": id_}, sort_keys=False, allow_unicode=True))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}
    for sub, _, id_ in taken:
        assert reasons[f"{sub}/{id_}.yaml"] == [f"id is {id_}, which a page of the site already uses: choose another id and file name"]


def test_input_not_fitted_is_one_sentence_ending_in_a_full_stop(bench: Path):
    path = bench / "algorithms" / "sadeh-pyactigraphy.yaml"
    says = "input_not_fitted should be one sentence of at most 300 characters, ending in a full stop"
    for bad in ("Fitted on zero-crossing counts. Fed ActiGraph counts.", "Fitted on zero-crossing counts", "A" * 300 + ".", "Two\nlines."):
        edit_yaml(path, lambda a, bad=bad: a.update(input_not_fitted=bad))
        assert {p["file"]: p["reasons"] for p in check_bench(bench)}["algorithms/sadeh-pyactigraphy.yaml"] == [says], bad
    edit_yaml(path, lambda a: a.update(input_not_fitted="Fitted on zero-crossing counts at 0.5 g, as its paper says; fed ActiGraph counts."))
    assert check_bench(bench) == []


def test_a_result_that_missed_people_says_who_and_the_algorithm_file_says_why(bench: Path):
    path = bench / "results" / "sleep-wake-night" / "sadeh-pyactigraphy.json"
    raw = json.loads(path.read_text())
    raw["datasets"][0]["missed"] = [{"person": "1", "reason": "a\nb"}, {"person": "1", "reason": "TypeError"}]
    path.write_text(json.dumps(raw))
    assert {p["file"]: p["reasons"] for p in check_bench(bench)} == {"results/sleep-wake-night/sadeh-pyactigraphy.json": [
        "datasets[0].missed[0].reason should be one line", "datasets[0].missed names 1 twice",
        "datasets[0].total should be the people scored and the people missed together",
        "datasets miss people, and the algorithm file has no unanswered sentence saying why"]}
    raw["datasets"][0].update(missed=[{"person": "1", "reason": "TypeError"}], total=raw["datasets"][0]["people"] + 1)
    path.write_text(json.dumps(raw))
    edit_yaml(bench / "algorithms" / "sadeh-pyactigraphy.yaml", lambda a: a.update(unanswered="Its own code stops on person 1."))
    edit_yaml(bench / "algorithms" / "scripps-pyactigraphy.yaml", lambda a: a.update(unanswered="Its own code stops on no one."))
    should_go = ["datasets miss no one, so the algorithm file’s unanswered sentence should go"]
    assert {p["file"]: p["reasons"] for p in check_bench(bench)} == {"results/sleep-wake-night/scripps-pyactigraphy.json": should_go,
        "results/sleep-totals-night/scripps-pyactigraphy.json": should_go, "results/sleep-totals-night/sadeh-pyactigraphy.json": should_go}


def device(bench: Path, name: str, change=None) -> Path:
    raw = yaml.safe_load((bench / "devices" / "empatica-e4.yaml").read_text())
    raw["id"] = name
    if change:
        change(raw)
    path = bench / "devices" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    return path


FIGURE = {"task": "heart-rate-activity", "condition": "activity", "model": "E4", "people": 20, "who": "Adults.", "reference": "ECG.", "obtained": "From the band.",
          "cite": "A paper.", "url": "https://doi.org/10.1000/x", "funded_by": "A fund.", "maker_ties": "None declared.",
          "figures": [{"metric": "mae-bpm", "value": 12.8}]}


def test_the_committed_device_and_its_result_check_out():
    raw = json.loads((ROOT / "bench" / "results" / "heart-rate-activity" / "empatica-e4.json").read_text())
    assert raw["device"] == {"id": "empatica-e4"} and "algorithm" not in raw and raw["runner"] == {"version": "0.1.0"}
    assert raw["by"] == "selftrials" and all(d["missed"] == [] for d in raw["datasets"])
    assert not any(p["file"].startswith(("devices/", "results/heart-rate-activity/empatica")) for p in check_bench(ROOT / "bench"))


def test_device_ids_never_take_an_algorithms_or_a_pages(bench: Path):
    device(bench, "espruino-bangle-steps")
    device(bench, "try")
    device(bench, "coverage")
    device(bench, "other", lambda d: d.update(id="something-else"))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}
    assert reasons["devices/coverage.yaml"] == ["id is coverage, which a page of the site already uses: choose another id and file name"]
    assert reasons["devices/espruino-bangle-steps.yaml"] == [
        "id is espruino-bangle-steps, which an algorithm file already uses: choose another id and file name"]
    assert reasons["devices/try.yaml"] == ["id is try, which a page of the site already uses: choose another id and file name"]
    assert reasons["devices/other.yaml"] == ["id should be other, the file’s name"]


def test_a_devices_outputs_and_figures_name_what_the_tasks_hold(bench: Path):
    def broken(d):
        d["outputs"] = [{**d["outputs"][0], "task": "no-such-task"}, {**d["outputs"][0], "dataset": "walch-2019"}]
        d["measured"] = [{**FIGURE, "task": "no-such-task"},
                         {**FIGURE, "people": 19, "figures": [{"metric": "cohen-kappa", "value": 0.4}, {"metric": "mae-bpm", "value": 1}, {"metric": "mae-bpm", "value": 2}]},
                         {**FIGURE, "model": "E4 again", "people": 20.5, "figures": []}]
    device(bench, "polar", broken)
    assert {p["file"]: p["reasons"] for p in check_bench(bench)}["devices/polar.yaml"] == [
        "outputs[0].task names no-such-task, which has no task file that could be read",
        "outputs[1].dataset names walch-2019, which is not one of the task’s datasets",
        "measured[0].task names no-such-task, which has no task file that could be read",
        "measured[1].people should be at least 20",
        "measured[1].figures[0].metric is not a metric the task names",
        "measured[1].figures names mae-bpm twice",
        "measured[2].people should be a whole number",
        "measured[2].figures is empty"]


def test_a_devices_output_names_a_dataset_the_task_holds_and_each_pair_and_study_once(bench: Path):
    out = {"task": "sleep-wake-night", "source": "A file.", "made_by": "The band.", "how": "The latest."}
    device(bench, "polar", lambda d: d.update(outputs=[{**out, "dataset": "walch-2019"}, {**out, "dataset": "dreamt"}, {**out, "dataset": "dreamt"}],
                                              measured=[FIGURE, {**FIGURE, "people": 30}, {**FIGURE, "model": "Another model"}]))
    assert {p["file"]: p["reasons"] for p in check_bench(bench)}["devices/polar.yaml"] == [
        "outputs[1].dataset names dreamt, which the task does not hold",
        "outputs[2].dataset names dreamt, which the task does not hold",
        "outputs names sleep-wake-night and dreamt twice",
        f"measured names heart-rate-activity, {FIGURE['model']} and {FIGURE['cite']} twice"]


def test_a_device_needs_outputs_or_measured_and_both_keys(bench: Path):
    device(bench, "garmin", lambda d: d.update(outputs=[], measured=[]))
    device(bench, "fitbit", lambda d: d.pop("measured"))
    device(bench, "polar", lambda d: d.update(outputs=[], measured=[FIGURE]))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}
    assert reasons["devices/garmin.yaml"] == ["outputs and measured are both empty: a device needs one or the other"]
    assert reasons["devices/fitbit.yaml"] == ["measured is missing"]
    assert "devices/polar.yaml" not in reasons


def test_a_devices_figures_say_the_condition_and_may_say_the_placement(bench: Path):
    no_condition = {k: v for k, v in FIGURE.items() if k != "condition"}
    device(bench, "polar", lambda d: d.update(measured=[{**FIGURE, "placement": "pocket"}, {**FIGURE, "model": "B", "condition": "running"},
                                                        {**no_condition, "model": "C"}, {**FIGURE, "model": "D", "placement": "upper-arm"}]))
    assert {p["file"]: p["reasons"] for p in check_bench(bench)}["devices/polar.yaml"] == [
        f"measured[0].placement should be one of {SITES_SAY}", f"measured[1].condition should be one of {CONDITIONS_SAY}",
        "measured[2].condition is missing"]


def test_a_devices_wearable_names_a_wearable_file_when_there_is_a_wearables_folder(bench: Path):
    worn = bench.parent / "wearables"
    worn.mkdir()
    for p in (bench / "devices").glob("*.yaml"):
        if wearable := yaml.safe_load(p.read_text()).get("wearable"):
            (worn / f"{wearable}.yaml").write_text(f"id: {wearable}\n")
    assert check_bench(bench) == []
    device(bench, "polar", lambda d: d.update(wearable="polar-vantage"))
    device(bench, "garmin", lambda d: d.update(wearable="no-such-band"))
    device(bench, "fitbit", lambda d: d.update(wearable="Fitbit Charge"))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}
    assert "devices/polar.yaml" not in reasons
    assert reasons["devices/garmin.yaml"] == ["wearable names no-such-band, which has no wearables/no-such-band.yaml"]
    assert reasons["devices/fitbit.yaml"] == ["wearable should be a wearable id"]
    shutil.rmtree(worn)
    assert "devices/garmin.yaml" not in {p["file"] for p in check_bench(bench)}


def device_result(bench: Path, change, folder: str = "heart-rate-activity", name: str = "empatica-e4") -> list[str]:
    raw = json.loads((ROOT / "bench" / "results" / "heart-rate-activity" / "empatica-e4.json").read_text())
    raw["datasets"] = [d for d in raw["datasets"] if d["id"] == "ppg-dalia-2019"]
    change(raw)
    (bench / "results" / folder).mkdir(exist_ok=True)
    (bench / "results" / folder / f"{name}.json").write_text(json.dumps(raw))
    return {p["file"]: p["reasons"] for p in check_bench(bench)}.get(f"results/{folder}/{name}.json", [])


def test_a_devices_result_names_the_device_and_no_runner_image(bench: Path):
    def broken(r):
        r["algorithm"] = {"id": "empatica-e4"}
        r["device"]["id"] = "e4"
        r["runner"]["image"] = None
        r["datasets"][0].update(missed=[{"person": "S1", "reason": "no value"}], total=16)
    assert device_result(bench, broken) == [
        "algorithm should be left out: this result is a device’s",
        "device.id should be empatica-e4, the file’s name",
        "datasets[0].missed should be empty: a device’s answer has to cover everyone scored",
        "runner.image should be left out: a device’s answer is read from the dataset, with no image"]
    assert device_result(bench, lambda r: r.pop("device")) == ["device is missing", "device.id is missing"]


def test_a_devices_result_sits_where_the_device_has_an_output(bench: Path):
    assert device_result(bench, lambda r: r.update(task="steps-walk"), folder="steps-walk")[:2] == [
        "its folder names steps-walk, but the device has no output on that task",
        "datasets[0].id names ppg-dalia-2019, which is not one of the task’s datasets"]
    device(bench, "empatica-e4", lambda d: d["outputs"].append({**d["outputs"][0], "task": "sleep-wake-night", "dataset": "walch-2019"}))
    walch = lambda r: r.update(task="sleep-wake-night") or r["datasets"][0].update(id="walch-2019")  # noqa: E731
    assert device_result(bench, walch, folder="sleep-wake-night") == ["datasets[0].metrics.cohen-kappa is missing: it is the task’s metric",
                                                                      "datasets[0].metrics.mae-bpm is not a metric the task names",
                                                                      "datasets[0].metrics.within-10-bpm is not a metric the task names"]


def test_a_dataset_the_device_gives_no_output_for_is_refused():
    from selftrials_bench.check import check_dataset, check_result, check_task
    held = {p.stem: check_dataset(yaml.safe_load(p.read_text()), p.stem) for p in (ROOT / "bench" / "datasets").glob("*.yaml")}
    task = check_task(yaml.safe_load((ROOT / "bench" / "tasks" / "heart-rate-activity.yaml").read_text()), "heart-rate-activity", held)
    raw = json.loads((ROOT / "bench" / "results" / "heart-rate-activity" / "empatica-e4.json").read_text())
    elsewhere = {"id": "empatica-e4", "outputs": [{"task": "heart-rate-activity", "dataset": "another-dataset"}]}
    assert check_result(raw, "heart-rate-activity", "empatica-e4", task, None, elsewhere) == [
        "datasets[0].id names ppg-dalia-2019, which the device file gives no output for",
        "datasets[1].id names galaxyppg-2025, which the device file gives no output for"]


def test_a_result_for_no_file_and_the_order_files_are_listed_in(bench: Path):
    (bench / "results" / "heart-rate-activity" / "nobody.json").write_text((bench / "results" / "heart-rate-activity" / "empatica-e4.json").read_text())
    device(bench, "garmin", lambda d: d.update(outputs=[], measured=[]))
    edit_yaml(bench / "algorithms" / "heartpy-ppg.yaml", lambda a: a.update(title=""))
    problems = check_bench(bench)
    assert [p["file"] for p in problems] == ["algorithms/heartpy-ppg.yaml", "devices/garmin.yaml", "results/heart-rate-activity/heartpy-ppg.json",
                                             "results/heart-rate-activity/nobody.json", "results/heart-rate-night/heartpy-ppg.json",
                                             "results/training-load-activity/heartpy-ppg.json"]
    assert problems[3]["reasons"][0] == "its name names nobody, which has no algorithm or device file that could be read"


def test_a_dataset_a_method_failed_on_is_named_once_apart_from_its_scores(bench: Path):
    path = bench / "results" / "heart-rate-activity" / "heartpy-ppg.json"
    raw = json.loads(path.read_text())
    assert [f["id"] for f in raw["failed"]] == ["galaxyppg-2025"]
    raw["failed"] += [{"id": "galaxyppg-2025", "error": "a\nb"}, {"id": "ppg-dalia-2019", "error": "x"}, {"id": "walch-2019", "error": "x"},
                      {"id": "neudorfer-2024", "error": "x", "image": "an image"}]
    path.write_text(json.dumps(raw))
    assert {p["file"]: p["reasons"] for p in check_bench(bench)}["results/heart-rate-activity/heartpy-ppg.json"] == [
        "failed[1].error should be one line", "failed[2].id names ppg-dalia-2019, which also has scores in datasets",
        "failed[3].id names walch-2019, which is not one of the task’s held datasets",
        "failed[4].image should be sha256: and 64 hex characters", "failed names galaxyppg-2025 twice"]
    raw.update(status="failed", error="exit code 1", datasets=[], failed=[{"id": "galaxyppg-2025", "error": "x"}])
    path.write_text(json.dumps(raw))
    assert {p["file"]: p["reasons"] for p in check_bench(bench)}["results/heart-rate-activity/heartpy-ppg.json"] == [
        "failed should be left out of a failed run, whose error says why"]
    assert device_result(bench, lambda r: r.update(failed=[{"id": "galaxyppg-2025", "error": "x"}])) == [
        "failed should be left out: a device’s answer is read from the dataset, so it fails nowhere"]


def test_dataset_files_and_the_tasks_naming_them(bench: Path):
    edit_yaml(bench / "datasets" / "walch-2019.yaml", lambda d: d.update(id="walch", access="members-only"))
    edit_yaml(bench / "datasets" / "kastelic-2021.yaml", lambda d: d["files"][0].update(sha256="f" * 64))

    def steps(t):
        t["datasets"][0]["digest"] = "sha256:x"
        t["datasets"].append({**t["datasets"][0], "id": "no-such-data"})
        del t["datasets"][-1]["digest"]
    edit_yaml(bench / "tasks" / "steps-walk.yaml", steps)
    edit_yaml(bench / "tasks" / "heart-rate-activity.yaml", lambda t: t.update(measure="steps", condition="sometime"))
    reasons = {p["file"]: p["reasons"] for p in check_bench(bench)}
    assert reasons["datasets/walch-2019.yaml"] == ["id should be walch-2019, the file’s name", "access should be one of open, credentialed"]
    assert reasons["datasets/kastelic-2021.yaml"] == ["digest does not match its files"]
    assert reasons["tasks/sleep-wake-night.yaml"] == ["datasets[0].id names walch-2019, which has no dataset file that could be read"]
    assert reasons["tasks/steps-walk.yaml"] == [
        "datasets[0].digest belongs in datasets/oxwalk-2022.yaml, not the task file",
        "datasets[1].id names kastelic-2021, which has no dataset file that could be read",
        "datasets[2].id names no-such-data, which has no dataset file that could be read"]
    assert reasons["tasks/heart-rate-activity.yaml"] == [
        "measure should be heart-rate, the same as gives", "condition should be one of night, rest, activity, walk, free-living, day, lab-test"]
    assert all(f.startswith(("datasets/", "tasks/", "algorithms/", "results/", "devices/")) for f in reasons)


def test_a_credentialed_dataset_checks_out_and_every_dataset_says_where_to_get_it(bench: Path):
    edit_yaml(bench / "datasets" / "walch-2019.yaml", lambda d: d.update(access="credentialed"))
    assert check_bench(bench) == []
    edit_yaml(bench / "datasets" / "walch-2019.yaml", lambda d: d.pop("download"))
    assert check_bench(bench)[0] == {"file": "datasets/walch-2019.yaml", "reasons": ["download is missing"]}


def test_devices_only_is_gone_from_a_task_s_datasets(bench: Path):
    assert says(bench, "tasks", "steps-walk", lambda t: t["datasets"][1].update(devices_only=True)) == [
        "datasets[1].devices_only should be left out: an algorithm runs wherever a recording holds what its measures read"]


def test_a_result_sits_in_a_folder_whose_measure_the_algorithm_names(bench: Path):
    edit_yaml(bench / "algorithms" / "heartpy-ppg.yaml", lambda a: a.update(measures={"steps": {"call": "adapter:run", "form": "simple"}}))
    assert {p["file"]: p["reasons"] for p in check_bench(bench)}["results/heart-rate-activity/heartpy-ppg.json"] == [
        "its folder names heart-rate-activity, whose measure heart-rate is none the algorithm’s measures name"]


def test_a_task_says_its_grid_and_a_dataset_entry_its_grid_and_device(bench: Path):
    windows = {"kind": "windows", "width_s": 8, "step_s": 2, "start_s": 0, "condition": "the person walking"}
    for at in (windows, {"kind": "epochs"}, {"kind": "spans", "width_s": 300}, {"kind": "nights"}):
        assert says(bench, "tasks", "steps-walk", lambda t, at=at: t.update(at=at)) == [], at
    assert says(bench, "tasks", "steps-walk", lambda t: t.update(at="given")) == ["at should be a mapping"]
    assert says(bench, "tasks", "steps-walk", lambda t: t.update(at={"kind": "windows"})) == ["at.width_s is missing"]
    assert says(bench, "tasks", "steps-walk", lambda t: t.update(at={"width_s": 8})) == ["at.kind is missing"]
    assert says(bench, "tasks", "steps-walk", lambda t: t.update(at={"kind": "hourly", "width_s": 8})) == [
        "at.kind should be one of windows, epochs, spans, nights"]
    assert says(bench, "tasks", "steps-walk", lambda t: t.update(at={"kind": "epochs", "width_s": 0, "step_s": "2", "start_s": -1, "condition": 3})) == [
        "at.width_s should be at least 0.001", "at.step_s should be a number", "at.start_s should be at least 0", "at.condition should be quoted text"]
    for at in ("given", {"kind": "spans"}, windows):
        assert says(bench, "tasks", "steps-walk", lambda t, at=at: t["datasets"][0].pop("devices") and t["datasets"][0].update(at=at, device="axivity-ax3")) == [], at
    assert says(bench, "tasks", "steps-walk", lambda t: t["datasets"][0].update(at="later")) == ["datasets[0].at should be a mapping"]
    assert says(bench, "tasks", "steps-walk", lambda t: t["datasets"][0].update(at={"kind": "windows", "step_s": 0})) == [
        "datasets[0].at.width_s is missing", "datasets[0].at.step_s should be at least 0.001"]
    assert says(bench, "tasks", "steps-walk", lambda t: t["datasets"][0].pop("devices") and t["datasets"][0].update(device="Axivity AX3")) == [
        "datasets[0].device should be a device id from the recordings"]
    assert says(bench, "tasks", "steps-walk", lambda t: t["datasets"][0].pop("devices") and t["datasets"][0].update(device=3, at="later")) == [
        "datasets[0].device should be quoted text", "datasets[0].at should be a mapping"]


def test_check_task_gives_its_measure_and_condition():
    held = {p.stem: check_dataset(yaml.safe_load(p.read_text()), p.stem) for p in (ROOT / "bench" / "datasets").glob("*.yaml")}
    got = check_task(yaml.safe_load((ROOT / "bench" / "tasks" / "steps-walk.yaml").read_text()), "steps-walk", held)
    assert isinstance(got, dict) and (got["measure"], got["condition"]) == ("steps", "walk")


def site(people: int = 9, missed: tuple = (), **more) -> dict:
    return {"people": people, "total": people + len(missed), "missed": list(missed),
            "metrics": {"mae-bpm": {"value": 17, "low": 13, "high": 21}}, **more}


def split_says(bench: Path, splits, fits=None, **entry) -> list[str]:
    if fits is not None:
        edit_yaml(bench / "algorithms" / "heartpy-ppg.yaml", lambda a: a.update(fits=fits))
    path = bench / "results" / "heart-rate-activity" / "heartpy-ppg.json"
    raw = json.loads((ROOT / "bench" / "results" / "heart-rate-activity" / "heartpy-ppg.json").read_text())
    raw["datasets"][0].update({"placement": "mixed", "splits": splits, **entry})
    raw["datasets"][0] = {k: v for k, v in raw["datasets"][0].items() if v is not None}
    path.write_text(json.dumps(raw))
    return {p["file"]: p["reasons"] for p in check_bench(bench)}.get("results/heart-rate-activity/heartpy-ppg.json", [])


def test_a_datasets_splits_by_placement(bench: Path):
    at = "datasets[0].splits"
    assert split_says(bench, {"placement": {"wrist": site(9, ({"person": "S3", "reason": "no beats"},)), "unknown": site(3, metrics={})}}) == []
    assert split_says(bench, []) == [f"{at} should be a mapping", f"{at}.placement is missing"]
    assert split_says(bench, {"placement": {"wrist": site()}, "device": {}}) == [
        f"{at}.device is not a split: the splits are placement, side, dominant and devices",
        f"{at}.placement should name two placements or more: a split appears only when the devices span more than one"]
    wrist = {**site(9), "total": 11, "missed": [{"person": "S1"}],
             "metrics": {"cohen-kappa": {"value": 0.5, "low": 0.4, "high": 0.6}, "mae-bpm": {"value": 1, "low": 2, "high": 3}}}
    assert split_says(bench, {"placement": {"pocket": site(), "wrist": wrist}}) == [
        f"{at}.placement.pocket is not a placement: it should be one of {SITES_SAY} or unknown",
        f"{at}.placement.wrist.missed[0].reason is missing",
        f"{at}.placement.wrist.total should be the people scored and the people missed together",
        f"{at}.placement.wrist.metrics.cohen-kappa is not a metric the task names",
        f"{at}.placement.wrist.metrics.mae-bpm should have low ≤ value ≤ high"]


def test_a_split_is_outside_fits_only_where_the_algorithm_fits_elsewhere(bench: Path):
    at = "datasets[0].splits.placement"
    assert split_says(bench, {"placement": {"wrist": site(outside_fits=True), "ankle": site(outside_fits="yes")}}) == [
        f"{at}.wrist.outside_fits should be left out: the algorithm names no placement it fits",
        f"{at}.ankle.outside_fits should be true, or left out"]
    assert split_says(bench, {"placement": {"wrist": site(outside_fits=True), "upper-arm": site(outside_fits=True)}}, {"placement": ["wrist"]}) == [
        f"{at}.wrist.outside_fits should be left out: the algorithm’s fits name wrist"]
    assert split_says(bench, {"placement": {"wrist": site(), "upper-arm": site(outside_fits=True)}}) == []


def test_a_datasets_placement_is_mixed_exactly_when_it_has_splits(bench: Path):
    two = {"placement": {"wrist": site(), "upper-arm": site()}}
    assert split_says(bench, None, placement="wrist") == []
    assert split_says(bench, None, placement=None) == []
    assert split_says(bench, None, placement="pocket") == [f"datasets[0].placement should be one of {SITES_SAY}, mixed"]
    assert split_says(bench, two, placement=None) == ["datasets[0].placement is missing: an entry with splits says placement mixed"]
    assert split_says(bench, two, placement="wrist") == ["datasets[0].placement should be mixed exactly when the entry has splits"]
    assert split_says(bench, None, placement="mixed") == ["datasets[0].placement should be mixed exactly when the entry has splits"]
