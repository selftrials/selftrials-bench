"""HMC's converter on a made-up night written as the dataset writes one (an EDF file and its scoring text), and on the
held data when it is there: the EDF read to the microvolt, the stages kept back to back, the ECG kept on the reference
so the view an algorithm reads holds the beat intervals alone."""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from bodydata import measures, recording

from selftrials_bench.datasets import hmc
from selftrials_bench.files import Refused

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
LABELS = ["EEG F4-M1", "EMG chin", "ECG"]
EPOCHS = ["W", "W", "N1", "N2", "N3", "R"]


def edf(path: Path, seconds: int, rate: int = 256, start: str = "01.01.0123.59.30", flat_from: int | None = None) -> np.ndarray:
    """A three-signal EDF of `seconds` one-second records, its ECG at the rail from `flat_from`; returns the ECG's
    digital samples."""
    ns, rng = len(LABELS), np.random.default_rng(7)
    def cells(values, width):
        return "".join(str(v).ljust(width)[:width] for v in values)
    head = ("0".ljust(8) + "SN999 X X X".ljust(80) + "Startdate X X X X".ljust(80) + start + str(256 * (ns + 1)).ljust(8)
            + "".ljust(44) + str(seconds).ljust(8) + "1".ljust(8) + str(ns).ljust(4))
    head += (cells(LABELS, 16) + cells([""] * ns, 80) + cells(["uV"] * ns, 8) + cells([-800, -800, -2400], 8)
             + cells([800, 800, 2400], 8) + cells([-32768] * ns, 8) + cells([32767] * ns, 8) + cells(["HP:1.0Hz LP:150.0Hz"] * ns, 80)
             + cells([rate] * ns, 8) + cells([""] * ns, 32))
    data = rng.integers(-2000, 2000, (seconds, ns, rate)).astype("<i2")
    if flat_from is not None:
        data[flat_from:, 2, :] = 32767
    path.write_bytes(head.encode("ascii") + data.tobytes())
    return data[:, 2, :].ravel()


def scoring(path: Path, stages: list[str], extra: str = "") -> None:
    rows = [f"01.01.01, 00.00.00, {30 * i}, 30, Sleep stage {s}, " for i, s in enumerate(stages)]
    path.write_text("Date, Time, Recording onset, Duration, Annotation, Linked channel\n" + "\n".join(rows) + "\n" + extra)


@pytest.fixture
def night(tmp_path: Path) -> Path:
    (tmp_path / "recordings").mkdir()
    edf(tmp_path / "recordings" / "SN999.edf", 30 * len(EPOCHS) + 30)
    scoring(tmp_path / "recordings" / "SN999_sleepscoring.txt", EPOCHS,
            "01.01.01, 00.00.03.430, 3.43, 0, Lights off, EEG F4-A1\n")
    return tmp_path


def test_edf_is_read_in_microvolts_from_its_own_start(tmp_path: Path):
    digital = edf(tmp_path / "x.edf", 4)
    ecg, rate, start = hmc.read_edf(tmp_path / "x.edf")
    assert rate == 256 and len(ecg) == 4 * 256 and start.isoformat() == "2001-01-01T23:59:30+00:00"
    assert np.allclose(ecg, -2400 + (digital.astype(float) + 32768) * 4800 / 65535, atol=1e-3)


def test_scoring_keeps_stages_and_refuses_what_it_cannot_place(tmp_path: Path):
    scoring(tmp_path / "s.txt", ["W", "?", "R"], "01.01.01, 00.01.30, 90, 0, Lights on, EEG F4-A1\n")
    assert hmc.read_scoring(tmp_path / "s.txt") == [(0, 30, "wake"), (30, 30, "unknown"), (60, 30, "rem")]
    scoring(tmp_path / "s.txt", ["W", "N4"])
    with pytest.raises(Refused, match="does not use"):
        hmc.read_scoring(tmp_path / "s.txt")
    (tmp_path / "s.txt").write_text("Date, Time, Recording onset, Duration, Annotation\n01.01.01, 0, 30, 30, Sleep stage W\n")
    with pytest.raises(Refused, match="back to back"):
        hmc.read_scoring(tmp_path / "s.txt")


def test_a_night_becomes_a_recording_whose_view_holds_only_beats(night: Path, tmp_path: Path):
    ds = {"id": "hmc-2021", "files": [{"path": "recordings/SN999.edf", "sha256": "0" * 64, "bytes": 1}]}
    fixed = lambda ecg, rate: np.arange(100, len(ecg), 200)  # noqa: E731 - a detector with known peaks
    description, tables = hmc.person(night, "SN999", ds, detect=fixed)
    rec = recording.open(recording.write(tmp_path / "out", description, tables))
    assert rec.description["session"]["start"] == "2001-01-01T23:59:30.000000Z"
    assert rec.description["session"]["end"] == "2001-01-02T00:02:30.000000Z"
    assert rec.table("psg.stages")["stage"].to_pylist() == ["wake", "wake", "n1", "n2", "n3", "rem"]
    assert rec.table("psg.ecg").num_rows == 30 * len(EPOCHS) * 256
    beats = rec.table("chest-ecg.beats")
    assert np.allclose(beats["ms"].to_numpy(), 200 / 256 * 1000) and beats.num_rows == len(range(100, 46080, 200)) - 1
    view = measures.build_view(rec, "sleep-stages")
    assert set(view.signals) == {"beats"} and view.device["id"] == "chest-ecg" and view.placement == "chest"


def test_labels_are_stage_words_and_lead_off_stretches_are_left_out(night: Path, tmp_path: Path):
    from selftrials_bench.datasets import labels as L

    beats = lambda ecg, rate: np.r_[np.arange(100, 30 * 256 * 5, 200), np.arange(30 * 256 * 5 + 100, len(ecg), 2000)]  # noqa: E731
    description, tables = hmc.person(night, "SN999", {"id": "hmc-2021"}, detect=beats)
    rec = recording.open(recording.write(tmp_path / "out", description, tables))
    built = L.build(rec, hmc.LABELS["sleep-stages"], {"kind": "epochs"}, "SN999")
    assert built.why[-1] == hmc.LEAD_OFF and built.why[:-1] == [None] * 5
    L.write(tmp_path / "labels", built, hmc.LABELS["sleep-stages"])
    assert (tmp_path / "labels" / "SN999.csv").read_text().splitlines() == ["t,label", "0,wake", "30,wake", "60,light", "90,light", "120,deep"]


def test_a_scoring_longer_than_its_ecg_is_refused(night: Path):
    scoring(night / "recordings" / "SN999_sleepscoring.txt", EPOCHS * 2)
    with pytest.raises(Refused, match="the scoring runs"):
        hmc.person(night, "SN999", {"id": "hmc-2021"}, detect=lambda ecg, rate: np.array([], int))


def test_a_night_whose_ecg_is_flat_for_most_of_it_is_left_out(night: Path, tmp_path: Path):
    edf(night / "recordings" / "SN998.edf", 30 * len(EPOCHS) + 30, flat_from=60)
    scoring(night / "recordings" / "SN998_sleepscoring.txt", EPOCHS)
    assert hmc.kept(night, "SN999") and not hmc.kept(night, "SN998")
    said = []
    hmc.convert(night, tmp_path / "out", {"id": "hmc-2021"}, say=said.append, only=["SN998"])
    assert not (tmp_path / "out" / "SN998").exists() and "SN998: left out" in said[0]
    with pytest.raises(Refused, match="not one of"):
        hmc.convert(night, tmp_path / "out", {"id": "hmc-2021"}, only=["SN000"])


@pytest.mark.skipif(not (DATA / "recordings" / "hmc-2021").is_dir(), reason="no HMC recordings under data/bench")
def test_every_held_night_checks_as_format_0_2_with_beats_on_the_chest():
    pins = yaml.safe_load((ROOT / "bench" / "datasets" / "hmc-2021.yaml").read_text())
    folders = sorted(p for p in (DATA / "recordings" / "hmc-2021").iterdir() if p.is_dir())
    assert len(folders) == 149 and not {"SN036", "SN098"} & {f.name for f in folders}
    for folder in folders:
        rec = recording.open(folder)
        assert rec.description["format_version"] == "0.2.0"
        originals = {o["path"] for o in rec.description["source"]["originals"]}
        assert originals == {f"recordings/{folder.name}.edf", f"recordings/{folder.name}_sleepscoring.txt"}
        assert originals <= {f["path"] for f in pins["files"]}
        assert rec.table("chest-ecg.beats").num_rows > 1000
