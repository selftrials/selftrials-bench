"""MIMIC PERform AF's and the 2017 challenge's readers on made-up archives shaped as published, and on the held data
when it is there: each recording's label becomes one rhythm span on the reference, the name of a MIMIC recording never
says its group, windows with a gap in the light are left out, and the signal adapter's pieces and scaling."""

import hashlib
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
from bodydata import measures, recording

from selftrials_bench.datasets import af_wear, labels
from selftrials_bench.files import Refused

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
WINDOWS = {"kind": "windows", "width_s": 30, "step_s": 30}


def pin(path: str, data: bytes) -> dict:
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def mimic(raw: Path, seconds: int = 120, hole: tuple[int, int] | None = (40 * 125, 40 * 125 + 100)) -> dict:
    """Two archives, one AF patient and one not, each a sine of light with `hole` samples (0.8 s) missing in the AF one."""
    members = []
    for archive, (group, _, _) in af_wear.GROUPS.items():
        folder = archive.removesuffix(".zip")
        n = seconds * 125 + 1
        ppg = 0.5 + 0.4 * np.sin(np.arange(n) / 125 * 2 * np.pi * 1.2)
        rows = ["Time,PPG,ECG"] + [f"{k / 125:g},{'NaN' if group == 'af' and hole and hole[0] <= k < hole[1] else f'{v:.6f}'},0.5"
                                   for k, v in enumerate(ppg)]
        files = {f"{folder}/mimic_perform_{group}_001_data.csv": "\n".join(rows).encode(),
                 f"{folder}/mimic_perform_{group}_001_fix.txt": f"Sampling frequency: 125 Hz\nOriginal Subject ID: "
                                                                f"p00{1 if group == 'af' else 2}\n".encode()}
        with zipfile.ZipFile(raw / archive, "w") as z:
            for name, data in files.items():
                z.writestr(name, data)
                members.append(pin(name, data))
    return {"id": af_wear.MIMIC, "licence": {"name": "ODbL"}, "files": [], "members": members}


def test_mimic_recordings_are_named_by_subject_and_labelled_whole(tmp_path: Path):
    ds = mimic(tmp_path)
    assert af_wear.mimic_index(tmp_path, ds) == {
        "p001": ("mimic_perform_af_csv.zip", "mimic_perform_af_csv/mimic_perform_af_001_data.csv", "af"),
        "p002": ("mimic_perform_non_af_csv.zip", "mimic_perform_non_af_csv/mimic_perform_non_af_001_data.csv", "non_af")}
    paths = af_wear.convert(tmp_path, tmp_path / "out", ds, say=lambda *_: None)
    rec = recording.open(paths[0])
    assert rec.table("rhythm-label.rhythm").to_pydict()["rhythm"] == ["atrial-fibrillation"]
    assert recording.open(paths[1]).table("rhythm-label.rhythm").to_pydict()["rhythm"] == ["other"]
    assert len(rec.table("bedside-finger.ppg")) == 120 * 125 + 1 - 100
    view = measures.build_view(rec, "af")
    assert set(view.signals) == {"ppg"} and "af" not in view.about["recording"].removeprefix(af_wear.MIMIC)
    built = labels.build(rec, af_wear.LABELS["af"], WINDOWS, "p001")
    assert built.why == [None, af_wear.NO_LIGHT, None, None] and built.value[0] == 1


def test_a_mimic_member_that_differs_from_its_pin_is_refused(tmp_path: Path):
    ds = mimic(tmp_path)
    ds["members"][0]["sha256"] = "0" * 64
    with pytest.raises(Refused, match="does not match its pinned"):
        af_wear.convert(tmp_path, tmp_path / "out", ds, say=lambda *_: None)


def mat4(values: np.ndarray) -> bytes:
    head = np.array([30, 1, len(values), 0, 4], "<i4").tobytes()
    return head + b"val\0" + np.asarray(values, "<i2").tobytes()


def test_a_challenge_recording_is_one_span_and_noise_is_unscored(tmp_path: Path):
    with zipfile.ZipFile(tmp_path / "training2017.zip", "w") as z:
        for pid, n in (("A00001", 9000), ("A00002", 2700)):
            z.writestr(f"training2017/{pid}.hea", f"{pid} 1 300 {n} 05:05:15 1/05/2000\n"
                                                  f"{pid}.mat 16+24 1000/mV 16 0 -127 0 0 ECG\n")
            z.writestr(f"training2017/{pid}.mat", mat4(np.round(500 * np.sin(np.arange(n) / 300 * 7))))
    (tmp_path / "REFERENCE-v3.csv").write_text("A00001,A\nA00002,~\n")
    af_wear.cinc_labels.cache_clear()
    ds = {"id": af_wear.CINC, "licence": {"name": "ODC-By"}, "files": [pin("training2017.zip", b""), pin("REFERENCE-v3.csv", b"")]}
    one, two = af_wear.convert(tmp_path, tmp_path / "out", ds, say=lambda *_: None)
    rec = recording.open(one)
    ecg = rec.table("alivecor-ecg.ecg")["ecg"].to_numpy()
    assert len(ecg) == 9000 and abs(ecg).max() == pytest.approx(0.5, abs=1e-3)
    at = {"kind": "spans"}
    assert labels.build(rec, af_wear.LABELS["af"], at, "A00001").value.tolist() == [1.0]
    assert labels.build(recording.open(two), af_wear.LABELS["af"], at, "A00002").why == [labels.UNSCORED]
    view = measures.build_view(rec, "af")
    assert not view.even("ecg")[2].any()


def test_a_mat_file_not_shaped_as_the_challenges_is_refused():
    with pytest.raises(Refused, match="int16 row named val"):
        af_wear.read_mat4(mat4(np.zeros(10))[:-2], "A1")


def _adapter():
    import importlib.util

    spec = importlib.util.spec_from_file_location("af_signal", ROOT / "py" / "bench" / "adapters" / "af_signal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_recording_is_read_in_30_second_pieces_the_last_ending_at_its_end():
    af = _adapter()
    assert af._pieces(0, 29.9, 300, 30) == []
    assert af._pieces(0, 30, 300, 30) == [(0, 9000)]
    assert af._pieces(0, 61, 300, 30) == [(0, 9000), (9000, 18000), (9300, 18300)]
    assert af._pieces(60, 90, 125, 30) == [(7500, 11250)]
    assert af._pieces(0, 9988 / 300 - 1e-7, 300, 30) == [(0, 9000), (987, 9987)]  # an end stamped to the microsecond


def test_siamaf_input_is_2400_samples_between_0_and_1_and_flat_is_none():
    af = _adapter()
    x = af._siamaf_input("ecg", 300, np.sin(np.arange(9000) / 300 * 2 * np.pi))
    assert x.shape == (2400,) and x.min() == 0 and x.max() == 1
    assert af._siamaf_input("ppg", 125, np.ones(3750)) is None
    assert af._siamaf_input("ppg", 125, np.r_[np.zeros(10), np.nan, np.zeros(3739)]) is None


@pytest.mark.skipif(not (DATA / "af-ppg" / af_wear.MIMIC / "labels" / "about.json").is_file(), reason="af-ppg is not prepared here")
def test_the_held_mimic_data_gives_its_windows():
    import json

    about = json.loads((DATA / "af-ppg" / af_wear.MIMIC / "labels" / "about.json").read_text())
    assert (about["people"], about["units"]) == (35, 1391)


@pytest.mark.skipif(not (DATA / "af-ecg" / af_wear.CINC / "labels" / "about.json").is_file(), reason="af-ecg is not prepared here")
def test_the_held_challenge_data_gives_its_recordings():
    import json

    folder = DATA / "af-ecg" / af_wear.CINC / "labels"
    about = json.loads((folder / "about.json").read_text())
    assert (about["people"], about["units"]) == (8249, 8249)
    rows = [ln.split(",") for f in folder.glob("*.csv") for ln in f.read_text().splitlines()[1:]]
    assert sum(int(r[1]) for r in rows) == 758
