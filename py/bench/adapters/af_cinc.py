"""Adapter: AF or not in each short single-lead ECG, by entries to the 2017 PhysioNet/CinC Challenge run as their
authors shipped them, each in the old interpreter it needs, kept beside the bench's own in the image.

ENCASE (Hong et al., hsd1503/ENCASE, GPL-3.0) is the challenge entry's own code and models. Its next.sh runs MATLAB's
preprocess_sub.m (the QRS detector qrs_detect2.m, retried at lower thresholds while any gap passes two seconds, then
the recording, each beat-to-beat segment and the gaps written to three CSV files), then challenge.py, whose
pred_one_sample averages an xgboost ensemble's class probabilities over its expert features and a TF1 network's over
6,000-sample windows (stride 100), and answers N, A, O or ~. Here Octave runs preprocess_sub.m unchanged, its rdmat
replaced by a reader of the view's samples in millivolts, and one Python 3.5 process loads both models once and calls
pred_one_sample on each recording. A is AF, N and O are not, and ~ (too noisy) is no answer, as a watch's inconclusive
result is. A gap or a value that is not a number in the recording: no answer.

CONSTRUE is Teijeiro et al.'s entry (PhysioNet's tomas-teijeiro-220, GPL-3.0, on citiususc/construe), whose next.sh
runs `python cinc17.py -r <record>` under Python 2.7: WFDB's gqrs finds the beats, Construe's abductive search
interprets the record, and xgboost, three Keras networks and a stacking classifier answer. Here each recording is
written as a WFDB record (format 16, 1000 units a millivolt, the challenge's own header) named r rather than its
challenge name, so the table of validation-set answers cinc17.py carries is never looked up, and cinc17.py is run on
it as next.sh runs it, A, N, O and ~ read as for ENCASE."""

import functools
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

SRC = "/bench/src"
PY35, PY27 = f"{SRC}/py35/bin/python3.5", f"{SRC}/py27/bin/python2.7"
# the challenge's headers byte for byte, trailing spaces and CRLF included: the entry knows its lead as "ECG "
HEADER = "r 1 {rate:.12g} {n} 05:05:15 1/05/2000 \r\nr.dat 16 1000/mV 16 0 {first} {checksum} 0 ECG \r\n"
OCTAVE = "octave-cli"
AF_OF = {"A": 1.0, "N": 0.0, "O": 0.0, "~": float("nan")}
DONE = "@@"

# rdmat as preprocess_sub calls it, reading the samples the adapter wrote rather than a WFDB .mat and .hea pair
RDMAT_M = """function [tm, ecg, fs, siginfo] = rdmat(name)
ecg = load([name '.ecg']); ecg = ecg(:); fs = load([name '.fs']);
tm = linspace(0, (numel(ecg) - 1) / fs, numel(ecg)); siginfo = struct();
end
"""

# Python 3.5: stdout is kept for answers and the library's prints go to stderr. Both models are read once: dill's
# load is cached by file, and the TF1 network tflearn builds and loads on the first call is kept for the rest.
ENCASE_PY = """
import json, os, sys
answers = os.fdopen(os.dup(1), 'w')
os.dup2(2, 1)
sys.path[:0] = ['/bench/src/code', '/bench/src/dill-0.2.6']
os.chdir('/bench/src')
import numpy as np
import dill, tflearn, ReadData, features_mimic, challenge_encase_mimic
loaded, kept = {}, []

class Pickles(object):
    def load(self, f):
        if f.name not in loaded:
            loaded[f.name] = dill.load(f)
        return loaded[f.name]

DNN = tflearn.DNN

class Kept(DNN):
    def load(self, *a, **k):
        DNN.load(self, *a, **k)
        kept.append(self)

first = features_mimic.get_deep_mimic_feats

def feats(test_data):
    if not kept:
        return first(test_data)
    return list(kept[0].predict(np.array(test_data, dtype=np.float32).reshape([-1, 6000, 1])))

challenge_encase_mimic.dill = Pickles()
tflearn.DNN = Kept
features_mimic.get_deep_mimic_feats = feats
answers.write(json.dumps({'ready': True}) + '\\n')
answers.flush()
for line in sys.stdin:
    d = line.strip()
    try:
        s_pid, s_data, _ = ReadData.ReadData(d + '/short.csv')
        l_pid, l_data, _ = ReadData.ReadData(d + '/long.csv')
        q_pid, q_data, _ = ReadData.ReadData(d + '/QRSinfo.csv')
        got = {'label': challenge_encase_mimic.pred_one_sample(s_data, l_data, q_data, l_pid, s_pid)}
    except Exception as e:
        got = {'error': '%s: %s' % (type(e).__name__, str(e).splitlines()[0] if str(e) else '')}
    answers.write(json.dumps(got) + '\\n')
    answers.flush()
"""


def not_answered(why: str):
    """The runner's own NotAnswered, so the recording is listed as missed with why and the run goes on."""
    raise getattr(sys.modules.get("__main__"), "NotAnswered", RuntimeError)(why)


def ecg_of(view) -> tuple[float, np.ndarray, np.ndarray]:
    """The view's one ECG channel on its even grid, its rate, and where the grid has a gap."""
    if not view.has("ecg"):
        raise ValueError(f"the view should hold an ecg, and holds {', '.join(view.signals) or 'nothing'}")
    rate, chans, gap = view.even("ecg")
    if len(chans) != 1:
        raise ValueError(f"ecg has {len(chans)} channels; these entries read one lead")
    return rate, next(iter(chans.values())), gap


def span(t: float, end: float, rate: float, n: int) -> tuple[int, int] | None:
    """[start, stop) samples of the span [t, end), or None where it runs outside the recording or holds no sample."""
    a = int(round(t * rate))
    b = a + int(np.floor((end - t) * rate + 1e-6))
    return (a, b) if 0 <= a < b <= n else None


def af_of(label: str) -> float:
    """An entry's class as the af measure's answer: A is AF, N and O are not, ~ is no answer."""
    if label not in AF_OF:
        raise RuntimeError(f"the entry answered {label!r}, which is none of N, A, O or ~")
    return AF_OF[label]


class Pipe:
    """A long-lived process read line by line: one request written, one answer read back."""

    def __init__(self, cmd: list[str], cwd: str, ready: str):
        self.log = open(os.path.join(cwd, f"{os.path.basename(cmd[0])}.err"), "w")
        self.proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     text=True, env={**os.environ, "HOME": cwd})
        self.ready = ready

    def read(self) -> str:
        while line := self.proc.stdout.readline():
            if line.startswith(self.ready):
                return line.strip()
        self.log.flush()
        with open(self.log.name) as f:
            tail = [ln.strip() for ln in f if ln.strip()][-3:]
        raise RuntimeError(f"{os.path.basename(self.proc.args[0])} stopped: {' | '.join(tail)[-400:]}")

    def ask(self, line: str) -> str:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        return self.read()


@functools.cache
def _work() -> str:
    folder = tempfile.mkdtemp(dir="/tmp" if os.path.isdir("/tmp") else None)
    with open(os.path.join(folder, "rdmat.m"), "w") as f:
        f.write(RDMAT_M)
    os.mkdir(os.path.join(folder, "data1"))
    return folder


@functools.cache
def _octave() -> Pipe:
    o = Pipe([OCTAVE, "--no-gui", "--norc", "--quiet", "--no-line-editing", "--no-history"], _work(), DONE)
    if (said := o.ask(f"pkg load signal; addpath('{SRC}'); addpath('{_work()}'); disp('{DONE}ok')")) != f"{DONE}ok":
        raise RuntimeError(f"octave did not start: {said}")
    return o


@functools.cache
def _encase() -> Pipe:
    p = Pipe([PY35, "-I", "-c", ENCASE_PY], _work(), "{")
    p.read()
    return p


def encase_one(x: np.ndarray, rate: float) -> str:
    """ENCASE's N, A, O or ~ for one recording in millivolts."""
    work = _work()
    np.savetxt(os.path.join(work, "r.ecg"), x, fmt="%.6f")
    np.savetxt(os.path.join(work, "r.fs"), [rate], fmt="%.9g")
    said = _octave().ask(f"try, preprocess_sub('r'); disp('{DONE}ok'); catch e, disp(['{DONE}' e.message]); end")
    if said != f"{DONE}ok":
        not_answered(f"preprocess_sub.m: {said.removeprefix(DONE)}")
    got = json.loads(_encase().ask(os.path.join(work, "data1")))
    if "error" in got:
        not_answered(f"pred_one_sample: {got['error']}")
    return got["label"]


def _each(view, at, one) -> list[float]:
    """Each span's answer by `one`, given its samples and rate; none where it has a gap or a value not a number."""
    rate, x, gap = ecg_of(view)
    out = []
    for t, end in zip(np.asarray(at.t, float), np.asarray(at.end, float)):
        ab = span(t, end, rate, len(x))
        if ab is None or gap[ab[0]:ab[1]].any() or not np.all(np.isfinite(x[ab[0]:ab[1]])):
            out.append(float("nan"))
            continue
        out.append(af_of(one(x[ab[0]:ab[1]], rate)))
    return out


def encase(view, at) -> list[float]:
    return _each(view, at, encase_one)


def wfdb_record(x: np.ndarray, rate: float) -> tuple[str, bytes]:
    """A recording in millivolts as a WFDB header and format-16 samples at 1000 units a millivolt."""
    adu = np.round(np.asarray(x, float) * 1000)
    if adu.size == 0 or np.abs(adu).max() > 32767:
        raise ValueError("a recording is written as 16-bit samples of a microvolt, within 32.767 millivolts")
    adu = adu.astype("<i2")
    checksum = int(adu.astype(np.int64).sum()) % 65536
    head = HEADER.format(rate=rate, n=len(adu), first=int(adu[0]), checksum=checksum - 65536 if checksum > 32767 else checksum)
    return head, adu.tobytes()


def construe_one(x: np.ndarray, rate: float) -> str:
    """The entry's N, A, O or ~ for one recording in millivolts, from cinc17.py run as next.sh runs it."""
    work = _work()
    for stale in ("answers.txt", "r.qrs", "r.gqrs01"):
        if os.path.exists(path := os.path.join(work, stale)):
            os.remove(path)
    if not os.path.exists(os.path.join(work, "models")):
        os.symlink(f"{SRC}/entry/models", os.path.join(work, "models"))
    head, samples = wfdb_record(x, rate)
    with open(os.path.join(work, "r.hea"), "w", newline="") as f:
        f.write(head)
    with open(os.path.join(work, "r.dat"), "wb") as f:
        f.write(samples)
    got = subprocess.run([PY27, "-E", "-s", f"{SRC}/entry/cinc17.py", "-r", "r"], cwd=work, capture_output=True, text=True,
                         env={**os.environ, "HOME": work, "PATH": f"{SRC}/wfdb/bin:{os.environ.get('PATH', '/usr/bin:/bin')}"})
    if got.returncode != 0:
        tail = [ln.strip() for ln in got.stderr.splitlines() if ln.strip()][-1:] or [f"exit code {got.returncode}"]
        not_answered(f"cinc17.py: {tail[0][:300]}")
    with open(os.path.join(work, "answers.txt")) as f:
        return f.read().strip().splitlines()[-1].split(",")[1]


def construe(view, at) -> list[float]:
    return _each(view, at, construe_one)
