"""Adapter: atrial fibrillation or not in each 30-second window, from beat intervals, two ways.

PETRENAS runs LTAF-detection (Tabaraei, MIT), a MATLAB implementation of Petrėnas, Marozas and Sörnmo's low-complexity
detector (Comput Biol Med 2015;65:184-191), in Octave: the record's whole series of intervals in seconds goes through
its median filter, forward-backward averager, irregularity detector, bigeminy suppressor and signal fusion with the
paper's settings as its main.m sets them (alpha 0.02, N 8, gamma 0.03 s, delta 2e-4, eta 0.725), which call each
interval AF or not. A window is AF where more than half of the intervals closing inside it are; with none, no answer.

DASH is the bench's own rule after Dash et al. (Ann Biomed Eng 2009;37:1701-1709), from their Table 1: the 128
intervals ending at the last beat in the window are AF when their RMSSD is over a tenth of their mean, their
turning-point ratio is between 0.54 and 0.77, and their Shannon entropy over 16 bins, the 8 longest and 8 shortest left
out, is over 0.7. The paper's ectopic-beat filter is left out. Fewer than 128 intervals so far, or no beat in the
window: no answer."""

import os
import shutil
import subprocess
import tempfile

import numpy as np

OCTAVE = "octave-cli"
SEGMENT, OUTLIERS, BINS, RMSSD_OVER_MEAN, ENTROPY, TPR = 128, 8, 16, 0.1, 0.7, (0.54, 0.77)


def intervals(view) -> tuple[np.ndarray, np.ndarray]:
    """Each interval's closing beat in seconds from the view's origin, and the interval in seconds."""
    if not view.has("beats"):
        raise ValueError("this device gives no beat intervals")
    t, cols = view.stamped("beats")
    if len(t) < 2:
        raise ValueError("the recording holds under two beat intervals")
    return np.asarray(t, float), np.asarray(cols["ms"], float) / 1000.0


def by_majority(t: np.ndarray, called: np.ndarray, at) -> list[float]:
    """Each window AF (1) where more than half of the intervals closing inside it are called AF; none inside: nan."""
    lo, hi = np.searchsorted(t, np.asarray(at.t), "left"), np.searchsorted(t, np.asarray(at.end), "left")
    sums = np.concatenate([[0], np.cumsum(called)])
    return [float(2 * (sums[b] - sums[a]) > b - a) if b > a else float("nan") for a, b in zip(lo, hi)]


def _octave(script: str, arrays: dict[str, np.ndarray], out: str) -> np.ndarray:
    """Run an Octave script in a fresh folder under /tmp holding each array as a text file; returns `out` as numbers."""
    folder = tempfile.mkdtemp(dir="/tmp" if os.path.isdir("/tmp") else None)
    try:
        for name, a in arrays.items():
            np.savetxt(os.path.join(folder, name), a, fmt="%.9g")
        got = subprocess.run([OCTAVE, "--no-gui", "--norc", "--quiet", "--eval", script], cwd=folder, capture_output=True,
                             text=True, env={**os.environ, "HOME": folder})
        if got.returncode != 0:
            raise RuntimeError("octave: " + " | ".join((got.stderr or got.stdout).strip().splitlines()[-3:])[-400:])
        return np.loadtxt(os.path.join(folder, out), ndmin=2, delimiter=",")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


PETRENAS_M = """pkg load signal; addpath('/bench/src/functions');
r = load('rr.txt'); r = r(:); n = numel(r);
rm = median_filter(r); rt = forward_backward_averager(r, 0.02);
[M, Mt, It] = irregularity_detector(rm, rt, n, 8, 0.03, 0.02);
[B, Bt] = bigeminy_supressor(r, rm, n, 8, 0.02);
[O, called] = signal_fusion(It, Bt, 2e-4, 0.725);
dlmwrite('called.txt', double(called(:)));"""


def petrenas(view, at) -> list[float]:
    t, rr = intervals(view)
    called = _octave(PETRENAS_M, {"rr.txt": rr}, "called.txt")[:, 0]
    if len(called) != len(rr):
        raise RuntimeError(f"LTAF-detection called {len(called)} intervals of {len(rr)}")
    return by_majority(t, called, at)


def entropy(seg: np.ndarray) -> float:
    """Dash's Shannon entropy: the 8 longest and 8 shortest left out, the rest in 16 equal bins, over log(1/16)."""
    kept = np.sort(seg)[OUTLIERS:-OUTLIERS]
    if kept[-1] == kept[0]:
        return 0.0
    p = np.histogram(kept, bins=BINS, range=(kept[0], kept[-1]))[0] / len(kept)
    p = p[p > 0]
    return float(np.sum(p * np.log(p)) / np.log(1 / BINS))


def dash(view, at) -> list[float]:
    t, rr = intervals(view)
    last = np.searchsorted(t, np.asarray(at.end), "left")
    first = np.searchsorted(t, np.asarray(at.t), "left")
    out = []
    for a, b in zip(first, last):
        if b <= a or b < SEGMENT:
            out.append(float("nan"))
            continue
        seg = rr[b - SEGMENT:b]
        d = np.diff(seg)
        irregular = np.sqrt(np.mean(d ** 2)) > RMSSD_OVER_MEAN * seg.mean()
        tpr = np.count_nonzero(d[:-1] * d[1:] < 0) / SEGMENT
        out.append(float(irregular and TPR[0] < tpr < TPR[1] and entropy(seg) > ENTROPY))
    return out
