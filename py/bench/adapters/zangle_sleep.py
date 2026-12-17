"""Adapter: sleep from how still the arm's z-angle stays (van Hees and colleagues, 2015 and 2018), on raw acceleration.

SLEEP[ggir] sources GGIR's own R functions at the pinned commit: g.applymetrics() gives the z-angle per 5-second
epoch and HASIB() marks sustained inactivity bouts, which GGIR calls sleep. SLEEP[nimbalwear] runs nimbalwear's
detect_sleep(), which finds sleep period windows (HDCZA) and the sustained inactivity bouts inside them. Each is
sleep-wake's simple form, sleep_wake(t, x, y, z, epochs); when the method's own library raises for a recording, the
loader (measure_io.py) lists that person as missed and goes on.
"""

import datetime
import os
import subprocess
import tempfile

import numpy as np

SRC = "/bench/src/R"
EPOCH = 5
FLAGS = ("anglex angley anglez bfen bfx bfy bfz brondcounts dev_roll_med_acc_x dev_roll_med_acc_y dev_roll_med_acc_z en enmo enmoa "
         "hfen hfenplus hfx hfy hfz lfen lfenmo lfx lfy lfz mad neishabouricounts roll_med_acc_x roll_med_acc_y roll_med_acc_z zcx zcy zcz").split()

R = """
source('{src}/g.applymetrics.R'); source('{src}/HASIB.R')
d <- matrix(readBin('{data}', 'double', n = {count}, size = 4), ncol = 3, byrow = TRUE); colnames(d) <- c('x', 'y', 'z')
flags <- setNames(as.list(rep(FALSE, {n})), paste0('do.', c({flags}))); flags$do.anglez <- TRUE
m <- g.applymetrics(d, sf = {rate}, ws3 = {epoch}, metrics2do = flags)
z <- m$angle_z
sib <- HASIB(HASIB.algo = 'vanHees2015', timethreshold = 5, anglethreshold = 5, time = seq_along(z), anglez = z, ws3 = {epoch})
write.table(sib[, 1], '{out}', row.names = FALSE, col.names = FALSE)
"""


def even(t, xyz):
    """The watch samples unevenly; put it on an even grid at its own usual rate, starting on a whole 30 seconds."""
    rate = max(10, int(round(1.0 / np.median(np.diff(t)))))
    start = np.floor(t[0] / 30.0) * 30.0
    grid = start + np.arange(int((t[-1] - start) * rate)) / rate
    return start, rate, np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)])


def ggir(t, xyz):
    """1 for each 5-second epoch inside a sustained inactivity bout, from the first epoch of the even grid."""
    start, rate, acc = even(t, xyz)
    with tempfile.TemporaryDirectory() as tmp:
        data, out = os.path.join(tmp, "acc.f32"), os.path.join(tmp, "sib.txt")
        acc.astype("<f4").tofile(data)
        script = R.format(src=SRC, data=data, count=acc.size, out=out, rate=rate, epoch=EPOCH, n=len(FLAGS), flags=", ".join(f"'{f}'" for f in FLAGS))
        got = subprocess.run(["Rscript", "--vanilla", "-e", script], capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"Rscript failed: {got.stderr.strip()[-300:]}")
        return start, np.loadtxt(out, ndmin=1)


ORIGIN = datetime.datetime(2000, 1, 1, 22, 0)  # the data carry no clock time; the lab recording is placed at 22:00


def nimbalwear(t, xyz):
    import pandas as pd
    from nimbalwear.sleep import detect_sleep

    start, rate, acc = even(t, xyz)
    # nimbalwear's own Pipeline.sleep() hands detect_sptw its nonwear bouts, which its van Hees detection judges over
    # 60-minute windows; an hour with no sample is nonwear, where even()'s line would read as hours of perfect stillness
    gap = np.flatnonzero(np.diff(t) >= 3600)
    when = [[ORIGIN + datetime.timedelta(seconds=float(s)) for s in t[ends]] for ends in (gap, gap + 1)]
    nonwear = pd.DataFrame({"start_time": when[0], "end_time": when[1]})
    _, bouts, _, _, _ = detect_sleep(acc[:, 0], acc[:, 1], acc[:, 2], rate, ORIGIN + datetime.timedelta(seconds=start), nonwear=nonwear)
    sib = np.zeros(int(len(acc) / rate // EPOCH))
    for a, b in zip(bouts["start_time"], bouts["end_time"]):
        i, j = ((x - ORIGIN).total_seconds() - start for x in (a, b))
        sib[int(i // EPOCH):int(j // EPOCH)] = 1
    return start, sib


METHODS = {"ggir": ggir, "nimbalwear": nimbalwear}


def sleep_wake(method):
    def fn(t, x, y, z, epochs):
        start, sib = METHODS[method](np.asarray(t, float), np.column_stack([x, y, z]))
        first = np.round((np.asarray(epochs, float) - start) / EPOCH).astype(int)
        if first.min() < 0 or first.max() >= len(sib):
            raise SystemExit(f"{len(sib)} epochs from the method do not cover every stretch")
        # asleep when most of the stretch's 5-second epochs are in a sustained inactivity bout (a tie counts as asleep);
        # a recording that stops a moment before its last stretch ends leaves that stretch fewer than six epochs
        return [int(sib[i:i + 30 // EPOCH].mean() >= 0.5) for i in first]
    fn.__name__ = method
    return fn


SLEEP = {m: sleep_wake(m) for m in METHODS}
