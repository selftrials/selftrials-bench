"""Adapter: active minutes from GGIR's own cut-points on raw acceleration (van Hees and colleagues; Hildebrand and
colleagues, Med Sci Sports Exerc 2014), as GGIR's part 5 counts moderate-to-vigorous time without bouts.

MVPA[ggir] sources GGIR's own R files at the pinned commit: load_params() gives its default moderate threshold
(threshold.mod, in mg of ENMO) and g.applymetrics() gives ENMO per 5-second epoch. Each epoch at or over the
threshold is 5 seconds of moderate or harder activity; a span's answer is those seconds in minutes. It is
active-minutes' view form, fn(view, at); a span the acceleration does not cover has no answer (NaN).
"""

import os
import subprocess
import tempfile

import numpy as np

SRC = "/bench/src/R"
EPOCH = 5
FLAGS = ("anglex angley anglez bfen bfx bfy bfz brondcounts dev_roll_med_acc_x dev_roll_med_acc_y dev_roll_med_acc_z en enmo enmoa "
         "hfen hfenplus hfx hfy hfz lfen lfenmo lfx lfy lfz mad neishabouricounts roll_med_acc_x roll_med_acc_y roll_med_acc_z zcx zcy zcz").split()

R = """
source('{src}/load_params.R'); source('{src}/g.applymetrics.R')
mod <- load_params()$params_phyact$threshold.mod
d <- matrix(readBin('{data}', 'double', n = {count}, size = 4), ncol = 3, byrow = TRUE); colnames(d) <- c('x', 'y', 'z')
flags <- setNames(as.list(rep(FALSE, {n})), paste0('do.', c({flags}))); flags$do.enmo <- TRUE
m <- g.applymetrics(d, sf = {rate}, ws3 = {epoch}, metrics2do = flags)
write.table(data.frame(m$ENMO * 1000, mod), '{out}', sep = ',', row.names = FALSE, col.names = FALSE)
"""


def enmo_mg(rate: float, xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """ENMO in mg for each 5-second epoch from the even grid's start, and GGIR's default moderate threshold in mg."""
    with tempfile.TemporaryDirectory() as tmp:
        data, out = os.path.join(tmp, "acc.f32"), os.path.join(tmp, "enmo.csv")
        xyz.astype("<f4").tofile(data)
        script = R.format(src=SRC, data=data, count=xyz.size, out=out, rate=rate, epoch=EPOCH, n=len(FLAGS),
                          flags=", ".join(f"'{f}'" for f in FLAGS))
        got = subprocess.run(["Rscript", "--vanilla", "-e", script], capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"Rscript failed: {got.stderr.strip()[-400:]}")
        rows = np.loadtxt(out, delimiter=",", ndmin=2)
    return rows[:, 0], float(rows[0, 1])


def ggir(view, at) -> list[float]:
    rate, chans, _ = view.even("accel")
    xyz = np.column_stack([chans[c].astype(np.float64) for c in "xyz"])
    enmo, mod = enmo_mg(rate, xyz)
    print(f"GGIR threshold.mod {mod:g} mg, {len(enmo)} epochs of {EPOCH} s")
    answers = []
    for a, b, ok in zip(np.asarray(at.t), np.asarray(at.end), view.covered("accel", at)):
        i, j = int(np.ceil(a / EPOCH - 1e-9)), int(np.floor(b / EPOCH + 1e-9))
        good = ok and j > i and j <= len(enmo)
        answers.append(float(np.sum(enmo[i:j] >= mod)) * EPOCH / 60 if good else float("nan"))
    return answers


MVPA = {"ggir": ggir}
