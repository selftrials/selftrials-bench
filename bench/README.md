# Bench: results selftrials scores itself

Each result here is scored by selftrials on openly licensed data whose true answers are known. Most come from
selftrials running an open algorithm, at a pinned commit, inside a locked container. A closed device's comes from its
own answer, which the dataset already stores and `extract` reads out (see [Closed devices](#closed-devices)).
Everything needed to repeat either is in this folder and in `py/bench`.

| Folder | What it holds |
|---|---|
| `tasks/<task>.yaml` | What is worked out (its `measure`) and under what `condition`, how it is scored, and the datasets it is scored on, each with the people, reference and split this task uses |
| `datasets/<dataset>.yaml` | Where a dataset comes from, its licence and citation, whether it is `open` or `credentialed`, and every file's sha256, written once however many tasks use it |
| `algorithms/<algorithm>.yaml` | The repository, the commit, the licence, the adapter, every package pinned, and how raw signal is turned into what the algorithm takes |
| `devices/<device>.yaml` | A closed device: where a held dataset stores its own answer, what produced it and how it becomes the task's units, and figures published validation studies measured |
| `results/<task>/<id>.json` | What a run, or a device's own answers, gave: `ok` with each metric and its 95% interval and anyone the method's own code missed, and `failed` naming any dataset its run failed on, with the error; or `failed` with its error |
| `../py/bench` | The runner (`selftrials_bench`), the adapters (`adapters/`) and the wall tests (`tests/`) |

## Run it yourself

You need git, [uv](https://docs.astral.sh/uv/) and Docker (with BuildKit, the default). Disk, data plus prepared inputs:
about 3 GB for the sleep task (2.4 GB of data), 5 GB for heart rate (archives of 2.9 GB and 0.5 GB, read in place and
never unpacked, and Neudorfer 2024's 0.5 GB of SPSS files) and 1 GB for steps; each image is 0.3 to 1.4 GB, and BeliefPPG's, with TensorFlow, about 3 GB. From a clean
checkout, at the repository root:

```bash
uv run --project py/bench selftrials-bench fetch sleep-wake-night
uv run --project py/bench selftrials-bench prepare sleep-wake-night
uv run --project py/bench selftrials-bench run cole-kripke-pyactigraphy
uv run --project py/bench selftrials-bench score cole-kripke-pyactigraphy
```

Swap the algorithm id for any file in `algorithms/`. Each step:

- **fetch** downloads every file a task's datasets pin into `data/bench/raw/<dataset>/` (git ignores `data/`);
  `fetch --dataset <dataset>` fetches one dataset alone. A dataset marked `access: credentialed` is never downloaded:
  you get it from its publisher under your own agreement, then `fetch --dataset <dataset> --from <folder>` checks every
  file in that folder against the same pins and uses it in place, fetching nothing (for a task, `--from` names a folder
  holding one folder per dataset id). Where
  the publisher prints its own digests (PhysioNet's `SHA256SUMS.txt`), it first checks that every pin equals the
  publisher's. Each file is hashed while it downloads and is thrown away, never opened, if its sha256 or size differs
  from the pin. Where a dataset comes as one archive, its `members` pin every file inside it as well, and `prepare`
  reads only pinned members, each checked as it is read. A dataset's `digest` is `sha256:` plus the sha256 of its sorted `"<sha256>  <path>\n"` lines, which is
  what `sha256sum <files> | sort | sha256sum` gives.
- **prepare** checks every held file against its pin again, refuses on any difference, then writes per-person inputs to
  `data/bench/<task>/<dataset>/inputs/` and the true labels, apart, to `data/bench/<task>/<dataset>/labels/`.
  PPG-DaLiA's files are Python 2 pickles. They are never given to `pickle.load`: `prepare.NumpyOnly`, an unpickler
  that builds only the three numpy types those files hold (`numpy.core.multiarray._reconstruct`, `numpy.ndarray`,
  `numpy.dtype`), refuses any other name or outside object before anything in the file is run.
- **run** builds the algorithm's image and runs it on the inputs (see the walls below). Predictions go to
  `data/bench/runs/<algorithm>/<dataset>/out/`, with `run.json`, the container's log and the build log beside them.
  A run that fails, to build, by error, or at a limit, is recorded as failed with its error; `run` then exits 1 and
  `score` still writes the failed result.
- **score** compares the predictions with the labels outside the container and writes `results/<task>/<algorithm>.json`.
  A method whose run failed on one dataset and scored on another keeps its scores, and the result's `failed` list
  names the dataset with the run's one-line error and the image it ran in; a result is `failed` as a whole only when
  no dataset scored. `score <algorithm> --only <dataset>` scores that one dataset's run and keeps every other entry
  exactly as committed. It refuses when the committed result ran another commit than the algorithm file names, or names
  a failed dataset the task no longer holds, and the result fails as a whole if no dataset is left scored.
  Every scored stretch of every person must have a prediction, or that dataset fails, with one exception: a person
  the method's own code raised for. An adapter calls the method through `own()`, which turns an error raised with no
  frame of the adapter's file below the call into a missed person, written to `missed.json` beside the predictions
  with the error and where in the library it was raised; an error in the adapter's own code, a callback from the
  library included, still fails the run. The result lists each missed person with that reason, counts the people
  scored (`people`) and everyone (`total`), and is scored on the people answered. A run that answers no one, or that
  gives any impossible value, is still `failed`. Sleep and heart rate pool
  every person's stretches or windows; steps give one count per person and average over people. The 95% interval comes from 2,000 resamples of people with replacement, with a fixed seed, so a repeat
  gives the same interval.

`uv run --project py/bench selftrials-bench lock <algorithm>` builds once letting pip resolve dependencies and prints
every installed package but pip itself as an exact pin, for adding a new algorithm (setuptools and wheel are kept:
the base image has neither, and some packages need them when they run). `--root` and `--data` move the repository and the
data folder.

`uv run --project py/bench selftrials-bench compare` sets every algorithm's result in `results/` beside the figure the algorithm's
own authors report (`reported` in its file), and marks each gap: their figure inside or outside our 95% interval, a
metric this task doesn't score, a result on data it was trained on, a failed run, or no published figure at all. A
published figure was nearly always measured on other people and devices, so a gap is a question, not a verdict. A
result that is scored but not ranked (below) says so in its mark, and its figures are counted apart from the
"outside our 95% interval" count, since they don't fairly meet the authors' own.

### Scored, not ranked

A result keeps its real score and interval but takes no place in the order, on the site or in `compare`, when either
is true. The pages draw it in its own group under the ranked rows, with one line saying why, so a method can't climb
the table by skipping hard people, and a mismatched input isn't read as a verdict on the library.

- **`input_not_fitted`** in the algorithm file: one sentence (a full stop at the end and nowhere before, at most 300
  characters) saying what the method was fitted on and what the bench feeds it. It may be set only when the library's
  documentation or the method's paper states the fitted input, and the sentence names that source in words; a
  maintainer reads the source before taking it in.
- **People missed** by the method's own code (see `score` above). The algorithm file then needs **`unanswered`**, one
  sentence in the same form saying in plain words why its code gives no answer for them; `check` refuses a result
  that misses people without one, and an `unanswered` beside a result that misses no one.

The walls are tested with a hostile adapter: `cd py/bench && uv run pytest`.

### Closed devices

A device file, `devices/<id>.yaml`, holds a closed device such as the Empatica E4, Oura or WHOOP. Nobody runs its
maker's code, so it has no repository, commit or image, and `run` and `lock` refuse its id. Its rows are of two kinds.

- **Scored here** (`outputs`): where a held dataset stores the device's own answer, what the dataset's own notes say
  produced it, and how its values become the task's units. `extract <device>` reads that answer out of the pinned
  archive in place, each member checked against its pin, and writes it where a run's predictions go
  (`data/bench/runs/<device>/<dataset>/out/`, with a `log.txt` and a `run.json` that names no image). `score <device>`
  then scores it with the same scorer, people and interval as an algorithm, and writes `results/<task>/<device>.json`
  with `device: { id }` where an algorithm's result names its repository and commit. Its `missed` is always empty, and
  `compare` leaves it out, since no authors' figure belongs to it.
- **Measured by others** (`measured`): a figure from a published validation study, with who was measured, against
  what, how the device's answer reached the authors, who paid and the maker's ties to them. These are other people on
  other days, so they are shown and never ranked. `check` refuses a figure from fewer than 20 people or in a metric the
  task doesn't name.

```bash
uv run --project py/bench selftrials-bench fetch heart-rate-activity
uv run --project py/bench selftrials-bench prepare heart-rate-activity
uv run --project py/bench selftrials-bench extract empatica-e4
uv run --project py/bench selftrials-bench score empatica-e4
```

For the Empatica E4 on PPG-DaLiA, the answer is `HR.csv` in each person's `S<n>_E4.zip`: one heart rate a second,
stamped on the band's own clock. The dataset's pickles carry no clock time, so `extract` finds where each person's
pickle sits in the band's `BVP.csv` by matching the wrist signal sample for sample. For ten people the pickle is a
plain stretch of `BVP.csv`; for five (S3, S5, S9, S10 and S14) the dataset's authors left out single samples at
regular gaps, 43 to 75 in a recording, and the match follows them. Any other difference, or a start found at more than
one place, is refused. Each 8-second window then takes the latest `HR.csv` value stamped at or before the window's
end, a rule fixed before any score was seen. A window with no such value refuses the whole extract; nothing is filled
in.

#### Steps on Kastelic 2021

`kastelic-2021` on the steps task holds three watches' own step totals and no motion signal, so its task file
marks it `devices_only: true`: `run`, `score` for an algorithm, `try` and `sample` leave it out, and `prepare` writes its labels
with no inputs. Its one file is an Excel workbook. It is read as XML straight out of its pinned members, each checked
as it is read, and is never opened in a spreadsheet program, so nothing in it can run. Only the sheet
`Data_controled` is read: 28 people, each with four five-minute tasks (`prefwalk`, `slowwalk`, `dish`, `cards`), a
researcher's count from video for each, and each watch's total, which the paper says a researcher transcribed from the
watch before the first task and after each one. The free-living sheets, checked against an ActiGraph with no video,
are left unread.

```bash
uv run --project py/bench selftrials-bench fetch steps-walk
uv run --project py/bench selftrials-bench prepare steps-walk
uv run --project py/bench selftrials-bench extract polar-vantage-m
uv run --project py/bench selftrials-bench score polar-vantage-m
```

The same goes for `garmin-vivoactive-4s` and `garmin-vivosport`. These rules were fixed on 2026-12-14, before any
error was worked out, and `tests/test_kastelic.py` holds each:

- The unit is one person. A person's device count is the sum of the watch's totals over every task with both the
  watch's total and the video count, and the true count is the sum of the video counts over the same tasks. No task is
  picked or dropped for any other reason. Each person is one row of the labels and the answers, `t` 0, holding those
  sums; the run's `log.txt` keeps each task's watch total beside its video count.
- A count is a whole number of zero or more. A blank cell or `NA`, which the workbook writes for a missing value on
  its other sheets, is no count; any other text refuses the read. A task with no video count is left out of the labels
  and the answers alike. A task with a video count and no watch total refuses the extract, since the labels sum
  every task with a video count; the pinned sheet has every count, so no task is left out and all 28 people are scored
  for each watch.
- The columns are named for the watch, except one: the Vivoactive 4S's preferred-pace walk is `GARgrey_prefwalk
  (steps)`. The paper names three trackers, the Polar Vantage M, Garmin Vivoactive 4S and Garmin Vivosport, and the
  Vivosport has its own `GARMINvivosport_prefwalk (steps)`, so the one Garmin column left over is the Vivoactive 4S's.
  `extract` refuses unless the sheet's header is exactly the 17 columns it expects.

#### Neudorfer 2024: four devices on one ECG, second by second

[Zenodo record 13767292](https://zenodo.org/records/13767292) holds four SPSS files, one per device (Garmin Venu 2S
and Polar Vantage M2 on the wrist, Polar Verity Sense and Scosche Rhythm24 on the upper arm), in which the authors
already paired the device's heart rate with a medical ECG's (Amedtec ECGpro EP830) at each second. The task file marks
it `devices_only: true`, so `run`, an algorithm's `score` and `sample` pass it by, and its inputs folder holds only an
`about.json` saying so. `prepare` reads each file's ECG into `labels/<device>/`, since each device has its own seconds
(`files.OWN_SECONDS`), and `extract <device>` reads the device's column from the same rows. The files are read by
`neudorfer.read_sav`, a reader of the SPSS format in this repository that only unpacks numbers and text. It takes
only bytecode-compressed files, as these are, and refuses any record it does not know and any length or count that is
negative, impossible or runs past the end of the file. These rules were fixed on 2026-12-14, before any error against the ECG was
worked out:

- A scored unit is one row of the device's file, a second as the authors paired it, keyed by their local clock time
  in whole seconds. Nothing is moved, merged, windowed or filled in.
- A row is scored when it has both an ECG value and a device value above 0. A row with no device value, or with 0,
  which no heart can show and the Polar Vantage M2 writes where it has none, is not scored; nor is a row with no ECG
  value. Each kind is counted per person in the run's `log.txt` and per device in `labels/<device>/about.json`.
- Every activity is pooled: the lab sessions, free living and the stretches the authors call `no_activity`. The two
  Scosche sessions of a person (`_S1`, `_S2`) are one person.
- A device is scored on the people with at least one scored second; all 32 have one for each device. The Scosche was
  worn only in the two lab sessions, so its seconds are far fewer than the others'.
- On any row, scored or not, a time off a whole second by more than a millisecond, the same second twice for a person
  or a heart rate on a row with no time refuses the whole step, as do an ECG value of 0 or less, a negative device
  value or a file name that is not a person's. The Scosche file holds one empty row, with no time and no values; it
  counts as a row with no ECG value.

### GalaxyPPG: a reference we work out, two devices and the open methods on one watch

GalaxyPPG (Zenodo 14635823, CC BY 4.0) holds about an hour each of 24 people, from rest and a stress task to running,
with a Samsung Galaxy Watch 5 (its raw green-light PPG and acceleration at 25 a second, and its own heart rate), an
Empatica E4 (its own heart rate) and a Polar H10 chest strap (its raw ECG at 130 a second, and its
own heart rate). It comes as one 482 MB archive, read in place: every member is pinned and checked as it is read, and
nothing is unpacked or run. The archive holds no watch signal or activity log for P01, so 23 people are in the dataset.
The rules below were written here and into `py/bench/tests/test_galaxyppg.py` on 2026-12-14, before any device's or
method's error against the reference was worked out, and are not tuned on those errors.

- **Clocks.** Each file's own stamps, as the dataset's README gives them: the watch's `timestamp` and the activity
  log's in unix milliseconds, the E4's in unix microseconds, and the Polar H10's `phoneTimestamp` in milliseconds "in
  UTC+9", so nine hours are taken off (the dataset's authors do the same in their own code). Nothing is shifted to
  make two devices agree.
- **Windows.** 8 seconds moved on every 2, from the first entry in the person's activity log (`Event.csv`) to the
  last; a window that would end after the last entry is not made. Every window goes to the methods.
- **The methods' input.** The watch's PPG and acceleration are placed on an even 25-a-second grid from the log's first
  entry by the watch's own stamps, with a straight line between neighbouring samples, since the watch's samples come
  about 40 ms apart with jitter and slightly under 25 a second over an hour. Samples the watch marks `-999` (another
  sensor had the light) are not PPG and are left out before placing. Acceleration goes from m/s² to g. The PPG is the
  watch's own reading, neither filtered nor flipped, and `wrist.npz` carries `ppg_hz` and `accel_hz` so the adapter
  reads the rate.
- **The reference.** R-peaks in the strap's whole raw ECG by NeuroKit2 0.3.0's own default detector (`ecg_clean` then
  `ecg_peaks`, method `neurokit`, as its `ecg_process` runs them), at the strap's stated 130 a second; each R-peak takes
  the time stamped on its sample. The rule first named the Hamilton (2002) detector PPG-DaLiA's authors used. Its first
  run found 47 and 51 R-peaks in an hour for P07 and P22 and about half the beats for P03: the strap's ECG saturates at
  about ±20,000 µV while it is put on or moved, and Hamilton's adaptive threshold, like Pan and Tompkins's, never comes
  back down after that. NeuroKit2's default detector was put in its place the same day, judged only on those R-peak
  counts and the strap check below, before any device's or method's error had been worked out. As PPG-DaLiA defines its labels, a window's heart rate is the mean of the
  instantaneous heart rates (60,000 over the milliseconds since the R-peak before) of the R-peaks inside it. PPG-DaLiA's
  authors corrected their R-peaks by hand; nothing is corrected here, so a window is left out instead when
  - the watch's real PPG samples or the ECG's samples do not reach across it, or leave a gap of more than half a second
    inside it,
  - it holds fewer than 4 R-peaks that each have an R-peak before them,
  - any of those intervals is under 0.25 or over 2 seconds (above 240 or below 30 beats a minute), or
  - any of those intervals is more than 30% away from the window's median interval, as a missed or an extra R-peak
    makes it.

  `prepare` reports how many windows each reason left out, in its output and in the labels' `reference.json`, with how
  far the strap's own heart rate (the mean of `PolarH10/HR.csv` inside each scored window) is from the reference. The
  strap's own value is a check, never the reference.
- **The devices' answers.** Each window takes the latest value the device stamped at or before the window's end, the
  rule the E4 is read by on PPG-DaLiA, with ties going to the row written last. For the watch only rows with `hrStatus` 1,
  the watch's own code for a measured heart rate, are answers; its other rows carry 0 or a status for a weak signal,
  movement or the watch being off. A person whose device had stamped no answer yet when some window ended is left out
  of that device's score, with the reason in the extract's log, and so is anyone the dataset holds no answer for (P07
  and P08's watch heart rate was not recorded). Nothing is filled in. A device is scored on the people its answer
  covers, so its result's `total` is that number of the dataset's 23, and `missed` stays empty.

```bash
uv run --project py/bench selftrials-bench extract samsung-galaxy-watch-5
uv run --project py/bench selftrials-bench score samsung-galaxy-watch-5
```

The open methods run on the watch's signal through the same adapter and images as on PPG-DaLiA. Three cannot take
it as their libraries stand, and each fails before answering anyone: BeliefPPG's shipped model filters the PPG up to
18 Hz, which needs more than 36 samples a second; HeartPy finds no fit in any 8-second window at 25 a second; and
NeuroKit2's MSPTDfast raises inside its own peak finder. Their results name GalaxyPPG in `failed` with that error,
written by `score <algorithm> --only galaxyppg-2025`, and keep their PPG-DaLiA entries exactly as committed; BeliefPPG's
does not repeat between runs on its image, so it is never scored again there.

NeuroKit2's Elgendi pipeline answers at 25 a second and is far off (38.5 beats per minute). A check made on
2026-12-14, after scoring and with no rule changed by it, resampled the watch's signal to 64 a second for P02, P03 and
P04 and ran the same adapter: its mean error over their 5,382 windows fell from 37.1 to 17.2. The methods are still
scored on the signal as the watch stored it.

### What should match and what may not

The dataset digest, the commit, the packages and the adapter are fixed, so a repeat on the same kind of machine should
give the same predictions and the same numbers. The image id in a result (`runner.image`) will differ on another
machine: the base image is pinned by digest and every Python package by version, but packages are not pinned by hash,
apt packages (a compiler, `libgfortran5`, `libgomp1`, R) are whatever Debian bookworm serves that day, and wheels differ by
processor. These results were made on Apple silicon (linux/arm64 containers). `seconds` is the container's own run
time, not the image build.

## The walls a run sits behind

The image build has network: it installs the algorithm from its repository's archive at the pinned commit and every
package at its pinned version, `--no-deps`, then `pip check` confirms nothing is missing. An algorithm file may say
`install: pypi` (the algorithm is one of the pinned packages, for a project whose repository does not build as is), or
`install: archive` for code that is not a Python package: the repository's archive at the commit is unpacked in a
build stage, the file's one-line `build` commands run there (a C compiler for Espruino's and Pebble's step counters), and only the
paths under `keep` are copied into the run image at `/bench/src`. `env.apt` names Debian packages for the build stage,
`env.runtime_apt` for the run image (R, for GGIR's and Verisense's R functions). The run has none of that:

- no network (`--network none`: only the loopback device, no route),
- a read-only root filesystem, and a non-root user (uid 65534) with every capability dropped and no new privileges,
- memory (2 GB, no swap), CPU (2), process (256) and time (one hour) limits, each of which an algorithm file may
  lower under `limits:` but never raise; a run past the time limit is killed, and one past the memory limit is stopped
  by the kernel, and both are recorded as failed,
- the inputs mounted read-only at `/in`, one writable output folder at `/out`, and a 256 MB in-memory `/tmp` that
  counts against the memory limit and is gone when the container is,
- `/out` has no hard disk quota during a run; a run that leaves more than 200 MB there is recorded as failed,
- no Docker socket,
- **the true labels are never mounted.** They sit beside the inputs on disk, and only the inputs folder is given to
  the container. Scoring reads the labels on the host, after the container has exited, and reads only the plain files
  the run wrote in `/out`, never a link.

`py/bench/tests/test_walls.py` proves each of these with a hostile adapter: its connection and name lookups fail, its
writes everywhere but `/out` and `/tmp` fail, it is uid 65534 and cannot become root, it sees the cgroup limits, it
cannot fork past the process limit, a walk of its whole filesystem never finds the labels (and does find the inputs),
runs that sleep past the time limit or allocate past the memory limit are stopped and recorded as failed, predictions
linked to the labels are refused at scoring, and a run that leaves too much in `/out` fails.

## What the runner does not protect against

- **The build runs the algorithm's own install code with network.** A package's `setup.py` or build backend can do
  anything during `docker build`, including reach the internet and write into the image. The walls apply to the run,
  not the build.
- **Only algorithms a maintainer has read are run.** The container is a strong fence for honest code that might be
  buggy, not a reviewed sandbox for hostile code: it shares the host's kernel (Docker Desktop's VM on a Mac), and a
  kernel or Docker escape is out of scope. So a sent-in algorithm is read in full before it is built, and nothing
  builds or runs one automatically; running unread code waits for a reviewed design (gVisor or a VM per run, a build
  without network from a vendored lock).
- **An adapter is selftrials' code.** It turns the inputs into what the algorithm expects and its answer into the task's unit,
  and each algorithm file says how. A choice there (for example, which axis becomes activity counts) changes the
  result, so it is written down, not hidden.
- **The inputs are not secret.** An algorithm could have been tuned on the same public data; each algorithm file says
  what it was trained or tuned on in `trained_on`.
- **Build cache.** Docker keeps the build stages' cache, which is not labelled and is not removed by the runner.
