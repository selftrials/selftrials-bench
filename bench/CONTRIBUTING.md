# Add your step counter

Write one Python function that counts steps from wrist motion, and selftrials runs it on 39 people whose every step
was marked by hand from video. Its score goes up beside the other counters, with your name on it.

You need a GitHub account and a little Python. You don't need to know how selftrials works inside.

## What you write

One Python file with one function in it, like this one, which is also the playground's starting point:

```python
import numpy as np

THRESHOLD = 1.35  # g: a step is a peak in total acceleration above this
MIN_GAP = 0.35    # seconds: two steps are never closer together than this


def count_steps(t, x, y, z):
    """Return the time, in seconds, of each step found."""
    magnitude = np.sqrt(x**2 + y**2 + z**2)
    # A peak is a reading higher than the one before it and at least the one after.
    middle = magnitude[1:-1]
    peak = (middle > magnitude[:-2]) & (middle >= magnitude[2:]) & (middle > THRESHOLD)
    steps = []
    for i in np.flatnonzero(peak) + 1:
        if not steps or t[i] - steps[-1] >= MIN_GAP:
            steps.append(t[i])
    return steps
```

- **What it gets.** Four numpy arrays of the same length, one whole recording at a time: `t` is the time of each
  reading in seconds from the start, and `x`, `y` and `z` are the acceleration along each axis in g, where 1 g is
  the pull of gravity, so a wrist lying still reads about 1 in total. Each recording is about an hour long, from a
  sensor worn on the wrist the person writes with. Its readings are put on an even grid of 100 a second by drawing
  straight lines between the recorded ones, so the values between recorded moments are worked out; `t` goes up by a
  hundredth of a second each reading, and the values are kept to 32-bit precision. The playground hands your function
  these same numbers.
- **What it gives back.** Either the number of steps as a whole number (`return 5123`), or the time in seconds of
  each step it found (`return step_times`), in which case the count is how many times there are. A decimal like
  `5123.0`, a negative number, text or anything else is refused, with a message saying what came back.
- **What it may use.** Python 3.12, its standard library and numpy, nothing else. The file runs with no network, so
  it can't download a model, and nothing it writes outlasts the run.
- **Speed.** The whole run, all 39 recordings, has to finish within an hour using two processor cores and 2 GB of
  memory. Most counters take seconds.

## Steps

### 1. Write count_steps

Start from the example above, or from a counter you already have: whatever it does inside, it needs the name
`count_steps` and those four inputs. Test it on your own recordings first. The data it is scored on, OxWalk, is
public, but a counter tuned on those very people would look better than it is, so tune it on other walks.

### 2. Try it in the playground

In the [playground](https://selftrials.com/benchmarks/steps-walk/try) you can paste your function, press Run and see
its score, so you know it works before you send it.

### 3. Put it in a public repository under an open licence

Make a public repository on GitHub, or use one you have, and add the file to it. Add a licence that lets anyone run
and share the code, such as MIT or Apache-2.0: put a `LICENSE` file at the top of the repository. Then commit and push.

Copy the full commit hash, the 40 characters GitHub shows for the commit you pushed (`git rev-parse HEAD` prints
it). selftrials runs exactly that version, so a later change to the repository never changes a published result. To
send in a newer version later, send its new commit.

### 4. Fill in the algorithm file

The algorithm file tells selftrials where your code is and what it is. Copy this template, change the values, and
save it as `<id>.yaml`, named by its id:

```yaml
id: my-step-counter
title: "My step counter"
about: "Counts each peak in the strength of the wrist's motion above a fixed height as a step."
repo: https://github.com/your-name/your-repo
commit: "0123456789abcdef0123456789abcdef01234567"
licence: MIT
entry: py/bench/adapters/steps_plain.py
measures:
  steps: {call: "src/count_steps.py:count_steps", form: simple}
install: archive
keep: [count_steps.py]
counts: "No counts. Acceleration in g, put on an even 100-a-second grid, goes to count_steps()."
env:
  python: "3.12"
  packages:
    - "numpy==2.5.5"
trained_on: ["nothing in this dataset; its threshold was set by hand on my own walks"]
reported: []
submitted_by: your-github-name
```

What each line means:

- `id`: a short name for your counter in lower-case letters, digits and dashes, which becomes its address on the
  site. `try`, `recordings` and `coverage` are taken by pages of the site.
- `title`: the name people see, in a few words.
- `about`: one or two plain sentences on how it counts, for someone who has never seen the code.
- `repo`: the address of your public GitHub repository.
- `commit`: the full 40-character commit hash from step 3, in quotes.
- `licence`: the licence your repository is under, such as `MIT` or `Apache-2.0`.
- `entry`: the piece of selftrials' code that loads your file and hands it each recording. Leave it as it is.
- `install`: how your code gets into the locked container it runs in. `archive` means selftrials downloads your
  repository at that commit and keeps only the file named under `keep`. Leave it as it is.
- `keep`: the path of your file inside your repository, such as `count_steps.py` or `src/steps.py`.
- `measures`: what the counter answers and which function answers it. Leave `steps` and `form: simple` as they are,
  and put the same path as `keep` between `src/` and `:count_steps`, so the loader knows which file to open. It is
  scored on every steps task whose recordings carry wrist motion.
- `counts`: how the raw signal reaches your function. For a plain `count_steps` file it is always the sentence above:
  leave it as it is unless your function expects something else, and then say what.
- `env`: the version of Python and of numpy it runs with. Leave it as it is; if your file needs a different numpy,
  say so when you send it.
- `trained_on`: every dataset your counter learned from or was tuned on, by name, or in words how its settings were
  chosen. If it was tuned on OxWalk, the dataset it is scored on, say so: its result is then shown apart and never
  ranked beside the others, because it has seen these answers before.
- `reported`: numbers you have published for it elsewhere, each with its metric, value, the data it was measured on
  and a link. Leave it as `[]` if there are none.
- `submitted_by`: your GitHub username, without the @. It appears on the result as "Submitted by", linking to your
  GitHub profile.
- `input_not_fitted` (leave it out unless it applies): one sentence saying what your method was fitted on and what
  this bench feeds it, when the two differ, such as "Fitted on a hip-worn sensor's counts, as my paper says; given
  raw wrist acceleration." Use it only when your method's documentation or paper states what it was fitted on, and
  name that source in the sentence: a maintainer reads it before taking the file in. Your result is then scored as
  usual but shown apart and not ranked, with your sentence beside it, so a mismatch isn't read as a poor method.

### 5. Send it

The benchmark's public repository: https://github.com/selftrials/selftrials-bench.

Fork that repository on GitHub, clone your fork, and add your algorithm file to it as `bench/algorithms/<id>.yaml`.

Before you send it, two things are worth a minute, run from the top folder of your clone with
[uv](https://docs.astral.sh/uv/) installed. `check` names anything missing or malformed in the file, the same check
every pull request gets. `try` scores your counter on all 39 people the way a run is scored, so you see its number
before anyone else does: `fetch` downloads OxWalk once (about 1 GB) and `prepare` lays it out, then `try` runs your
own file on your own machine, outside any container, so give it only your own code. Once your commit is pushed,
`try` on the algorithm file itself builds it from that commit and runs it in Docker behind the same walls as a
bench run, so you see it work exactly as a maintainer's run will.

```bash
uv run --project py/bench selftrials-bench check
uv run --project py/bench selftrials-bench fetch steps-walk
uv run --project py/bench selftrials-bench prepare steps-walk
uv run --project py/bench selftrials-bench try ../your-repo/count_steps.py
uv run --project py/bench selftrials-bench try bench/algorithms/<id>.yaml
```

Each `try` writes a result file shaped exactly like the bench's own, in a `results` folder beside your file, or in
`data/bench/try/results` for a file inside your clone (`--out` puts it elsewhere), with `"verified": false` and the file's sha256 or the commit it ran. It is for you: a
result in `bench/results` comes only from a maintainer's run, and the check refuses any other.

Then commit the file with a sign-off, push it to your fork, and open a pull request from there:

```bash
git add bench/algorithms/<id>.yaml
git commit -s -m "Add <id>"
git push
```

The `-s` adds a `Signed-off-by` line with your name and email, saying you wrote the change or have the right to send
it (the Developer Certificate of Origin, which `CONTRIBUTING.md` at the top of the repository explains). Every commit
in a pull request needs one, or its check fails; `git commit --amend -s --no-edit` and `git push --force` fix a commit
that has none. Adding the file on GitHub's own website works too: the repository signs off commits made there.

The pull request's description starts with a short checklist: tick each box, or say why one doesn't apply. On every
pull request `selftrials-bench check` reads the file and names anything missing or malformed. It runs none of your
code.

## What happens next

A maintainer reads your code at the commit you named before anything runs. The run itself happens behind walls:
your file gets no network, can write nowhere but its own answers, runs as a user with no special rights, is stopped
at its time and memory limits, and never sees the steps marked from video. Those true counts are read only
afterwards, outside the container, to score what your function returned.

It runs on all 39 people. The main score is the mean error: for each person, how far the count is from the steps
marked from video, as a percent of those steps, averaged over people, with a 95% interval showing how much that
average could move with other people like these. The result goes on the steps page with your name and the commit it
ran, whether the run worked or failed, and a failed run says why.

How long this takes depends on who is free to read the code, and no time is promised. If something in the file needs
changing, you will hear back by the same way you sent it.

## Every measure

The steps above are for a step counter, and every other measure goes the same way: one function in one file, called
by the same loader (`bodydata.measures`) on every dataset whose recordings carry what it reads, on a wrist, a finger,
an arm or a chest. Each measure below has a starter in `bench/examples/`, the simplest open method for it, which runs
as it is: copy one and change it.

A function is called in one of two forms. Its **simple form** takes plain numpy arrays, as `count_steps` does. Its
**view form** is `fn(view, at)`: `view` is one device's signals from one recording, and `at` is the grid to answer
on, with `at.t` and `at.end` the start and end of each entry in seconds. `view.has("ppg")` says whether a signal is
there; `view.stamped(name)` gives its times as recorded and a dict of its channels; `view.even(name)` gives its rate,
its channels on an even grid and where that grid falls in a gap. Light a dataset stores with each pulse as a dip
(`polarity: pulse-down`) arrives turned over, each pulse a peak, with `from_polarity` saying so; light of unknown
polarity arrives as stored. Signals are named `ppg`, `accel` (in g), `beats`
(beat intervals: `t` when each ends, `ms` its length), `ecg`, `eda` and `temp`. Neither form ever sees the reference
the answers are scored against, nor the device's own answer for that measure.

`try` (step 5's command) reads the measure off the function your file defines, or takes `--measure`. It runs on every
task that scores the measure and has been fetched and prepared on your machine, or on the one `--task` names.
`--form view` calls the view form and `--function` names another function. A file that names no function the
measure calls, a task that scores another measure, or answers that don't fit the grid are each refused with one line
saying what was wanted.

For an algorithm file on a measure other than steps, `entry` is the loader itself, and `measures` names your file and
function:

```yaml
entry: py/bench/adapters/measure_io.py
measures:
  hrv: {call: "src/hrv.py:rmssd", form: simple}
install: archive
keep: [hrv.py]
```

### Heart rate

- **Function.** `heart_rate(ppg, accel, starts, hz, accel_hz, width=8)`. `ppg` is the light sensor's green channel
  on an even grid at `hz` readings a second (25 on the Galaxy Watch 5, 64 on the Empatica E4), `accel` is an (n, 3)
  array of acceleration in g at `accel_hz` (zeros when the device has none), `starts` are the windows' starts in
  seconds and `width` their length. A function that takes no `width` runs only on 8-second windows.
- **Grid.** Windows: 8 seconds moved on every 2 in `heart-rate-activity` (PPG-DaLiA, GalaxyPPG), a minute each in
  `heart-rate-night` (AAUWSS).
- **Answer.** A number per window, in beats a minute. NaN where it has none: the window takes the nearest earlier
  answer, and a run with no answer at all is refused.
- **Scored.** Against a chest ECG's heart rate: the mean error in beats a minute over every window of everyone, and
  the share within 10 (and, at night, within 5, the floor ANSI/AAMI EC13 holds monitors to).
- **Starter.** `bench/examples/heart-rate.py` band-passes the signal and counts its peaks:
  `try bench/examples/heart-rate.py --task heart-rate-activity`.

### HRV

- **Function.** `rmssd(beat_t, beat_ms, starts, width)`. `beat_t` is when each of the device's own beat intervals
  ends, in seconds, `beat_ms` its length in milliseconds, and `starts` and `width` the windows.
- **Grid.** Five-minute windows through the night in `hrv-night` (AAUWSS, the Empatica E4's intervals).
- **Answer.** RMSSD in milliseconds per window, NaN where it has none; an unanswered window is counted, not filled.
- **Scored.** Against RMSSD from the ECG's beats: the mean error in milliseconds, the same for each night's mean (as
  Oura reports nightly HRV), the share within 10%, and the share of windows answered.
- **Starter.** `bench/examples/hrv.py`, RMSSD of the intervals as given: `try bench/examples/hrv.py`.

### Resting heart rate

- **Function.** View form only: `resting_hr(view, at)`, reading `view.stamped("beats")` or the PPG.
- **Grid.** Nights: one entry per recording, from `at.t[0]` to `at.end[0]`, in `resting-hr-night` (AAUWSS).
- **Answer.** One heart rate per night in beats a minute, NaN where it has none.
- **Scored.** Against the ECG's lowest mean over five minutes in a row: the mean error, the share within 5 beats a
  minute, the mean difference and the share of nights answered.
- **Starter.** `bench/examples/resting-hr.py`, the lowest five-minute mean of the beat intervals:
  `try bench/examples/resting-hr.py`.

### Asleep or awake

- **Function.** `sleep_wake(t, x, y, z, epochs)`. `t` is each reading's time in seconds as recorded, `x`, `y` and
  `z` the acceleration in g, and `epochs` the start of each 30-second stretch to call.
- **Grid.** 30-second stretches, the ones the sleep lab scored, in `sleep-wake-night` and `sleep-totals-night`
  (Walch's Apple Watch nights, Newcastle's GENEActiv nights).
- **Answer.** 1 asleep or 0 awake for every stretch; a stretch left unanswered is refused.
- **Scored.** Against the sleep lab's scoring: Cohen's kappa, accuracy, and the share of sleep and of wake found. The
  same answers are added up into each night's total sleep, sleep efficiency, time to fall asleep and time awake
  after it, scored in minutes and points against the lab's in `sleep-totals-night`.
- **Starter.** `bench/examples/sleep-wake.py`, Cole and Kripke's 1992 rule on a simple count of movement:
  `try bench/examples/sleep-wake.py`.

### Sleep stages

- **Function.** `sleep_stages(view, epochs)`, which takes the view, since stagers read different signals: on HMC it
  holds the beat intervals of a chest ECG.
- **Grid.** 30-second stretches in `sleep-stages-night` (HMC).
- **Answer.** `"wake"`, `"light"`, `"deep"` or `"rem"` for every stretch. A file that sets `CLASSES = 3` answers
  `"wake"`, `"nrem"` or `"rem"` instead; so does `--classes 3`, or `classes: 3` under `measures` in an algorithm file.
- **Scored.** Against the sleep lab's stages: Cohen's kappa and accuracy over wake, non-REM and REM (light and deep
  as one), how much of each stage is found and how many calls of it are right; four-stage answers also get the
  four-stage figures.
- **Starter.** `bench/examples/sleep-stages.py`, two rules on the heart rate's level and steadiness:
  `try bench/examples/sleep-stages.py`.

### Steps

- **Function.** `count_steps(t, x, y, z)`, as "What you write" above says.
- **Grid.** One span per recording in `steps-walk` (OxWalk).
- **Answer.** A whole number of steps, or the time of each step.
- **Scored.** Against steps marked by hand from video: the mean error as a percent of each person's steps, and in
  steps.
- **Starter.** `bench/examples/steps.py`, the counter at the top of this guide: `try bench/examples/steps.py`.

## For maintainers

Everything below runs from the root of this repository, or of a selftrials checkout, with uv and Docker running.
Never run a sent-in file on your own machine outside the container, and never merge a pull request's own result file:
results come only from a maintainer's run.

### Before opening this repository

- In its settings, under Actions, set fork pull request workflows to "Require approval for all outside
  collaborators", so nothing in a stranger's pull request runs until a maintainer has looked.
- In its settings, under General, turn on "Require contributors to sign off on web-based commits", so a file added on
  GitHub's website carries the sign-off the check asks for, as "5. Send it" promises.
- Treat any change under `py/bench` or `.github` in a pull request as code to review line by line, never as part of
  an algorithm file: the checks run from the pull request's own tree.
- Edit "The benchmark's public repository: not open yet." under "5. Send it" to give the repository's address, and
  delete the paragraph that begins "Until the repository opens".

### For each counter sent in

1. Before running anything, confirm `submitted_by` is the pull request's author, or, for a file sent by email, the
   owner of the repository it names. If it isn't, take the credit out or ask the sender.
2. Read the code at the pinned commit, all of it, and check the licence at that commit allows running and
   publishing it. If the file sets `input_not_fitted`, open the source its sentence names and check it says so. Open `https://github.com/<owner>/<repo>/tree/<commit>` and its file. Anything that reaches for the
   network, the filesystem outside `/out` or other processes is a reason to stop and ask.
3. Take the pull request's file in as `bench/algorithms/<id>.yaml`, then check it. This runs no algorithm code:

   ```bash
   uv run --project py/bench selftrials-bench check
   ```

4. Fetch and prepare the data, once per machine (about 1 GB):

   ```bash
   uv run --project py/bench selftrials-bench fetch steps-walk
   uv run --project py/bench selftrials-bench prepare steps-walk
   ```

5. Only if the file needs packages beyond numpy, pin them. This builds the image once with network and prints every
   package as an exact pin for `env.packages`:

   ```bash
   uv run --project py/bench selftrials-bench lock <id>
   ```

6. Run it and score it. `run` builds the image from the pinned commit and runs it behind the walls in
   `bench/README.md`; `score` compares its answers with the marked steps and writes the result file:

   ```bash
   uv run --project py/bench selftrials-bench run <id>
   uv run --project py/bench selftrials-bench score <id>
   ```

7. In a selftrials checkout, write the site's sample recordings again, so the new counter's answers show on them:

   ```bash
   uv run --project py/bench selftrials-bench sample steps-walk
   ```

8. Check again, then commit the algorithm file and its result together, failed or not, with the sample recordings
   step 7 wrote:

   ```bash
   uv run --project py/bench selftrials-bench check
   git add bench/algorithms/<id>.yaml bench/results/steps-walk/<id>.json
   git commit
   ```

9. Close the pull request with a link to the result, or write back to the sender with it.
