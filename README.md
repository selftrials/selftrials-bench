# selftrials bench

Open algorithms for health wearables, run on openly licensed data whose right answers are known, each inside a
locked container, and closed devices' own answers scored the same way where a dataset stores them, with every result
here to read, question and repeat.

## In five minutes

- **Try a step counter in your browser.** The [playground](https://selftrials.com/benchmarks/steps-walk/try) runs a
  `count_steps(t, x, y, z)` function you paste on wrist recordings whose every step was marked by hand from video,
  and sets its error beside the counters already here. Nothing to install.
- **Read the results.** [selftrials.com/benchmarks](https://selftrials.com/benchmarks) sets every algorithm side by
  side for each task (steps, sleep, heart rate, HRV, breathing, blood oxygen, stress and more), each with a 95% interval, and closed devices in a group of
  their own. The same numbers are files in [`bench/results/`](bench/results), and `selftrials-bench compare` sets each
  algorithm's result beside the figure its own authors report.
- **Add your own algorithm.** One Python function in a public repository of yours, and one file here:
  [bench/CONTRIBUTING.md](bench/CONTRIBUTING.md) walks through it with a template and a section for each measure
  (heart rate, HRV, resting heart rate, sleep, steps and cadence, activity and calories, breathing, AF, sleep apnea,
  training load, stress and VO2max), most with a starter in [`bench/examples/`](bench/examples) that runs as it is. `selftrials-bench try` scores yours on the public data on
  your own machine before you send it.

Something looks wrong, or you want a new task? [Open an issue](../../issues/new/choose): there are forms to submit an
algorithm without a pull request, question a result, propose a task or propose a dataset. Security problems go privately, as
[SECURITY.md](SECURITY.md) says.

selftrials is an open platform for health wearables: algorithms, datasets, hardware and apps. On it, a result says
"run by selftrials" only when selftrials ran it with this runner, from this repository, and anyone can repeat it from
here. A closed device's maker's code is never run: its own answer is read out of the dataset and scored by the same
runner, so its result can be repeated from here too. Everything here is under the Apache-2.0 licence; the algorithms keep their own licences in their own
repositories, and [NOTICE](NOTICE) names each library an adapter loads under its own, pyActigraphy's GPL-3.0 among them.

## What is here

| Path | What it is |
|---|---|
| `bench/tasks/<task>.yaml` | What is worked out (sleep or wake from wrist motion, heart rate from PPG, steps), how it is scored, and each dataset with its licence and every file's sha256 |
| `bench/algorithms/<id>.yaml` | One algorithm: its repository at a pinned commit, its licence, how it is installed, the adapter that feeds it, every package pinned, and how raw signal becomes what it takes |
| `bench/devices/<id>.yaml` | One closed device, such as the Empatica E4: where a held dataset stores its own answer and how that becomes the task's units, and figures published validation studies measured, which are shown and never ranked |
| `bench/results/<task>/<id>.json` | What a run, or a device's own answers, gave: `ok` with each metric and its 95% interval, and any dataset the run failed on with its error; or `failed` with its error |
| `bench/README.md` | The runner's steps in full, the walls a run sits behind, and what the runner does not protect against |
| `py/bench` | The runner (`selftrials_bench`), the adapters (`adapters/`) and its tests (`tests/`), the wall tests among them |
| `NOTICE`, `SECURITY.md` | Which code is under which licence, and how to report a security problem privately |

## Repeat any result

You need git, [uv](https://docs.astral.sh/uv/) and Docker. Data and prepared inputs take about 3 GB for the sleep
task, 5 GB for heart rate and 1 GB for steps, and each image 0.3 to 3 GB. From the root of a clone:

```bash
uv run --project py/bench selftrials-bench fetch sleep-wake-night
uv run --project py/bench selftrials-bench prepare sleep-wake-night
uv run --project py/bench selftrials-bench run cole-kripke-pyactigraphy
uv run --project py/bench selftrials-bench score cole-kripke-pyactigraphy
```

Swap the task for any file in `bench/tasks/` and the algorithm for any file in `bench/algorithms/`. For a closed
device, `extract <device>` takes the place of `run`: it reads the device's own answer out of the held data, and
`score <device>` scores it. `fetch` checks
every downloaded file against its pin and keeps nothing that differs; `score` writes the result file again, so
`git diff bench/results` sets your numbers beside ours (the run's time and image id always differ). Data lands in
`data/`, which git ignores.
[bench/README.md](bench/README.md) explains each step, what should match exactly on another machine and what may not.

## Submit an algorithm

A step counter that is one Python function needs only the algorithm file: [bench/CONTRIBUTING.md](bench/CONTRIBUTING.md)
walks through it, with a template. For anything else:

1. **Add one file, `bench/algorithms/<id>.yaml`.** Copy the closest existing file and change it: `repo` and a full
   40-character `commit`, `licence`, `task`, `title` and `about`, `trained_on`, and `reported`, the numbers its
   authors give, with a link. `trained_on` names every dataset the algorithm was trained or tuned on, by its id or
   title in the task file (`PPG-DaLiA`), or says in words what it learned from; a result on a dataset it names is shown
   apart and never set beside the others.
2. **Say how it is installed.** Leave `install` out when the repository at the commit is a Python package pip can
   build. Write `install: pypi` when it is published there but its repository does not build as is, and pin it among
   the packages. Write `install: archive` for code that is not a Python package: the repository, which must be on
   GitHub, is unpacked at the commit, the file's `build` lines run there one by one (each a plain one-line shell
   command, such as compiling a C step counter with `gcc`), and only the relative paths under `keep` are copied into
   the run image, at `/bench/src`. `env.apt` names Debian 12 packages the build needs (`gcc`, `libc6-dev`) and
   `env.runtime_apt` those the run needs (`r-base-core` for an algorithm written in R).
3. **Point `entry` at an adapter and name its `measures`.** An adapter holds the functions that answer a measure,
   each called by the loader (`py/bench/adapters/measure_io.py`, a copy of `bodydata.measures`) with one person's
   view, or with the measure's simple form; `measures: {heart-rate: {call: "adapter:fn", form: simple}}` says which.
   The algorithm runs on every task of each measure it names. If an adapter in `py/bench/adapters/` already fits,
   reuse it; if not, add `py/bench/adapters/<name>.py`, written as plainly as the ones there, and say in `counts`
   how raw signal is turned into what the algorithm takes, because that choice changes the result.
4. **Pin every package.** `uv run --project py/bench selftrials-bench lock <id>` builds the image once, letting pip
   resolve, and prints each installed package but pip itself as an exact pin (`numpy==2.5.5`) for `env.packages`.
5. **Check it, then open a pull request.** `uv run --project py/bench selftrials-bench check` names every problem in
   the file before anything runs. You can run the algorithm yourself as above, but leave `bench/results/` alone:
   results come only from selftrials' own runs.

### What is checked automatically

On every pull request, CI (`.github/workflows/check.yml`) runs:

- `selftrials-bench check`, which reads every task, algorithm, device and result file the way selftrials' pages read them and
  names each field that is missing, malformed or inconsistent (a digest that doesn't match its files, a result for an
  algorithm with no file, a metric the task doesn't name), and refuses whatever the runner would refuse to build (a
  package without an exact pin, a `build` line over two lines, a `keep` path outside the checkout, an archive install
  off GitHub);
- the runner's tests that need no Docker. These, and the check above, are code from the pull request's own tree, so
  a pull request that changes them changes what runs: they run on GitHub's runner with read-only access to the
  repository and no secrets. No image is built and no algorithm file's code is run; the wall tests, which prove in real containers that a run has no network, cannot write
  anywhere but `/out` and its own `/tmp`, never sees the right answers, and is stopped at its time and memory limits,
  run on a maintainer's machine with `cd py/bench && uv run pytest`;
- a check that every commit carries a sign-off (see [CONTRIBUTING.md](CONTRIBUTING.md)).

### What happens after

A maintainer reads every pull request before anything of it runs, because the image build installs the algorithm's
own code with network. Once it is accepted, selftrials builds the algorithm's image and runs it on every dataset its
task holds that has a signal it can read, inside the locked container described in [bench/README.md](bench/README.md), scores it, and publishes the
result on selftrials as "run by selftrials", with the commit, the dataset digest and the date. A run that fails, to
build, by error or at a limit, is published too, with its error.

## How this repository relates to selftrials

This is a one-way mirror of the bench in selftrials' own repository. Each sync replaces this tree with a fresh copy,
so its history is a series of syncs. A maintainer applies an accepted pull request there, keeping you as its author,
and the next sync brings it here.

## Licence

Apache-2.0, in [LICENSE](LICENSE). Each algorithm keeps its own licence, named in its file, and [NOTICE](NOTICE) lists
the libraries each adapter loads inside its run image under their own licences. Each dataset keeps its publisher's
licence, named in its task file; no data is held in this repository.
