<!-- Adding an algorithm? Tick each box, or say under it why it doesn't apply. Anything else: replace this checklist with what the change does. -->

## Adding an algorithm

- [ ] One file added: `bench/algorithms/<id>.yaml`, and nothing under `bench/results/`
- [ ] The code is in a **public** repository on GitHub
- [ ] That repository has an **open licence** (MIT, Apache-2.0, BSD, MPL or similar), named in `licence`
- [ ] `commit` is the full 40-character hash of the version to run, already pushed
- [ ] `trained_on` names every dataset the algorithm learned from or was tuned on, or says how its settings were chosen
- [ ] Every package in `env.packages` is pinned to one version (`numpy==2.5.5`)
- [ ] `uv run --project py/bench selftrials-bench check` prints "every file checks out"
- [ ] For a one-file step counter: `selftrials-bench try` gave a mean error of ___ % (leave blank if you didn't run it)
- [ ] `submitted_by` is my GitHub username, if I want my name on the result
- [ ] Every commit is signed off (`git commit -s`)

Nothing here runs your code. A maintainer reads it at that commit, then runs it by hand in the locked container that
`bench/README.md` describes and publishes the result, whether it works or fails.

## What it is

One or two sentences on what the algorithm does, and anything a reviewer should know.
