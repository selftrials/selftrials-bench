# Contributing

New algorithms, adapters, fixes to the runner and better tests are all welcome. The README's "Submit an algorithm"
says what one algorithm needs.

## How a change gets in

1. **Open a pull request here**, against `main`. CI checks every bench file, runs the runner's tests and checks
   the sign-off below.
2. **A maintainer reviews it here.** Nothing from a pull request runs on selftrials' machines before that.
3. **Once accepted, it is applied to selftrials' own repository** with your commits, your name as author and your
   sign-off kept, and the next sync brings it here. The maintainer closes your pull request with a link to it.
4. **selftrials runs the algorithm** and publishes the result, failed or not, on its results pages.

## Sign your work

Every commit needs a `Signed-off-by` line matching its author, which `git commit -s` adds:

```
Signed-off-by: Avery Example <avery@example.com>
```

It certifies the [Developer Certificate of Origin 1.1](https://developercertificate.org/): that you wrote the change
or otherwise have the right to submit it under this project's licence. What you contribute is licensed under
Apache-2.0, as section 5 of [LICENSE](LICENSE) says. The algorithm you point to keeps its own licence.

## What makes a change easy to accept

- **One algorithm per pull request**, with every package pinned and a full commit hash.
- **Say what it learned from** in `trained_on`: every dataset it was trained or tuned on. A result on one of those is
  shown apart.
- **Keep the build short.** An archive install's `build` lines and Debian packages run with network at build time, so
  a maintainer reads each one; name only what the run needs under `keep`.
- **Keep the adapter small** and say every choice it makes in the algorithm file's `counts`.
- **No results, no data.** Results come only from selftrials' runs, and datasets are fetched by their pins.
- **A test for runner changes.** `cd py/bench && uv run pytest` runs them; the wall tests need Docker.

Security problems in the runner, such as a way out of the container, go privately through GitHub's private
vulnerability reporting on this repository, never in a public issue.
