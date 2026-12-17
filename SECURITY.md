# Security

## Reporting a problem

Please report a vulnerability privately, through GitHub: open the **Security** tab of this repository and choose
**Report a vulnerability**. Only the maintainers see the report. Don't open a public issue or pull request for it.

Say what you found, how to reproduce it, and what someone could do with it. A file that shows it (an adapter, an
algorithm file, a crafted download) is welcome as an attachment to the private report.

We aim to reply within a week, and to agree a date with you before anything is disclosed. We credit reporters who
want to be named.

## What counts

The runner builds and runs other people's code behind the walls that [bench/README.md](bench/README.md) lists, and
reads files downloaded from dataset publishers. So in particular:

- a way for a run to reach the network, write outside `/out` and its own `/tmp`, become root, reach the Docker
  socket, or outlast its time, memory or process limits;
- a way for a run to read the true labels, or to change how its own answers are scored;
- a downloaded file that `fetch` or `prepare` accepts although it differs from its pin, or that runs code when
  read (an archive path, a pickle, a huge member);
- a way for a pull request's files to make the checks on GitHub run something they shouldn't, or reach a secret;
- anything in this repository that shouldn't be public: a key, a token or a real person's data.

[bench/README.md](bench/README.md) says what the runner does not protect against: the image build has network and
runs an algorithm's own install code, and a kernel or Docker escape is out of scope. That is why a maintainer reads
every algorithm before it is built. A report that one of those limits is weaker than that page says is welcome.

A problem in the selftrials site itself can be reported the same way. A problem in an algorithm's own code belongs
with its authors, in its own repository.

## Supported versions

Only `main` is supported. Fixes land in selftrials' own repository and reach `main` here with the next sync.
