# Contributing to bayes-som

Thanks for your interest. Issues and pull requests are welcome in English or Spanish.

## Reporting a problem or asking a question

- **Bugs:** open an issue with the *Bug report* template. Include the package version, the
  language (Python or Scala/Spark), a minimal example that reproduces the problem, and what
  you expected.
- **Questions on use:** open an issue with the *Question* template. There is no mailing list;
  issues are the support channel.
- **Ideas for new features:** open an issue before writing code, so we can check that the idea
  fits the model specification.

We aim to answer within two weeks.

## How the project is organised

- `spec/MODELO.md` defines the model. Both implementations follow it. If a change needs a
  different model, the specification is changed first, then Python, then Scala.
- Python (`python/`) is the reference implementation. Scala/Spark (`scala/`) must give the
  same results within the tolerances checked by the parity tests.
- Work is planned in `backlog.yaml`: one branch per task, conventional commit messages with
  the task ID (for example `feat(B13): ...`).

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Python: `pip install -e "python[dev]"`, then `ruff check python` and `pytest python/tests -q`.
3. Scala: JDK 17 and sbt, then `cd scala && sbt test`.
4. A change to the Gibbs sampler must be made in both languages and pass the parity test.
5. Add an entry to `CHANGELOG.md` and tests for new behaviour.

## Maintainers and decisions

Maintainers: Gabriel Antonio Valverde Castilla (@gvalverd) and José Manuel Mira McWilliams.
Maintainers review and merge pull requests. Changes to the model, releases to PyPI, Maven
Central or CRAN, and the licence are decided by the maintainers.

## Licence

By contributing you agree that your contribution is released under the same dual licence as
the project: MIT or GPL-3.0-or-later, at the user's choice.

## Use of AI tools

Parts of this code base were written with generative AI and reviewed by the maintainers (see
the AI usage disclosure in `paper/paper.md`). If you use such tools in a contribution, say so
in the pull request.
