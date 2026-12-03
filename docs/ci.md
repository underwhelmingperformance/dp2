<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Continuous integration

CI builds the flake. `nix flake check` on a developer's machine and CI on GitHub
build the same derivations, so a check that passes locally passes in CI unless
the runner lacks something that the developer's machine has.

## What CI builds

`nix/cupboard.nix` defines the flake output `cupboardOutputs`, which lists the
targets:

- every check in `checks.x86_64-linux` and `checks.aarch64-darwin`;
- every package in `packages` for those two systems, except `demo-capture`.

A new check or package in the flake is a new target, with no change to the
workflows. The workflow files are linted by the `treefmt` check, which runs
`actionlint` and `zizmor` on them.

Each target has a `cohort`, and the targets of one cohort build in one job. On
Linux, the lints share a job, the checks that only compile and test the
workspace share a job, and the packages share a job. Each VM test and each model
test has a job of its own, because one of them needs most of a runner's memory.
A new Linux check gets a job of its own until it is added to a cohort in
`nix/cupboard.nix`. macOS builds everything in one job, because GitHub starts
only five macOS jobs at a time.

## The workflows

`.github/workflows/ci.yml` runs for pull requests, merge groups and pushes to
`main`:

- For a pull request from this repository and for a push to `main`, the
  `publish` job calls [cupboard]'s `cupboard-flake-publish.yml`. It builds each
  cohort and publishes the results to the binary cache at
  `https://cupboard.supply/t/dp2`. A pull request publishes to a cache of its
  own, which closes with the pull request. A push to `main` publishes to the
  default cache, from which users substitute.
- For a merge group and for a pull request from a fork, the `plan` and `build`
  jobs build the same cohorts with `nix build` and publish nothing. A merge
  group reads the cache of its pull request. When `main` has not changed since
  the pull request's run, the merge group's derivations are the same and its
  jobs download every result.
- The `nix flake check` job then runs that command with `--all-systems`. The
  jobs before it have built the checks, so it downloads their results from the
  cache. It also evaluates the outputs that are not targets, such as the modules
  and the development shell, for every system.
- After a push to `main`, the `flakehub` job publishes the flake's source to
  [FlakeHub] as a rolling release.
- The `check` job passes when the `publish` job or the `build` jobs passed and
  no job failed.

`.github/workflows/commit-messages.yml` lints the commit messages with
[wrapscallion], which is also the `commit-msg` hook. A flake check sees the
source tree without its history, so this lint is a workflow.

The `main` ruleset requires `check` and `lint`. It requires no individual build
job, so a new target needs no change to the ruleset.

[cupboard]: https://github.com/underwhelmingperformance/cupboard
[FlakeHub]: https://flakehub.com/flake/underwhelmingperformance/dp2
[wrapscallion]: https://github.com/underwhelmingperformance/wrapscallion

## The binary cache

The cache is the `dp2` tenant of the cupboard deployment at `cupboard.supply`.
Its trust rules accept the `publish` job's OIDC token for this repository, so
the repository has no secret for it.
`cupboard github check https://cupboard.supply/t/dp2 --repo underwhelmingperformance/dp2`
reports whether the tenant accepts the jobs in the workflow files.

## What CI does not cover

- The tests that need an AMD GPU with MIGraphX (`a_migraphx_*`), and the tests
  that need a DMA-BUF exporter or a VA-API device. Run them on a machine with
  that hardware.
- `aarch64-linux`. The flake evaluates for it, and CI builds nothing for it.
- The screenshots and the screencast in `docs/demos`. `just record-demo`
  captures them.
