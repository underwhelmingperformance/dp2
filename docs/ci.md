<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Continuous integration

CI builds the flake. `nix flake check` on a developer's machine and CI on GitHub
build the same derivations, so a check that passes locally passes in CI unless
the runner lacks something that the developer's machine has.

## What CI builds

`nix/cupboard.nix` lists the targets:

- every check in `checks.x86_64-linux` and `checks.aarch64-darwin`;
- every package in `packages` for those two systems, except `demo-capture`.

A new check or package in the flake is a new target, with no change to the
workflows. The workflow files are linted by the `treefmt` check, which runs
`actionlint` and `zizmor` on them.

Each target has a `cohort`, and the targets of one cohort build in one job. On
Linux the cohorts form two stages, which are the flake outputs
`cupboardBuildOutputs` and `cupboardTestOutputs`:

- The `build` stage compiles the workspace once. One job builds the packages and
  runs the lints, `clippy`, `cargo test` and `cargo doc`. A second job builds
  the WebGPU runtime, which compiles ONNX Runtime.
- The `test` stage starts when the `build` stage has finished. Its jobs download
  the packages and the Cargo artifacts from the cache, so each one compiles only
  its own tests. Each VM test and each model test has a job of its own, because
  one of them needs most of a runner's memory.

A new Linux check is in the `test` stage with a job of its own until it is added
to a cohort in `nix/cupboard.nix`. macOS builds everything in one job of the
`build` stage, because GitHub starts only five macOS jobs at a time.

`cupboardOutputs` is the targets of both stages.

## The workflows

`.github/workflows/ci.yml` runs for pull requests, merge groups and pushes to
`main`:

- For a pull request from this repository and for a push to `main`, the `build`
  and `test` jobs call [cupboard]'s `cupboard-flake-publish.yml`, one stage
  each. It builds each cohort and publishes the results to the binary cache at
  `https://cupboard.supply/t/dp2`. A pull request publishes to a cache of its
  own, which closes with the pull request. A push to `main` publishes to the
  default cache, from which users substitute.
- For a merge group and for a pull request from a fork, the `plan` and
  `unpublished` jobs build the cohorts of both stages with `nix build` and
  publish nothing. A merge group reads the cache of its pull request. When
  `main` has not changed since the pull request's run, the merge group's
  derivations are the same and its jobs download every result. Otherwise each
  job builds what it needs.
- The `nix flake check` job runs `nix flake check --all-systems --no-build`. The
  other jobs build every check, because every check is a target. This job adds
  the evaluation of the outputs that are not targets, such as the modules and
  the development shell, for every system.
- After a push to `main`, the `flakehub` job publishes the flake's source to
  [FlakeHub] as a rolling release.
- The `check` job passes when both stages or the `unpublished` jobs passed and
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
Its trust rules accept the OIDC tokens of the `build` and `test` jobs for this
repository, so the repository has no secret for it. A webhook on the repository
tells the tenant when a pull request closes, and the tenant then closes that
pull request's cache. `cupboard github setup` creates the trust rules and the
webhook, and
`cupboard github check https://cupboard.supply/t/dp2 --repo underwhelmingperformance/dp2`
reports whether the tenant accepts the jobs in the workflow files.

## What CI does not cover

- The tests that need an AMD GPU with MIGraphX (`a_migraphx_*`), and the tests
  that need a DMA-BUF exporter or a VA-API device. Run them on a machine with
  that hardware.
- `aarch64-linux`. The flake evaluates for it, and CI builds nothing for it.
- The screenshots and the screencast in `docs/demos`. `just record-demo`
  captures them.
