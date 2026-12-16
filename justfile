# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later

fmt:
    nix fmt

build:
    cargo build --locked --workspace

clippy:
    cargo clippy --locked --workspace --all-targets -- --deny warnings

test:
    cargo test --locked --workspace

doc:
    RUSTDOCFLAGS="--deny warnings" cargo doc --locked --workspace --no-deps

deny:
    cargo deny check bans licenses sources

audit:
    cargo audit

reuse:
    reuse lint

po-update:
    cd crates/dp2-settings && find src/linux -name '*.rs' | LC_ALL=C sort > po/POTFILES
    cd crates/dp2-settings && xgettext --language=Rust --keyword=gettext --from-code=UTF-8 \
        --add-comments=TRANSLATORS --package-name=dp2-settings \
        --msgid-bugs-address=https://github.com/underwhelmingperformance/dp2/issues \
        --files-from=po/POTFILES --output=po/dp2-settings.pot
    cd extensions/dp2@orangesquash.org.uk && find src -name '*.ts' -not -path 'src/generated/*' | LC_ALL=C sort > po/POTFILES
    cd extensions/dp2@orangesquash.org.uk && xgettext --language=TypeScript --keyword=_ --keyword=gettext \
        --from-code=UTF-8 --package-name=dp2-shell-extension \
        --msgid-bugs-address=https://github.com/underwhelmingperformance/dp2/issues \
        --files-from=po/POTFILES --output=po/dp2-shell-extension.pot

ts-generate:
    cargo run --quiet --locked --package dp2-wire-ts -- extensions/dp2@orangesquash.org.uk/src/generated/wire.ts

# The pre-commit hook runs ts-check on every commit, so an installation that is
# newer than the manifests is reused, and committing works offline.
ts-deps:
    #!/usr/bin/env bash
    set -euo pipefail
    cd extensions/dp2@orangesquash.org.uk
    installed=node_modules/.package-lock.json
    if [ "$installed" -nt package.json ] && [ "$installed" -nt package-lock.json ]; then
        exit 0
    fi
    npm ci --no-audit --no-fund

ts-check: ts-generate ts-deps
    tsc --project extensions/dp2@orangesquash.org.uk/tsconfig.json --noEmit
    tsc --project extensions/dp2@orangesquash.org.uk/tsconfig.test.json
    oxlint --config extensions/dp2@orangesquash.org.uk/oxlint.json --deny-warnings extensions/dp2@orangesquash.org.uk/src extensions/dp2@orangesquash.org.uk/tests

ts-test: ts-generate ts-deps
    npm test --prefix extensions/dp2@orangesquash.org.uk

vm-test:
    nix build --no-link --print-build-logs .#checks.x86_64-linux.vm-pipeline .#checks.x86_64-linux.vm-gnome-extension .#checks.x86_64-linux.vm-gnome-models

vm-test-pipeline:
    nix build --no-link --print-build-logs .#checks.x86_64-linux.vm-pipeline

vm-test-gnome:
    nix build --no-link --print-build-logs .#checks.x86_64-linux.vm-gnome-extension

vm-test-gnome-models:
    nix build --no-link --print-build-logs .#checks.x86_64-linux.vm-gnome-models

record-demo:
    scripts/record-demo

check: clippy test doc deny audit reuse ts-check ts-test
    nix flake check
