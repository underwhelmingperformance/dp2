#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Repair the bindgen/syn/prettyplease pairing in Cargo.lock.
#
# bindgen 0.73.1 and later declare wide ranges for both syn
# (>=2, <4) and prettyplease (>=0.2.7, <0.4), but bindgen passes
# its syn types to prettyplease, so the two must agree on the syn
# major: prettyplease 0.2 is built against syn 2 and prettyplease
# 0.3 against syn 3. Nothing in the manifests constrains cargo to
# a matching pair. A fresh resolution picks the newest of each and
# happens to match, but a partial update that re-resolves a syn 2
# consumer (for example `cargo update -p thiserror`, which is the
# shape of a Renovate lockfile update) flips bindgen onto syn 2
# while prettyplease stays at 0.3, and bindgen then fails to
# compile with E0277 in prettyplease::unparse. Adding syn or
# prettyplease as direct dependencies does not stop this: cargo
# satisfies bindgen's wide range from either major independently
# of every other requirement in the graph.
#
# The central Renovate workflow runs this script after each
# update (see renovate.json5). It points each bindgen package in
# Cargo.lock at the syn major its prettyplease is built against,
# using the syn version already in the lockfile; that version is
# always present, because prettyplease itself depends on it. Run
# it by hand after a local `cargo update` that breaks the build
# the same way.

set -euo pipefail

lockfile="${1:-Cargo.lock}"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT

awk '
	# First pass: record the syn version in the lockfile for each
	# major, and every prettyplease version, so a dependency entry
	# without an explicit version can be resolved.
	FNR == NR {
		if ($0 == "[[package]]") {
			name = ""
			next
		}
		if (name == "" && $0 ~ /^name = "/) {
			name = $0
			sub(/^name = "/, "", name)
			sub(/"$/, "", name)
			next
		}
		if ($0 ~ /^version = "/) {
			version = $0
			sub(/^version = "/, "", version)
			sub(/"$/, "", version)
			if (name == "syn") {
				split(version, parts, ".")
				syn[parts[1]] = version
			} else if (name == "prettyplease") {
				prettyplease_versions[++prettyplease_count] = version
			}
		}
		next
	}

	# Second pass: buffer each bindgen package block, repair its
	# syn entry if it disagrees with its prettyplease, and print
	# every other line unchanged.
	function flush(    i, prettyplease, syn_major, wanted) {
		if (!buffering) {
			return
		}
		prettyplease = ""
		for (i = 1; i <= lines; i++) {
			if (block[i] ~ /^ "prettyplease [0-9]/) {
				prettyplease = block[i]
				sub(/^ "prettyplease /, "", prettyplease)
				sub(/",$/, "", prettyplease)
			} else if (block[i] == " \"prettyplease\",") {
				if (prettyplease_count == 1) {
					prettyplease = prettyplease_versions[1]
				}
			}
		}
		if (prettyplease ~ /^0\.2\./) {
			syn_major = 2
		} else if (prettyplease ~ /^0\.3\./) {
			syn_major = 3
		} else if (prettyplease != "") {
			printf "renovate-post-upgrade: bindgen %s uses prettyplease %s, whose syn major is not known; leaving Cargo.lock unchanged\n", bindgen_version, prettyplease > "/dev/stderr"
			syn_major = ""
		}
		if (syn_major != "" && syn_major in syn) {
			wanted = " \"syn " syn[syn_major] "\","
			for (i = 1; i <= lines; i++) {
				if (block[i] ~ /^ "syn [0-9]/ && block[i] != wanted) {
					printf "renovate-post-upgrade: bindgen %s: %s -> %s (prettyplease %s needs syn %s)\n", bindgen_version, block[i], wanted, prettyplease, syn_major > "/dev/stderr"
					block[i] = wanted
				}
			}
		}
		for (i = 1; i <= lines; i++) {
			print block[i]
		}
		buffering = 0
		lines = 0
	}

	$0 == "[[package]]" {
		flush()
		pending = $0
		next
	}

	pending != "" {
		if ($0 == "name = \"bindgen\"") {
			buffering = 1
			block[++lines] = pending
			block[++lines] = $0
		} else {
			print pending
			print $0
		}
		pending = ""
		next
	}

	buffering {
		block[++lines] = $0
		if ($0 ~ /^version = "/) {
			bindgen_version = $0
			sub(/^version = "/, "", bindgen_version)
			sub(/"$/, "", bindgen_version)
		}
		if ($0 == "") {
			# The blank line ends the block; keep it outside the
			# buffer so blocks stay separated as they were.
			lines--
			flush()
			print ""
		}
		next
	}

	{ print }

	END { flush() }
' "$lockfile" "$lockfile" >"$tmp"

if ! cmp -s "$lockfile" "$tmp"; then
	cat "$tmp" >"$lockfile"
fi
