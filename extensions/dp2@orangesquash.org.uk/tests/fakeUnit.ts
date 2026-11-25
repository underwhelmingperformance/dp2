// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type { UnitStateSource } from "../src/presence.js";

/** A systemd unit whose `ActiveState` the test sets. */
export class FakeUnit implements UnitStateSource {
  private listener: ((activeState: string) => void) | null = null;
  private state: string;
  unfollowed = 0;

  constructor(state = "inactive") {
    this.state = state;
  }

  follow(onChange: (activeState: string) => void): () => void {
    this.listener = onChange;
    onChange(this.state);
    return () => {
      this.listener = null;
      this.unfollowed += 1;
    };
  }

  set(state: string): void {
    this.state = state;
    this.listener?.(state);
  }
}
