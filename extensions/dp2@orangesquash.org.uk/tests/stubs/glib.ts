// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Stand-in for the parts of `gi://GLib` that the tested modules use. Timers
 * registered with `timeout_add` do not run by themselves: a test fires them
 * with `fireTimers`.
 */

const timers = new Map<number, () => boolean>();
let nextTimerId = 1;

export const PRIORITY_DEFAULT = 0;
export const SOURCE_CONTINUE = true;
export const SOURCE_REMOVE = false;

/** Stand-in for `GLib.Bytes`, which returns its contents from `get_data`. */
export const Bytes = {
  new(data: Uint8Array): { get_data(): Uint8Array } {
    return { get_data: () => data };
  },
};

export function timeout_add(
  _priority: number,
  _interval: number,
  callback: () => boolean,
): number {
  const id = nextTimerId;
  nextTimerId += 1;
  timers.set(id, callback);
  return id;
}

export function source_remove(id: number): boolean {
  return timers.delete(id);
}

/**
 * Runs every registered timer callback once, removes timers whose callback
 * returns false, and returns how many callbacks ran.
 */
export function fireTimers(): number {
  const due = [...timers];
  for (const [id, callback] of due) {
    if (!callback()) {
      timers.delete(id);
    }
  }
  return due.length;
}

/** Returns the number of registered timers. */
export function activeTimers(): number {
  return timers.size;
}

/** Stand-in for `GLib.Error`, which GJS throws for a failed GIO call. */
class GError extends globalThis.Error {}

export { GError as Error };

export default {
  Error: GError,
  PRIORITY_DEFAULT,
  SOURCE_CONTINUE,
  SOURCE_REMOVE,
  Bytes,
  timeout_add,
  source_remove,
};
