// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Stand-in for `gi://Gio`. The tested modules import Gio only through the
 * Unix socket connector, which the tests replace, so it needs no members.
 */
export default {};
