# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Waits in the GNOME VM tests for GNOME Shell to reach a state.

The object command watches an application's accessibility tree, as a
screen reader does, until an object with a given accessible name has, or
lacks, the given states. It searches GNOME Shell unless the test names
part of another application's name, and an empty name searches every
application. It checks the tree again after each accessibility event
that can change the answer. The extension command waits for GNOME Shell's
ExtensionStateChanged signal to report an extension as active. Each wait
blocks until something happens, and the test driver's timeout is the only
limit.
"""

import argparse
import re
import sys

import gi

gi.require_version("Atspi", "2.0")
from gi.repository import Atspi, Gio, GLib  # noqa: E402

# GNOME Shell's ExtensionState value for an enabled, running extension.
ACTIVE = 1

EVENTS = (
    "object:state-changed",
    "object:children-changed",
    "object:property-change:accessible-name",
)


def applications():
    desktop = Atspi.get_desktop(0)
    found = (desktop.get_child_at_index(i) for i in range(desktop.get_child_count()))
    return [application for application in found if application is not None]


def name_of(node):
    """Returns the accessible name of `node`, or None when its application
    does not answer, as happens while an application starts."""
    try:
        return node.get_name()
    except GLib.Error:
        return None


def applications_named(name):
    """Returns the accessible applications whose names contain `name`."""
    named = ((found, name_of(found)) for found in applications())
    return [found for found, found_name in named if found_name is not None and name in found_name]


def find(node, matches):
    """Yields each object below `node` whose accessible name matches."""
    if node is None:
        return
    try:
        name = node.get_name()
        children = [node.get_child_at_index(i) for i in range(node.get_child_count())]
    except GLib.Error:
        return
    if matches(name):
        yield node
    for child in children:
        yield from find(child, matches)


def states_of(node):
    try:
        return {state.value_nick for state in node.get_state_set().get_states()}
    except GLib.Error:
        return set()


def wait_for_object(application, matches, near, wanted, unwanted):
    """Waits until an object whose name `matches` has the `wanted` states
    and none of the `unwanted` ones. With `near`, it looks only among the
    descendants of the parent of the object called `near`.
    """

    def acceptable(node):
        states = states_of(node)
        return wanted <= states and not (unwanted & states)

    def satisfied():
        roots = applications_named(application)
        if near is not None:
            anchors = (anchor for root in roots for anchor in find(root, lambda name: name == near))
            anchor = next(anchors, None)
            roots = [anchor.get_parent()] if anchor is not None else []
        return any(acceptable(node) for root in roots for node in find(root, matches))

    # Events arrive in bursts, and each check walks the tree, so a burst
    # schedules one check for when the main loop is idle.
    check_pending = False

    def check():
        nonlocal check_pending
        check_pending = False
        if satisfied():
            Atspi.event_quit()
        return GLib.SOURCE_REMOVE

    def on_event(_event):
        nonlocal check_pending
        if not check_pending:
            check_pending = True
            GLib.idle_add(check)

    listener = Atspi.EventListener.new(on_event)
    for event in EVENTS:
        listener.register(event)
    if not applications_named(application):
        names = [name_of(found) for found in applications()]
        print(f"waiting for {application!r} among {names}", file=sys.stderr)
    if not satisfied():
        Atspi.event_main()


def wait_for_extension(uuid):
    """Waits until GNOME Shell reports the extension `uuid` as active."""
    extensions = Gio.DBusProxy.new_for_bus_sync(
        Gio.BusType.SESSION,
        Gio.DBusProxyFlags.NONE,
        None,
        "org.gnome.Shell.Extensions",
        "/org/gnome/Shell/Extensions",
        "org.gnome.Shell.Extensions",
        None,
    )
    loop = GLib.MainLoop()

    def on_signal(_proxy, _sender, signal, parameters):
        if signal != "ExtensionStateChanged":
            return
        changed, info = parameters.unpack()
        if changed == uuid and info.get("state") == ACTIVE:
            loop.quit()

    extensions.connect("g-signal", on_signal)
    (info,) = extensions.call_sync(
        "GetExtensionInfo",
        GLib.Variant("(s)", (uuid,)),
        Gio.DBusCallFlags.NONE,
        -1,
        None,
    ).unpack()
    if info.get("state") != ACTIVE:
        loop.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    target = commands.add_parser("object")
    target.add_argument("name")
    target.add_argument("--application", default="gnome-shell")
    target.add_argument("--regex", action="store_true")
    target.add_argument("--near")
    target.add_argument("--has", action="append", default=[])
    target.add_argument("--lacks", action="append", default=[])
    extension = commands.add_parser("extension")
    extension.add_argument("uuid")
    args = parser.parse_args()

    if args.command == "object":
        if args.regex:
            pattern = re.compile(args.name)

            def matches(name):
                return pattern.fullmatch(name) is not None

        else:

            def matches(name):
                return name == args.name

        wait_for_object(
            args.application, matches, args.near, set(args.has), set(args.lacks)
        )
    else:
        wait_for_extension(args.uuid)
    # Leave without deregistering the event listeners, which would dispatch
    # the events that are still queued.
    sys.exit(0)


main()
