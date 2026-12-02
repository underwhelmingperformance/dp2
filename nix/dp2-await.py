# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Waits in the VM tests for dp2's state or for a process to exit.

The status, models, sources and preview commands follow dp2's Varlink streams and
print the first value that satisfies a Python expression, which the test
script supplies and this script evaluates. The node command follows
pw-dump's monitor output until a PipeWire node appears or disappears, and
the exit command waits on a pidfd. Each wait blocks until something
happens, and the test driver's timeout is the only limit.
"""

import argparse
import base64
from contextlib import closing
import json
import os
import select
import socket
import subprocess
import sys

INTERFACE = "uk.org.orangesquash.dp2"
SOCKET = f"/run/user/{os.getuid()}/{INTERFACE}"


def replies(method, parameters):
    """Yields the parameters of each reply to a streaming call."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(SOCKET)
        call = {
            "method": f"{INTERFACE}.{method}",
            "parameters": parameters,
            "more": True,
        }
        connection.sendall(json.dumps(call).encode() + b"\0")
        pending = b""
        while chunk := connection.recv(1 << 20):
            *messages, pending = (pending + chunk).split(b"\0")
            for message in messages:
                reply = json.loads(message)
                if "error" in reply:
                    sys.exit(f"{method} failed: {reply}")
                yield reply.get("parameters", {})


def frames(count, parameters):
    """Prints the first `count` preview frames with distinct sequences."""
    seen = {}
    for reply in replies("WatchPreview", parameters):
        frame = reply.get("frame")
        if frame is not None:
            seen.setdefault(frame["sequence"], frame)
        if len(seen) >= count:
            print(json.dumps(list(seen.values())))
            return
    sys.exit("the WatchPreview stream ended early")


def preview_stream(stage, max_width):
    """Reads frames from the PipeWire node while a WatchPreview lease is open,
    and compares them with a byte preview of the same stage.

    The comparison runs here because the frames are too large to send to the
    test driver: the guest's console has dropped part of a reply of that size.
    """
    with closing(replies("WatchPreview", {"stage": stage, "max_width": max_width})) as updates:
        byte_preview = next(update["frame"] for update in updates if update.get("frame"))
    expected = base64.b64decode(byte_preview["rgba_base64"])
    request = {"stage": stage, "stream": True}
    for reply in replies("WatchPreview", request):
        stream = reply.get("stream")
        if stream is None:
            continue
        assert reply.get("frame") is None, "the stream reply contained preview bytes"
        with closing(replies("WatchPreview", request)) as second:
            same_stage = next(update["stream"] for update in second if update.get("stream"))
            assert same_stage == stream, (same_stage, stream)
        serial = stream["serial"]
        graph = json.loads(subprocess.check_output(["pw-dump", "--no-colors"]))
        node, = [
            entry["info"]["props"] for entry in graph
            if entry["type"] == "PipeWire:Interface:Node" and entry["info"]["props"].get("object.serial") == serial
        ]
        properties = (
            "preview,media.type=(string)Video,media.category=(string)Capture,"
            "media.role=(string)Production,node.name=(string)dp2-preview-stream-test,"
            "node.dont-fallback=(string)true"
        )
        pixels = subprocess.check_output([
            "dp2-consume", "/dev/stdout", f"target-object={serial}",
            "client-name=dp2-preview-stream-test", f"stream-properties={properties}",
        ])
        streamed = [pixels[i:i + len(expected)] for i in range(0, len(pixels), len(expected))]
        print(json.dumps({
            "name": node["node.name"],
            "class": node["media.class"],
            "size": stream["size"],
            "preview_size": {"width": byte_preview["width"], "height": byte_preview["height"]},
            "frames": len(streamed),
            "frames_equal_to_preview": sum(frame == expected for frame in streamed),
        }))
        return
    sys.exit("the WatchPreview stream ended before a PipeWire node was published")


def first(method, parameters, name, select_value, condition, ready_file=None):
    """Prints the first value that satisfies `condition`.

    When requested, creates the readiness file after the stream starts.
    """
    for reply in replies(method, parameters):
        value = select_value(reply)
        if value is None:
            continue
        if ready_file is not None:
            with open(ready_file, "x"):
                pass
            ready_file = None
        scope = {name: value, "pixels": pixels}
        if eval(condition, {}, scope):
            print(json.dumps(value))
            return
    sys.exit(f"the {method} stream ended before {condition} held")


def pixels(frame):
    """Returns the RGBA values of each pixel of a preview frame."""
    data = base64.b64decode(frame["rgba_base64"])
    return [tuple(data[i:i + 4]) for i in range(0, len(data), 4)]


def wait_for_node(name, present):
    """Waits until a PipeWire node called `name` exists, or no longer does.

    pw-dump prints the whole graph and then each change as a JSON array,
    and it prints a removed object with no info.
    """
    monitor = subprocess.Popen(
        ["pw-dump", "--monitor", "--no-colors"],
        stdout=subprocess.PIPE,
        text=True,
    )
    nodes = {}
    lines = []
    for line in monitor.stdout:
        lines.append(line)
        if line.rstrip("\n") != "]":
            continue
        for change in json.loads("".join(lines)):
            info = change.get("info")
            if info is None:
                nodes.pop(change["id"], None)
            elif change.get("type") == "PipeWire:Interface:Node":
                props = info.get("props") or {}
                nodes[change["id"]] = props.get("node.name", nodes.get(change["id"]))
        lines = []
        if (name in nodes.values()) == present:
            monitor.terminate()
            return
    sys.exit("pw-dump stopped")


def wait_for_exit(pid):
    """Waits until process `pid` exits. A pidfd becomes readable then. A
    process that has already exited has no pidfd, and the wait is over."""
    try:
        pidfd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    select.select([pidfd], [], [])
    os.close(pidfd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "models", "sources"):
        command = commands.add_parser(name)
        command.add_argument("condition", nargs="?", default="True")
        command.add_argument("--ready-file")
    preview = commands.add_parser("preview")
    preview.add_argument("--stage", default="output")
    preview.add_argument("--max-width", type=int, default=160)
    preview.add_argument("--frames", type=int)
    preview.add_argument("condition", nargs="?", default="True")
    stream = commands.add_parser("preview-stream")
    stream.add_argument("--stage", required=True)
    stream.add_argument("--max-width", type=int, required=True)
    node = commands.add_parser("node")
    node.add_argument("name")
    node.add_argument("--absent", action="store_true")
    exit_ = commands.add_parser("exit")
    exit_.add_argument("pid", type=int)
    args = parser.parse_args()

    if args.command == "status":
        first("WatchStatus", {}, "status", lambda r: r["status"], args.condition, args.ready_file)
    elif args.command == "models":
        first("WatchModels", {}, "models", lambda r: r, args.condition, args.ready_file)
    elif args.command == "sources":
        first("WatchSources", {}, "sources", lambda r: r["sources"], args.condition, args.ready_file)
    elif args.command == "preview" and args.frames:
        frames(args.frames, {"stage": args.stage, "max_width": args.max_width})
    elif args.command == "preview":
        first(
            "WatchPreview",
            {"stage": args.stage, "max_width": args.max_width},
            "frame",
            lambda r: r.get("frame"),
            args.condition,
        )
    elif args.command == "preview-stream":
        preview_stream(args.stage, args.max_width)
    elif args.command == "node":
        wait_for_node(args.name, not args.absent)
    else:
        wait_for_exit(args.pid)


main()
