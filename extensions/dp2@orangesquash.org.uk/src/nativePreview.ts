// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Dp2 from "gi://Dp2?version=1.0";
import type Cogl from "gi://Cogl";
import GIRepository from "gi://GIRepository?version=3.0";
import GLib from "gi://GLib";

import type { PreviewStreamInfo } from "./generated/wire.js";

const FRAME_TIMEOUT_MS = 3000;

export type OpenPreview = (
  info: PreviewStreamInfo,
  frame: (texture: Cogl.Texture | null) => void,
  failed: (error: string) => void,
) => () => void;

let loaded: Promise<OpenPreview | null> | undefined;

export function loadPreview(directory: string): Promise<OpenPreview | null> {
  loaded ??= importPreview(directory);
  return loaded;
}

async function importPreview(directory: string): Promise<OpenPreview | null> {
  try {
    const repository = GIRepository.Repository.dup_default();
    const abi = repository.get_version("Cogl");
    const library = GLib.build_filenamev([directory, "native", abi]);
    const typelibs = GLib.build_filenamev([library, "girepository-1.0"]);
    if (!GLib.file_test(typelibs, GLib.FileTest.IS_DIR)) {
      console.log(
        `dp2: using byte previews because the native module for Cogl ${abi} is unavailable`,
      );
      return null;
    }

    repository.prepend_search_path(typelibs);
    repository.prepend_library_path(library);
    const { default: module } = await import("gi://Dp2?version=1.0");
    return (info, frame, failed) => openStream(module, info, frame, failed);
  } catch (error) {
    console.log(
      `dp2: using byte previews because the native module failed to load: ${String(error)}`,
    );
    return null;
  }
}

function openStream(
  module: typeof Dp2,
  info: PreviewStreamInfo,
  frame: Parameters<OpenPreview>[1],
  failed: Parameters<OpenPreview>[2],
): () => void {
  const context = global.stage.context.get_backend().get_cogl_context();
  const stream = module.PreviewStream.new(
    info.serial,
    info.size.width,
    info.size.height,
    context,
  );
  if (stream === null) {
    throw new Error("Dp2.PreviewStream returned no stream");
  }
  const deadline = frameDeadline(failed);
  const ready = stream.connect("frame-ready", () => {
    try {
      const texture = stream.texture;
      if (texture !== null) {
        deadline.reset();
      }
      frame(texture);
    } catch (error) {
      failed(String(error));
    }
  });
  const failure = stream.connect("failed", (_stream, message) =>
    failed(message),
  );
  return () => {
    deadline.cancel();
    stream.disconnect(ready);
    stream.disconnect(failure);
    stream.close();
  };
}

function frameDeadline(failed: Parameters<OpenPreview>[2]) {
  let timeout: number | null = null;
  const cancelTimeout = () => {
    if (timeout !== null) {
      GLib.source_remove(timeout);
      timeout = null;
    }
  };
  const expectFrame = () => {
    cancelTimeout();
    timeout = GLib.timeout_add(GLib.PRIORITY_DEFAULT, FRAME_TIMEOUT_MS, () => {
      timeout = null;
      failed("the PipeWire stream did not deliver a frame");
      return GLib.SOURCE_REMOVE;
    });
  };
  expectFrame();
  return { reset: expectFrame, cancel: cancelTimeout };
}
