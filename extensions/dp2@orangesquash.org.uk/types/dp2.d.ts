// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

declare module "gi://Dp2?version=1.0" {
  import type Cogl from "gi://Cogl";

  namespace Dp2 {
    export class PreviewStream {
      static new(
        serial: number,
        width: number,
        height: number,
        context: Cogl.Context,
      ): PreviewStream | null;
      readonly texture: Cogl.Texture | null;
      connect(signal: "frame-ready", callback: () => void): number;
      connect(
        signal: "failed",
        callback: (stream: PreviewStream, message: string) => void,
      ): number;
      disconnect(id: number): void;
      close(): void;
    }
  }

  export default Dp2;
}
