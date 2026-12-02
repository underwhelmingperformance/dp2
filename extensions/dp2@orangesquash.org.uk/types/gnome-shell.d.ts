// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

interface CoglContext {
  readonly __brand: "CoglContext";
}

declare const global: {
  stage: {
    context: {
      get_backend(): {
        get_cogl_context(): CoglContext;
      };
    };
  };
};

declare const console: { log(message: string): void };

declare function logError(error: unknown, prefix?: string): void;

declare class TextEncoder {
  encode(input?: string): Uint8Array;
}

declare class TextDecoder {
  constructor(label?: string);
  decode(input?: Uint8Array): string;
}

declare module "gi://GLib" {
  namespace GLib {
    export class Bytes {
      static new(data: Uint8Array): Bytes;
    }

    export const PRIORITY_DEFAULT: number;
    export const SOURCE_CONTINUE: boolean;
    export const SOURCE_REMOVE: boolean;

    export const FileTest: { IS_DIR: number };
    export function file_test(filename: string, test: number): boolean;
    export function getenv(variable: string): string | null;
    export function get_user_runtime_dir(): string;
    export function build_filenamev(args: string[]): string;
    export function base64_decode(text: string): Uint8Array;
    export function timeout_add(
      priority: number,
      interval: number,
      callback: () => boolean,
    ): number;
    export function source_remove(tag: number): boolean;

    export class VariantType {
      constructor(typeString: string);
    }

    export class Error {
      readonly message: string;
    }

    export class Variant {
      constructor(signature: string, value: unknown);
      unpack(): unknown;
      deepUnpack(): unknown;
    }
  }

  export default GLib;
}

declare module "gi://Gio" {
  import type GLib from "gi://GLib";

  namespace Gio {
    export interface AsyncResult {}
    export class Cancellable {
      cancel(): void;
      is_cancelled(): boolean;
      connect(callback: () => void): number;
      disconnect(id: number): void;
    }
    export interface Icon {}
    export function icon_new_for_string(str: string): Icon;

    export class UnixSocketAddress {
      static new(path: string): UnixSocketAddress;
    }

    export class InputStream {}

    export class OutputStream {
      write_bytes_async(
        bytes: GLib.Bytes,
        ioPriority: number,
        cancellable: Cancellable | null,
        callback: (src: OutputStream, res: AsyncResult) => void,
      ): void;
      write_bytes_finish(res: AsyncResult): number;
    }

    export class DataInputStream {
      constructor(params: { base_stream: InputStream });
      get_available(): number;
      read_upto_async(
        stopChars: string,
        stopCharsLen: number,
        ioPriority: number,
        cancellable: Cancellable | null,
        callback: (src: DataInputStream, res: AsyncResult) => void,
      ): void;
      read_upto_finish(res: AsyncResult): [string | Uint8Array | null, number];
      read_byte(cancellable: Cancellable | null): number;
    }

    export class SocketConnection {
      get_input_stream(): InputStream;
      get_output_stream(): OutputStream;
      close(cancellable: Cancellable | null): boolean;
    }

    export class SocketClient {
      connect_async(
        connectable: UnixSocketAddress,
        cancellable: Cancellable | null,
        callback: (src: SocketClient, res: AsyncResult) => void,
      ): void;
      connect_finish(res: AsyncResult): SocketConnection;
    }

    export const DBusCallFlags: { NONE: number };
    export const DBusProxyFlags: { NONE: number };

    export class DBusConnection {
      call(
        busName: string,
        objectPath: string,
        interfaceName: string,
        methodName: string,
        parameters: GLib.Variant | null,
        replyType: GLib.VariantType | null,
        flags: number,
        timeoutMsec: number,
        cancellable: Cancellable | null,
        callback: (conn: DBusConnection, res: AsyncResult) => void,
      ): void;
      call_finish(res: AsyncResult): GLib.Variant;
    }

    export const DBus: { readonly session: DBusConnection };

    export const DBusError: {
      get_remote_error(error: GLib.Error): string | null;
    };

    export class DBusProxy {
      static new(
        connection: DBusConnection,
        flags: number,
        info: null,
        name: string,
        objectPath: string,
        interfaceName: string,
        cancellable: Cancellable | null,
        callback: (source: null, res: AsyncResult) => void,
      ): void;
      static new_finish(res: AsyncResult): DBusProxy;
      get_cached_property(name: string): GLib.Variant | null;
      connect(signal: "g-properties-changed", callback: () => void): number;
      disconnect(id: number): void;
    }

    export class DesktopAppInfo {
      static new(desktopId: string): DesktopAppInfo | null;
      launch(files: unknown[], context: unknown): boolean;
    }

    export class DBusActionGroup {
      static get(
        connection: DBusConnection,
        busName: string,
        objectPath: string,
      ): DBusActionGroup;
      activate_action(name: string, parameter: GLib.Variant | null): void;
    }

    export const SubprocessFlags: {
      STDOUT_PIPE: number;
      STDERR_PIPE: number;
    };

    export class Subprocess {
      static new(argv: string[], flags: number): Subprocess;
      communicate_utf8_async(
        stdinBuf: string | null,
        cancellable: Cancellable | null,
        callback: (sub: Subprocess, res: AsyncResult) => void,
      ): void;
      communicate_utf8_finish(
        res: AsyncResult,
      ): [boolean, string | null, string | null];
      get_successful(): boolean;
    }
  }

  export default Gio;
}

declare module "gi://GObject" {
  namespace GObject {
    export class Object {}
    export function registerClass<
      T extends abstract new (...args: never[]) => object,
    >(klass: T): T;
  }

  export default GObject;
}

declare module "gi://Cogl" {
  namespace Cogl {
    export class Texture {
      get_width(): number;
      get_height(): number;
    }
    export const PixelFormat: {
      RGBA_8888: number;
    };
  }

  export default Cogl;
}

declare module "gi://Atk" {
  namespace Atk {
    export const Role: {
      IMAGE: number;
    };
  }

  export default Atk;
}

declare module "gi://Clutter" {
  import type Cogl from "gi://Cogl";

  namespace Clutter {
    export const Orientation: {
      HORIZONTAL: number;
      VERTICAL: number;
    };

    export const ActorAlign: {
      FILL: number;
      START: number;
      CENTER: number;
      END: number;
    };

    export const ContentGravity: {
      RESIZE_ASPECT: number;
    };

    export class TextureContent {
      static new_from_texture(
        texture: Cogl.Texture,
        clip: null,
      ): TextureContent;
      invalidate(): void;
    }

    export class Actor {
      content: unknown;
      visible: boolean;
      reactive: boolean;
      accessible_name: string;
      constructor(params?: {
        width?: number;
        height?: number;
        content?: unknown;
        content_gravity?: number;
        visible?: boolean;
        accessible_name?: string;
        accessible_role?: number;
        x_align?: number;
        y_align?: number;
        x_expand?: boolean;
      });
      set_size(width: number, height: number): void;
      add_child(child: Actor): void;
      destroy_all_children(): void;
      destroy(): void;
    }
  }

  export default Clutter;
}

declare module "gi://St" {
  import type Clutter from "gi://Clutter";
  import type Gio from "gi://Gio";
  import type GLib from "gi://GLib";

  namespace St {
    export class Widget extends Clutter.Actor {
      add_style_class_name(name: string): void;
      get_theme_node(): ThemeNode;
    }

    export interface ThemeNode {
      get_foreground_color(): {
        red: number;
        green: number;
        blue: number;
        alpha: number;
      };
    }

    /** The parts of a Cairo context that the progress ring uses. */
    export interface CairoContext {
      setLineWidth(width: number): void;
      setSourceRGBA(
        red: number,
        green: number,
        blue: number,
        alpha: number,
      ): void;
      arc(
        xc: number,
        yc: number,
        radius: number,
        angle1: number,
        angle2: number,
      ): void;
      stroke(): void;
      $dispose(): void;
    }

    export class DrawingArea extends Widget {
      constructor(params?: {
        width?: number;
        height?: number;
        style_class?: string;
        accessible_name?: string;
      });
      queue_repaint(): void;
      get_context(): CairoContext;
      get_surface_size(): [number, number];
      connect(signal: "repaint", callback: (area: DrawingArea) => void): number;
    }

    export class BoxLayout extends Widget {
      constructor(params?: {
        orientation?: number;
        x_expand?: boolean;
        x_align?: number;
        y_align?: number;
        style_class?: string;
      });
    }

    export class Bin extends Widget {
      constructor(params?: {
        width?: number;
        height?: number;
        x_align?: number;
        y_align?: number;
        style_class?: string;
        child?: Clutter.Actor;
      });
      get_child(): Clutter.Actor | null;
      set_child(child: Clutter.Actor | null): void;
    }

    export class Label extends Widget {
      text: string;
      clutter_text: { line_wrap: boolean };
      constructor(params?: {
        text?: string;
        x_align?: number;
        y_align?: number;
        style_class?: string;
      });
    }

    export class Icon extends Widget {
      icon_name: string;
      gicon: Gio.Icon | null;
      constructor(params?: {
        icon_name?: string;
        gicon?: Gio.Icon;
        icon_size?: number;
        style_class?: string;
      });
    }

    export class Button extends Widget {
      label: string;
      constructor(params?: {
        label?: string;
        child?: Clutter.Actor;
        can_focus?: boolean;
        reactive?: boolean;
        x_expand?: boolean;
        style_class?: string;
      });
      connect(signal: "clicked", callback: () => void): number;
    }

    export class ImageContent {
      static new_with_preferred_size(
        width: number,
        height: number,
      ): ImageContent;
      set_bytes(
        coglContext: CoglContext,
        data: GLib.Bytes,
        pixelFormat: number,
        width: number,
        height: number,
        rowStride: number,
      ): boolean;
    }
  }

  export default St;
}

declare module "resource:///org/gnome/shell/extensions/extension.js" {
  export class Extension {
    readonly path: string;
    initTranslations(domain?: string): void;
    enable(): void;
    disable(): void;
  }

  /** Translates `text` with the extension's gettext domain. */
  export function gettext(text: string): string;
}

declare module "resource:///org/gnome/shell/ui/animation.js" {
  import type St from "gi://St";

  export class Spinner extends St.Widget {
    constructor(size: number, params?: { animate?: boolean });
    play(): void;
    stop(): void;
  }
}

declare module "resource:///org/gnome/shell/ui/quickSettings.js" {
  import type St from "gi://St";
  import type {
    PopupBaseMenuItem,
    PopupMenuBase,
  } from "resource:///org/gnome/shell/ui/popupMenu.js";

  export class QuickToggleMenu extends PopupMenuBase {
    setHeader(icon: string, title: string, subtitle?: string): void;
    addSettingsAction(title: string, desktopFile: string): PopupBaseMenuItem;
  }

  interface QuickMenuToggleParams {
    title?: string;
    subtitle?: string;
    iconName?: string;
    toggleMode?: boolean;
    menuButtonAccessibleName?: string;
  }

  export class QuickMenuToggle extends St.Widget {
    title: string;
    subtitle: string | null;
    iconName: string;
    checked: boolean;
    menuEnabled: boolean;
    menu: QuickToggleMenu;
    constructor(params?: QuickMenuToggleParams);
    _init(params?: QuickMenuToggleParams): void;
    connect(signal: "clicked", callback: () => void): number;
  }

  export class SystemIndicator extends St.BoxLayout {
    quickSettingsItems: St.Widget[];
    constructor();
    _init(): void;
    _addIndicator(): St.Icon;
  }
}

declare module "resource:///org/gnome/shell/ui/messageTray.js" {
  export class Source {
    constructor(params: { title: string; iconName: string });
    addNotification(notification: Notification): void;
    connect(signal: "destroy", callback: () => void): number;
    destroy(): void;
  }

  export class Notification {
    constructor(params: { source: Source; title: string; body: string });
    connect(signal: "activated", callback: () => void): number;
  }
}

declare module "resource:///org/gnome/shell/ui/popupMenu.js" {
  import type Gio from "gi://Gio";
  import type St from "gi://St";

  export const Ornament: {
    NONE: number;
    DOT: number;
    CHECK: number;
    HIDDEN: number;
    NO_DOT: number;
  };

  export class PopupBaseMenuItem extends St.Widget {
    constructor(params?: {
      reactive?: boolean;
      can_focus?: boolean;
      style_class?: string;
    });
    _init(params?: {
      reactive?: boolean;
      can_focus?: boolean;
      style_class?: string;
    }): void;
    setOrnament(ornament: number): void;
    setSensitive(sensitive: boolean): void;
    connect(signal: "activate", callback: () => void): number;
  }

  export class PopupMenuItem extends PopupBaseMenuItem {
    label: St.Label;
    constructor(
      text: string,
      params?: {
        reactive?: boolean;
        can_focus?: boolean;
        style_class?: string;
      },
    );
  }

  export class PopupImageMenuItem extends PopupBaseMenuItem {
    label: St.Label;
    constructor(text: string, icon: string | Gio.Icon);
  }

  export class PopupSwitchMenuItem extends PopupBaseMenuItem {
    constructor(text: string, active: boolean);
    setToggleState(state: boolean): void;
    override connect(signal: "activate", callback: () => void): number;
    connect(
      signal: "toggled",
      callback: (item: PopupSwitchMenuItem, state: boolean) => void,
    ): number;
    block_signal_handler(id: number): void;
    unblock_signal_handler(id: number): void;
  }

  export class PopupSeparatorMenuItem extends PopupBaseMenuItem {
    constructor(text?: string);
  }

  export class PopupMenuBase {
    box: St.BoxLayout;
    isOpen: boolean;
    addMenuItem(item: PopupBaseMenuItem | PopupMenuSection): void;
    removeAll(): void;
    open(animate?: boolean): void;
    close(animate?: boolean): void;
    connect(
      signal: "open-state-changed",
      callback: (menu: PopupMenuBase, isOpen: boolean) => void,
    ): number;
    disconnect(id: number): void;
  }

  export class PopupMenuSection extends PopupMenuBase {
    constructor();
  }

  export class PopupSubMenuMenuItem extends PopupBaseMenuItem {
    label: St.Label;
    icon: St.Icon;
    menu: PopupMenuBase;
    constructor(text: string, wantIcon?: boolean);
  }
}

declare module "resource:///org/gnome/shell/ui/panelMenu.js" {
  import type Clutter from "gi://Clutter";
  import type { PopupMenuBase } from "resource:///org/gnome/shell/ui/popupMenu.js";

  export class Button extends Clutter.Actor {
    menu: PopupMenuBase;
    constructor(
      menuAlignment?: number,
      nameText?: string,
      dontCreateMenu?: boolean,
    );
    _init(
      menuAlignment: number,
      nameText: string,
      dontCreateMenu?: boolean,
    ): void;
    destroy(): void;
  }
}

declare module "resource:///org/gnome/shell/ui/main.js" {
  import type { Source } from "resource:///org/gnome/shell/ui/messageTray.js";
  import type { PopupMenuBase } from "resource:///org/gnome/shell/ui/popupMenu.js";
  import type { SystemIndicator } from "resource:///org/gnome/shell/ui/quickSettings.js";

  export const panel: {
    statusArea: {
      quickSettings: {
        menu: PopupMenuBase;
        addExternalIndicator(indicator: SystemIndicator): void;
      };
    };
  };

  export const messageTray: {
    add(source: Source): void;
  };
}

declare module "gi://GIRepository?version=3.0" {
  namespace GIRepository {
    export class Repository {
      static dup_default(): Repository;
      get_version(namespace: string): string;
      prepend_search_path(directory: string): void;
      prepend_library_path(directory: string): void;
    }
  }

  export default GIRepository;
}

declare module "gi://Dp2?version=1.0" {
  import type Cogl from "gi://Cogl";

  namespace Dp2 {
    export class PreviewStream {
      static new(
        serial: number,
        width: number,
        height: number,
        context: CoglContext,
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
