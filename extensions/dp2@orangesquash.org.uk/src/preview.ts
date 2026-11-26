// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Atk from "gi://Atk";
import Clutter from "gi://Clutter";
import Cogl from "gi://Cogl";
import GLib from "gi://GLib";
import GObject from "gi://GObject";
import St from "gi://St";

import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { gettext as _ } from "resource:///org/gnome/shell/extensions/extension.js";

import type { PreviewFrameInfo } from "./generated/wire.js";

import { PREVIEW_WIDTH } from "./previewWidth.js";
const PREVIEW_HEIGHT = 176;

/**
 * Inline live video preview card rendered inside the top-bar popover using
 * St.ImageContent.
 */
export const PreviewMenuItem = GObject.registerClass(
  class PreviewMenuItem extends PopupMenu.PopupBaseMenuItem {
    private container!: St.BoxLayout;
    private imageContent!: St.ImageContent;
    private imageActor!: Clutter.Actor;
    private placeholder!: St.BoxLayout;
    private placeholderLabel!: St.Label;
    private frameBin!: St.Bin;
    private caption!: St.Label;

    override _init(): void {
      super._init({
        reactive: false,
        can_focus: false,
        style_class: "dp2-preview-item",
      });

      this.container = new St.BoxLayout({
        orientation: Clutter.Orientation.VERTICAL,
        x_expand: true,
        style_class: "dp2-preview-box",
      });
      this.imageContent = St.ImageContent.new_with_preferred_size(
        PREVIEW_WIDTH,
        PREVIEW_HEIGHT,
      );
      this.imageActor = new Clutter.Actor({
        width: PREVIEW_WIDTH,
        height: PREVIEW_HEIGHT,
        content: this.imageContent,
        content_gravity: Clutter.ContentGravity.RESIZE_ASPECT,
        visible: false,
        accessible_name: _("Camera preview"),
        accessible_role: Atk.Role.IMAGE,
      });

      this.buildPlaceholder();
      this.frameBin = new St.Bin({
        width: PREVIEW_WIDTH,
        height: PREVIEW_HEIGHT,
        x_align: Clutter.ActorAlign.CENTER,
        y_align: Clutter.ActorAlign.CENTER,
        style_class: "dp2-preview-frame",
        child: this.placeholder,
      });
      this.caption = new St.Label({
        text: "",
        x_align: Clutter.ActorAlign.CENTER,
        style_class: "dp2-preview-caption",
      });

      this.container.add_child(this.frameBin);
      this.container.add_child(this.caption);
      this.add_child(this.container);
    }

    private buildPlaceholder(): void {
      this.placeholder = new St.BoxLayout({
        orientation: Clutter.Orientation.VERTICAL,
        x_align: Clutter.ActorAlign.CENTER,
        y_align: Clutter.ActorAlign.CENTER,
        style_class: "dp2-preview-placeholder-box",
      });
      this.placeholder.add_child(
        new St.Icon({
          icon_name: "camera-video-symbolic",
          icon_size: 28,
          style_class: "dp2-preview-placeholder-icon",
        }),
      );
      this.placeholderLabel = new St.Label({
        text: _("Waiting for video"),
        x_align: Clutter.ActorAlign.CENTER,
        style_class: "dp2-preview-placeholder",
      });
      this.placeholder.add_child(this.placeholderLabel);
    }

    setCaption(text: string): void {
      this.caption.text = text;
    }

    showPlaceholder(message: string): void {
      if (this.frameBin.get_child() !== this.placeholder) {
        this.frameBin.set_child(this.placeholder);
      }
      this.placeholderLabel.text = message;
      this.imageActor.visible = false;
    }

    updateFrame(frame: PreviewFrameInfo | null): void {
      if (
        !frame ||
        !frame.rgba_base64 ||
        frame.width <= 0 ||
        frame.height <= 0
      ) {
        return;
      }

      const decoded = GLib.base64_decode(frame.rgba_base64);
      const expectedLen = frame.width * frame.height * 4;
      if (decoded.length < expectedLen) {
        return;
      }

      const coglContext = global.stage.context.get_backend().get_cogl_context();
      const bytes = GLib.Bytes.new(decoded);
      this.imageContent.set_bytes(
        coglContext,
        bytes,
        Cogl.PixelFormat.RGBA_8888,
        frame.width,
        frame.height,
        frame.width * 4,
      );

      const aspectHeight = Math.max(
        130,
        Math.min(
          PREVIEW_HEIGHT,
          Math.round((PREVIEW_WIDTH * frame.height) / frame.width),
        ),
      );
      this.imageActor.set_size(PREVIEW_WIDTH, aspectHeight);
      this.frameBin.set_size(PREVIEW_WIDTH, aspectHeight);
      this.imageActor.visible = true;
      if (this.frameBin.get_child() !== this.imageActor) {
        this.frameBin.set_child(this.imageActor);
      }
    }
  },
);
