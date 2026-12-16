// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Atk from "gi://Atk";
import Clutter from "gi://Clutter";
import Cogl from "gi://Cogl";
import GLib from "gi://GLib";
import GObject from "gi://GObject";
import St from "gi://St";

import { Spinner } from "resource:///org/gnome/shell/ui/animation.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { gettext as _ } from "resource:///org/gnome/shell/extensions/extension.js";

import type { PreviewFrameInfo } from "./generated/wire.js";

import { PREVIEW_WIDTH } from "./previewWidth.js";
const PREVIEW_HEIGHT = 176;
const MAX_FRAME_HEIGHT = 4096;

/** Live video in the Quick Settings menu. */
export const PreviewMenuItem = GObject.registerClass(
  class PreviewMenuItem extends PopupMenu.PopupBaseMenuItem {
    private container!: St.BoxLayout;
    private imageContent!: St.ImageContent;
    private nativeTexture!: Cogl.Texture | null;
    private nativeContent!: Clutter.Content | null;
    private imageActor!: Clutter.Actor;
    private placeholder!: St.BoxLayout;
    private placeholderLabel!: St.Label;
    private frameBin!: St.Bin;
    private loading!: St.BoxLayout;
    private spinner!: Spinner;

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
      this.imageContent = new St.ImageContent({
        preferred_width: PREVIEW_WIDTH,
        preferred_height: PREVIEW_HEIGHT,
      });
      this.nativeTexture = null;
      this.nativeContent = null;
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
      this.buildLoading();

      this.container.add_child(this.frameBin);
      this.container.add_child(this.loading);
      this.add_child(this.container);
    }

    private buildLoading(): void {
      this.loading = new St.BoxLayout({
        x_align: Clutter.ActorAlign.CENTER,
        style_class: "dp2-preview-loading",
      });
      this.loading.visible = false;
      this.spinner = new Spinner(16, { animate: true });
      this.loading.add_child(this.spinner);
      this.loading.add_child(
        new St.Label({
          text: _("Preparing depth model"),
          y_align: Clutter.ActorAlign.CENTER,
        }),
      );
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

    /** Shows a spinner under the picture while the effect's model loads. */
    setLoading(loading: boolean): void {
      if (this.loading.visible === loading) {
        return;
      }
      this.loading.visible = loading;
      if (loading) {
        this.spinner.play();
      } else {
        this.spinner.stop();
      }
    }

    showPlaceholder(message: string): void {
      if (this.nativeTexture !== null) {
        return;
      }
      if (this.frameBin.get_child() !== this.placeholder) {
        this.frameBin.set_child(this.placeholder);
      }
      this.placeholderLabel.text = message;
      this.imageActor.visible = false;
    }

    updateTexture(texture: Cogl.Texture | null): void {
      if (texture === null) {
        this.imageActor.content = this.imageContent;
        this.nativeTexture = null;
        this.nativeContent = null;
        return;
      }
      const current =
        this.nativeTexture === texture ? this.nativeContent : null;
      const content =
        current ?? Clutter.TextureContent.new_from_texture(texture, null);
      this.imageActor.content = content;
      this.nativeTexture = texture;
      this.nativeContent = content;
      content.invalidate();
      this.showImage(texture.get_width(), texture.get_height());
    }

    updateFrame(frame: PreviewFrameInfo | null): void {
      if (
        this.nativeTexture !== null ||
        !frame ||
        !frame.rgba_base64 ||
        !Number.isInteger(frame.width) ||
        !Number.isInteger(frame.height) ||
        frame.width <= 0 ||
        frame.width > PREVIEW_WIDTH ||
        frame.height <= 0 ||
        frame.height > MAX_FRAME_HEIGHT
      ) {
        return;
      }

      const expectedLen = frame.width * frame.height * 4;
      if (frame.rgba_base64.length !== Math.ceil(expectedLen / 3) * 4) {
        return;
      }
      const decoded = GLib.base64_decode(frame.rgba_base64);
      if (decoded.length !== expectedLen) {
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

      this.showImage(frame.width, frame.height);
    }

    private showImage(width: number, height: number): void {
      const aspectHeight = Math.max(
        130,
        Math.min(PREVIEW_HEIGHT, Math.round((PREVIEW_WIDTH * height) / width)),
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
