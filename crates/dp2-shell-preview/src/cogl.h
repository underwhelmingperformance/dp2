// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cogl/cogl.h>

G_BEGIN_DECLS

#define DP2_TYPE_PREVIEW_STREAM (dp2_preview_stream_get_type ())
G_DECLARE_FINAL_TYPE (Dp2PreviewStream, dp2_preview_stream, DP2, PREVIEW_STREAM, GObject)

/**
 * dp2_preview_stream_new:
 * @serial: the PipeWire node's object serial
 * @width: the negotiated width in pixels
 * @height: the negotiated height in pixels
 * @context: (transfer none): the Shell's Cogl context
 * @error: return location for an error
 *
 * Call on the Shell's main thread.
 *
 * Returns: (transfer full) (nullable): the new preview stream
 */
Dp2PreviewStream *dp2_preview_stream_new (guint64        serial,
                                          guint          width,
                                          guint          height,
                                          CoglContext   *context,
                                          GError       **error);

/**
 * dp2_preview_stream_close:
 * @self: a #Dp2PreviewStream
 *
 * Call on the Shell's main thread. Detach the texture from its actor before closing
 * the stream so the compositor cannot sample a buffer after it returns to
 * PipeWire.
 */
void dp2_preview_stream_close (Dp2PreviewStream *self);

G_END_DECLS
