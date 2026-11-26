// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::io::Cursor;

use pipewire::spa::{
    self,
    param::{
        ParamType,
        format::{FormatProperties, MediaSubtype, MediaType},
        video::VideoFormat,
    },
    pod::{Object, Property, PropertyFlags, Value, serialize::PodSerializer},
    utils::{Fraction, Rectangle, SpaTypes},
};

use crate::{CameraConfig, CameraError, ColourBars};

/// The only format that the camera offers: BGRA at the configured size and
/// rate.
pub(super) fn format(config: &CameraConfig) -> Result<Vec<u8>, CameraError> {
    let object = spa::pod::object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        spa::pod::property!(FormatProperties::MediaType, Id, MediaType::Video),
        spa::pod::property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
        spa::pod::property!(FormatProperties::VideoFormat, Id, VideoFormat::BGRA),
        spa::pod::property!(
            FormatProperties::VideoSize,
            Rectangle,
            Rectangle {
                width: config.bars.width(),
                height: config.bars.height(),
            }
        ),
        spa::pod::property!(
            FormatProperties::VideoFramerate,
            Fraction,
            Fraction {
                num: config.frames_per_second.get(),
                denom: 1,
            }
        ),
    );
    serialize(object)
}

/// Buffers of one DMA-BUF plane, each the size of a frame.
pub(super) fn buffers(bars: ColourBars) -> Result<Vec<u8>, CameraError> {
    let too_large = |_| CameraError::FrameTooLarge {
        width: bars.width(),
        height: bars.height(),
    };
    let size = i32::try_from(bars.len()).map_err(too_large)?;
    let stride = i32::try_from(bars.stride()).map_err(too_large)?;
    let int = |key, value| Property {
        key,
        flags: PropertyFlags::empty(),
        value: Value::Int(value),
    };
    let object = Object {
        type_: spa::sys::SPA_TYPE_OBJECT_ParamBuffers,
        id: spa::sys::SPA_PARAM_Buffers,
        properties: vec![
            int(spa::sys::SPA_PARAM_BUFFERS_buffers, 4),
            int(spa::sys::SPA_PARAM_BUFFERS_blocks, 1),
            int(spa::sys::SPA_PARAM_BUFFERS_size, size),
            int(spa::sys::SPA_PARAM_BUFFERS_stride, stride),
            int(
                spa::sys::SPA_PARAM_BUFFERS_dataType,
                1 << spa::sys::SPA_DATA_DmaBuf,
            ),
        ],
    };
    serialize(object)
}

fn serialize(object: Object) -> Result<Vec<u8>, CameraError> {
    let (cursor, _) = PodSerializer::serialize(Cursor::new(Vec::new()), &Value::Object(object))?;
    Ok(cursor.into_inner())
}
