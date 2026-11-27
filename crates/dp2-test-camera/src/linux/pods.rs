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

use crate::{CameraConfig, CameraError, CameraFormat};

/// The only format that the camera offers: BGRA or Motion JPEG at the
/// configured size and rate.
pub(super) fn format(config: &CameraConfig) -> Result<Vec<u8>, CameraError> {
    let mut object = spa::pod::object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        spa::pod::property!(FormatProperties::MediaType, Id, MediaType::Video),
        spa::pod::property!(
            FormatProperties::MediaSubtype,
            Id,
            match config.format {
                CameraFormat::Bgra => MediaSubtype::Raw,
                CameraFormat::Mjpeg => MediaSubtype::Mjpg,
            }
        ),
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
    if config.format == CameraFormat::Bgra {
        object.properties.push(spa::pod::property!(
            FormatProperties::VideoFormat,
            Id,
            VideoFormat::BGRA
        ));
    }
    serialize(object)
}

/// Buffers of one DMA-BUF plane, each the size of `frame`.
pub(super) fn buffers(config: &CameraConfig, frame: &Frame) -> Result<Vec<u8>, CameraError> {
    let too_large = |_| CameraError::FrameTooLarge {
        width: config.bars.width(),
        height: config.bars.height(),
    };
    let size = i32::try_from(frame.bytes.len()).map_err(too_large)?;
    let stride = i32::try_from(frame.stride).map_err(too_large)?;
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

/// One frame as the camera sends it.
pub(super) struct Frame {
    pub(super) bytes: Vec<u8>,
    /// The length of a row in bytes, or 0 for a JPEG.
    pub(super) stride: usize,
}

impl Frame {
    /// The colour bars of `config` in its format.
    pub(super) fn new(config: &CameraConfig) -> Result<Self, CameraError> {
        let bars = config.bars;
        Ok(match config.format {
            CameraFormat::Bgra => {
                let mut bytes = vec![0; bars.len()];
                bars.fill_bgra(&mut bytes);
                Self {
                    bytes,
                    stride: bars.stride(),
                }
            }
            CameraFormat::Mjpeg => Self {
                bytes: bars.jpeg()?,
                stride: 0,
            },
        })
    }
}

fn serialize(object: Object) -> Result<Vec<u8>, CameraError> {
    let (cursor, _) = PodSerializer::serialize(Cursor::new(Vec::new()), &Value::Object(object))?;
    Ok(cursor.into_inner())
}
