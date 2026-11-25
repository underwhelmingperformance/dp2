// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::io::Cursor;

use dp2_core::{Dimensions, PixelFormat};
use pipewire::spa;
use spa::{
    param::{
        ParamType,
        format::{FormatProperties, MediaSubtype, MediaType},
        video::VideoFormat,
    },
    pod::{Object, Property, PropertyFlags, Value, serialize::PodSerializer},
    utils::{Fraction, Rectangle, SpaTypes},
};

use crate::{PipeWireError, PipeWireSinkConfig, SpaVideoFormat};

pub(super) fn build_capture_format_pod() -> Result<Vec<u8>, PipeWireError> {
    let obj = spa::pod::object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        spa::pod::property!(FormatProperties::MediaType, Id, MediaType::Video),
        spa::pod::property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
        spa::pod::property!(
            FormatProperties::VideoFormat,
            Choice,
            Enum,
            Id,
            VideoFormat::RGBA,
            VideoFormat::RGBA,
            VideoFormat::RGBx,
            VideoFormat::BGRA,
            VideoFormat::BGRx,
            VideoFormat::RGB,
            VideoFormat::BGR,
            VideoFormat::YUY2,
            VideoFormat::NV12,
            VideoFormat::I420,
        ),
        spa::pod::property!(
            FormatProperties::VideoSize,
            Choice,
            Range,
            Rectangle,
            Rectangle {
                width: 640,
                height: 480
            },
            Rectangle {
                width: 1,
                height: 1
            },
            Rectangle {
                width: 4096,
                height: 4096
            }
        ),
        spa::pod::property!(
            FormatProperties::VideoFramerate,
            Choice,
            Range,
            Fraction,
            Fraction { num: 30, denom: 1 },
            Fraction { num: 0, denom: 1 },
            Fraction {
                num: 1000,
                denom: 1
            }
        ),
    );
    serialize_object(obj)
}

pub(super) fn build_sink_format_pod(config: &PipeWireSinkConfig) -> Result<Vec<u8>, PipeWireError> {
    let preferred = pixel_format_to_pw(config.format);
    let rect = Rectangle {
        width: config.dimensions.width(),
        height: config.dimensions.height(),
    };
    let rate = Fraction {
        num: config.framerate_num,
        denom: config.framerate_denom.max(1),
    };

    let obj = spa::pod::object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        spa::pod::property!(FormatProperties::MediaType, Id, MediaType::Video),
        spa::pod::property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
        spa::pod::property!(
            FormatProperties::VideoFormat,
            Choice,
            Enum,
            Id,
            preferred,
            VideoFormat::RGBA,
            VideoFormat::BGRA,
            VideoFormat::RGB,
            VideoFormat::BGR,
        ),
        spa::pod::property!(FormatProperties::VideoSize, Rectangle, rect),
        spa::pod::property!(
            FormatProperties::VideoFramerate,
            Choice,
            Range,
            Fraction,
            rate,
            Fraction { num: 0, denom: 1 },
            Fraction { num: 120, denom: 1 }
        ),
    );
    serialize_object(obj)
}

pub(super) fn build_buffers_pod(
    dimensions: Dimensions,
    format: PixelFormat,
) -> Result<Vec<u8>, PipeWireError> {
    let stride = i32::try_from((dimensions.width() as usize) * format.bytes_per_pixel())
        .map_err(|_| PipeWireError::Pod("stride overflow".into()))?;
    let size = i32::try_from((dimensions.height() as usize) * usize::try_from(stride).unwrap_or(0))
        .map_err(|_| PipeWireError::Pod("buffer size overflow".into()))?;

    let data_types =
        i32::try_from((1u32 << spa::sys::SPA_DATA_MemPtr) | (1u32 << spa::sys::SPA_DATA_MemFd))
            .unwrap_or(1);

    let obj = Object {
        type_: spa::sys::SPA_TYPE_OBJECT_ParamBuffers,
        id: spa::sys::SPA_PARAM_Buffers,
        properties: vec![
            Property {
                key: spa::sys::SPA_PARAM_BUFFERS_buffers,
                flags: PropertyFlags::empty(),
                value: Value::Choice(spa::pod::ChoiceValue::Int(spa::utils::Choice(
                    spa::utils::ChoiceFlags::empty(),
                    spa::utils::ChoiceEnum::Range {
                        default: 4,
                        min: 2,
                        max: 8,
                    },
                ))),
            },
            Property {
                key: spa::sys::SPA_PARAM_BUFFERS_blocks,
                flags: PropertyFlags::empty(),
                value: Value::Int(1),
            },
            Property {
                key: spa::sys::SPA_PARAM_BUFFERS_size,
                flags: PropertyFlags::empty(),
                value: Value::Int(size),
            },
            Property {
                key: spa::sys::SPA_PARAM_BUFFERS_stride,
                flags: PropertyFlags::empty(),
                value: Value::Int(stride),
            },
            Property {
                key: spa::sys::SPA_PARAM_BUFFERS_dataType,
                flags: PropertyFlags::empty(),
                value: Value::Int(data_types),
            },
        ],
    };

    serialize_object(obj)
}

pub(super) fn serialize_object(obj: Object) -> Result<Vec<u8>, PipeWireError> {
    let (cursor, _) = PodSerializer::serialize(Cursor::new(Vec::new()), &Value::Object(obj))
        .map_err(|e| PipeWireError::Pod(format!("{e:?}")))?;
    Ok(cursor.into_inner())
}

pub(super) const fn map_pw_video_format(format: VideoFormat) -> Option<SpaVideoFormat> {
    match format {
        VideoFormat::RGBA => Some(SpaVideoFormat::Rgba),
        VideoFormat::RGBx => Some(SpaVideoFormat::Rgbx),
        VideoFormat::BGRA => Some(SpaVideoFormat::Bgra),
        VideoFormat::BGRx => Some(SpaVideoFormat::Bgrx),
        VideoFormat::RGB => Some(SpaVideoFormat::Rgb),
        VideoFormat::BGR => Some(SpaVideoFormat::Bgr),
        VideoFormat::YUY2 => Some(SpaVideoFormat::Yuy2),
        VideoFormat::I420 => Some(SpaVideoFormat::I420),
        VideoFormat::NV12 => Some(SpaVideoFormat::Nv12),
        _ => None,
    }
}

pub(super) const fn map_pw_to_pixel_format(format: VideoFormat) -> Option<PixelFormat> {
    match format {
        VideoFormat::RGBA | VideoFormat::RGBx => Some(PixelFormat::Rgba8),
        VideoFormat::BGRA | VideoFormat::BGRx => Some(PixelFormat::Bgra8),
        VideoFormat::RGB => Some(PixelFormat::Rgb8),
        VideoFormat::BGR => Some(PixelFormat::Bgr8),
        _ => None,
    }
}

pub(super) const fn pixel_format_to_pw(format: PixelFormat) -> VideoFormat {
    match format {
        PixelFormat::Rgba8 => VideoFormat::RGBA,
        PixelFormat::Bgra8 => VideoFormat::BGRA,
        PixelFormat::Rgb8 => VideoFormat::RGB,
        PixelFormat::Bgr8 => VideoFormat::BGR,
    }
}
