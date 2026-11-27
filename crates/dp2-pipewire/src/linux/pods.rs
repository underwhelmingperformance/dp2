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

use crate::{PipeWireError, PipeWireSinkConfig, RateOffer, SpaVideoFormat};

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
    let preferred = VideoFormat::from(SpaVideoFormat::from(config.format));
    let rect = Rectangle {
        width: config.dimensions.width(),
        height: config.dimensions.height(),
    };
    let rate = Fraction {
        num: config.framerate.numerator(),
        denom: config.framerate.denominator(),
    };

    let mut obj = spa::pod::object!(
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
    );
    obj.properties.push(Property {
        key: spa::sys::SPA_FORMAT_VIDEO_framerate,
        flags: PropertyFlags::empty(),
        value: match config.rate_offer {
            RateOffer::Range => Value::Choice(spa::pod::ChoiceValue::Fraction(spa::utils::Choice(
                spa::utils::ChoiceFlags::empty(),
                spa::utils::ChoiceEnum::Range {
                    default: rate,
                    min: Fraction { num: 0, denom: 1 },
                    max: Fraction { num: 120, denom: 1 },
                },
            ))),
            RateOffer::Exact => Value::Fraction(rate),
        },
    });
    serialize_object(obj)
}

pub(super) fn build_buffers_pod(
    dimensions: Dimensions,
    format: PixelFormat,
    dma_buf: bool,
) -> Result<Vec<u8>, PipeWireError> {
    let too_large = |_| PipeWireError::FrameTooLarge {
        width: dimensions.width(),
        height: dimensions.height(),
    };
    let stride = i32::try_from((dimensions.width() as usize) * format.bytes_per_pixel())
        .map_err(too_large)?;
    let size = i32::try_from((dimensions.height() as usize) * usize::try_from(stride).unwrap_or(0))
        .map_err(too_large)?;

    let mut data_types = (1u32 << spa::sys::SPA_DATA_MemPtr) | (1u32 << spa::sys::SPA_DATA_MemFd);
    if dma_buf {
        data_types |= 1u32 << spa::sys::SPA_DATA_DmaBuf;
    }
    let data_types = i32::try_from(data_types).unwrap_or(1);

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

/// Builds the `SPA_PARAM_Buffers` param that a capture stream sends once its
/// format is negotiated. It accepts the buffer types that the stream can map
/// into memory, so the camera allocates buffers that the stream can read.
pub(super) fn build_capture_buffers_pod(dma_buf: bool) -> Result<Vec<u8>, PipeWireError> {
    let mapped = (1u32 << spa::sys::SPA_DATA_MemPtr) | (1u32 << spa::sys::SPA_DATA_MemFd);
    let dma_bufs = if dma_buf {
        1u32 << spa::sys::SPA_DATA_DmaBuf
    } else {
        0
    };
    let data_types = i32::try_from(mapped | dma_bufs).unwrap_or(1);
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
                        max: 16,
                    },
                ))),
            },
            Property {
                key: spa::sys::SPA_PARAM_BUFFERS_blocks,
                flags: PropertyFlags::empty(),
                value: Value::Int(1),
            },
            Property {
                key: spa::sys::SPA_PARAM_BUFFERS_dataType,
                flags: PropertyFlags::empty(),
                value: Value::Choice(spa::pod::ChoiceValue::Int(spa::utils::Choice(
                    spa::utils::ChoiceFlags::empty(),
                    spa::utils::ChoiceEnum::Flags {
                        default: data_types,
                        flags: Vec::new(),
                    },
                ))),
            },
        ],
    };

    serialize_object(obj)
}

fn serialize_object(obj: Object) -> Result<Vec<u8>, PipeWireError> {
    let (cursor, _) = PodSerializer::serialize(Cursor::new(Vec::new()), &Value::Object(obj))
        .map_err(PipeWireError::PodSerialize)?;
    Ok(cursor.into_inner())
}

#[cfg(test)]
mod tests {
    use dp2_core::FrameRate;
    use pretty_assertions::assert_eq;
    use rstest::rstest;
    use spa::{
        pod::{ChoiceValue, deserialize::PodDeserializer},
        utils::{Choice, ChoiceEnum, ChoiceFlags},
    };

    use super::*;

    #[rstest]
    #[case::range(
        RateOffer::Range,
        Value::Choice(ChoiceValue::Fraction(Choice(
            ChoiceFlags::empty(),
            ChoiceEnum::Range {
                default: Fraction { num: 25, denom: 1 },
                min: Fraction { num: 0, denom: 1 },
                max: Fraction { num: 120, denom: 1 },
            },
        )))
    )]
    #[case::exact(RateOffer::Exact, Value::Fraction(Fraction { num: 25, denom: 1 }))]
    fn the_sink_offers_its_frame_rate_as_configured(
        #[case] rate_offer: RateOffer,
        #[case] expected: Value,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut config = PipeWireSinkConfig::new("dp2-test", "Test", Dimensions::new(4, 2)?);
        config.framerate = FrameRate::new(25, 1).ok_or("25 fps is a valid rate")?;
        config.rate_offer = rate_offer;
        let bytes = build_sink_format_pod(&config)?;

        let (_, value) =
            PodDeserializer::deserialize_any_from(&bytes).expect("the format is a valid pod");
        let Value::Object(object) = value else {
            panic!("the format is not an object");
        };
        let framerate = object
            .properties
            .into_iter()
            .find(|property| property.key == spa::sys::SPA_FORMAT_VIDEO_framerate)
            .map(|property| property.value);

        assert_eq!(framerate, Some(expected));
        Ok(())
    }

    #[rstest]
    #[case::mapped(false, (1 << spa::sys::SPA_DATA_MemPtr) | (1 << spa::sys::SPA_DATA_MemFd))]
    #[case::dma_buf(
        true,
        (1 << spa::sys::SPA_DATA_MemPtr)
            | (1 << spa::sys::SPA_DATA_MemFd)
            | (1 << spa::sys::SPA_DATA_DmaBuf)
    )]
    fn the_capture_accepts_the_buffers_that_its_importer_reads(
        #[case] dma_buf: bool,
        #[case] data_types: i32,
    ) -> Result<(), PipeWireError> {
        let bytes = build_capture_buffers_pod(dma_buf)?;

        let (_, value) = PodDeserializer::deserialize_any_from(&bytes)
            .expect("the buffer params are a valid pod");

        let int_choice =
            |choice| Value::Choice(ChoiceValue::Int(Choice(ChoiceFlags::empty(), choice)));
        let property = |key, value| Property {
            key,
            flags: PropertyFlags::empty(),
            value,
        };
        assert_eq!(
            value,
            Value::Object(Object {
                type_: spa::sys::SPA_TYPE_OBJECT_ParamBuffers,
                id: spa::sys::SPA_PARAM_Buffers,
                properties: vec![
                    property(
                        spa::sys::SPA_PARAM_BUFFERS_buffers,
                        int_choice(ChoiceEnum::Range {
                            default: 4,
                            min: 2,
                            max: 16,
                        }),
                    ),
                    property(spa::sys::SPA_PARAM_BUFFERS_blocks, Value::Int(1)),
                    property(
                        spa::sys::SPA_PARAM_BUFFERS_dataType,
                        int_choice(ChoiceEnum::Flags {
                            default: data_types,
                            flags: Vec::new(),
                        }),
                    ),
                ],
            })
        );
        Ok(())
    }
}
