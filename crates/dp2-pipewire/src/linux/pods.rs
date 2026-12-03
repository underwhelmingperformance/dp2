// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::io::Cursor;

use dp2_core::{CaptureFormat, Dimensions, FrameRate, PixelFormat, YuvMatrix, YuvRange};
use pipewire::spa;
use spa::{
    param::{
        ParamType,
        format::{FormatProperties, MediaSubtype, MediaType},
        video::VideoFormat,
    },
    pod::{
        ChoiceValue, Object, Property, PropertyFlags, Value, deserialize::PodDeserializer,
        serialize::PodSerializer,
    },
    utils::{Choice, ChoiceEnum, Fraction, Rectangle, SpaTypes},
};

use crate::{EncodedBuffer, PipeWireError, PipeWireSinkConfig, RateOffer, SpaVideoFormat};

// AMD's GFX9–GFX11 EGL driver requires this byte alignment for linear RGB
// DMA-BUFs.
const DMA_BUF_PITCH_ALIGNMENT: usize = 256;

/// The raw layouts that the capture stream offers, in order of preference.
const CAPTURE_LAYOUTS: [VideoFormat; 9] = [
    VideoFormat::NV12,
    VideoFormat::YUY2,
    VideoFormat::I420,
    VideoFormat::RGBA,
    VideoFormat::RGBx,
    VideoFormat::BGRA,
    VideoFormat::BGRx,
    VideoFormat::RGB,
    VideoFormat::BGR,
];

/// The capture stream's format offers: one for each raw layout in
/// [`CAPTURE_LAYOUTS`], then Motion JPEG.
///
/// When PipeWire links a camera, it first tries each offer with every choice
/// replaced by its default, here 640x480 at 30 frames per second, and takes the
/// first offer that the camera matches. Only if none matches does it try the
/// offers again with their full ranges. A choice of layouts in one offer would
/// therefore collapse to a single default layout. With one offer per layout,
/// the camera sends JPEG frames only when it has no raw layout at the default
/// size and rate.
pub(super) fn build_capture_format_pods(
    mode: Option<VideoMode>,
) -> Result<Vec<Vec<u8>>, PipeWireError> {
    let size = mode.map_or_else(capture_size, |mode| {
        spa::pod::property!(FormatProperties::VideoSize, Rectangle, mode.size())
    });
    let rate = mode
        .and_then(VideoMode::fraction)
        .map_or_else(capture_framerate, |rate| {
            spa::pod::property!(FormatProperties::VideoFramerate, Fraction, rate)
        });
    let mut pods = CAPTURE_LAYOUTS
        .into_iter()
        .map(|layout| {
            serialize_object(spa::pod::object!(
                SpaTypes::ObjectParamFormat,
                ParamType::EnumFormat,
                spa::pod::property!(FormatProperties::MediaType, Id, MediaType::Video),
                spa::pod::property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
                spa::pod::property!(FormatProperties::VideoFormat, Id, layout),
                size.clone(),
                rate.clone(),
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    pods.push(serialize_object(spa::pod::object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        spa::pod::property!(FormatProperties::MediaType, Id, MediaType::Video),
        spa::pod::property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Mjpg),
        size,
        rate,
    ))?);
    Ok(pods)
}

fn capture_size() -> Property {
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
    )
}

fn capture_framerate() -> Property {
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
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct VideoMode {
    pub(super) dimensions: Dimensions,
    pub(super) rate: Option<FrameRate>,
}

impl VideoMode {
    fn size(self) -> Rectangle {
        Rectangle {
            width: self.dimensions.width(),
            height: self.dimensions.height(),
        }
    }

    fn fraction(self) -> Option<Fraction> {
        self.rate.map(|rate| Fraction {
            num: rate.numerator(),
            denom: rate.denominator(),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct CameraModeOffer {
    size: Property,
    rate: Option<Property>,
}

impl CameraModeOffer {
    pub(super) fn parse(bytes: &[u8]) -> Option<Self> {
        let (_, Value::Object(object)) = PodDeserializer::deserialize_any_from(bytes).ok()? else {
            return None;
        };
        let find = |key| {
            object
                .properties
                .iter()
                .find(|property| property.key == key)
        };
        let id = |key| match fixed(&find(key)?.value) {
            Value::Id(id) => Some(id.0),
            _ => None,
        };
        if id(spa::sys::SPA_FORMAT_mediaType)? != MediaType::Video.as_raw() {
            return None;
        }
        let subtype = id(spa::sys::SPA_FORMAT_mediaSubtype)?;
        if subtype == MediaSubtype::Raw.as_raw() {
            match &find(spa::sys::SPA_FORMAT_VIDEO_format)?.value {
                Value::Choice(ChoiceValue::Id(Choice(
                    _,
                    ChoiceEnum::Enum {
                        default,
                        alternatives,
                    },
                ))) if std::iter::once(default)
                    .chain(alternatives)
                    .any(|id| CAPTURE_LAYOUTS.contains(&VideoFormat::from_raw(id.0))) => {}
                value => match fixed(value) {
                    Value::Id(id) if CAPTURE_LAYOUTS.contains(&VideoFormat::from_raw(id.0)) => {}
                    _ => return None,
                },
            }
        } else if subtype != MediaSubtype::Mjpg.as_raw() {
            return None;
        }
        let size = find(spa::sys::SPA_FORMAT_VIDEO_size)?.clone();
        let rate = find(spa::sys::SPA_FORMAT_VIDEO_framerate).cloned();
        Some(Self { size, rate })
    }

    pub(super) fn preferred(&self) -> Option<VideoMode> {
        let size = match &self.size.value {
            Value::Rectangle(size) => *size,
            Value::Choice(ChoiceValue::Rectangle(Choice(_, values))) => default_choice(values),
            _ => return None,
        };
        let rate = match self.rate.as_ref().map(|property| &property.value) {
            Some(Value::Fraction(rate)) => Some(*rate),
            Some(Value::Choice(ChoiceValue::Fraction(Choice(_, values)))) => {
                Some(default_choice(values))
            }
            _ => None,
        };
        Some(VideoMode {
            dimensions: Dimensions::new(size.width, size.height).ok()?,
            rate: rate.and_then(|rate| FrameRate::new(rate.num, rate.denom)),
        })
    }

    pub(super) fn build_output_pods(
        config: &PipeWireSinkConfig,
        offers: &[Self],
    ) -> Result<Vec<Vec<u8>>, PipeWireError> {
        if offers.is_empty() {
            return Ok(vec![build_sink_format_pod(config, OutputFormat::Camera)?]);
        }
        offers
            .iter()
            .map(|offer| {
                let mut object = sink_format(config, OutputFormat::Camera);
                object.properties.retain(|property| {
                    property.key != FormatProperties::VideoSize.as_raw()
                        && property.key != FormatProperties::VideoFramerate.as_raw()
                });
                object.properties.push(offer.size.clone());
                object.properties.extend(offer.rate.clone());
                serialize_object(object)
            })
            .collect()
    }
}

fn default_choice<T: spa::pod::CanonicalFixedSizedPod + Copy>(choice: &ChoiceEnum<T>) -> T {
    match choice {
        ChoiceEnum::None(default)
        | ChoiceEnum::Range { default, .. }
        | ChoiceEnum::Step { default, .. }
        | ChoiceEnum::Enum { default, .. }
        | ChoiceEnum::Flags { default, .. } => *default,
    }
}

/// The video format that a capture stream negotiated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CaptureVideo {
    pub(super) format: CaptureFormat,
    pub(super) dimensions: Dimensions,
    /// The nominal frame rate, or `None` for a variable rate.
    pub(super) rate: Option<FrameRate>,
    pub(super) yuv_matrix: YuvMatrix,
    pub(super) yuv_range: YuvRange,
}

/// Reads the negotiated format `bytes`. Returns `None` for a format that the
/// capture stream did not offer.
pub(super) fn parse_capture_format(bytes: &[u8]) -> Option<CaptureVideo> {
    let (_, Value::Object(object)) = PodDeserializer::deserialize_any_from(bytes).ok()? else {
        return None;
    };
    let property = |key| {
        object
            .properties
            .iter()
            .find(|property| property.key == key)
            .map(|property| fixed(&property.value))
    };
    let id = |key| match property(key) {
        Some(Value::Id(id)) => Some(id.0),
        _ => None,
    };
    if id(spa::sys::SPA_FORMAT_mediaType)? != MediaType::Video.as_raw() {
        return None;
    }
    let subtype = id(spa::sys::SPA_FORMAT_mediaSubtype)?;
    let format = if subtype == MediaSubtype::Raw.as_raw() {
        let layout = VideoFormat::from_raw(id(spa::sys::SPA_FORMAT_VIDEO_format)?);
        CaptureFormat::from(SpaVideoFormat::try_from(layout).ok()?)
    } else if subtype == MediaSubtype::Mjpg.as_raw() {
        CaptureFormat::Mjpeg
    } else {
        return None;
    };
    let Some(Value::Rectangle(size)) = property(spa::sys::SPA_FORMAT_VIDEO_size) else {
        return None;
    };
    let rate = match property(spa::sys::SPA_FORMAT_VIDEO_framerate) {
        Some(Value::Fraction(rate)) => FrameRate::new(rate.num, rate.denom),
        _ => None,
    };
    let yuv_matrix = match id(spa::sys::SPA_FORMAT_VIDEO_colorMatrix) {
        Some(spa::sys::SPA_VIDEO_COLOR_MATRIX_BT709) if format != CaptureFormat::Mjpeg => {
            YuvMatrix::Bt709
        }
        _ => YuvMatrix::Bt601,
    };
    let yuv_range = match id(spa::sys::SPA_FORMAT_VIDEO_colorRange) {
        Some(spa::sys::SPA_VIDEO_COLOR_RANGE_0_255) if format != CaptureFormat::Mjpeg => {
            YuvRange::Full
        }
        _ => YuvRange::Limited,
    };
    Some(CaptureVideo {
        format,
        dimensions: Dimensions::new(size.width, size.height).ok()?,
        rate,
        yuv_matrix,
        yuv_range,
    })
}

/// `value` itself, or the value of a choice of type `None`, which is how
/// PipeWire sends a value that it fixated from a choice.
fn fixed(value: &Value) -> Value {
    match value {
        Value::Choice(ChoiceValue::Id(Choice(_, ChoiceEnum::None(id)))) => Value::Id(*id),
        Value::Choice(ChoiceValue::Rectangle(Choice(_, ChoiceEnum::None(size)))) => {
            Value::Rectangle(*size)
        }
        Value::Choice(ChoiceValue::Fraction(Choice(_, ChoiceEnum::None(rate)))) => {
            Value::Fraction(*rate)
        }
        other => other.clone(),
    }
}

pub(super) fn build_sink_format_pod(
    config: &PipeWireSinkConfig,
    format: OutputFormat,
) -> Result<Vec<u8>, PipeWireError> {
    serialize_object(sink_format(config, format))
}

fn sink_format(config: &PipeWireSinkConfig, format: OutputFormat) -> Object {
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
    if format == OutputFormat::PreviewDmaBuf {
        obj.properties.push(Property {
            key: FormatProperties::VideoModifier.as_raw(),
            flags: PropertyFlags::MANDATORY,
            value: Value::Long(0),
        });
    }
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
    obj
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputFormat {
    Camera,
    PreviewMemFd,
    PreviewDmaBuf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputBufferTypes {
    SharedMemory,
    DmaBuf,
    Either,
}

pub(super) fn build_buffers_pod(
    dimensions: Dimensions,
    format: PixelFormat,
    buffers: OutputBufferTypes,
) -> Result<(Vec<u8>, EncodedBuffer), PipeWireError> {
    let alignment = match buffers {
        OutputBufferTypes::SharedMemory => 1,
        OutputBufferTypes::DmaBuf | OutputBufferTypes::Either => DMA_BUF_PITCH_ALIGNMENT,
    };
    let layout = EncodedBuffer::layout(dimensions, format, alignment)?;
    let too_large = |_| PipeWireError::FrameTooLarge {
        width: dimensions.width(),
        height: dimensions.height(),
    };
    let stride = i32::try_from(layout.stride).map_err(too_large)?;
    let size = i32::try_from(layout.size).map_err(too_large)?;

    let shared = (1i32 << spa::sys::SPA_DATA_MemPtr) | (1i32 << spa::sys::SPA_DATA_MemFd);
    let dma_buf = 1i32 << spa::sys::SPA_DATA_DmaBuf;
    let data_types = match buffers {
        OutputBufferTypes::SharedMemory => shared,
        OutputBufferTypes::DmaBuf => dma_buf,
        OutputBufferTypes::Either => shared | dma_buf,
    };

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

    Ok((serialize_object(obj)?, layout))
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
    use pretty_assertions::assert_eq;
    use rstest::rstest;
    use spa::{pod::CanonicalFixedSizedPod, utils::ChoiceFlags};

    use super::*;

    #[rstest]
    #[case::preview(OutputBufferTypes::DmaBuf, PixelFormat::Rgba8, 288, 1280)]
    #[case::camera(OutputBufferTypes::Either, PixelFormat::Bgra8, 300, 1280)]
    #[case::aligned(OutputBufferTypes::Either, PixelFormat::Rgba8, 640, 2560)]
    #[case::rgb(OutputBufferTypes::DmaBuf, PixelFormat::Rgb8, 301, 1024)]
    #[case::memfd(OutputBufferTypes::SharedMemory, PixelFormat::Rgba8, 288, 1152)]
    fn output_buffers_advertise_their_row_layout(
        #[case] buffers: OutputBufferTypes,
        #[case] format: PixelFormat,
        #[case] width: u32,
        #[case] stride: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (bytes, _) = build_buffers_pod(Dimensions::new(width, 3)?, format, buffers)?;
        let (_, value) = PodDeserializer::deserialize_any_from(&bytes)
            .expect("the output buffer parameters form a valid pod");
        let Value::Object(object) = value else {
            return Err("expected an output buffer parameter object".into());
        };
        let layout: Vec<_> = object
            .properties
            .into_iter()
            .filter(|property| {
                matches!(
                    property.key,
                    spa::sys::SPA_PARAM_BUFFERS_size | spa::sys::SPA_PARAM_BUFFERS_stride
                )
            })
            .map(|property| property.value)
            .collect();
        assert_eq!(layout, vec![Value::Int(stride * 3), Value::Int(stride)]);
        Ok(())
    }

    /// `value` as a choice of type `None`, which is how PipeWire sends a
    /// value that it fixated from a choice.
    fn fixated(value: Value) -> Value {
        fn none<T: CanonicalFixedSizedPod>(value: T) -> Choice<T> {
            Choice(ChoiceFlags::empty(), ChoiceEnum::None(value))
        }
        match value {
            Value::Id(id) => Value::Choice(ChoiceValue::Id(none(id))),
            Value::Rectangle(size) => Value::Choice(ChoiceValue::Rectangle(none(size))),
            Value::Fraction(rate) => Value::Choice(ChoiceValue::Fraction(none(rate))),
            other => other,
        }
    }

    /// The media subtype and pixel layout of each format pod in `pods`.
    fn offers(pods: &[Vec<u8>]) -> Vec<(Option<Value>, Option<Value>)> {
        pods.iter()
            .map(|bytes| {
                let (_, value) = PodDeserializer::deserialize_any_from(bytes)
                    .expect("the format is a valid pod");
                let Value::Object(object) = value else {
                    return (None, None);
                };
                let property = |key| {
                    object
                        .properties
                        .iter()
                        .find(|property| property.key == key)
                        .map(|property| property.value.clone())
                };
                (
                    property(spa::sys::SPA_FORMAT_mediaSubtype),
                    property(spa::sys::SPA_FORMAT_VIDEO_format),
                )
            })
            .collect()
    }

    #[rstest]
    #[case(Dimensions::new(1280, 720)?, FrameRate::new(30000, 1001))]
    #[case(Dimensions::new(640, 480)?, FrameRate::new(25, 1))]
    fn camera_mode_is_advertised_to_the_reader_and_requested_from_capture(
        #[case] dimensions: Dimensions,
        #[case] rate: Option<FrameRate>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mode = VideoMode { dimensions, rate };
        let config = PipeWireSinkConfig::new("camera", "Camera", Dimensions::new(1, 1)?);
        let capture = build_capture_format_pods(Some(mode))?;
        let offers = capture
            .iter()
            .map(|bytes| CameraModeOffer::parse(bytes).expect("the format is supported"))
            .collect::<Vec<_>>();
        let output = CameraModeOffer::build_output_pods(&config, &offers[..1])?;
        let forwarded = CameraModeOffer::parse(&output[0]).expect("the output is raw video");

        assert_eq!(
            (
                offers
                    .iter()
                    .map(CameraModeOffer::preferred)
                    .collect::<Vec<_>>(),
                forwarded
            ),
            (vec![Some(mode); 10], offers[0].clone())
        );
        Ok(())
    }

    #[test]
    fn the_capture_offers_each_raw_layout_and_then_mjpeg() -> Result<(), PipeWireError> {
        let pods = build_capture_format_pods(None)?;

        let id = |raw| Some(Value::Id(spa::utils::Id(raw)));
        let raw = |layout: VideoFormat| (id(MediaSubtype::Raw.as_raw()), id(layout.as_raw()));
        assert_eq!(
            offers(&pods),
            vec![
                raw(VideoFormat::NV12),
                raw(VideoFormat::YUY2),
                raw(VideoFormat::I420),
                raw(VideoFormat::RGBA),
                raw(VideoFormat::RGBx),
                raw(VideoFormat::BGRA),
                raw(VideoFormat::BGRx),
                raw(VideoFormat::RGB),
                raw(VideoFormat::BGR),
                (id(MediaSubtype::Mjpg.as_raw()), None),
            ]
        );
        Ok(())
    }

    #[rstest]
    #[case::memfd(OutputFormat::PreviewMemFd)]
    #[case::dma_buf(OutputFormat::PreviewDmaBuf)]
    fn previews_offer_the_formats_they_can_pack(
        #[case] offer: OutputFormat,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let config = PipeWireSinkConfig::new("dp2-test", "Test", Dimensions::new(4, 2)?);
        let pod = build_sink_format_pod(&config, offer)?;
        let id = |format: VideoFormat| spa::utils::Id(format.as_raw());
        let layouts = Value::Choice(ChoiceValue::Id(Choice(
            ChoiceFlags::empty(),
            ChoiceEnum::Enum {
                default: id(VideoFormat::RGBA),
                alternatives: [
                    VideoFormat::RGBA,
                    VideoFormat::BGRA,
                    VideoFormat::RGB,
                    VideoFormat::BGR,
                ]
                .map(id)
                .to_vec(),
            },
        )));

        assert_eq!(
            offers(&[pod]),
            vec![(
                Some(Value::Id(spa::utils::Id(MediaSubtype::Raw.as_raw()))),
                Some(layouts),
            )],
        );
        Ok(())
    }

    #[rstest]
    #[case::raw(
        MediaSubtype::Raw,
        Some(VideoFormat::YUY2),
        CaptureFormat::Yuy2,
        YuvMatrix::Bt709,
        None,
        YuvRange::Limited
    )]
    #[case::full_range(
        MediaSubtype::Raw,
        Some(VideoFormat::NV12),
        CaptureFormat::Nv12,
        YuvMatrix::Bt709,
        Some(spa::sys::SPA_VIDEO_COLOR_RANGE_0_255),
        YuvRange::Full
    )]
    #[case::mjpeg(
        MediaSubtype::Mjpg,
        None,
        CaptureFormat::Mjpeg,
        YuvMatrix::Bt601,
        Some(spa::sys::SPA_VIDEO_COLOR_RANGE_0_255),
        YuvRange::Limited
    )]
    fn negotiated_capture_formats_are_read(
        #[case] subtype: MediaSubtype,
        #[case] video_format: Option<VideoFormat>,
        #[case] expected: CaptureFormat,
        #[case] yuv_matrix: YuvMatrix,
        #[case] color_range: Option<u32>,
        #[case] yuv_range: YuvRange,
        #[values(false, true)] fixated_choices: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut properties = vec![
            Property::new(
                spa::sys::SPA_FORMAT_mediaType,
                Value::Id(spa::utils::Id(MediaType::Video.as_raw())),
            ),
            Property::new(
                spa::sys::SPA_FORMAT_mediaSubtype,
                Value::Id(spa::utils::Id(subtype.as_raw())),
            ),
            Property::new(
                spa::sys::SPA_FORMAT_VIDEO_size,
                Value::Rectangle(Rectangle {
                    width: 1280,
                    height: 720,
                }),
            ),
            Property::new(
                spa::sys::SPA_FORMAT_VIDEO_framerate,
                Value::Fraction(Fraction { num: 30, denom: 1 }),
            ),
            Property::new(
                spa::sys::SPA_FORMAT_VIDEO_colorMatrix,
                Value::Id(spa::utils::Id(spa::sys::SPA_VIDEO_COLOR_MATRIX_BT709)),
            ),
        ];
        if let Some(video_format) = video_format {
            properties.push(Property::new(
                spa::sys::SPA_FORMAT_VIDEO_format,
                Value::Id(spa::utils::Id(video_format.as_raw())),
            ));
        }
        if let Some(color_range) = color_range {
            properties.push(Property::new(
                spa::sys::SPA_FORMAT_VIDEO_colorRange,
                Value::Id(spa::utils::Id(color_range)),
            ));
        }
        if fixated_choices {
            for property in &mut properties {
                property.value = fixated(property.value.clone());
            }
        }
        let bytes = serialize_object(Object {
            type_: SpaTypes::ObjectParamFormat.as_raw(),
            id: ParamType::Format.as_raw(),
            properties,
        })?;

        assert_eq!(
            parse_capture_format(&bytes),
            Some(CaptureVideo {
                format: expected,
                dimensions: Dimensions::new(1280, 720)?,
                rate: FrameRate::new(30, 1),
                yuv_matrix,
                yuv_range,
            })
        );
        Ok(())
    }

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
        let bytes = build_sink_format_pod(&config, OutputFormat::Camera)?;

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
