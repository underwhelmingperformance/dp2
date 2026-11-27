// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt;

use dp2_core::{ErrorCause, HardwareDecodeError};

/// The class of a Huffman table: one for DC coefficients or one for AC
/// coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HuffmanClass {
    /// A table for the DC coefficient of each block.
    Dc,
    /// A table for the AC coefficients of each block.
    Ac,
}

impl fmt::Display for HuffmanClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Dc => "DC",
            Self::Ac => "AC",
        })
    }
}

/// Why the VA-API decoder did not decode an image.
#[derive(Debug, thiserror::Error)]
pub enum VaapiError {
    /// The image's headers cannot be decoded in hardware.
    #[error("the JPEG headers cannot be decoded in hardware")]
    Jpeg(#[from] JpegError),
    /// The image's chroma subsampling is not one that the decoder writes.
    #[error("JPEG images with sampling factors {factors:?} are not decoded in hardware")]
    UnsupportedSampling {
        /// The horizontal and vertical sampling factors of each component.
        factors: Vec<(u8, u8)>,
    },
    /// The image's size is not the size that the camera negotiated.
    #[error(
        "the JPEG image is {width}x{height}, not {}x{}",
        expected.width(),
        expected.height()
    )]
    WrongSize {
        /// The negotiated size.
        expected: dp2_core::Dimensions,
        /// The image's width.
        width: u16,
        /// The image's height.
        height: u16,
    },
    /// The driver's surfaces do not have the layout that the importer reads:
    /// one linear memory object with the frame's planes in one layer.
    #[error(
        "the driver's surface has {objects} memory objects, {layers} layers and modifier {modifier:#x}"
    )]
    UnsupportedLayout {
        /// The number of memory objects.
        objects: usize,
        /// The number of layers.
        layers: usize,
        /// The DRM format modifier of the first object.
        modifier: u64,
    },
    /// The image is larger than VA-API's buffers can describe.
    #[error("the JPEG image is too large for VA-API")]
    TooLarge,
    /// No VA-API device could be opened.
    #[error("no VA-API device could be opened")]
    NoDevice,
    /// The device has no baseline JPEG decoder.
    #[error("the VA-API device cannot decode baseline JPEG")]
    NoJpegDecoder,
    /// A VA-API call failed.
    #[cfg(target_os = "linux")]
    #[error("a VA-API call failed")]
    Va(#[from] cros_libva::VaError),
    /// The decoder's thread or a file descriptor could not be created.
    #[error("the decoder could not create its thread or a file descriptor")]
    Io(#[from] std::io::Error),
    /// The decoder's thread has stopped.
    #[error("the decoder's thread has stopped")]
    Stopped,
}

impl From<VaapiError> for HardwareDecodeError {
    fn from(error: VaapiError) -> Self {
        match error {
            VaapiError::Jpeg(_)
            | VaapiError::UnsupportedSampling { .. }
            | VaapiError::WrongSize { .. }
            | VaapiError::TooLarge => Self::Unsupported(ErrorCause::new(error)),
            _ => Self::Failed(ErrorCause::new(error)),
        }
    }
}

/// Why the headers of a JPEG image could not be read for hardware decoding.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JpegError {
    /// The data does not start with a start-of-image marker.
    #[error("the data does not start with a JPEG start-of-image marker")]
    NotJpeg,
    /// The data ends inside the segment that starts at `offset`.
    #[error("the data ends inside the segment at byte {offset}")]
    Truncated {
        /// The offset of the segment's marker.
        offset: usize,
    },
    /// The byte at `offset` should start a marker but is not `0xff`.
    #[error("expected a marker at byte {offset}")]
    MarkerExpected {
        /// The offset of the byte.
        offset: usize,
    },
    /// The segment that starts at `offset` has a length that does not match
    /// its contents.
    #[error("the segment at byte {offset} has an invalid length")]
    SegmentLength {
        /// The offset of the segment's marker.
        offset: usize,
    },
    /// The frame is progressive, lossless or arithmetic-coded.
    #[error("frame type {marker:#04x} is not baseline")]
    UnsupportedFrame {
        /// The frame's start-of-frame marker.
        marker: u8,
    },
    /// The samples have a precision other than 8 bits.
    #[error("{bits}-bit samples are not supported")]
    UnsupportedPrecision {
        /// The sample precision in bits.
        bits: u8,
    },
    /// The frame has a zero width or height. A zero height means that the
    /// height follows the first scan in a DNL segment.
    #[error("a {width}x{height} frame is not supported")]
    UnsupportedDimensions {
        /// The frame's width in pixels.
        width: u16,
        /// The frame's height in pixels.
        height: u16,
    },
    /// The frame has no components or more than four.
    #[error("a frame with {count} components is not supported")]
    ComponentCount {
        /// The number of components.
        count: u8,
    },
    /// A component has a sampling factor outside 1 to 4.
    #[error("component {component} has an invalid sampling factor")]
    SamplingFactor {
        /// The component's identifier.
        component: u8,
    },
    /// A quantisation table has 16-bit entries, which baseline JPEG does not
    /// allow.
    #[error("quantisation table {table} has 16-bit entries")]
    QuantisationPrecision {
        /// The table's identifier.
        table: u8,
    },
    /// A quantisation table identifier is greater than 3.
    #[error("quantisation table {table} does not exist")]
    QuantisationTable {
        /// The table's identifier.
        table: u8,
    },
    /// A Huffman table has a class other than DC or AC.
    #[error("Huffman table class {class} does not exist")]
    UnknownHuffmanClass {
        /// The class from the segment.
        class: u8,
    },
    /// A Huffman table identifier is greater than 1, which baseline JPEG does
    /// not allow.
    #[error("{class} Huffman table {table} does not exist")]
    HuffmanTable {
        /// The table's class.
        class: HuffmanClass,
        /// The table's identifier.
        table: u8,
    },
    /// A Huffman table has more values than its class allows: 12 for DC and
    /// 162 for AC.
    #[error("a {class} Huffman table has {count} values")]
    HuffmanValues {
        /// The table's class.
        class: HuffmanClass,
        /// The number of values.
        count: usize,
    },
    /// A scan starts before the frame header.
    #[error("the scan starts before the frame header")]
    MissingFrame,
    /// The image ends before its first scan.
    #[error("the image has no scan")]
    MissingScan,
    /// A component refers to a quantisation table that the image does not
    /// define.
    #[error("quantisation table {table} is not defined")]
    UndefinedQuantisationTable {
        /// The table's identifier.
        table: u8,
    },
    /// The scan refers to a component that the frame does not have.
    #[error("the scan refers to unknown component {component}")]
    UnknownComponent {
        /// The component identifier in the scan.
        component: u8,
    },
    /// Two components of the frame have the same identifier.
    #[error("the frame has two components with identifier {component}")]
    DuplicateComponent {
        /// The repeated identifier.
        component: u8,
    },
    /// The scan's components are not the frame's components in the frame's
    /// order.
    #[error("the scan's components are not in the frame's order")]
    ScanOrder,
    /// A Huffman table has more codes of some length than codes of that
    /// length can number.
    #[error("a {class} Huffman table has more codes than its code lengths allow")]
    HuffmanCodes {
        /// The table's class.
        class: HuffmanClass,
    },
    /// A Huffman table has a value that baseline JPEG does not use: a DC
    /// category above 11, or an AC coefficient size above 10.
    #[error("a {class} Huffman table has value {value:#04x}")]
    HuffmanValue {
        /// The table's class.
        class: HuffmanClass,
        /// The value.
        value: u8,
    },
    /// The scan does not end with an end-of-image marker, so the image is
    /// cut short or has more than one scan.
    #[error("the scan does not end with an end-of-image marker")]
    MissingEnd,
    /// The first scan does not contain every component of the frame, so the
    /// image has several scans.
    #[error("the first scan does not contain every component")]
    PartialScan,
    /// The scan's spectral selection or successive approximation is not that
    /// of a baseline scan.
    #[error("the scan is not a baseline scan")]
    UnsupportedScan,
}
