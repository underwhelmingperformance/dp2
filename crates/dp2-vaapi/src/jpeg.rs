// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::Range;

use crate::error::{HuffmanClass, JpegError};

/// The headers of a baseline JPEG image, as VA-API's JPEG decoder takes them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JpegHeaders {
    pub(crate) frame: Frame,
    /// The quantisation tables by identifier, in zig-zag order.
    pub(crate) quantisation: [Option<[u8; 64]>; 4],
    /// The Huffman tables by identifier. Tables that the image does not
    /// define are the example tables from Annex K of the JPEG standard,
    /// which Motion JPEG cameras use without sending them.
    pub(crate) huffman: [HuffmanTables; 2],
    pub(crate) scan: Scan,
    /// The number of MCUs between restart markers, or zero for none.
    pub(crate) restart_interval: u16,
}

/// A baseline frame header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Frame {
    pub(crate) width: u16,
    pub(crate) height: u16,
    pub(crate) components: Vec<FrameComponent>,
}

/// One component of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameComponent {
    pub(crate) id: u8,
    pub(crate) horizontal_sampling: u8,
    pub(crate) vertical_sampling: u8,
    pub(crate) quantisation_table: u8,
}

/// The DC and AC tables with one identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HuffmanTables {
    pub(crate) dc: HuffmanTable<12>,
    pub(crate) ac: HuffmanTable<162>,
}

/// A Huffman table with at most `N` values, padded with zeros.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HuffmanTable<const N: usize> {
    /// The number of codes of each length from 1 to 16 bits.
    pub(crate) counts: [u8; 16],
    pub(crate) values: [u8; N],
}

/// The first scan of an image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Scan {
    pub(crate) components: Vec<ScanComponent>,
    /// The entropy-coded data, including its restart markers.
    pub(crate) data: Range<usize>,
}

/// One component of a scan and its Huffman tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScanComponent {
    pub(crate) id: u8,
    pub(crate) dc_table: u8,
    pub(crate) ac_table: u8,
}

const SOF0: u8 = 0xc0;
const SOF1: u8 = 0xc1;
const DHT: u8 = 0xc4;
const SOI: u8 = 0xd8;
const EOI: u8 = 0xd9;
const SOS: u8 = 0xda;
const DQT: u8 = 0xdb;
const DRI: u8 = 0xdd;
const RESTART: std::ops::RangeInclusive<u8> = 0xd0..=0xd7;

/// The start-of-frame markers of progressive, lossless and arithmetic-coded
/// frames. 0xc4 (DHT), 0xc8 (reserved) and 0xcc (DAC) are not frames.
const UNSUPPORTED_FRAMES: [u8; 11] = [
    0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf,
];

impl JpegHeaders {
    /// Reads the headers of the baseline JPEG image in `bytes`.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, JpegError> {
        if bytes.get(..2) != Some(&[0xff, SOI][..]) {
            return Err(JpegError::NotJpeg);
        }

        let mut frame = None;
        let mut quantisation = [None; 4];
        let mut huffman = HuffmanTables::standard();
        let mut restart_interval = 0;
        let mut offset = 2;
        loop {
            let Some(&byte) = bytes.get(offset) else {
                return Err(JpegError::MissingScan);
            };
            if byte != 0xff {
                return Err(JpegError::MarkerExpected { offset });
            }

            let start = offset;
            while bytes.get(offset) == Some(&0xff) {
                offset += 1;
            }
            let Some(&marker) = bytes.get(offset) else {
                return Err(JpegError::MissingScan);
            };
            offset += 1;
            if marker == EOI {
                return Err(JpegError::MissingScan);
            }
            if marker == SOI || marker == 0x01 || RESTART.contains(&marker) {
                continue;
            }

            let segment = Segment::read(bytes, start, offset)?;
            offset = segment.end;
            match marker {
                SOF0 | SOF1 => frame = Some(Frame::parse(&segment)?),
                marker if UNSUPPORTED_FRAMES.contains(&marker) => {
                    return Err(JpegError::UnsupportedFrame { marker });
                }
                DQT => parse_quantisation(&segment, &mut quantisation)?,
                DHT => parse_huffman(&segment, &mut huffman)?,
                DRI => restart_interval = parse_restart_interval(&segment)?,
                SOS => {
                    let frame = frame.ok_or(JpegError::MissingFrame)?;
                    let components = parse_scan(&segment, &frame)?;
                    for component in &frame.components {
                        let table = component.quantisation_table;
                        if quantisation[usize::from(table)].is_none() {
                            return Err(JpegError::UndefinedQuantisationTable { table });
                        }
                    }
                    return Ok(Self {
                        frame,
                        quantisation,
                        huffman,
                        scan: Scan {
                            components,
                            data: offset..scan_end(bytes, offset)?,
                        },
                        restart_interval,
                    });
                }
                _ => {}
            }
        }
    }

    /// The number of MCUs in the scan.
    pub(crate) fn mcu_count(&self) -> u32 {
        let width = u32::from(self.frame.width);
        let height = u32::from(self.frame.height);
        let components = &self.frame.components;
        let horizontal = components
            .iter()
            .map(|component| u32::from(component.horizontal_sampling))
            .max()
            .unwrap_or(1);
        let vertical = components
            .iter()
            .map(|component| u32::from(component.vertical_sampling))
            .max()
            .unwrap_or(1);

        // A scan of one component has no MCUs of several blocks: each MCU is
        // one 8x8 block of the component at its own resolution.
        let only = match self.scan.components.as_slice() {
            [only] => components.iter().find(|component| component.id == only.id),
            _ => None,
        };
        if let Some(component) = only {
            let component_width =
                (width * u32::from(component.horizontal_sampling)).div_ceil(horizontal);
            let component_height =
                (height * u32::from(component.vertical_sampling)).div_ceil(vertical);
            return component_width.div_ceil(8) * component_height.div_ceil(8);
        }

        width.div_ceil(8 * horizontal) * height.div_ceil(8 * vertical)
    }
}

/// The body of one marker segment.
struct Segment<'b> {
    body: &'b [u8],
    /// The offset of the segment's marker, for errors.
    start: usize,
    /// The offset just after the segment.
    end: usize,
}

impl<'b> Segment<'b> {
    /// Reads the segment whose marker starts at `start` and whose length
    /// field starts at `length_offset`.
    fn read(bytes: &'b [u8], start: usize, length_offset: usize) -> Result<Self, JpegError> {
        let truncated = JpegError::Truncated { offset: start };
        let length = bytes
            .get(length_offset..length_offset + 2)
            .ok_or_else(|| truncated.clone())?;
        let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
        if length < 2 {
            return Err(JpegError::SegmentLength { offset: start });
        }
        let end = length_offset + length;
        let body = bytes.get(length_offset + 2..end).ok_or(truncated)?;
        Ok(Self { body, start, end })
    }

    fn reader(&self) -> Reader<'b> {
        Reader {
            bytes: self.body,
            start: self.start,
        }
    }
}

/// Reads a segment's body from the front. Reading past its end is an error
/// in the segment's length.
struct Reader<'b> {
    bytes: &'b [u8],
    start: usize,
}

impl<'b> Reader<'b> {
    fn take(&mut self, count: usize) -> Result<&'b [u8], JpegError> {
        if self.bytes.len() < count {
            return Err(JpegError::SegmentLength { offset: self.start });
        }
        let (taken, rest) = self.bytes.split_at(count);
        self.bytes = rest;
        Ok(taken)
    }

    fn u8(&mut self) -> Result<u8, JpegError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, JpegError> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    /// Reads a byte as its high and low four bits.
    fn nibbles(&mut self) -> Result<(u8, u8), JpegError> {
        let byte = self.u8()?;
        Ok((byte >> 4, byte & 0x0f))
    }

    fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Checks that the segment has no bytes left.
    fn finish(&self) -> Result<(), JpegError> {
        if self.is_empty() {
            return Ok(());
        }
        Err(JpegError::SegmentLength { offset: self.start })
    }
}

impl Frame {
    fn parse(segment: &Segment<'_>) -> Result<Self, JpegError> {
        let mut reader = segment.reader();
        let bits = reader.u8()?;
        if bits != 8 {
            return Err(JpegError::UnsupportedPrecision { bits });
        }
        let height = reader.u16()?;
        let width = reader.u16()?;
        if width == 0 || height == 0 {
            return Err(JpegError::UnsupportedDimensions { width, height });
        }
        let count = reader.u8()?;
        if !(1..=4).contains(&count) {
            return Err(JpegError::ComponentCount { count });
        }

        let mut components = Vec::with_capacity(usize::from(count));
        for _ in 0..count {
            let id = reader.u8()?;
            let (horizontal_sampling, vertical_sampling) = reader.nibbles()?;
            let quantisation_table = reader.u8()?;
            if !(1..=4).contains(&horizontal_sampling) || !(1..=4).contains(&vertical_sampling) {
                return Err(JpegError::SamplingFactor { component: id });
            }
            if quantisation_table > 3 {
                return Err(JpegError::QuantisationTable {
                    table: quantisation_table,
                });
            }
            if components
                .iter()
                .any(|component: &FrameComponent| component.id == id)
            {
                return Err(JpegError::DuplicateComponent { component: id });
            }
            components.push(FrameComponent {
                id,
                horizontal_sampling,
                vertical_sampling,
                quantisation_table,
            });
        }
        reader.finish()?;
        Ok(Self {
            width,
            height,
            components,
        })
    }
}

fn parse_quantisation(
    segment: &Segment<'_>,
    tables: &mut [Option<[u8; 64]>; 4],
) -> Result<(), JpegError> {
    let mut reader = segment.reader();
    while !reader.is_empty() {
        let (precision, table) = reader.nibbles()?;
        if precision != 0 {
            return Err(JpegError::QuantisationPrecision { table });
        }
        let slot = tables
            .get_mut(usize::from(table))
            .ok_or(JpegError::QuantisationTable { table })?;
        let mut values = [0; 64];
        values.copy_from_slice(reader.take(64)?);
        *slot = Some(values);
    }
    Ok(())
}

fn parse_huffman(segment: &Segment<'_>, tables: &mut [HuffmanTables; 2]) -> Result<(), JpegError> {
    let mut reader = segment.reader();
    while !reader.is_empty() {
        let (class, table) = reader.nibbles()?;
        let class = match class {
            0 => HuffmanClass::Dc,
            1 => HuffmanClass::Ac,
            class => return Err(JpegError::UnknownHuffmanClass { class }),
        };
        let slot = tables
            .get_mut(usize::from(table))
            .ok_or(JpegError::HuffmanTable { class, table })?;
        let mut counts = [0; 16];
        counts.copy_from_slice(reader.take(16)?);
        let count = counts.iter().map(|&count| usize::from(count)).sum();
        match class {
            HuffmanClass::Dc => slot.dc = HuffmanTable::read(counts, &mut reader, count, class)?,
            HuffmanClass::Ac => slot.ac = HuffmanTable::read(counts, &mut reader, count, class)?,
        }
    }
    Ok(())
}

impl<const N: usize> HuffmanTable<N> {
    fn read(
        counts: [u8; 16],
        reader: &mut Reader<'_>,
        count: usize,
        class: HuffmanClass,
    ) -> Result<Self, JpegError> {
        if count > N {
            return Err(JpegError::HuffmanValues { class, count });
        }
        // Each extra bit doubles the codes that are still free, and the codes
        // of each length use some of them.
        let mut free: i32 = 1;
        for &length_count in &counts {
            free = free * 2 - i32::from(length_count);
            if free < 0 {
                return Err(JpegError::HuffmanCodes { class });
            }
        }
        let mut values = [0; N];
        values[..count].copy_from_slice(reader.take(count)?);
        let invalid = values[..count].iter().find(|&&value| match class {
            HuffmanClass::Dc => value > 11,
            HuffmanClass::Ac => value & 0x0f > 10,
        });
        if let Some(&value) = invalid {
            return Err(JpegError::HuffmanValue { class, value });
        }
        Ok(Self { counts, values })
    }

    fn from_spec(counts: [u8; 16], specified: &[u8]) -> Self {
        let mut values = [0; N];
        values[..specified.len()].copy_from_slice(specified);
        Self { counts, values }
    }
}

fn parse_restart_interval(segment: &Segment<'_>) -> Result<u16, JpegError> {
    let mut reader = segment.reader();
    let interval = reader.u16()?;
    reader.finish()?;
    Ok(interval)
}

fn parse_scan(segment: &Segment<'_>, frame: &Frame) -> Result<Vec<ScanComponent>, JpegError> {
    let mut reader = segment.reader();
    let count = reader.u8()?;
    let mut components = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let id = reader.u8()?;
        let (dc_table, ac_table) = reader.nibbles()?;
        if !frame.components.iter().any(|component| component.id == id) {
            return Err(JpegError::UnknownComponent { component: id });
        }
        for (class, table) in [(HuffmanClass::Dc, dc_table), (HuffmanClass::Ac, ac_table)] {
            if table > 1 {
                return Err(JpegError::HuffmanTable { class, table });
            }
        }
        components.push(ScanComponent {
            id,
            dc_table,
            ac_table,
        });
    }
    let spectral_start = reader.u8()?;
    let spectral_end = reader.u8()?;
    let approximation = reader.u8()?;
    reader.finish()?;
    if (spectral_start, spectral_end, approximation) != (0, 63, 0) {
        return Err(JpegError::UnsupportedScan);
    }
    if components.len() != frame.components.len() {
        return Err(JpegError::PartialScan);
    }
    let in_frame_order = components
        .iter()
        .zip(&frame.components)
        .all(|(scan, frame)| scan.id == frame.id);
    if !in_frame_order {
        return Err(JpegError::ScanOrder);
    }
    Ok(components)
}

/// Finds the end of the entropy-coded data that starts at `start`, which is
/// the end-of-image marker. A `0xff` in the data is followed by a zero byte or
/// a restart marker's code, and fill bytes may precede a marker. Any other
/// marker, or the end of `bytes`, means that the image has another scan or is
/// cut short.
fn scan_end(bytes: &[u8], start: usize) -> Result<usize, JpegError> {
    let mut offset = start;
    while let Some(position) = bytes[offset..].iter().position(|&byte| byte == 0xff) {
        let marker = offset + position;
        let mut next = marker + 1;
        while bytes.get(next) == Some(&0xff) {
            next += 1;
        }
        match bytes.get(next) {
            Some(&EOI) => return Ok(marker),
            Some(&byte) if byte == 0x00 || RESTART.contains(&byte) => offset = next + 1,
            _ => return Err(JpegError::MissingEnd),
        }
    }
    Err(JpegError::MissingEnd)
}

impl HuffmanTables {
    /// The example tables from Annex K.3 of the JPEG standard: identifier 0
    /// for luminance and identifier 1 for chrominance.
    fn standard() -> [Self; 2] {
        [
            Self {
                dc: HuffmanTable::from_spec(
                    [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                    &STANDARD_DC_VALUES,
                ),
                ac: HuffmanTable::from_spec(
                    [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d],
                    &STANDARD_LUMINANCE_AC_VALUES,
                ),
            },
            Self {
                dc: HuffmanTable::from_spec(
                    [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                    &STANDARD_DC_VALUES,
                ),
                ac: HuffmanTable::from_spec(
                    [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
                    &STANDARD_CHROMINANCE_AC_VALUES,
                ),
            },
        ]
    }
}

const STANDARD_DC_VALUES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

#[rustfmt::skip]
const STANDARD_LUMINANCE_AC_VALUES: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

#[rustfmt::skip]
const STANDARD_CHROMINANCE_AC_VALUES: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    const SOI: [u8; 2] = [0xff, 0xd8];
    const EOI: [u8; 2] = [0xff, 0xd9];
    const FRAME: [u8; 15] = [8, 0, 16, 0, 32, 3, 1, 0x21, 0, 2, 0x11, 1, 3, 0x11, 1];
    const SCAN: [u8; 10] = [3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0];
    /// Entropy-coded bytes with a stuffed `0xff` and a restart marker.
    const ENTROPY: [u8; 8] = [0x12, 0xff, 0x00, 0x34, 0xff, 0xd0, 0x56, 0x78];

    fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
        let length = u16::try_from(body.len() + 2).expect("a test segment is short");
        [&[0xff, marker][..], &length.to_be_bytes(), body].concat()
    }

    fn quantisation(table: u8) -> Vec<u8> {
        [vec![table], (1..=64).map(|value| value + table).collect()].concat()
    }

    fn quantisation_values(table: u8) -> [u8; 64] {
        std::array::from_fn(|index| u8::try_from(index + 1).unwrap_or(0) + table)
    }

    /// A DC table for identifier 1 with a single one-bit code for value 5.
    fn huffman() -> Vec<u8> {
        [&[0x01, 1][..], &[0; 15], &[5]].concat()
    }

    fn baseline_segments() -> Vec<Vec<u8>> {
        vec![
            segment(0xe0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0"),
            segment(0xdb, &quantisation(0)),
            segment(0xdb, &quantisation(1)),
            segment(0xc0, &FRAME),
            segment(0xc4, &huffman()),
            segment(0xdd, &[0, 4]),
            segment(0xda, &SCAN),
        ]
    }

    fn image(segments: &[Vec<u8>], entropy: &[u8]) -> Vec<u8> {
        [&SOI[..], &segments.concat(), entropy, &EOI].concat()
    }

    fn baseline_with(index: usize, replacement: Vec<u8>) -> Vec<u8> {
        let mut segments = baseline_segments();
        segments[index] = replacement;
        image(&segments, &ENTROPY)
    }

    fn scan_start() -> usize {
        SOI.len() + baseline_segments().concat().len()
    }

    #[test]
    fn reads_a_baseline_image() -> Result<(), JpegError> {
        let bytes = image(&baseline_segments(), &ENTROPY);
        let [luma, chroma] = standard_tables();
        let start = scan_start();

        assert_eq!(
            JpegHeaders::parse(&bytes)?,
            JpegHeaders {
                frame: Frame {
                    width: 32,
                    height: 16,
                    components: vec![
                        FrameComponent {
                            id: 1,
                            horizontal_sampling: 2,
                            vertical_sampling: 1,
                            quantisation_table: 0,
                        },
                        FrameComponent {
                            id: 2,
                            horizontal_sampling: 1,
                            vertical_sampling: 1,
                            quantisation_table: 1,
                        },
                        FrameComponent {
                            id: 3,
                            horizontal_sampling: 1,
                            vertical_sampling: 1,
                            quantisation_table: 1,
                        },
                    ],
                },
                quantisation: [
                    Some(quantisation_values(0)),
                    Some(quantisation_values(1)),
                    None,
                    None
                ],
                huffman: [
                    luma,
                    HuffmanTables {
                        dc: HuffmanTable {
                            counts: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            values: [5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        },
                        ..chroma
                    },
                ],
                scan: Scan {
                    components: vec![
                        ScanComponent {
                            id: 1,
                            dc_table: 0,
                            ac_table: 0,
                        },
                        ScanComponent {
                            id: 2,
                            dc_table: 1,
                            ac_table: 1,
                        },
                        ScanComponent {
                            id: 3,
                            dc_table: 1,
                            ac_table: 1,
                        },
                    ],
                    data: start..start + ENTROPY.len(),
                },
                restart_interval: 4,
            }
        );
        Ok(())
    }

    fn standard_tables() -> [HuffmanTables; 2] {
        let encoded = encode(16, 8);
        JpegHeaders::parse(&encoded)
            .expect("the encoder's image is baseline")
            .huffman
    }

    fn encode(width: u16, height: u16) -> Vec<u8> {
        let rgb: Vec<u8> = (0..usize::from(width) * usize::from(height) * 3)
            .map(|index| u8::try_from(index % 251).unwrap_or(0))
            .collect();
        let mut jpeg = Vec::new();
        let mut encoder = jpeg_encoder::Encoder::new(&mut jpeg, 90);
        encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_2_2);
        encoder
            .encode(&rgb, width, height, jpeg_encoder::ColorType::Rgb)
            .expect("the test image encodes");
        jpeg
    }

    /// Removes every DHT segment from `jpeg` and returns the image and the
    /// number of bytes removed.
    fn without_huffman_tables(jpeg: &[u8]) -> (Vec<u8>, usize) {
        let mut output = jpeg[..2].to_vec();
        let mut offset = 2;
        loop {
            let marker = jpeg[offset + 1];
            let length = usize::from(u16::from_be_bytes([jpeg[offset + 2], jpeg[offset + 3]]));
            let end = offset + 2 + length;
            if marker != 0xc4 {
                output.extend_from_slice(&jpeg[offset..end]);
            }
            offset = end;
            if marker == 0xda {
                output.extend_from_slice(&jpeg[offset..]);
                let removed = jpeg.len() - output.len();
                return (output, removed);
            }
        }
    }

    /// The encoder writes the Annex K tables, so an image without its
    /// tables reads the same as the original.
    #[test]
    fn images_without_huffman_tables_use_the_standard_tables() -> Result<(), JpegError> {
        let encoded = encode(64, 32);
        let with_tables = JpegHeaders::parse(&encoded)?;
        let (stripped, removed) = without_huffman_tables(&encoded);
        let data = with_tables.scan.data.start - removed..with_tables.scan.data.end - removed;

        assert_eq!(
            (removed > 0, JpegHeaders::parse(&stripped)?),
            (
                true,
                JpegHeaders {
                    scan: Scan {
                        data,
                        ..with_tables.scan.clone()
                    },
                    ..with_tables
                }
            )
        );
        Ok(())
    }

    /// A frame cut short anywhere is an error. The hardware decoder writes
    /// into a surface that it reuses, so a short scan would leave part of an
    /// earlier frame in the decoded image.
    #[test]
    fn only_whole_images_parse() {
        let encoded = encode(32, 16);

        let parsed: Vec<bool> = (0..=encoded.len())
            .map(|length| JpegHeaders::parse(&encoded[..length]).is_ok())
            .collect();
        let expected: Vec<bool> = (0..=encoded.len())
            .map(|length| length == encoded.len())
            .collect();

        assert_eq!(parsed, expected);
    }

    #[rstest]
    #[case::fill_bytes_before_the_end(&[0x12, 0xff, 0xff, 0xff, 0xd9], 1)]
    #[case::restart_markers(&[0xff, 0xd7, 0x12, 0xff, 0xd0, 0xff, 0xd9], 5)]
    #[case::stuffed_bytes(&[0xff, 0x00, 0xff, 0x00, 0xff, 0xd9], 4)]
    fn the_scan_ends_at_the_end_of_image_marker(
        #[case] entropy: &[u8],
        #[case] length: usize,
    ) -> Result<(), JpegError> {
        let bytes = [&SOI[..], &baseline_segments().concat(), entropy].concat();
        let start = scan_start();

        assert_eq!(JpegHeaders::parse(&bytes)?.scan.data, start..start + length);
        Ok(())
    }

    #[rstest]
    #[case::empty(vec![], JpegError::NotJpeg)]
    #[case::not_jpeg(vec![0x89, b'P', b'N', b'G'], JpegError::NotJpeg)]
    #[case::no_marker([&SOI[..], &[0x12]].concat(), JpegError::MarkerExpected { offset: 2 })]
    #[case::truncated_length([&SOI[..], &[0xff, 0xdb, 0]].concat(), JpegError::Truncated { offset: 2 })]
    #[case::truncated_body([&SOI[..], &[0xff, 0xdb, 0, 67, 0, 1]].concat(), JpegError::Truncated { offset: 2 })]
    #[case::short_length([&SOI[..], &[0xff, 0xdb, 0, 1]].concat(), JpegError::SegmentLength { offset: 2 })]
    #[case::end_before_scan([&SOI[..], &EOI].concat(), JpegError::MissingScan)]
    #[case::end_of_data(SOI.to_vec(), JpegError::MissingScan)]
    #[case::progressive(baseline_with(3, segment(0xc2, &FRAME)), JpegError::UnsupportedFrame { marker: 0xc2 })]
    #[case::lossless(baseline_with(3, segment(0xc3, &FRAME)), JpegError::UnsupportedFrame { marker: 0xc3 })]
    #[case::arithmetic(baseline_with(3, segment(0xc9, &FRAME)), JpegError::UnsupportedFrame { marker: 0xc9 })]
    #[case::twelve_bit(
        baseline_with(3, segment(0xc1, &[&[12][..], &FRAME[1..]].concat())),
        JpegError::UnsupportedPrecision { bits: 12 }
    )]
    #[case::zero_height(
        baseline_with(3, segment(0xc0, &[&[8, 0, 0][..], &FRAME[3..]].concat())),
        JpegError::UnsupportedDimensions { width: 32, height: 0 }
    )]
    #[case::no_components(
        baseline_with(3, segment(0xc0, &[8, 0, 16, 0, 32, 0])),
        JpegError::ComponentCount { count: 0 }
    )]
    #[case::five_components(
        baseline_with(3, segment(0xc0, &[&[8, 0, 16, 0, 32, 5][..], &[1, 0x11, 0].repeat(5)].concat())),
        JpegError::ComponentCount { count: 5 }
    )]
    #[case::frame_length(
        baseline_with(3, segment(0xc0, &FRAME[..14])),
        JpegError::SegmentLength { offset: SOI.len() + baseline_segments()[..3].concat().len() }
    )]
    #[case::zero_sampling(
        baseline_with(3, segment(0xc0, &[8, 0, 16, 0, 32, 1, 7, 0x01, 0])),
        JpegError::SamplingFactor { component: 7 }
    )]
    #[case::large_sampling(
        baseline_with(3, segment(0xc0, &[8, 0, 16, 0, 32, 1, 7, 0x51, 0])),
        JpegError::SamplingFactor { component: 7 }
    )]
    #[case::frame_quantisation_table(
        baseline_with(3, segment(0xc0, &[8, 0, 16, 0, 32, 1, 1, 0x11, 4])),
        JpegError::QuantisationTable { table: 4 }
    )]
    #[case::sixteen_bit_quantisation(
        baseline_with(1, segment(0xdb, &[&[0x10][..], &[1; 128]].concat())),
        JpegError::QuantisationPrecision { table: 0 }
    )]
    #[case::quantisation_table(
        baseline_with(1, segment(0xdb, &quantisation(4))),
        JpegError::QuantisationTable { table: 4 }
    )]
    #[case::short_quantisation(
        baseline_with(1, segment(0xdb, &quantisation(0)[..40])),
        JpegError::SegmentLength { offset: SOI.len() + baseline_segments()[0].len() }
    )]
    #[case::undefined_quantisation(
        baseline_with(2, segment(0xfe, b"comment")),
        JpegError::UndefinedQuantisationTable { table: 1 }
    )]
    #[case::huffman_class(
        baseline_with(4, segment(0xc4, &[&[0x21][..], &[0; 16]].concat())),
        JpegError::UnknownHuffmanClass { class: 2 }
    )]
    #[case::huffman_table(
        baseline_with(4, segment(0xc4, &[&[0x12][..], &[0; 16]].concat())),
        JpegError::HuffmanTable { class: HuffmanClass::Ac, table: 2 }
    )]
    #[case::dc_values(
        baseline_with(4, segment(0xc4, &[&[0x00, 0, 13][..], &[0; 14], &[0; 13]].concat())),
        JpegError::HuffmanValues { class: HuffmanClass::Dc, count: 13 }
    )]
    #[case::ac_values(
        baseline_with(4, segment(0xc4, &[&[0x10][..], &[0; 15], &[163], &[0; 163]].concat())),
        JpegError::HuffmanValues { class: HuffmanClass::Ac, count: 163 }
    )]
    #[case::short_huffman(
        baseline_with(4, segment(0xc4, &[0x00, 0, 1])),
        JpegError::SegmentLength { offset: SOI.len() + baseline_segments()[..4].concat().len() }
    )]
    #[case::restart_length(
        baseline_with(5, segment(0xdd, &[0, 4, 0])),
        JpegError::SegmentLength { offset: SOI.len() + baseline_segments()[..5].concat().len() }
    )]
    #[case::scan_before_frame(baseline_with(3, segment(0xfe, b"comment")), JpegError::MissingFrame)]
    #[case::unknown_component(
        baseline_with(6, segment(0xda, &[3, 1, 0x00, 2, 0x11, 4, 0x11, 0, 63, 0])),
        JpegError::UnknownComponent { component: 4 }
    )]
    #[case::partial_scan(
        baseline_with(6, segment(0xda, &[1, 1, 0x00, 0, 63, 0])),
        JpegError::PartialScan
    )]
    #[case::scan_huffman_table(
        baseline_with(6, segment(0xda, &[3, 1, 0x02, 2, 0x11, 3, 0x11, 0, 63, 0])),
        JpegError::HuffmanTable { class: HuffmanClass::Ac, table: 2 }
    )]
    #[case::spectral_selection(
        baseline_with(6, segment(0xda, &[3, 1, 0x00, 2, 0x11, 3, 0x11, 1, 63, 0])),
        JpegError::UnsupportedScan
    )]
    #[case::successive_approximation(
        baseline_with(6, segment(0xda, &[3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0x10])),
        JpegError::UnsupportedScan
    )]
    #[case::scan_length(
        baseline_with(6, segment(0xda, &[3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63])),
        JpegError::SegmentLength { offset: SOI.len() + baseline_segments()[..6].concat().len() }
    )]
    #[case::no_end_marker(
        [&SOI[..], &baseline_segments().concat(), &[0x12, 0x34]].concat(),
        JpegError::MissingEnd
    )]
    #[case::another_marker_after_the_scan(
        [&SOI[..], &baseline_segments().concat(), &[0x12, 0xff, 0xdc, 0x00, 0x04, 0, 16], &EOI].concat(),
        JpegError::MissingEnd
    )]
    #[case::duplicate_component(
        baseline_with(3, segment(0xc0, &[8, 0, 16, 0, 32, 3, 1, 0x21, 0, 1, 0x11, 1, 3, 0x11, 1])),
        JpegError::DuplicateComponent { component: 1 }
    )]
    #[case::scan_order(
        baseline_with(6, segment(0xda, &[3, 2, 0x11, 1, 0x00, 3, 0x11, 0, 63, 0])),
        JpegError::ScanOrder
    )]
    #[case::repeated_scan_component(
        baseline_with(6, segment(0xda, &[3, 1, 0x00, 1, 0x00, 3, 0x11, 0, 63, 0])),
        JpegError::ScanOrder
    )]
    #[case::too_many_short_codes(
        baseline_with(4, segment(0xc4, &[&[0x00, 3][..], &[0; 15], &[0, 1, 2]].concat())),
        JpegError::HuffmanCodes { class: HuffmanClass::Dc }
    )]
    #[case::dc_category(
        baseline_with(4, segment(0xc4, &[&[0x00, 1][..], &[0; 15], &[12]].concat())),
        JpegError::HuffmanValue { class: HuffmanClass::Dc, value: 12 }
    )]
    #[case::ac_size(
        baseline_with(4, segment(0xc4, &[&[0x10, 1][..], &[0; 15], &[0x0b]].concat())),
        JpegError::HuffmanValue { class: HuffmanClass::Ac, value: 0x0b }
    )]
    fn rejects_images_that_are_not_baseline(#[case] bytes: Vec<u8>, #[case] error: JpegError) {
        assert_eq!(JpegHeaders::parse(&bytes), Err(error));
    }

    fn frame_with(width: u16, height: u16, sampling: &[(u8, u8)]) -> Frame {
        Frame {
            width,
            height,
            components: sampling
                .iter()
                .zip(1..)
                .map(|(&(horizontal, vertical), id)| FrameComponent {
                    id,
                    horizontal_sampling: horizontal,
                    vertical_sampling: vertical,
                    quantisation_table: 0,
                })
                .collect(),
        }
    }

    #[rstest]
    #[case::yuv_422_720p(frame_with(1280, 720, &[(2, 1), (1, 1), (1, 1)]), 7200)]
    #[case::yuv_420_1080p(frame_with(1920, 1080, &[(2, 2), (1, 1), (1, 1)]), 8160)]
    #[case::grey(frame_with(33, 17, &[(1, 1)]), 15)]
    #[case::subsampled_grey(frame_with(33, 17, &[(2, 2)]), 15)]
    fn counts_the_mcus_of_a_scan(#[case] frame: Frame, #[case] count: u32) {
        let [luma, chroma] = standard_tables();
        let components = frame
            .components
            .iter()
            .map(|component| ScanComponent {
                id: component.id,
                dc_table: 0,
                ac_table: 0,
            })
            .collect();
        let headers = JpegHeaders {
            frame,
            quantisation: [Some([1; 64]), None, None, None],
            huffman: [luma, chroma],
            scan: Scan {
                components,
                data: 0..0,
            },
            restart_interval: 0,
        };

        assert_eq!(headers.mcu_count(), count);
    }
}
