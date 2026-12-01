// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Plane {
    pub(super) offset: u32,
    pub(super) stride: u32,
    pub(super) end: u32,
}

impl Plane {
    const MAX_BYTES: u32 = 16 * 1024 * 1024;

    pub(super) fn packed(
        row_bytes: u32,
        height: u32,
        offset: u32,
        stride: i32,
        size: u32,
        capacity: u32,
    ) -> Option<Self> {
        let stride = u32::try_from(stride).ok()?;
        if row_bytes == 0 || stride < row_bytes || stride.checked_mul(height)? > Self::MAX_BYTES {
            return None;
        }
        let length = height
            .checked_sub(1)?
            .checked_mul(stride)?
            .checked_add(row_bytes)?;
        let end = offset.checked_add(length)?;
        (length <= size && end <= capacity).then_some(Self {
            offset,
            stride,
            end,
        })
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::Plane;

    #[rstest]
    #[case::padded(8, 12, 20, 28, Some(Plane { offset: 8, stride: 12, end: 28 }))]
    #[case::short_stride(0, 7, 16, 16, None)]
    #[case::negative_stride(0, -8, 16, 16, None)]
    #[case::short_chunk(0, 8, 15, 16, None)]
    #[case::short_buffer(8, 8, 16, 23, None)]
    #[case::oversized_stride(0, i32::MAX, u32::MAX, u32::MAX, None)]
    #[case::overflow(u32::MAX, 8, 16, u32::MAX, None)]
    fn validates_the_full_extent_of_a_packed_plane(
        #[case] offset: u32,
        #[case] stride: i32,
        #[case] size: u32,
        #[case] capacity: u32,
        #[case] expected: Option<Plane>,
    ) {
        assert_eq!(
            Plane::packed(8, 2, offset, stride, size, capacity),
            expected
        );
    }
}
