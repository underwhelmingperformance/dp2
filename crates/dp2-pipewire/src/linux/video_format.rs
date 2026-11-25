// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use pipewire::spa::param::video::VideoFormat;

use crate::{PipeWireError, SpaVideoFormat};

impl TryFrom<VideoFormat> for SpaVideoFormat {
    type Error = PipeWireError;

    fn try_from(format: VideoFormat) -> Result<Self, Self::Error> {
        match format {
            VideoFormat::RGBA => Ok(Self::Rgba),
            VideoFormat::RGBx => Ok(Self::Rgbx),
            VideoFormat::BGRA => Ok(Self::Bgra),
            VideoFormat::BGRx => Ok(Self::Bgrx),
            VideoFormat::RGB => Ok(Self::Rgb),
            VideoFormat::BGR => Ok(Self::Bgr),
            VideoFormat::YUY2 => Ok(Self::Yuy2),
            VideoFormat::I420 => Ok(Self::I420),
            VideoFormat::NV12 => Ok(Self::Nv12),
            other => Err(PipeWireError::UnsupportedFormat(format!("{other:?}"))),
        }
    }
}

impl From<SpaVideoFormat> for VideoFormat {
    fn from(format: SpaVideoFormat) -> Self {
        match format {
            SpaVideoFormat::Rgba => Self::RGBA,
            SpaVideoFormat::Rgbx => Self::RGBx,
            SpaVideoFormat::Bgra => Self::BGRA,
            SpaVideoFormat::Bgrx => Self::BGRx,
            SpaVideoFormat::Rgb => Self::RGB,
            SpaVideoFormat::Bgr => Self::BGR,
            SpaVideoFormat::Yuy2 => Self::YUY2,
            SpaVideoFormat::I420 => Self::I420,
            SpaVideoFormat::Nv12 => Self::NV12,
        }
    }
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::rgba(SpaVideoFormat::Rgba)]
    #[case::rgbx(SpaVideoFormat::Rgbx)]
    #[case::bgra(SpaVideoFormat::Bgra)]
    #[case::bgrx(SpaVideoFormat::Bgrx)]
    #[case::rgb(SpaVideoFormat::Rgb)]
    #[case::bgr(SpaVideoFormat::Bgr)]
    #[case::yuy2(SpaVideoFormat::Yuy2)]
    #[case::i420(SpaVideoFormat::I420)]
    #[case::nv12(SpaVideoFormat::Nv12)]
    fn spa_formats_survive_a_round_trip(#[case] format: SpaVideoFormat) {
        assert_eq!(
            SpaVideoFormat::try_from(VideoFormat::from(format)).ok(),
            Some(format)
        );
    }

    #[test]
    fn other_formats_are_unsupported() {
        assert_matches!(
            SpaVideoFormat::try_from(VideoFormat::GRAY8),
            Err(PipeWireError::UnsupportedFormat(_))
        );
    }
}
