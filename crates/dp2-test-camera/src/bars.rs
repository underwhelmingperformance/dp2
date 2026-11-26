// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/// Eight vertical bars of equal width, in tightly packed BGRA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColourBars {
    width: u32,
    height: u32,
}

impl ColourBars {
    /// The bars' colours from left to right, as RGB.
    pub const COLOURS: [[u8; 3]; 8] = [
        [255, 255, 255],
        [255, 255, 0],
        [0, 255, 255],
        [0, 255, 0],
        [255, 0, 255],
        [255, 0, 0],
        [0, 0, 255],
        [0, 0, 0],
    ];

    /// Bars for frames of `width` by `height` pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_camera::ColourBars;
    ///
    /// assert_eq!(ColourBars::new(320, 180).len(), 320 * 180 * 4);
    /// ```
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// The width of a frame in pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_camera::ColourBars;
    ///
    /// assert_eq!(ColourBars::new(320, 180).width(), 320);
    /// ```
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The height of a frame in pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_camera::ColourBars;
    ///
    /// assert_eq!(ColourBars::new(320, 180).height(), 180);
    /// ```
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The number of bytes in one row.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_camera::ColourBars;
    ///
    /// assert_eq!(ColourBars::new(320, 180).stride(), 1280);
    /// ```
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.width as usize * 4
    }

    /// The number of bytes in one frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_camera::ColourBars;
    ///
    /// assert_eq!(ColourBars::new(2, 3).len(), 24);
    /// ```
    #[must_use]
    pub const fn len(&self) -> usize {
        self.stride() * self.height as usize
    }

    /// Whether a frame has no pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_camera::ColourBars;
    ///
    /// assert!(ColourBars::new(0, 3).is_empty());
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes one frame into the start of `frame`, which must be at least
    /// [`ColourBars::len`] bytes long.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_camera::ColourBars;
    ///
    /// let bars = ColourBars::new(8, 1);
    /// let mut frame = vec![0; bars.len()];
    /// bars.fill_bgra(&mut frame);
    /// assert_eq!(&frame[20..24], &[0, 0, 255, 255]);
    /// ```
    pub fn fill_bgra(&self, frame: &mut [u8]) {
        let width = self.width as usize;
        let bar_count = Self::COLOURS.len();
        for row in frame[..self.len()].chunks_exact_mut(self.stride()) {
            let (pixels, _) = row.as_chunks_mut::<4>();
            for (x, pixel) in pixels.iter_mut().enumerate() {
                let [red, green, blue] = Self::COLOURS[x * bar_count / width];
                *pixel = [blue, green, red, 255];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::ColourBars;

    #[rstest]
    #[case::one_pixel_per_bar(8, 1, vec![
        255, 255, 255, 255,
        0, 255, 255, 255,
        255, 255, 0, 255,
        0, 255, 0, 255,
        255, 0, 255, 255,
        0, 0, 255, 255,
        255, 0, 0, 255,
        0, 0, 0, 255,
    ])]
    #[case::two_rows_of_wide_bars(16, 2, [
        255, 255, 255, 255,
        255, 255, 255, 255,
        0, 255, 255, 255,
        0, 255, 255, 255,
        255, 255, 0, 255,
        255, 255, 0, 255,
        0, 255, 0, 255,
        0, 255, 0, 255,
        255, 0, 255, 255,
        255, 0, 255, 255,
        0, 0, 255, 255,
        0, 0, 255, 255,
        255, 0, 0, 255,
        255, 0, 0, 255,
        0, 0, 0, 255,
        0, 0, 0, 255,
    ].repeat(2))]
    fn fills_eight_bars_in_bgra(
        #[case] width: u32,
        #[case] height: u32,
        #[case] expected: Vec<u8>,
    ) {
        let bars = ColourBars::new(width, height);
        let mut frame = vec![0; bars.len()];

        bars.fill_bgra(&mut frame);

        assert_eq!(frame, expected);
    }
}
