// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    DepthMap, Dimensions, FrameError, PixelFormat, VideoFrame, depth_resize::weighted_depth,
};

/// Whether effects move each depth map to the frame that they apply it to.
/// Clones share the setting, so the controller can change it while the
/// effects read it for each frame.
#[derive(Debug, Clone)]
pub struct MotionCompensation {
    on: Arc<AtomicBool>,
}

impl MotionCompensation {
    /// A setting that starts as `on`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::MotionCompensation;
    ///
    /// assert!(MotionCompensation::new(true).is_on());
    /// ```
    #[must_use]
    pub fn new(on: bool) -> Self {
        Self {
            on: Arc::new(AtomicBool::new(on)),
        }
    }

    /// Whether effects move depth maps.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::MotionCompensation;
    ///
    /// assert!(!MotionCompensation::new(false).is_on());
    /// ```
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// Turns the setting on or off for this value and its clones.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::MotionCompensation;
    ///
    /// let setting = MotionCompensation::new(true);
    /// let effects = setting.clone();
    /// setting.set(false);
    /// assert!(!effects.is_on());
    /// ```
    pub fn set(&self, on: bool) {
        self.on.store(on, Ordering::Relaxed);
    }
}

/// The width that a frame's brightness is reduced to before motion is
/// estimated. A frame is reduced by a whole factor, so the reduced image can
/// be narrower than this.
const MOTION_WIDTH: u32 = 320;

/// The most levels that a pyramid has.
const MAX_LEVELS: usize = 4;

/// The shortest side that a pyramid level can have.
const MIN_LEVEL_SIDE: u32 = 12;

/// The sizes of the levels of a frame's [`LumaPyramid`]. The estimate on the
/// CPU and the GPU pass in `dp2-gpu` both take them from here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyramidLayout {
    /// The width and height, in frame pixels, of the block that one sample
    /// of the finest level averages.
    pub block: (u32, u32),
    /// The width and height of each level in samples, finest first.
    pub levels: Vec<(u32, u32)>,
}

impl PyramidLayout {
    /// The layout of the pyramid of a frame of `frame` dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PyramidLayout};
    ///
    /// let layout = PyramidLayout::of(Dimensions::new(1280, 720)?);
    /// assert_eq!(
    ///     layout,
    ///     PyramidLayout {
    ///         block: (4, 4),
    ///         levels: vec![(320, 180), (160, 90), (80, 45), (40, 22)],
    ///     }
    /// );
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn of(frame: Dimensions) -> Self {
        let factor = frame.width().div_ceil(MOTION_WIDTH);
        let width = (frame.width() / factor).max(1);
        let height = (frame.height() / factor).max(1);
        let mut levels = vec![(width, height)];
        while levels.len() < MAX_LEVELS {
            let Some((width, height)) = levels
                .last()
                .map(|(width, height)| (width / 2, height / 2))
                .filter(|(width, height)| *width.min(height) >= MIN_LEVEL_SIDE)
            else {
                break;
            };
            levels.push((width, height));
        }
        Self {
            block: (frame.width() / width, frame.height() / height),
            levels,
        }
    }
}

/// The radius of the window of samples that two positions are compared over.
const WINDOW: isize = 2;
/// The window's width and height in samples.
const SIDE: usize = 5;

/// How far, in samples, the search looks around the predicted vector on the
/// coarsest level and on the other levels. One sample on the coarsest of four
/// levels is eight samples on the finest.
const COARSEST_SEARCH: i16 = 2;
const FINER_SEARCH: i16 = 1;

/// What each sample of distance from the predicted vector adds to a
/// candidate's cost. In an area without texture every candidate matches
/// equally well, and the penalty keeps the predicted vector there.
const DISTANCE_PENALTY: u32 = 16;

/// A frame's brightness at one scale.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Plane {
    width: usize,
    height: usize,
    values: Vec<u8>,
}

impl Plane {
    /// The sample at `(x, y)`, or the nearest sample for a position outside
    /// the plane.
    fn at(&self, x: isize, y: isize) -> u8 {
        let x = x.clamp(0, self.width.cast_signed() - 1).cast_unsigned();
        let y = y.clamp(0, self.height.cast_signed() - 1).cast_unsigned();
        self.values[y * self.width + x]
    }

    /// The plane at half the size, where each sample is the mean of two by
    /// two samples.
    fn halved(&self) -> Self {
        let width = self.width / 2;
        let height = self.height / 2;
        let mut values = Vec::with_capacity(width * height);
        for y in 0..height {
            let top = &self.values[2 * y * self.width..][..2 * width];
            let bottom = &self.values[(2 * y + 1) * self.width..][..2 * width];
            let pairs = top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0);
            values.extend(pairs.map(|(upper, lower)| {
                let sum = u16::from(upper[0])
                    + u16::from(upper[1])
                    + u16::from(lower[0])
                    + u16::from(lower[1]);
                u8::try_from((sum + 2) / 4).unwrap_or(u8::MAX)
            }));
        }
        Self {
            width,
            height,
            values,
        }
    }

    /// Whether every sample of the window around `(x, y)` is inside the
    /// plane, so the window can be read without clamping positions.
    const fn contains_window(&self, x: isize, y: isize) -> bool {
        x >= WINDOW
            && y >= WINDOW
            && x + WINDOW < self.width.cast_signed()
            && y + WINDOW < self.height.cast_signed()
    }

    /// The sum of absolute differences between the window around `(x, y)` in
    /// this plane and the window around `(x + dx, y + dy)` in `other`. The
    /// sum stops growing once it has reached `limit`, so a result of `limit`
    /// or more says only that the true sum is at least `limit`.
    fn difference(
        &self,
        other: &Self,
        x: isize,
        y: isize,
        vector: MotionVector,
        limit: u32,
    ) -> u32 {
        let (there_x, there_y) = (x + isize::from(vector.x), y + isize::from(vector.y));
        let mut sum = 0;
        if self.contains_window(x, y) && other.contains_window(there_x, there_y) {
            let here = ((y - WINDOW) * self.width.cast_signed() + x - WINDOW).cast_unsigned();
            let there =
                ((there_y - WINDOW) * other.width.cast_signed() + there_x - WINDOW).cast_unsigned();
            for row in 0..SIDE {
                let ours: Option<&[u8; SIDE]> =
                    self.values[here + row * self.width..].first_chunk();
                let theirs: Option<&[u8; SIDE]> =
                    other.values[there + row * other.width..].first_chunk();
                let (Some(ours), Some(theirs)) = (ours, theirs) else {
                    break;
                };
                for (a, b) in ours.iter().zip(theirs) {
                    sum += u32::from(a.abs_diff(*b));
                }
                if sum >= limit {
                    break;
                }
            }
            return sum;
        }
        for row in -WINDOW..=WINDOW {
            for column in -WINDOW..=WINDOW {
                let here = self.at(x + column, y + row);
                let there = other.at(there_x + column, there_y + row);
                sum += u32::from(here.abs_diff(there));
            }
            if sum >= limit {
                break;
            }
        }
        sum
    }
}

/// The largest number of threads that one pass over a plane uses. The
/// estimate runs beside the depth model on the same processor.
const MAX_THREADS: usize = 4;

/// A plane with fewer samples than this is computed on the calling thread,
/// because starting threads costs more than they save.
const THREADED_SAMPLES: usize = 8 * 1024;

/// Computes `rows` rows of `width` values each with `row`, which appends one
/// row's values. Large planes are split into bands of rows, one for each of
/// a few threads. The result is the same either way.
fn in_bands<T: Send>(width: usize, rows: usize, row: impl Fn(usize, &mut Vec<T>) + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(MAX_THREADS)
        .min(rows.max(1));
    let band = |range: std::ops::Range<usize>| {
        let mut values = Vec::with_capacity(width * range.len());
        for y in range {
            row(y, &mut values);
        }
        values
    };
    if threads < 2 || width * rows < THREADED_SAMPLES {
        return band(0..rows);
    }
    let rows_each = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        let later: Vec<_> = (1..threads)
            .map(|index| {
                let range = (index * rows_each).min(rows)..((index + 1) * rows_each).min(rows);
                scope.spawn(move || band(range))
            })
            .collect();
        let mut values = band(0..rows_each.min(rows));
        values.reserve(width * rows - values.len());
        for handle in later {
            match handle.join() {
                Ok(part) => values.extend(part),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        values
    })
}

/// A frame's brightness at reduced size and at several scales, which is what
/// motion between two frames is estimated from.
///
/// The finest level is the frame reduced by a whole factor to at most 320
/// samples wide, and each further level has half the size of the level before
/// it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LumaPyramid {
    /// The levels, finest first.
    levels: Vec<Plane>,
}

impl LumaPyramid {
    /// Reduces `frame` to its brightness at each scale.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::DownloadFailed`] if the frame is on a device
    /// that cannot copy its pixels into host memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, LumaPyramid, PixelFormat, VideoFrame};
    ///
    /// let dimensions = Dimensions::new(1280, 720)?;
    /// let frame = VideoFrame::packed(
    ///     dimensions,
    ///     PixelFormat::Rgb8,
    ///     0,
    ///     0,
    ///     vec![0; dimensions.pixel_count() * 3],
    /// )?;
    /// let pyramid = LumaPyramid::new(&frame)?;
    /// assert_eq!(pyramid.dimensions(), (320, 180));
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    pub fn new(frame: &VideoFrame) -> Result<Self, FrameError> {
        let data = frame.data()?;
        let stride = frame.stride();
        let bytes = frame.format().bytes_per_pixel();
        let [red, green, blue] = match frame.format() {
            PixelFormat::Rgba8 | PixelFormat::Rgb8 => [0, 1, 2],
            PixelFormat::Bgra8 | PixelFormat::Bgr8 => [2, 1, 0],
        };
        let layout = PyramidLayout::of(frame.dimensions());
        let (width, height) = layout.levels[0];
        let (width, height) = (width as usize, height as usize);
        let (factor_x, factor_y) = (layout.block.0 as usize, layout.block.1 as usize);
        let count = layout.block.0 * layout.block.1;

        let values = in_bands(width, height, |y, values| {
            for x in 0..width {
                let mut sum = 0_u32;
                for row in 0..factor_y {
                    let start = (y * factor_y + row) * stride + x * factor_x * bytes;
                    sum += data[start..start + factor_x * bytes]
                        .chunks_exact(bytes)
                        .map(|pixel| luma([pixel[red], pixel[green], pixel[blue]]))
                        .sum::<u32>();
                }
                values.push(u8::try_from((sum + count / 2) / count).unwrap_or(u8::MAX));
            }
        });

        let mut levels = vec![Plane {
            width,
            height,
            values,
        }];
        for _ in 1..layout.levels.len() {
            let Some(next) = levels.last().map(Plane::halved) else {
                break;
            };
            levels.push(next);
        }

        Ok(Self { levels })
    }

    /// The width and height of the finest level, in samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, LumaPyramid, PixelFormat, VideoFrame};
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![0; 24])?;
    /// assert_eq!(LumaPyramid::new(&frame)?.dimensions(), (4, 2));
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        self.levels
            .first()
            .map_or((0, 0), |plane| (plane.width, plane.height))
    }
}

/// The brightness of an RGB pixel, with the BT.601 weights in fixed point.
fn luma([red, green, blue]: [u8; 3]) -> u32 {
    (77 * u32::from(red) + 150 * u32::from(green) + 29 * u32::from(blue) + 128) >> 8
}

/// Where the content of one sample was in an earlier frame, as an offset in
/// samples from the sample's own position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MotionVector {
    /// The offset to the right.
    pub x: i16,
    /// The offset downwards.
    pub y: i16,
}

impl MotionVector {
    const fn offset(self, x: i16, y: i16) -> Self {
        Self {
            x: self.x.saturating_add(x),
            y: self.y.saturating_add(y),
        }
    }

    const fn doubled(self) -> Self {
        Self {
            x: self.x.saturating_mul(2),
            y: self.y.saturating_mul(2),
        }
    }
}

/// The motion between two frames: for each sample of the current frame's
/// finest pyramid level, where that part of the scene was in the reference
/// frame.
///
/// The pipeline uses it to move a depth map, which describes the reference
/// frame, to where the scene is in the current frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MotionField {
    width: usize,
    height: usize,
    vectors: Vec<MotionVector>,
}

impl MotionField {
    /// Estimates the motion from `reference` to `current`. Returns `None`
    /// when the two pyramids come from frames of different sizes.
    ///
    /// The estimate starts on the coarsest level, where the search around
    /// each sample covers large movements, and each finer level corrects the
    /// vector that the level before it found by at most one sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, LumaPyramid, MotionField, MotionVector, PixelFormat, VideoFrame};
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![9; 24])?;
    /// let pyramid = LumaPyramid::new(&frame)?;
    /// let still = MotionField::between(&pyramid, &pyramid).expect("the sizes are equal");
    /// assert_eq!(still.vectors(), [MotionVector::default(); 8]);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn between(current: &LumaPyramid, reference: &LumaPyramid) -> Option<Self> {
        if current.levels.len() != reference.levels.len()
            || current
                .levels
                .iter()
                .zip(&reference.levels)
                .any(|(a, b)| (a.width, a.height) != (b.width, b.height))
        {
            return None;
        }

        let mut coarser: Option<Self> = None;
        for (now, then) in current.levels.iter().zip(&reference.levels).rev() {
            let search = if coarser.is_some() {
                FINER_SEARCH
            } else {
                COARSEST_SEARCH
            };
            let vectors = in_bands(now.width, now.height, |y, vectors| {
                for x in 0..now.width {
                    let predicted = coarser
                        .as_ref()
                        .map_or_else(MotionVector::default, |field| {
                            field.nearest(x / 2, y / 2).doubled()
                        });
                    vectors.push(best_vector(now, then, x, y, predicted, search));
                }
            });
            let found = Self {
                width: now.width,
                height: now.height,
                vectors,
            };
            coarser = Some(found.smoothed());
        }
        coarser
    }

    /// The field with each vector replaced by the median of the three by
    /// three vectors around it, for each component separately. A sample
    /// whose window matched a wrong position by chance has neighbours that
    /// matched the right one, and the next finer level can correct a vector
    /// by one sample only.
    fn smoothed(&self) -> Self {
        let vectors = in_bands(self.width, self.height, |y, vectors| {
            for x in 0..self.width {
                let mut across = [0_i16; 9];
                let mut down = [0_i16; 9];
                let neighbours = (0..3).flat_map(|row| (0..3).map(move |column| (column, row)));
                for (slot, (column, row)) in neighbours.enumerate() {
                    let vector =
                        self.nearest((x + column).saturating_sub(1), (y + row).saturating_sub(1));
                    across[slot] = vector.x;
                    down[slot] = vector.y;
                }
                across.sort_unstable();
                down.sort_unstable();
                vectors.push(MotionVector {
                    x: across[4],
                    y: down[4],
                });
            }
        });
        Self {
            width: self.width,
            height: self.height,
            vectors,
        }
    }

    /// The vector of the sample at `(x, y)`, or of the nearest sample for a
    /// position outside the field.
    fn nearest(&self, x: usize, y: usize) -> MotionVector {
        let x = x.min(self.width - 1);
        let y = y.min(self.height - 1);
        self.vectors[y * self.width + x]
    }

    /// The width and height of the field in samples, which are those of the
    /// finest pyramid level.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, LumaPyramid, MotionField, PixelFormat, VideoFrame};
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![9; 24])?;
    /// let pyramid = LumaPyramid::new(&frame)?;
    /// let field = MotionField::between(&pyramid, &pyramid).expect("the sizes are equal");
    /// assert_eq!(field.dimensions(), (4, 2));
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// The vectors in row-major order.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, LumaPyramid, MotionField, PixelFormat, VideoFrame};
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![9; 24])?;
    /// let pyramid = LumaPyramid::new(&frame)?;
    /// let field = MotionField::between(&pyramid, &pyramid).expect("the sizes are equal");
    /// assert_eq!(field.vectors().len(), 8);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn vectors(&self) -> &[MotionVector] {
        &self.vectors
    }

    /// Moves `map`, which describes the reference frame, to where the scene
    /// is in the current frame: each value of the result is the map's depth
    /// at the position that the sample's vector points to.
    ///
    /// Every value of the result comes from the map, so a part of the scene
    /// that the reference frame did not show gets the depth of what was
    /// there before.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions, LumaPyramid, MotionField, PixelFormat, VideoFrame};
    ///
    /// let dimensions = Dimensions::new(4, 2)?;
    /// let frame = VideoFrame::packed(dimensions, PixelFormat::Rgb8, 0, 0, vec![9; 24])?;
    /// let pyramid = LumaPyramid::new(&frame)?;
    /// let still = MotionField::between(&pyramid, &pyramid).expect("the sizes are equal");
    ///
    /// let map = DepthMap::new(dimensions, vec![1.0; 8], 500.0)?;
    /// assert_eq!(still.warp(&map), map);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn warp(&self, map: &DepthMap) -> DepthMap {
        let width = map.dimensions().width() as usize;
        let height = map.dimensions().height() as usize;
        let source = map.values_meters();
        let scale_x = ratio(width, self.width);
        let scale_y = ratio(height, self.height);

        let values = in_bands(width, height, |y, values| {
            let row = &self.vectors[(y * self.height / height).min(self.height - 1) * self.width..]
                [..self.width];
            for x in 0..width {
                let vector = row[(x * self.width / width).min(self.width - 1)];
                if vector == MotionVector::default() {
                    values.push(source[y * width + x]);
                    continue;
                }
                values.push(sample(
                    source,
                    width,
                    height,
                    index_to_f32(x) + f32::from(vector.x) * scale_x,
                    index_to_f32(y) + f32::from(vector.y) * scale_y,
                ));
            }
        });
        map.with_values(values)
    }
}

/// Moves depth maps to later frames on the CPU, for the effects that run
/// there. It keeps the brightness pyramids of the most recent frames, so it
/// can compare the frame of an effect with the frame that a map describes,
/// as `docs/motion-compensated-depth.md` explains.
#[derive(Debug, Default)]
pub struct DepthFollower {
    /// The pyramids of the most recent frames with their sequence numbers,
    /// oldest first.
    pyramids: VecDeque<(u64, LumaPyramid)>,
}

impl DepthFollower {
    /// The number of frames whose pyramids the follower keeps. A map whose
    /// frame is older than that is used as it is.
    pub const FRAMES: usize = 32;

    /// Returns `map` moved by the motion between the frame that it describes
    /// and `frame`, or `None` when the map is to be used as it is: it does
    /// not say which frame it describes, that frame is `frame` or is no
    /// longer kept, or nothing moved.
    ///
    /// Each call records `frame`, so the follower has to see every frame
    /// that a later map can describe.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::DownloadFailed`] if `frame` is on a device
    /// that cannot copy its pixels into host memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthFollower, DepthMap, Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dimensions = Dimensions::new(4, 2)?;
    /// let frame = VideoFrame::packed(dimensions, PixelFormat::Rgb8, 0, 1, vec![9; 24])?;
    /// let map = DepthMap::new(dimensions, vec![1.0; 8], 500.0)?.describing(1);
    ///
    /// assert_eq!(DepthFollower::default().follow(&frame, &map)?, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn follow(
        &mut self,
        frame: &VideoFrame,
        map: &DepthMap,
    ) -> Result<Option<DepthMap>, FrameError> {
        let current = LumaPyramid::new(frame)?;
        let moved = map
            .frame_sequence()
            .filter(|described| *described != frame.sequence())
            .and_then(|described| {
                self.pyramids
                    .iter()
                    .find(|(sequence, _)| *sequence == described)
            })
            .and_then(|(_, reference)| MotionField::between(&current, reference))
            .filter(|field| {
                field
                    .vectors()
                    .iter()
                    .any(|vector| *vector != MotionVector::default())
            })
            .map(|field| field.warp(map));

        self.pyramids
            .retain(|(sequence, _)| *sequence != frame.sequence());
        if self.pyramids.len() == Self::FRAMES {
            self.pyramids.pop_front();
        }
        self.pyramids.push_back((frame.sequence(), current));
        Ok(moved)
    }
}

/// The vector around `predicted` whose window in `then` differs least from
/// the window around `(x, y)` in `now`. The predicted vector wins a tie.
fn best_vector(
    now: &Plane,
    then: &Plane,
    x: usize,
    y: usize,
    predicted: MotionVector,
    search: i16,
) -> MotionVector {
    let x = x.cast_signed();
    let y = y.cast_signed();
    let mut best = predicted;
    let mut best_cost = now.difference(then, x, y, predicted, u32::MAX);
    for dy in -search..=search {
        for dx in -search..=search {
            if (dx, dy) == (0, 0) {
                continue;
            }
            let penalty = DISTANCE_PENALTY * u32::from(dx.unsigned_abs() + dy.unsigned_abs());
            // A candidate wins only with a lower cost, so its difference
            // need not be known beyond what the best cost leaves.
            let Some(limit) = best_cost.checked_sub(penalty).filter(|limit| *limit > 0) else {
                continue;
            };
            let candidate = predicted.offset(dx, dy);
            let cost = now.difference(then, x, y, candidate, limit) + penalty;
            if cost < best_cost {
                best = candidate;
                best_cost = cost;
            }
        }
    }
    best
}

#[expect(
    clippy::cast_precision_loss,
    reason = "frame and depth map sizes are well below 2^24"
)]
const fn index_to_f32(index: usize) -> f32 {
    index as f32
}

fn ratio(numerator: usize, denominator: usize) -> f32 {
    index_to_f32(numerator) / index_to_f32(denominator)
}

/// The depth at `(x, y)` in `values`, interpolated between the four nearest
/// samples. A position outside the map reads the nearest sample.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the position is clamped to the map before the cast"
)]
fn sample(values: &[f32], width: usize, height: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, index_to_f32(width - 1));
    let y = y.clamp(0.0, index_to_f32(height - 1));
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - index_to_f32(x0);
    let fy = y - index_to_f32(y0);
    weighted_depth([
        (values[y0 * width + x0], (1.0 - fx) * (1.0 - fy)),
        (values[y0 * width + x1], fx * (1.0 - fy)),
        (values[y1 * width + x0], (1.0 - fx) * fy),
        (values[y1 * width + x1], fx * fy),
    ])
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::Dimensions;

    const WIDTH: u32 = 160;
    const HEIGHT: u32 = 96;

    /// A grey scene with deterministic detail at four scales, as a
    /// photograph has, moved by `(shift_x, shift_y)` pixels. Each scale is a
    /// grid of blocks of 4, 8, 16 or 32 pixels with pseudo-random brightness.
    fn scene(shift_x: i16, shift_y: i16) -> Result<VideoFrame, FrameError> {
        let block = |x: i32, y: i32, size: i32| {
            let cell = x.div_euclid(size).cast_unsigned().wrapping_mul(0x9e37_79b9)
                ^ y.div_euclid(size).cast_unsigned().wrapping_mul(0x85eb_ca6b)
                ^ size.cast_unsigned().wrapping_mul(0x27d4_eb2f);
            let mixed = cell.wrapping_mul(0xc2b2_ae35) ^ (cell >> 15);
            u32::from(mixed.to_be_bytes()[1])
        };
        let grey = |x: i32, y: i32| {
            let sum: u32 = [4, 8, 16, 32].iter().map(|size| block(x, y, *size)).sum();
            u8::try_from(sum / 4).unwrap_or(u8::MAX)
        };
        let rgb = (0..HEIGHT.cast_signed())
            .flat_map(|y| {
                (0..WIDTH.cast_signed())
                    .flat_map(move |x| [grey(x - i32::from(shift_x), y - i32::from(shift_y)); 3])
            })
            .collect();
        VideoFrame::packed(
            Dimensions::new(WIDTH, HEIGHT)?,
            PixelFormat::Rgb8,
            0,
            0,
            rgb,
        )
    }

    /// The vectors of the samples that are at least `margin` from every
    /// edge: the most frequent vector, and the largest difference of any
    /// component of any vector from it.
    fn inner_vectors(field: &MotionField, margin: usize) -> (MotionVector, u16) {
        let vectors: Vec<MotionVector> = (margin..field.height - margin)
            .flat_map(|y| (margin..field.width - margin).map(move |x| (x, y)))
            .map(|(x, y)| field.nearest(x, y))
            .collect();
        let mut counts: BTreeMap<(i16, i16), usize> = BTreeMap::new();
        for vector in &vectors {
            *counts.entry((vector.x, vector.y)).or_default() += 1;
        }
        let (x, y) = counts
            .into_iter()
            .max_by_key(|(_, count)| *count)
            .map_or((0, 0), |(vector, _)| vector);
        let spread = vectors
            .iter()
            .map(|vector| vector.x.abs_diff(x).max(vector.y.abs_diff(y)))
            .max()
            .unwrap_or_default();
        (MotionVector { x, y }, spread)
    }

    #[test]
    fn a_pyramid_halves_each_level() -> Result<(), FrameError> {
        let dimensions = Dimensions::new(1280, 720)?;
        let frame = VideoFrame::packed(
            dimensions,
            PixelFormat::Rgb8,
            0,
            0,
            vec![0; dimensions.pixel_count() * 3],
        )?;

        let sizes: Vec<(usize, usize)> = LumaPyramid::new(&frame)?
            .levels
            .iter()
            .map(|plane| (plane.width, plane.height))
            .collect();

        assert_eq!(sizes, [(320, 180), (160, 90), (80, 45), (40, 22)]);
        Ok(())
    }

    // A sample whose surroundings look the same one pixel away keeps the
    // vector that the coarser level predicted, which can be one sample off
    // for a shift that the coarser level cannot represent.
    #[rstest]
    #[case::still(0, 0, 0)]
    #[case::to_the_right(6, 0, 0)]
    #[case::down_and_left(-9, 5, 1)]
    #[case::far(13, -10, 1)]
    fn the_field_points_to_where_the_scene_was(
        #[case] shift_x: i16,
        #[case] shift_y: i16,
        #[case] spread: u16,
    ) -> Result<(), FrameError> {
        let reference = LumaPyramid::new(&scene(0, 0)?)?;
        let current = LumaPyramid::new(&scene(shift_x, shift_y)?)?;

        let field = MotionField::between(&current, &reference).expect("the sizes are equal");

        assert_eq!(
            inner_vectors(&field, 24),
            (
                MotionVector {
                    x: -shift_x,
                    y: -shift_y
                },
                spread
            )
        );
        Ok(())
    }

    #[test]
    fn warping_moves_depth_with_the_scene() -> Result<(), Box<dyn std::error::Error>> {
        let reference = LumaPyramid::new(&scene(0, 0)?)?;
        let current = LumaPyramid::new(&scene(6, 0)?)?;
        let field = MotionField::between(&current, &reference).expect("the sizes are equal");
        // The left half of the reference frame is near, the right half far.
        let dimensions = Dimensions::new(WIDTH, HEIGHT)?;
        let width = WIDTH as usize;
        let map = DepthMap::new(
            dimensions,
            (0..dimensions.pixel_count())
                .map(|index| if index % width < 80 { 1.0 } else { 3.0 })
                .collect(),
            500.0,
        )?;

        let warped = field.warp(&map);

        let row = &warped.values_meters()[48 * width..][..width];
        assert_eq!(row[70..100], [[1.0; 16].as_slice(), &[3.0; 14]].concat());
        Ok(())
    }

    #[test]
    fn bands_keep_their_rows_in_order() {
        let values = in_bands(100, 200, |y, values| {
            values.extend((0..100).map(|x| y * 100 + x));
        });

        assert_eq!(values, (0..20_000).collect::<Vec<_>>());
    }

    /// A frame of the scene moved by `shift` pixels, with sequence number
    /// `sequence`.
    fn numbered(sequence: u64, shift: i16) -> Result<VideoFrame, FrameError> {
        let scene = scene(shift, 0)?;
        VideoFrame::packed(
            scene.dimensions(),
            scene.format(),
            0,
            sequence,
            scene.data()?.to_vec(),
        )
    }

    #[test]
    fn a_follower_moves_a_map_to_the_frames_after_the_one_that_it_describes()
    -> Result<(), Box<dyn std::error::Error>> {
        let dimensions = Dimensions::new(WIDTH, HEIGHT)?;
        let width = WIDTH as usize;
        let map = DepthMap::new(
            dimensions,
            (0..dimensions.pixel_count())
                .map(|index| if index % width < 80 { 1.0 } else { 3.0 })
                .collect(),
            500.0,
        )?
        .describing(1);
        let (first, second) = (numbered(1, 0)?, numbered(2, 6)?);
        let expected =
            MotionField::between(&LumaPyramid::new(&second)?, &LumaPyramid::new(&first)?)
                .map(|field| field.warp(&map));
        let mut follower = DepthFollower::default();

        let own_frame = follower.follow(&first, &map)?;
        let later_frame = follower.follow(&second, &map)?;
        let unknown_frame = follower.follow(&second, &map.clone().describing(7))?;

        assert_eq!(
            (own_frame, later_frame.is_some(), later_frame, unknown_frame),
            (None, true, expected, None)
        );
        Ok(())
    }

    #[test]
    fn a_follower_forgets_frames_older_than_its_ring() -> Result<(), Box<dyn std::error::Error>> {
        let map = DepthMap::new(Dimensions::new(WIDTH, HEIGHT)?, vec![1.0; 160 * 96], 500.0)?
            .describing(0);
        let mut follower = DepthFollower::default();
        follower.follow(&numbered(0, 0)?, &map)?;
        let frames = u64::try_from(DepthFollower::FRAMES)?;
        for sequence in 1..frames {
            follower.follow(&numbered(sequence, 0)?, &map)?;
        }

        let within = follower.follow(&numbered(frames, 6)?, &map)?.is_some();
        let beyond = follower.follow(&numbered(frames + 1, 6)?, &map)?.is_some();

        assert_eq!((within, beyond), (true, false));
        Ok(())
    }

    #[test]
    fn frames_of_different_sizes_have_no_field() -> Result<(), FrameError> {
        let small =
            VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![0; 24])?;

        assert_eq!(
            MotionField::between(
                &LumaPyramid::new(&small)?,
                &LumaPyramid::new(&scene(0, 0)?)?
            ),
            None
        );
        Ok(())
    }
}
