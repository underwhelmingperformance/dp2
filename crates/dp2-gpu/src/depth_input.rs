// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::DepthMap;

use crate::resources::HostBuffer;

/// The depth values that a pass reads, in metres and in row-major order.
///
/// A pass uploads plain values on every run. It uploads a depth map only
/// when it differs from the map that the pass uploaded last, so frames that
/// use the same depth map do not upload it again.
///
/// # Examples
///
/// ```
/// use dp2_core::{DepthMap, Dimensions};
/// use dp2_gpu::DepthInput;
///
/// let map = DepthMap::new(Dimensions::new(2, 1)?, vec![1.0, 2.0], 500.0)?;
/// assert!(matches!(DepthInput::from(&map), DepthInput::Map(_)));
/// assert!(matches!(
///     DepthInput::from(&[1.0, 2.0]),
///     DepthInput::Values(_)
/// ));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub enum DepthInput<'a> {
    /// Values that the pass uploads on every run.
    Values(&'a [f32]),
    /// A depth map that the pass uploads when it changes.
    Map(&'a DepthMap),
}

impl<'a> DepthInput<'a> {
    /// The depth values.
    pub(crate) fn values(self) -> &'a [f32] {
        match self {
            Self::Values(values) => values,
            Self::Map(map) => map.values_meters(),
        }
    }
}

impl<'a> From<&'a [f32]> for DepthInput<'a> {
    fn from(values: &'a [f32]) -> Self {
        Self::Values(values)
    }
}

impl<'a, const N: usize> From<&'a [f32; N]> for DepthInput<'a> {
    fn from(values: &'a [f32; N]) -> Self {
        Self::Values(values)
    }
}

impl<'a> From<&'a Vec<f32>> for DepthInput<'a> {
    fn from(values: &'a Vec<f32>) -> Self {
        Self::Values(values)
    }
}

impl<'a> From<&'a DepthMap> for DepthInput<'a> {
    fn from(map: &'a DepthMap) -> Self {
        Self::Map(map)
    }
}

/// The depth map in a pass's upload buffer, if the buffer contains a depth
/// map. The clone keeps the map's values alive, so a later map cannot reuse
/// their memory and pass for the uploaded one.
#[derive(Default)]
pub(crate) struct UploadedDepth(Option<DepthMap>);

impl UploadedDepth {
    /// Writes `depth` into `buffer`, unless `depth` is the map that `buffer`
    /// already contains. The caller has waited for the submissions that read
    /// `buffer`.
    pub(crate) fn write(&mut self, buffer: &mut HostBuffer, depth: DepthInput<'_>) {
        if let DepthInput::Map(map) = depth
            && self
                .0
                .as_ref()
                .is_some_and(|uploaded| uploaded.shares_values_with(map))
        {
            return;
        }
        let bytes: Vec<u8> = depth
            .values()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        buffer.write(0, &bytes);
        self.0 = match depth {
            DepthInput::Map(map) => Some(map.clone()),
            DepthInput::Values(_) => None,
        };
    }
}
