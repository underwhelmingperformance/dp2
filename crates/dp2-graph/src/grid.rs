// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{collections::BTreeSet, f64::consts::TAU};

use half::f16;

use crate::{
    GraphError, Model,
    proto::{
        GraphProto, NodeProto, TensorProto, ValueInfoProto,
        tensor_proto::{DataLocation, DataType},
        tensor_shape_proto::{Dimension, dimension},
        type_proto,
    },
};

/// The grid of patches that a vision transformer divides its input into.
/// The input is `rows` patches high and `columns` patches wide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchGrid {
    /// The number of patches from top to bottom.
    pub rows: u32,
    /// The number of patches from left to right.
    pub columns: u32,
}

impl PatchGrid {
    /// The grid for frames of `width` by `height` pixels, where `self` is
    /// the grid that a model was exported with. It has as many patches along
    /// its longer side as the exported grid, and the even number along its
    /// shorter side that comes nearest to the frames' shape. A grid that
    /// would then have more patches than the exported grid, as for square
    /// frames, is smaller along both sides, because a model's depth drifts
    /// on a grid that is larger than its export. Frames without a size keep
    /// the exported grid.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_graph::PatchGrid;
    ///
    /// let exported = PatchGrid {
    ///     rows: 30,
    ///     columns: 40,
    /// };
    /// assert_eq!(
    ///     exported.fitted(1280, 720),
    ///     PatchGrid {
    ///         rows: 22,
    ///         columns: 40
    ///     }
    /// );
    /// ```
    #[must_use]
    pub fn fitted(self, width: u32, height: u32) -> Self {
        let (longer, shorter) = (u64::from(width.max(height)), u64::from(width.min(height)));
        if shorter == 0 {
            return self;
        }
        let patches = u64::from(self.rows) * u64::from(self.columns);
        let sides = (1..=self.rows.max(self.columns) / 2)
            .rev()
            .map(|half| 2 * half)
            .find_map(|long| {
                // Half the patches along the shorter side, rounded to the
                // nearest whole number, and down from a half.
                let (halves, rest) = (
                    u64::from(long) * shorter / (2 * longer),
                    u64::from(long) * shorter % (2 * longer),
                );
                let short = (2 * (halves + u64::from(rest > longer))).max(2);
                (u64::from(long) * short <= patches)
                    .then(|| u32::try_from(short).ok().map(|short| (long, short)))
                    .flatten()
            });
        match sides {
            Some((long, short)) if width >= height => Self {
                rows: short,
                columns: long,
            },
            Some((long, short)) => Self {
                rows: long,
                columns: short,
            },
            None => self,
        }
    }
}

/// The base of the periods of the rotary position angles, as in `DINOv3`.
const PERIOD_BASE: f64 = 100.0;

/// The largest number of tokens besides the patches, such as class and
/// register tokens, that the rewrite recognises in a shape constant.
const MAX_EXTRA_TOKENS: i64 = 64;

/// The operators that a graph normalises its pixels with before the patch
/// embedding.
const ELEMENTWISE_OPERATORS: [&str; 5] = ["Sub", "Div", "Mul", "Add", "Cast"];

/// The operators whose later inputs are shapes or positions along an axis.
const SHAPE_OPERATORS: [&str; 3] = ["Reshape", "Expand", "Slice"];

impl Model {
    /// The grid of patches of the model's input, which the graph's patch
    /// embedding determines.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::NoPatchGrid`] if the graph has no input that a
    /// patch embedding divides into a grid.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::{Model, PatchGrid};
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// assert_eq!(
    ///     model.patch_grid()?,
    ///     PatchGrid {
    ///         rows: 30,
    ///         columns: 40
    ///     }
    /// );
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn patch_grid(&self) -> Result<PatchGrid, GraphError> {
        let layout = Layout::of(self.graph()?)?;
        let side = |patches: i64| u32::try_from(patches).map_err(|_| GraphError::NoPatchGrid);
        Ok(PatchGrid {
            rows: side(layout.rows)?,
            columns: side(layout.columns)?,
        })
    }

    /// Returns a copy of the model for an input of `grid` patches, so one
    /// exported model serves frames of any aspect ratio.
    ///
    /// A Depth Pro 2 graph depends on its grid in four places, and the copy
    /// has all four for the new grid:
    ///
    /// - The tables of rotary position angles, which have one row for each
    ///   patch. The rewrite computes them as `DINOv3` does, and first checks
    ///   that the same computation gives the graph's own tables.
    /// - The shape constants of `Reshape`, `Expand` and `Slice` nodes that
    ///   contain the number of tokens of one or more frames, or the grid.
    /// - The input's width, which the graph multiplies the inverse depth by
    ///   before it divides the focal length by the product.
    /// - The sizes of the inputs and outputs. The recorded shapes of
    ///   intermediate tensors are dropped.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnevenPatchGrid`] for a grid with an odd or
    /// zero number of rows or columns, [`GraphError::NoPatchGrid`] and
    /// [`GraphError::NoPositionTables`] for a graph that is not such a
    /// vision transformer, and [`GraphError::UnknownPositionTable`],
    /// [`GraphError::UnknownTokenCounts`] and
    /// [`GraphError::UnknownDepthScale`] for a graph that depends on its
    /// grid in a way that the rewrite does not recognise.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::{Model, PatchGrid};
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// let widescreen = model.to_patch_grid(PatchGrid {
    ///     rows: 22,
    ///     columns: 40,
    /// })?;
    /// widescreen.save("depthpro2-s-640x352.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn to_patch_grid(&self, grid: PatchGrid) -> Result<Self, GraphError> {
        let uneven = |side: u32| side == 0 || side % 2 == 1;
        if uneven(grid.rows) || uneven(grid.columns) {
            return Err(GraphError::UnevenPatchGrid {
                rows: grid.rows,
                columns: grid.columns,
            });
        }
        let old = Layout::of(self.graph()?)?;
        let new = Layout {
            rows: i64::from(grid.rows),
            columns: i64::from(grid.columns),
            ..old.clone()
        };

        let mut rewritten = self.clone();
        let graph = rewritten.graph_mut()?;
        let width = depth_scale(graph, &old)?;
        let shapes = shape_constants(graph);
        let mut tables = 0;
        for tensor in &mut graph.initializer {
            let name = tensor.name.as_deref().unwrap_or_default();
            if name == width {
                set_floats(tensor, &[new.width()]);
            } else if shapes.contains(name) {
                if let Some(values) = integers(tensor) {
                    set_integers(tensor, &old.reshaped(&values, &new));
                }
            } else if position_table(tensor, &old, &new)? {
                tables += 1;
            }
        }
        if tables == 0 {
            return Err(GraphError::NoPositionTables);
        }
        for value in graph.input.iter_mut().chain(&mut graph.output) {
            old.resize(value, &new);
        }
        for value in &mut graph.value_info {
            if let Some(tensor) = tensor_type_mut(value) {
                tensor.shape = None;
            }
        }
        Ok(rewritten)
    }
}

/// How a graph's sizes follow from its patch grid.
#[derive(Debug, Clone)]
struct Layout {
    /// The graph input that the patch embedding reads.
    pixels: String,
    /// The side of a patch in pixels.
    patch: i64,
    rows: i64,
    columns: i64,
    /// The tokens of a frame besides its patches.
    extra: i64,
}

impl Layout {
    /// Reads the layout from the patch embedding, which is a convolution
    /// whose stride is its kernel, over a graph input that the graph may
    /// normalise first, and from the shape constants.
    fn of(graph: &GraphProto) -> Result<Self, GraphError> {
        let constants: BTreeSet<&str> = graph
            .initializer
            .iter()
            .filter_map(|tensor| tensor.name.as_deref())
            .collect();
        let (pixels, patch, height, width) = graph
            .node
            .iter()
            .filter(|node| node.op_type.as_deref() == Some("Conv"))
            .find_map(|node| {
                let name = pixel_source(graph, node.input.first()?);
                let input = graph
                    .input
                    .iter()
                    .find(|value| value.name.as_deref() == Some(name))?;
                let [.., height, width] = *sizes(input)?.as_slice() else {
                    return None;
                };
                let [patch, across] = *attribute_ints(node, "kernel_shape")? else {
                    return None;
                };
                let divides = patch > 0 && height % patch == 0 && width % patch == 0;
                (!constants.contains(name)
                    && patch == across
                    && attribute_ints(node, "strides") == Some(&[patch, patch])
                    && divides)
                    .then(|| (name.to_owned(), patch, height, width))
            })
            .ok_or(GraphError::NoPatchGrid)?;
        let mut layout = Self {
            pixels,
            patch,
            rows: height / patch,
            columns: width / patch,
            extra: 0,
        };

        let shapes = shape_constants(graph);
        let extras: BTreeSet<i64> = graph
            .initializer
            .iter()
            .filter(|tensor| shapes.contains(tensor.name.as_deref().unwrap_or_default()))
            .filter_map(integers)
            .flatten()
            .map(|value| value - layout.tokens())
            .filter(|extra| (1..=MAX_EXTRA_TOKENS).contains(extra))
            .collect();
        layout.extra = match *extras.iter().collect::<Vec<_>>() {
            [] => 0,
            [extra] => *extra,
            _ => return Err(GraphError::UnknownTokenCounts),
        };
        Ok(layout)
    }

    const fn tokens(&self) -> i64 {
        self.rows * self.columns
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "an input is a few thousand pixels wide at most"
    )]
    const fn width(&self) -> f32 {
        (self.columns * self.patch) as f32
    }

    /// A size that counts the tokens of one or more frames of this layout,
    /// with or without the extra tokens, as the same count for `new`. Any
    /// other size stays as it is.
    fn recounted(&self, size: i64, new: &Self) -> i64 {
        let (frames, rest) = (size / self.tokens(), size % self.tokens());
        if frames < 1 {
            return size;
        }
        if rest == 0 {
            return frames * new.tokens();
        }
        if rest == self.extra {
            return frames * new.tokens() + new.extra;
        }
        size
    }

    /// The values of a shape constant for `new`: the rows and columns of
    /// this grid where the constant has them side by side, and the token
    /// counts.
    fn reshaped(&self, values: &[i64], new: &Self) -> Vec<i64> {
        let mut reshaped = Vec::with_capacity(values.len());
        let mut rest = values;
        while let [first, others @ ..] = rest {
            if let [columns, after @ ..] = others
                && (*first, *columns) == (self.rows, self.columns)
            {
                reshaped.extend([new.rows, new.columns]);
                rest = after;
                continue;
            }
            reshaped.push(self.recounted(*first, new));
            rest = others;
        }
        reshaped
    }

    /// Changes the sizes of a graph input or output to those of `new`: the
    /// height and width of the pixels and of an output of their size, and
    /// the token counts of the state.
    fn resize(&self, value: &mut ValueInfoProto, new: &Self) {
        let Some(old_sizes) = sizes(value) else {
            return;
        };
        let pixels = [self.rows * self.patch, self.columns * self.patch];
        let resized = match *old_sizes.as_slice() {
            [ref leading @ .., height, width] if [height, width] == pixels => leading
                .iter()
                .copied()
                .chain([new.rows * new.patch, new.columns * new.patch])
                .collect(),
            _ if value.name.as_deref() == Some(self.pixels.as_str()) => old_sizes,
            _ => old_sizes
                .iter()
                .map(|&size| self.recounted(size, new))
                .collect::<Vec<_>>(),
        };
        let Some(shape) = tensor_type_mut(value).and_then(|tensor| tensor.shape.as_mut()) else {
            return;
        };
        for (dimension, size) in shape.dim.iter_mut().zip(resized) {
            dimension.value = Some(dimension::Value::DimValue(size));
        }
    }
}

/// The tensor that `name` is computed from by nodes that keep the shape of
/// their first input, as the normalisation of the pixels does.
fn pixel_source<'a>(graph: &'a GraphProto, name: &'a str) -> &'a str {
    let mut source = name;
    while let Some(first) = graph
        .node
        .iter()
        .find(|node| {
            node.output.iter().any(|output| output == source)
                && node
                    .op_type
                    .as_deref()
                    .is_some_and(|operator| ELEMENTWISE_OPERATORS.contains(&operator))
        })
        .and_then(|node| node.input.first())
    {
        source = first;
    }
    source
}

/// The names of the constants that nodes read as a shape or as positions
/// along an axis.
fn shape_constants(graph: &GraphProto) -> BTreeSet<String> {
    graph
        .node
        .iter()
        .filter(|node| {
            node.op_type
                .as_deref()
                .is_some_and(|operator| SHAPE_OPERATORS.contains(&operator))
        })
        .flat_map(|node| node.input.iter().skip(1).cloned())
        .collect()
}

/// The name of the constant with the input's width, which the graph
/// multiplies the inverse depth by before a focal length input is divided by
/// the product. A half-precision variant casts the focal length first.
fn depth_scale(graph: &GraphProto, layout: &Layout) -> Result<String, GraphError> {
    let produced_by = |name: &str| {
        graph
            .node
            .iter()
            .find(|node| node.output.iter().any(|output| output == name))
    };
    let is_input = |name: &str| {
        name != layout.pixels
            && graph
                .input
                .iter()
                .any(|value| value.name.as_deref() == Some(name))
    };
    let from_input = |name: &str| {
        is_input(name)
            || produced_by(name).is_some_and(|node| {
                node.op_type.as_deref() == Some("Cast")
                    && node.input.first().is_some_and(|source| is_input(source))
            })
    };
    graph
        .node
        .iter()
        .filter(|node| node.op_type.as_deref() == Some("Div"))
        .filter_map(|node| match node.input.as_slice() {
            [focal, product] if from_input(focal) => produced_by(product),
            _ => None,
        })
        .filter(|product| product.op_type.as_deref() == Some("Mul"))
        .flat_map(|product| &product.input)
        .find(|name| {
            graph
                .initializer
                .iter()
                .find(|tensor| tensor.name.as_deref() == Some(name.as_str()))
                .and_then(floats)
                .is_some_and(|values| *values == [layout.width()])
        })
        .cloned()
        .ok_or(GraphError::UnknownDepthScale)
}

/// Replaces `tensor` with the table for `new` when it is a table of rotary
/// position angles for `old`, and returns whether it was one. A constant
/// with one row for each patch that is neither the cosines nor the sines is
/// an error, because the rewrite would leave it with the wrong size.
fn position_table(
    tensor: &mut TensorProto,
    old: &Layout,
    new: &Layout,
) -> Result<bool, GraphError> {
    let [patches, width] = *tensor.dims.as_slice() else {
        return Ok(false);
    };
    let Some(values) = floats(tensor) else {
        return Ok(false);
    };
    let Ok(angles) = usize::try_from(width) else {
        return Ok(false);
    };
    if patches != old.tokens() || angles == 0 || angles % 4 != 0 {
        return Ok(false);
    }
    // Half precision represents a value near one to about 5e-4.
    let tolerance = if tensor.data_type == Some(DataType::Float16 as i32) {
        2e-3
    } else {
        1e-5
    };
    let same = |table: &[f32]| {
        table.len() == values.len()
            && table
                .iter()
                .zip(&values)
                .all(|(computed, stored)| (computed - stored).abs() <= tolerance)
    };
    let (old_cosines, old_sines) = position_tables(old.rows, old.columns, angles);
    let (cosines, sines) = position_tables(new.rows, new.columns, angles);
    let table = if same(&old_cosines) {
        cosines
    } else if same(&old_sines) {
        sines
    } else {
        return Err(GraphError::UnknownPositionTable(
            tensor.name.clone().unwrap_or_default(),
        ));
    };
    tensor.dims = vec![new.tokens(), width];
    set_floats(tensor, &table);
    Ok(true)
}

/// The cosines and the sines of the rotary position angles of a grid of
/// `rows` by `columns` patches, one row of `width` values for each patch.
///
/// The centre of each patch has a coordinate from -1 to 1 along the longer
/// side of the grid, and the shorter side uses the same scale. An angle is a
/// coordinate times a full turn, divided by one of `width / 4` periods from
/// 1 up to the period base. A row contains the angles of the patch's vertical
/// coordinate, then those of its horizontal coordinate, and then both again.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the tables contain single-precision values"
)]
fn position_tables(rows: i64, columns: i64, width: usize) -> (Vec<f32>, Vec<f32>) {
    let quarter = u32::try_from(width / 4).unwrap_or(u32::MAX);
    let periods: Vec<f64> = (0..quarter)
        .map(|index| PERIOD_BASE.powf(f64::from(index) / f64::from(quarter)))
        .collect();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a grid has a few hundred patches along a side at most"
    )]
    let coordinate = |index: i64| 2.0 * (index as f64 + 0.5) / rows.max(columns) as f64 - 1.0;
    let mut cosines = Vec::new();
    let mut sines = Vec::new();
    for row in 0..rows {
        for column in 0..columns {
            let angles: Vec<f64> = [coordinate(row), coordinate(column)]
                .into_iter()
                .flat_map(|coordinate| periods.iter().map(move |period| TAU * coordinate / period))
                .collect();
            for _ in 0..2 {
                cosines.extend(angles.iter().map(|angle| angle.cos() as f32));
                sines.extend(angles.iter().map(|angle| angle.sin() as f32));
            }
        }
    }
    (cosines, sines)
}

/// The fixed sizes of a tensor's dimensions, or `None` when the tensor has
/// no shape or a dimension without a fixed size.
fn sizes(value: &ValueInfoProto) -> Option<Vec<i64>> {
    let Some(type_proto::Value::TensorType(tensor)) = &value.r#type.as_ref()?.value else {
        return None;
    };
    tensor
        .shape
        .as_ref()?
        .dim
        .iter()
        .map(|dimension: &Dimension| match dimension.value {
            Some(dimension::Value::DimValue(size)) => Some(size),
            _ => None,
        })
        .collect()
}

fn tensor_type_mut(value: &mut ValueInfoProto) -> Option<&mut type_proto::Tensor> {
    match &mut value.r#type.as_mut()?.value {
        Some(type_proto::Value::TensorType(tensor)) => Some(tensor),
        _ => None,
    }
}

fn attribute_ints<'a>(node: &'a NodeProto, name: &str) -> Option<&'a [i64]> {
    node.attribute
        .iter()
        .find(|attribute| attribute.name.as_deref() == Some(name))
        .map(|attribute| attribute.ints.as_slice())
}

fn embedded(tensor: &TensorProto) -> bool {
    tensor.data_location != Some(DataLocation::External as i32)
}

/// The values of a constant of 64-bit integers that the model file contains.
fn integers(tensor: &TensorProto) -> Option<Vec<i64>> {
    if tensor.data_type != Some(DataType::Int64 as i32) || !embedded(tensor) {
        return None;
    }
    Some(match &tensor.raw_data {
        Some(raw) => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| i64::from_le_bytes(*bytes))
            .collect(),
        None => tensor.int64_data.clone(),
    })
}

/// Writes `values` where the constant kept its values.
fn set_integers(tensor: &mut TensorProto, values: &[i64]) {
    let Some(raw) = &mut tensor.raw_data else {
        tensor.int64_data = values.to_vec();
        return;
    };
    *raw = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
}

/// The values of a single-precision or half-precision constant that the
/// model file contains, as single precision.
fn floats(tensor: &TensorProto) -> Option<Vec<f32>> {
    if !embedded(tensor) {
        return None;
    }
    let half = tensor.data_type == Some(DataType::Float16 as i32);
    if !half && tensor.data_type != Some(DataType::Float as i32) {
        return None;
    }
    Some(match (&tensor.raw_data, half) {
        (Some(raw), false) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect(),
        (Some(raw), true) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| f16::from_le_bytes(*bytes).to_f32())
            .collect(),
        (None, false) => tensor.float_data.clone(),
        // ONNX keeps half-precision values without raw data as their bits.
        (None, true) => tensor
            .int32_data
            .iter()
            .map(|bits| f16::from_bits(u16::try_from(*bits).unwrap_or_default()).to_f32())
            .collect(),
    })
}

/// Writes `values` in the constant's precision, where it kept its values.
fn set_floats(tensor: &mut TensorProto, values: &[f32]) {
    let halves = || values.iter().map(|value| f16::from_f32(*value));
    let half = tensor.data_type == Some(DataType::Float16 as i32);
    if let Some(raw) = &mut tensor.raw_data {
        *raw = if half {
            halves().flat_map(f16::to_le_bytes).collect()
        } else {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        return;
    }
    if half {
        // ONNX keeps half-precision values without raw data as their bits.
        tensor.int32_data = halves().map(|value| i32::from(value.to_bits())).collect();
        return;
    }
    tensor.float_data = values.to_vec();
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::proto::{
        AttributeProto, ModelProto, TensorShapeProto, TypeProto, attribute_proto::AttributeType,
        tensor_proto::DataType, tensor_shape_proto, type_proto,
    };

    fn value(name: &str, shape: Option<&[i64]>) -> ValueInfoProto {
        let shape = shape.map(|dims| TensorShapeProto {
            dim: dims
                .iter()
                .map(|&size| tensor_shape_proto::Dimension {
                    value: Some(tensor_shape_proto::dimension::Value::DimValue(size)),
                    ..tensor_shape_proto::Dimension::default()
                })
                .collect(),
        });
        ValueInfoProto {
            name: Some(name.to_owned()),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: Some(DataType::Float as i32),
                    shape,
                })),
                ..TypeProto::default()
            }),
            ..ValueInfoProto::default()
        }
    }

    fn node(op_type: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
        NodeProto {
            input: inputs.iter().map(|&name| name.to_owned()).collect(),
            output: outputs.iter().map(|&name| name.to_owned()).collect(),
            op_type: Some(op_type.to_owned()),
            ..NodeProto::default()
        }
    }

    fn ints(name: &str, values: &[i64]) -> AttributeProto {
        AttributeProto {
            name: Some(name.to_owned()),
            r#type: Some(AttributeType::Ints as i32),
            ints: values.to_vec(),
            ..AttributeProto::default()
        }
    }

    fn shape_constant(name: &str, values: &[i64]) -> TensorProto {
        TensorProto {
            name: Some(name.to_owned()),
            dims: vec![i64::try_from(values.len()).expect("a short list")],
            data_type: Some(DataType::Int64 as i32),
            int64_data: values.to_vec(),
            ..TensorProto::default()
        }
    }

    fn floats(name: &str, dims: &[i64], values: Vec<f32>) -> TensorProto {
        TensorProto {
            name: Some(name.to_owned()),
            dims: dims.to_vec(),
            data_type: Some(DataType::Float as i32),
            float_data: values,
            ..TensorProto::default()
        }
    }

    /// What a test graph contains besides its fixed nodes.
    struct Parts {
        /// The input's height and width in pixels.
        pixels: [i64; 2],
        cosines: Vec<f32>,
        sines: Vec<f32>,
        /// The patches, the patches with one extra token, and two frames of
        /// patches, as the graph's shape constants and state use them.
        tokens: [i64; 3],
        grid: [i64; 2],
        /// The constant that the graph multiplies the inverse depth by.
        width: Option<f32>,
        intermediate_shape: Option<Vec<i64>>,
    }

    /// A graph with what a Depth Pro 2 graph has that depends on its patch
    /// grid: a patch embedding of normalised pixels with patches of two
    /// pixels, position tables
    /// of eight values for each patch, shape constants, a state of two
    /// frames, and a depth that is the focal length divided by the width
    /// times the inverse depth.
    fn graph(parts: Parts) -> Model {
        let [height, width] = parts.pixels;
        let [tokens, with_extra, state] = parts.tokens;
        let [rows, columns] = parts.grid;
        let mut embedding = node("Conv", &["normalised", "kernel"], &["embedded"]);
        embedding.attribute = vec![ints("kernel_shape", &[2, 2]), ints("strides", &[2, 2])];
        let mut initializer = vec![
            floats("cosines", &[tokens, 8], parts.cosines),
            floats("sines", &[tokens, 8], parts.sines),
            shape_constant("to_tokens", &[1, with_extra, 3]),
            shape_constant("to_image", &[1, 5, rows, columns]),
            shape_constant("frame", &[tokens]),
            shape_constant("zero", &[0]),
            shape_constant("mask", &[1, tokens]),
            floats("mean", &[], vec![0.5]),
            floats("deviation", &[], vec![0.25]),
        ];
        initializer.extend(parts.width.map(|width| floats("width", &[], vec![width])));
        Model::from_proto(ModelProto {
            graph: Some(GraphProto {
                node: vec![
                    node("Sub", &["pixel_values", "mean"], &["centred"]),
                    node("Div", &["centred", "deviation"], &["normalised"]),
                    embedding,
                    node("Reshape", &["embedded", "to_tokens"], &["tokens"]),
                    node("Mul", &["tokens", "cosines"], &["rotated"]),
                    node("Mul", &["rotated", "sines"], &["turned"]),
                    node("Slice", &["past", "frame", "zero"], &["kept"]),
                    node("Expand", &["kept", "mask"], &["present"]),
                    node("Reshape", &["turned", "to_image"], &["inverse"]),
                    node("Mul", &["inverse", "width"], &["scaled"]),
                    node("Div", &["f_px", "scaled"], &["depth_meters"]),
                ],
                initializer,
                input: vec![
                    value("pixel_values", Some(&[1, 3, height, width])),
                    value("f_px", Some(&[1])),
                    value("past", Some(&[1, 2, state, 3])),
                ],
                output: vec![
                    value("depth_meters", Some(&[1, height, width])),
                    value("present", Some(&[1, 2, state, 3])),
                ],
                value_info: vec![value("tokens", parts.intermediate_shape.as_deref())],
                ..GraphProto::default()
            }),
            ..ModelProto::default()
        })
    }

    /// A graph for two rows of four patches.
    fn wide(change: impl FnOnce(&mut Parts)) -> Model {
        let (cosines, sines) = position_tables(2, 4, 8);
        let mut parts = Parts {
            pixels: [4, 8],
            cosines,
            sines,
            tokens: [8, 9, 16],
            grid: [2, 4],
            width: Some(8.0),
            intermediate_shape: Some(vec![1, 9, 3]),
        };
        change(&mut parts);
        graph(parts)
    }

    #[rstest]
    #[case::the_exported_shape((640, 480), (30, 40))]
    #[case::widescreen((1280, 720), (22, 40))]
    #[case::full_hd((1920, 1080), (22, 40))]
    #[case::sixteen_to_ten((1280, 800), (24, 40))]
    #[case::ultrawide((2560, 1080), (16, 40))]
    #[case::portrait((720, 1280), (40, 22))]
    #[case::square_with_no_more_patches_than_the_export((720, 720), (34, 34))]
    #[case::no_frame((0, 480), (30, 40))]
    fn fits_a_grid_to_the_shape_of_the_frames(
        #[case] (width, height): (u32, u32),
        #[case] (rows, columns): (u32, u32),
    ) {
        let exported = PatchGrid {
            rows: 30,
            columns: 40,
        };

        assert_eq!(exported.fitted(width, height), PatchGrid { rows, columns });
    }

    #[test]
    fn reads_the_grid_from_the_patch_embedding() -> Result<(), GraphError> {
        assert_eq!(
            wide(|_| {}).patch_grid()?,
            PatchGrid {
                rows: 2,
                columns: 4
            }
        );
        Ok(())
    }

    /// In a square grid of two by two patches, the patch centres are half
    /// the longer side from the middle in each direction. The two periods
    /// are 1 and 10, so the angles are a half turn and a twentieth of a
    /// turn, down and across, and each patch has them twice.
    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the tables contain single-precision values"
    )]
    fn rewrites_everything_that_depends_on_the_grid() -> Result<(), GraphError> {
        let (near_zero, small, large) = (PI.sin() as f32, (PI / 10.0).sin() as f32, {
            (PI / 10.0).cos() as f32
        });
        let cosines = [-1.0, large, -1.0, large].repeat(8);
        let sines: Vec<f32> = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
            .into_iter()
            .flat_map(|(down, across): (f32, f32)| {
                [
                    down * near_zero,
                    down * small,
                    across * near_zero,
                    across * small,
                ]
                .repeat(2)
            })
            .collect();

        let square = wide(|_| {}).to_patch_grid(PatchGrid {
            rows: 2,
            columns: 2,
        })?;

        assert_eq!(
            square,
            graph(Parts {
                pixels: [4, 4],
                cosines,
                sines,
                tokens: [4, 5, 8],
                grid: [2, 2],
                width: Some(4.0),
                intermediate_shape: None,
            })
        );
        Ok(())
    }

    #[test]
    fn the_same_grid_gives_the_same_tables() -> Result<(), GraphError> {
        let original = wide(|parts| parts.intermediate_shape = None);

        let again = original.to_patch_grid(PatchGrid {
            rows: 2,
            columns: 4,
        })?;

        assert_eq!(again, original);
        Ok(())
    }

    #[test]
    fn refuses_a_grid_that_is_not_even() {
        assert_matches!(
            wide(|_| {}).to_patch_grid(PatchGrid {
                rows: 3,
                columns: 4
            }),
            Err(GraphError::UnevenPatchGrid {
                rows: 3,
                columns: 4
            })
        );
    }

    #[test]
    fn refuses_a_table_that_it_cannot_compute() {
        let model = wide(|parts| parts.sines[3] += 0.5);

        assert_matches!(
            model.to_patch_grid(PatchGrid { rows: 2, columns: 2 }),
            Err(GraphError::UnknownPositionTable(name)) if name == "sines"
        );
    }

    #[test]
    fn refuses_a_graph_whose_depth_scale_it_cannot_find() {
        let model = wide(|parts| parts.width = Some(7.0));

        assert_matches!(
            model.to_patch_grid(PatchGrid {
                rows: 2,
                columns: 2
            }),
            Err(GraphError::UnknownDepthScale)
        );
    }
}
