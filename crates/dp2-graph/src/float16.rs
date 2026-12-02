// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashMap, HashSet};

use half::f16;

use crate::{
    GraphError, Model,
    proto::{
        AttributeProto, GraphProto, NodeProto, TensorProto, TypeProto, ValueInfoProto,
        attribute_proto::AttributeType,
        tensor_proto::{DataLocation, DataType},
        type_proto,
    },
};

/// The operators that the conversion handles. Every float input of these
/// operators may be half precision, and none of them has a float input that
/// must stay single precision, such as `Resize`'s scales.
const CONVERTIBLE_OPERATORS: &[&str] = &[
    "Add",
    "Cast",
    "Concat",
    "Constant",
    "Conv",
    "ConvTranspose",
    "Div",
    "Erf",
    "Expand",
    "Gather",
    "Gemm",
    "Identity",
    "LayerNormalization",
    "MatMul",
    "Mul",
    "Neg",
    "ReduceMean",
    "ReduceSum",
    "Relu",
    "Reshape",
    "Slice",
    "Softmax",
    "Split",
    "Squeeze",
    "Sub",
    "Transpose",
    "Unsqueeze",
];

/// Weights closer to zero than this become this value, so they do not round
/// to zero in half precision.
const MIN_MAGNITUDE: f32 = 1e-7;
/// Weights larger than this become this value. This is the limit that
/// `onnxconverter-common` uses, which keeps sums of large weights finite.
const MAX_MAGNITUDE: f32 = 1e4;

impl Model {
    /// Returns a copy of the model that computes in half precision, except
    /// in the nodes whose operator or name is in `single_precision`. Its inputs
    /// and outputs stay single precision: the graph casts each input to half
    /// precision and each output back, and it casts around the nodes that
    /// stay single precision. Weights that only those nodes read stay single
    /// precision too.
    ///
    /// Some runtimes compute every operator of a half-precision graph in half
    /// precision, and a model's activations can exceed half precision's range
    /// in some operators. Keeping those operators in single precision avoids
    /// that at a small cost.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnsupportedOperator`] if the graph uses an
    /// operator that the conversion does not handle,
    /// [`GraphError::ExternalData`] if a weight is stored outside the model
    /// file, and [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// model
    ///     .to_float16(&["Softmax"])?
    ///     .save("depthpro2-s-fp16.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn to_float16(&self, single_precision: &[&str]) -> Result<Self, GraphError> {
        self.to_float16_with_boundary(single_precision, &[])
    }

    /// Converts the model as [`Model::to_float16`] does, except that the
    /// graph inputs and outputs named in `half_precision` become half
    /// precision themselves, and the graph does not cast them.
    ///
    /// A streaming graph returns its state as outputs and reads it again as
    /// inputs on the next run. Casting that state to single precision at the
    /// output and back at the input costs time on every run and changes
    /// nothing, so a caller lists the state's inputs and outputs here and
    /// passes the state between runs in half precision.
    ///
    /// An input that only single-precision nodes read, and an output that a
    /// single-precision node writes, stay single precision.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Model::to_float16`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s-stream4.onnx".as_ref())?;
    /// model
    ///     .to_float16_with_boundary(&["Softmax"], &["past_keys_5", "present_keys_5"])?
    ///     .save("depthpro2-s-stream4-fp16.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn to_float16_with_boundary(
        &self,
        single_precision: &[&str],
        half_precision: &[&str],
    ) -> Result<Self, GraphError> {
        let mut converted = self.clone();
        convert_graph(converted.graph_mut()?, single_precision, half_precision)?;
        Ok(converted)
    }
}

fn convert_graph(
    graph: &mut GraphProto,
    single_precision: &[&str],
    half_boundary: &[&str],
) -> Result<(), GraphError> {
    for node in &graph.node {
        let operator = node.op_type.as_deref().unwrap_or_default();
        let standard = matches!(node.domain.as_deref(), None | Some("" | "ai.onnx"));
        if !standard || !CONVERTIBLE_OPERATORS.contains(&operator) {
            return Err(GraphError::UnsupportedOperator(operator.to_owned()));
        }
    }
    let plan = Plan::new(graph, single_precision);

    for tensor in &mut graph.initializer {
        if !tensor
            .name
            .as_ref()
            .is_some_and(|name| plan.single_tensors.contains(name))
        {
            convert_tensor(tensor)?;
        }
    }
    for node in &mut graph.node {
        for attribute in &mut node.attribute {
            convert_attribute(attribute)?;
        }
    }
    for value in &mut graph.value_info {
        set_float16(value);
    }

    // The casts around the nodes that stay single precision go in before the
    // graph's inputs and outputs are renamed, so they see the tensors' own
    // names.
    let mut added = Vec::new();
    let nodes = std::mem::take(&mut graph.node);
    for node in nodes {
        if plan.keeps(&node) {
            graph
                .node
                .extend(plan.single_precision_node(node, &mut added));
        } else {
            graph.node.push(node);
        }
    }
    plan.cast_boundary(graph, half_boundary, &mut added);
    graph
        .value_info
        .retain(|value| plan.has_half_copy(&value_name(value)));
    graph.value_info.extend(added);
    Ok(())
}

/// Which tensors of a graph stay single precision during a conversion.
struct Plan<'a> {
    single_precision: &'a [&'a str],
    float_tensors: HashSet<String>,
    /// Weights and graph inputs that only single-precision nodes read. They
    /// stay single precision, so they are not cast to half precision and
    /// back.
    single_tensors: HashSet<String>,
    /// Graph outputs that a single-precision node writes, which stay single
    /// precision for the same reason.
    single_outputs: HashSet<String>,
    /// Float tensors that single-precision nodes write, other than graph
    /// outputs. Single-precision readers read them directly.
    single_results: HashSet<String>,
    /// Tensors that a half-precision node reads.
    half_inputs: HashSet<String>,
    /// The types that the source graph declares, by tensor name.
    declared: HashMap<String, ValueInfoProto>,
}

impl<'a> Plan<'a> {
    fn new(graph: &GraphProto, single_precision: &'a [&'a str]) -> Self {
        let keeps = |node: &NodeProto| keeps(single_precision, node);
        let only_kept_read = |name: &String| {
            let mut readers = graph.node.iter().filter(|node| node.input.contains(name));
            readers.clone().next().is_some() && readers.all(keeps)
        };
        let single_tensors = graph
            .initializer
            .iter()
            .filter_map(|tensor| tensor.name.clone())
            .chain(graph.input.iter().map(value_name))
            .filter(only_kept_read)
            .collect();
        let single_outputs: HashSet<String> = graph
            .node
            .iter()
            .filter(|node| keeps(node))
            .flat_map(|node| node.output.iter().cloned())
            .filter(|output| {
                graph
                    .output
                    .iter()
                    .any(|value| value_name(value) == *output)
            })
            .collect();
        let float_tensors = float_tensor_names(graph);
        let single_results = graph
            .node
            .iter()
            .filter(|node| keeps(node))
            .flat_map(|node| node.output.iter().cloned())
            .filter(|output| float_tensors.contains(output) && !single_outputs.contains(output))
            .collect();
        let half_inputs = graph
            .node
            .iter()
            .filter(|node| !keeps(node))
            .flat_map(|node| node.input.iter().cloned())
            .collect();
        let declared = graph
            .input
            .iter()
            .chain(&graph.output)
            .chain(&graph.value_info)
            .map(|value| (value_name(value), value.clone()))
            .collect();
        Self {
            single_precision,
            float_tensors,
            single_tensors,
            single_outputs,
            single_results,
            half_inputs,
            declared,
        }
    }

    /// Whether the converted graph has a half-precision tensor called
    /// `name`. A single-precision node's result has none when only
    /// single-precision nodes read it.
    fn has_half_copy(&self, name: &str) -> bool {
        !self.single_results.contains(name) || self.half_inputs.contains(name)
    }

    /// The type of a tensor called `name` that the conversion adds as a copy
    /// of `source` in `element` precision. It has `source`'s shape when the
    /// source graph declares one.
    fn added_value(&self, source: &str, name: &str, element: DataType) -> ValueInfoProto {
        let mut value = self.declared.get(source).cloned().unwrap_or_default();
        value.name = Some(name.to_owned());
        let r#type = value.r#type.get_or_insert_with(TypeProto::default);
        match r#type.value.as_mut() {
            Some(type_proto::Value::TensorType(tensor)) => tensor.elem_type = Some(element as i32),
            _ => {
                r#type.value = Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: Some(element as i32),
                    shape: None,
                }));
            }
        }
        value
    }

    fn keeps(&self, node: &NodeProto) -> bool {
        keeps(self.single_precision, node)
    }

    /// Returns `node` with casts to single precision in front of its
    /// half-precision inputs and casts back to half precision behind its
    /// half-precision outputs, and adds the types of the single-precision
    /// copies to `added`.
    fn single_precision_node(
        &self,
        mut node: NodeProto,
        added: &mut Vec<ValueInfoProto>,
    ) -> Vec<NodeProto> {
        let label = node.name.clone().unwrap_or_else(|| node.output.join("_"));
        let mut casts_in = Vec::new();
        for (index, input) in node.input.iter_mut().enumerate() {
            if self.single_results.contains(input.as_str()) {
                *input = format!("{input}_single");
                continue;
            }
            if self.float_tensors.contains(input.as_str())
                && !self.single_tensors.contains(input.as_str())
                && !self.single_outputs.contains(input.as_str())
            {
                let single = format!("{label}_input{index}_single");
                casts_in.push(cast(input, &single, DataType::Float));
                added.push(self.added_value(input, &single, DataType::Float));
                *input = single;
            }
        }
        let mut casts_out = Vec::new();
        for output in &mut node.output {
            if !output.is_empty()
                && self.float_tensors.contains(output.as_str())
                && !self.single_outputs.contains(output.as_str())
            {
                let single = format!("{output}_single");
                if self.half_inputs.contains(output.as_str()) {
                    casts_out.push(cast(&single, output, DataType::Float16));
                }
                added.push(self.added_value(output, &single, DataType::Float));
                *output = single;
            }
        }
        casts_in
            .into_iter()
            .chain([node])
            .chain(casts_out)
            .collect()
    }

    /// Casts each single-precision graph input to half precision where the
    /// graph reads it, and each half-precision result back to single
    /// precision where the graph returns it, and adds the types of the
    /// half-precision copies to `added`. The inputs and outputs named in
    /// `half_boundary` become half precision and get no cast.
    fn cast_boundary(
        &self,
        graph: &mut GraphProto,
        half_boundary: &[&str],
        added: &mut Vec<ValueInfoProto>,
    ) {
        let weights: HashSet<String> = graph
            .initializer
            .iter()
            .filter_map(|tensor| tensor.name.clone())
            .collect();
        let inputs: Vec<String> = graph
            .input
            .iter()
            .map(value_name)
            .filter(|name| {
                self.float_tensors.contains(name)
                    && !weights.contains(name)
                    && !self.single_tensors.contains(name)
            })
            .collect();
        let outputs: Vec<String> = graph
            .output
            .iter()
            .map(value_name)
            .filter(|name| self.float_tensors.contains(name) && !self.single_outputs.contains(name))
            .collect();

        let is_half = |name: &String| half_boundary.contains(&name.as_str());
        let (half_inputs, inputs): (Vec<String>, Vec<String>) =
            inputs.into_iter().partition(is_half);
        let (half_outputs, outputs): (Vec<String>, Vec<String>) =
            outputs.into_iter().partition(is_half);
        for value in &mut graph.input {
            if half_inputs.contains(&value_name(value)) {
                set_float16(value);
            }
        }
        for value in &mut graph.output {
            if half_outputs.contains(&value_name(value)) {
                set_float16(value);
            }
        }

        let mut casts_in = Vec::new();
        for input in inputs {
            let internal = format!("{input}_float16");
            rename_uses(&mut graph.node, &input, &internal);
            casts_in.push(cast(&input, &internal, DataType::Float16));
            added.push(self.added_value(&input, &internal, DataType::Float16));
        }
        for output in outputs {
            let internal = format!("{output}_float16");
            rename_uses(&mut graph.node, &output, &internal);
            for node in &mut graph.node {
                for produced in &mut node.output {
                    if *produced == output {
                        produced.clone_from(&internal);
                    }
                }
            }
            graph.node.push(cast(&internal, &output, DataType::Float));
            added.push(self.added_value(&output, &internal, DataType::Float16));
        }
        graph.node.splice(0..0, casts_in);
    }
}

fn keeps(single_precision: &[&str], node: &NodeProto) -> bool {
    single_precision.contains(&node.op_type.as_deref().unwrap_or_default())
        || node
            .name
            .as_deref()
            .is_some_and(|name| single_precision.contains(&name))
}

/// The names of the graph's single-precision tensors. The types of the
/// inputs, outputs, weights and typed intermediate tensors are recorded, and
/// the others follow from them: every operator that the conversion handles
/// produces the element type of its first input, except `Cast`, which
/// produces its `to` type.
fn float_tensor_names(graph: &GraphProto) -> HashSet<String> {
    let mut types: HashMap<String, i32> = graph
        .input
        .iter()
        .chain(&graph.output)
        .chain(&graph.value_info)
        .filter_map(|value| Some((value.name.clone()?, element_type(value)?)))
        .collect();
    for tensor in &graph.initializer {
        if let (Some(name), Some(data_type)) = (&tensor.name, tensor.data_type) {
            types.insert(name.clone(), data_type);
        }
    }
    for node in &graph.node {
        let produced = if node.op_type.as_deref() == Some("Cast") {
            node.attribute
                .iter()
                .find(|attribute| attribute.name.as_deref() == Some("to"))
                .and_then(|attribute| attribute.i)
                .and_then(|to| i32::try_from(to).ok())
        } else {
            node.input
                .iter()
                .find(|input| !input.is_empty())
                .and_then(|input| types.get(input).copied())
        };
        if let Some(produced) = produced {
            for output in &node.output {
                types.entry(output.clone()).or_insert(produced);
            }
        }
    }
    types
        .into_iter()
        .filter(|&(_, data_type)| data_type == DataType::Float as i32)
        .map(|(name, _)| name)
        .collect()
}

/// Converts a single-precision tensor to half precision.
fn convert_tensor(tensor: &mut TensorProto) -> Result<(), GraphError> {
    if tensor.data_type != Some(DataType::Float as i32) {
        return Ok(());
    }
    if tensor.data_location == Some(DataLocation::External as i32) {
        return Err(GraphError::ExternalData(
            tensor.name.clone().unwrap_or_default(),
        ));
    }
    let values: Vec<f32> = match tensor.raw_data.take() {
        Some(raw) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect(),
        None => std::mem::take(&mut tensor.float_data),
    };
    tensor.raw_data = Some(
        values
            .into_iter()
            .flat_map(|value| half(value).to_le_bytes())
            .collect(),
    );
    tensor.float_data.clear();
    tensor.data_type = Some(DataType::Float16 as i32);
    Ok(())
}

fn convert_attribute(attribute: &mut AttributeProto) -> Result<(), GraphError> {
    if let Some(tensor) = &mut attribute.t {
        convert_tensor(tensor)?;
    }
    let is_cast_target = attribute.name.as_deref() == Some("to")
        && attribute.r#type == Some(AttributeType::Int as i32);
    if is_cast_target && attribute.i == Some(i64::from(DataType::Float as i32)) {
        attribute.i = Some(i64::from(DataType::Float16 as i32));
    }
    Ok(())
}

/// Rounds `value` to half precision after clamping its magnitude to
/// [`MIN_MAGNITUDE`] and [`MAX_MAGNITUDE`]. Zero, infinities and NaN stay as
/// they are.
fn half(value: f32) -> f16 {
    let magnitude = value.abs();
    let clamped = if magnitude > 0.0 && magnitude < MIN_MAGNITUDE {
        MIN_MAGNITUDE.copysign(value)
    } else if magnitude > MAX_MAGNITUDE && magnitude.is_finite() {
        MAX_MAGNITUDE.copysign(value)
    } else {
        value
    };
    f16::from_f32(clamped)
}

fn element_type(value: &ValueInfoProto) -> Option<i32> {
    match value.r#type.as_ref()?.value.as_ref()? {
        type_proto::Value::TensorType(tensor) => tensor.elem_type,
        _ => None,
    }
}

fn set_float16(value: &mut ValueInfoProto) {
    if let Some(type_proto::Value::TensorType(tensor)) =
        value.r#type.as_mut().and_then(|t| t.value.as_mut())
        && tensor.elem_type == Some(DataType::Float as i32)
    {
        tensor.elem_type = Some(DataType::Float16 as i32);
    }
}

fn value_name(value: &ValueInfoProto) -> String {
    value.name.clone().unwrap_or_default()
}

fn rename_uses(nodes: &mut [NodeProto], from: &str, to: &str) {
    for node in nodes {
        for input in &mut node.input {
            if input == from {
                to.clone_into(input);
            }
        }
    }
}

fn cast(input: &str, output: &str, to: DataType) -> NodeProto {
    NodeProto {
        input: vec![input.to_owned()],
        output: vec![output.to_owned()],
        name: Some(format!("{input}_to_{output}")),
        op_type: Some("Cast".to_owned()),
        attribute: vec![AttributeProto {
            name: Some("to".to_owned()),
            r#type: Some(AttributeType::Int as i32),
            i: Some(i64::from(to as i32)),
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::proto::{ModelProto, TensorShapeProto, tensor_shape_proto};

    fn tensor_value(name: &str, element: DataType) -> ValueInfoProto {
        ValueInfoProto {
            name: Some(name.to_owned()),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: Some(element as i32),
                    shape: None,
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

    fn weights(values: &[f32]) -> TensorProto {
        TensorProto {
            name: Some("w".to_owned()),
            dims: vec![i64::try_from(values.len()).expect("a short list")],
            data_type: Some(DataType::Float as i32),
            float_data: values.to_vec(),
            ..TensorProto::default()
        }
    }

    fn model(graph: GraphProto) -> Model {
        Model::from_proto(ModelProto {
            graph: Some(graph),
            ..ModelProto::default()
        })
    }

    #[test]
    fn computes_in_half_precision_behind_single_precision_inputs_and_outputs()
    -> Result<(), GraphError> {
        let original = model(GraphProto {
            node: vec![node("MatMul", &["x", "w"], &["y"])],
            initializer: vec![weights(&[1.0, -2.5])],
            input: vec![tensor_value("x", DataType::Float)],
            output: vec![tensor_value("y", DataType::Float)],
            value_info: vec![tensor_value("hidden", DataType::Float)],
            ..GraphProto::default()
        });

        let converted = original.to_float16(&[])?;

        let expected_weights = TensorProto {
            float_data: Vec::new(),
            data_type: Some(DataType::Float16 as i32),
            raw_data: Some(
                [f16::from_f32(1.0), f16::from_f32(-2.5)]
                    .into_iter()
                    .flat_map(f16::to_le_bytes)
                    .collect(),
            ),
            ..weights(&[1.0, -2.5])
        };
        assert_eq!(
            converted,
            model(GraphProto {
                node: vec![
                    cast("x", "x_float16", DataType::Float16),
                    node("MatMul", &["x_float16", "w"], &["y_float16"]),
                    cast("y_float16", "y", DataType::Float),
                ],
                initializer: vec![expected_weights],
                input: vec![tensor_value("x", DataType::Float)],
                output: vec![tensor_value("y", DataType::Float)],
                value_info: vec![
                    tensor_value("hidden", DataType::Float16),
                    tensor_value("x_float16", DataType::Float16),
                    tensor_value("y_float16", DataType::Float16),
                ],
                ..GraphProto::default()
            })
        );
        Ok(())
    }

    #[test]
    fn a_half_precision_boundary_tensor_has_no_cast() -> Result<(), GraphError> {
        let original = model(GraphProto {
            node: vec![
                node("Add", &["x", "past"], &["present"]),
                node("Mul", &["present", "w"], &["y"]),
            ],
            initializer: vec![weights(&[2.0])],
            input: vec![
                tensor_value("x", DataType::Float),
                tensor_value("past", DataType::Float),
            ],
            output: vec![
                tensor_value("y", DataType::Float),
                tensor_value("present", DataType::Float),
            ],
            ..GraphProto::default()
        });

        let converted = original.to_float16_with_boundary(&[], &["past", "present"])?;

        let graph = converted.graph()?;
        assert_eq!(
            (&graph.node, &graph.input, &graph.output),
            (
                &vec![
                    cast("x", "x_float16", DataType::Float16),
                    node("Add", &["x_float16", "past"], &["present"]),
                    node("Mul", &["present", "w"], &["y_float16"]),
                    cast("y_float16", "y", DataType::Float),
                ],
                &vec![
                    tensor_value("x", DataType::Float),
                    tensor_value("past", DataType::Float16),
                ],
                &vec![
                    tensor_value("y", DataType::Float),
                    tensor_value("present", DataType::Float16),
                ],
            )
        );
        Ok(())
    }

    #[test]
    fn a_boundary_tensor_of_a_single_precision_node_stays_single_precision()
    -> Result<(), GraphError> {
        let original = model(GraphProto {
            node: vec![node("Softmax", &["past"], &["present"])],
            input: vec![tensor_value("past", DataType::Float)],
            output: vec![tensor_value("present", DataType::Float)],
            ..GraphProto::default()
        });

        let converted = original.to_float16_with_boundary(&["Softmax"], &["past", "present"])?;

        assert_eq!(converted, original);
        Ok(())
    }

    #[test]
    fn keeps_the_chosen_operators_and_their_own_weights_in_single_precision()
    -> Result<(), GraphError> {
        let original = model(GraphProto {
            node: vec![
                node("MatMul", &["x", "w"], &["h"]),
                node("Softmax", &["h"], &["s"]),
                node("Mul", &["s", "w"], &["y"]),
            ],
            initializer: vec![weights(&[2.0])],
            input: vec![tensor_value("x", DataType::Float)],
            output: vec![tensor_value("y", DataType::Float)],
            value_info: vec![
                tensor_value("h", DataType::Float),
                tensor_value("s", DataType::Float),
            ],
            ..GraphProto::default()
        });

        let converted = original.to_float16(&["Softmax"])?;

        let operators: Vec<(String, Vec<String>, Vec<String>)> = converted
            .graph()?
            .node
            .iter()
            .map(|node| {
                (
                    node.op_type.clone().unwrap_or_default(),
                    node.input.clone(),
                    node.output.clone(),
                )
            })
            .collect();
        let strings = |names: &[&str]| names.iter().map(|&name| name.to_owned()).collect();
        assert_eq!(
            operators,
            vec![
                ("Cast".to_owned(), strings(&["x"]), strings(&["x_float16"])),
                (
                    "MatMul".to_owned(),
                    strings(&["x_float16", "w"]),
                    strings(&["h"])
                ),
                (
                    "Cast".to_owned(),
                    strings(&["h"]),
                    strings(&["s_input0_single"])
                ),
                (
                    "Softmax".to_owned(),
                    strings(&["s_input0_single"]),
                    strings(&["s_single"])
                ),
                ("Cast".to_owned(), strings(&["s_single"]), strings(&["s"])),
                (
                    "Mul".to_owned(),
                    strings(&["s", "w"]),
                    strings(&["y_float16"])
                ),
                ("Cast".to_owned(), strings(&["y_float16"]), strings(&["y"])),
            ]
        );
        Ok(())
    }

    /// `scaled` has no recorded type, `half_size` is integer arithmetic on a
    /// shape, and `ratio` reads the graph's input directly, so the first and
    /// last `Div` read half-precision tensors.
    #[test]
    fn infers_which_untyped_tensors_are_float() -> Result<(), GraphError> {
        let shape = TensorProto {
            name: Some("size".to_owned()),
            dims: vec![1],
            data_type: Some(DataType::Int64 as i32),
            int64_data: vec![8],
            ..TensorProto::default()
        };
        let two = TensorProto {
            name: Some("two".to_owned()),
            dims: vec![1],
            data_type: Some(DataType::Int64 as i32),
            int64_data: vec![2],
            ..TensorProto::default()
        };
        let original = model(GraphProto {
            node: vec![
                node("Mul", &["x", "w"], &["scaled"]),
                node("Div", &["scaled", "w"], &["y"]),
                node("Div", &["size", "two"], &["half_size"]),
                node("Div", &["x", "w"], &["ratio"]),
            ],
            initializer: vec![weights(&[2.0]), shape, two],
            input: vec![tensor_value("x", DataType::Float)],
            output: vec![tensor_value("y", DataType::Float)],
            ..GraphProto::default()
        });

        let converted = original.to_float16(&["Div"])?;

        let inputs: Vec<Vec<String>> = converted
            .graph()?
            .node
            .iter()
            .filter(|node| node.op_type.as_deref() == Some("Div"))
            .map(|node| node.input.clone())
            .collect();
        let strings =
            |names: &[&str]| -> Vec<String> { names.iter().map(|&name| name.to_owned()).collect() };
        assert_eq!(
            inputs,
            vec![
                strings(&["y_input0_single", "y_input1_single"]),
                strings(&["size", "two"]),
                strings(&["ratio_input0_single", "ratio_input1_single"]),
            ]
        );
        Ok(())
    }

    /// `f` is read only by the `Div` that stays single precision, which
    /// also writes the graph's output, so neither is cast.
    #[test]
    fn leaves_inputs_and_outputs_of_single_precision_nodes_uncast() -> Result<(), GraphError> {
        let graph = GraphProto {
            node: vec![
                node("Mul", &["x", "w"], &["scaled"]),
                node("Div", &["f", "scaled"], &["y"]),
            ],
            initializer: vec![weights(&[2.0])],
            input: vec![
                tensor_value("x", DataType::Float),
                tensor_value("f", DataType::Float),
            ],
            output: vec![tensor_value("y", DataType::Float)],
            value_info: vec![tensor_value("scaled", DataType::Float)],
            ..GraphProto::default()
        };

        let converted = model(graph).to_float16(&["Div"])?;

        let operators: Vec<(String, Vec<String>, Vec<String>)> = converted
            .graph()?
            .node
            .iter()
            .map(|node| {
                (
                    node.op_type.clone().unwrap_or_default(),
                    node.input.clone(),
                    node.output.clone(),
                )
            })
            .collect();
        let strings =
            |names: &[&str]| -> Vec<String> { names.iter().map(|&name| name.to_owned()).collect() };
        assert_eq!(
            operators,
            vec![
                ("Cast".to_owned(), strings(&["x"]), strings(&["x_float16"])),
                (
                    "Mul".to_owned(),
                    strings(&["x_float16", "w"]),
                    strings(&["scaled"])
                ),
                (
                    "Cast".to_owned(),
                    strings(&["scaled"]),
                    strings(&["y_input1_single"])
                ),
                (
                    "Div".to_owned(),
                    strings(&["f", "y_input1_single"]),
                    strings(&["y"])
                ),
            ]
        );
        Ok(())
    }

    #[test]
    fn keeps_a_named_node_in_single_precision() -> Result<(), GraphError> {
        let named = |op_type: &str, inputs: &[&str], outputs: &[&str], name: &str| NodeProto {
            name: Some(name.to_owned()),
            ..node(op_type, inputs, outputs)
        };
        let original = model(GraphProto {
            node: vec![
                named("MatMul", &["x", "w"], &["h"], "first"),
                named("MatMul", &["h", "w"], &["y"], "second"),
            ],
            initializer: vec![weights(&[2.0])],
            input: vec![tensor_value("x", DataType::Float)],
            output: vec![tensor_value("y", DataType::Float)],
            value_info: vec![tensor_value("h", DataType::Float)],
            ..GraphProto::default()
        });

        let converted = original.to_float16(&["first"])?;

        let operators: Vec<(String, Vec<String>)> = converted
            .graph()?
            .node
            .iter()
            .map(|node| (node.op_type.clone().unwrap_or_default(), node.input.clone()))
            .collect();
        let strings =
            |names: &[&str]| -> Vec<String> { names.iter().map(|&name| name.to_owned()).collect() };
        assert_eq!(
            operators,
            vec![
                ("Cast".to_owned(), strings(&["w"])),
                ("MatMul".to_owned(), strings(&["x", "first_input1_single"])),
                ("Cast".to_owned(), strings(&["h_single"])),
                ("MatMul".to_owned(), strings(&["h", "w"])),
                ("Cast".to_owned(), strings(&["y_float16"])),
            ]
        );
        Ok(())
    }

    /// `h` passes from one single-precision node to the other without a
    /// round trip through half precision, where its values could overflow.
    /// `Mul` reads `s` in half precision.
    #[test]
    fn passes_single_precision_between_single_precision_nodes() -> Result<(), GraphError> {
        let original = model(GraphProto {
            node: vec![
                node("Mul", &["x", "w"], &["a"]),
                node("MatMul", &["a", "w"], &["h"]),
                node("Softmax", &["h"], &["s"]),
                node("Mul", &["s", "w"], &["y"]),
            ],
            initializer: vec![weights(&[2.0])],
            input: vec![tensor_value("x", DataType::Float)],
            output: vec![tensor_value("y", DataType::Float)],
            value_info: vec![
                tensor_value("a", DataType::Float),
                tensor_value("h", DataType::Float),
                tensor_value("s", DataType::Float),
            ],
            ..GraphProto::default()
        });

        let converted = original.to_float16(&["MatMul", "Softmax"])?;

        let operators: Vec<(String, Vec<String>, Vec<String>)> = converted
            .graph()?
            .node
            .iter()
            .map(|node| {
                (
                    node.op_type.clone().unwrap_or_default(),
                    node.input.clone(),
                    node.output.clone(),
                )
            })
            .collect();
        let strings =
            |names: &[&str]| -> Vec<String> { names.iter().map(|&name| name.to_owned()).collect() };
        assert_eq!(
            operators,
            vec![
                ("Cast".to_owned(), strings(&["x"]), strings(&["x_float16"])),
                (
                    "Mul".to_owned(),
                    strings(&["x_float16", "w"]),
                    strings(&["a"])
                ),
                (
                    "Cast".to_owned(),
                    strings(&["a"]),
                    strings(&["h_input0_single"])
                ),
                (
                    "Cast".to_owned(),
                    strings(&["w"]),
                    strings(&["h_input1_single"])
                ),
                (
                    "MatMul".to_owned(),
                    strings(&["h_input0_single", "h_input1_single"]),
                    strings(&["h_single"])
                ),
                (
                    "Softmax".to_owned(),
                    strings(&["h_single"]),
                    strings(&["s_single"])
                ),
                ("Cast".to_owned(), strings(&["s_single"]), strings(&["s"])),
                (
                    "Mul".to_owned(),
                    strings(&["s", "w"]),
                    strings(&["y_float16"])
                ),
                ("Cast".to_owned(), strings(&["y_float16"]), strings(&["y"])),
            ]
        );
        Ok(())
    }

    /// `s` has a recorded shape, which its single-precision copies keep, and
    /// `y` has none.
    #[test]
    fn records_the_types_of_the_tensors_that_it_adds() -> Result<(), GraphError> {
        let shaped = |name: &str, element: DataType| ValueInfoProto {
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: Some(element as i32),
                    shape: Some(TensorShapeProto {
                        dim: vec![tensor_shape_proto::Dimension {
                            value: Some(tensor_shape_proto::dimension::Value::DimValue(4)),
                            ..tensor_shape_proto::Dimension::default()
                        }],
                    }),
                })),
                ..TypeProto::default()
            }),
            ..tensor_value(name, element)
        };
        let original = model(GraphProto {
            node: vec![
                node("MatMul", &["x", "w"], &["h"]),
                node("Softmax", &["h"], &["s"]),
                node("Mul", &["s", "w"], &["y"]),
            ],
            initializer: vec![weights(&[2.0])],
            input: vec![tensor_value("x", DataType::Float)],
            output: vec![tensor_value("y", DataType::Float)],
            value_info: vec![
                tensor_value("h", DataType::Float),
                shaped("s", DataType::Float),
            ],
            ..GraphProto::default()
        });

        let converted = original.to_float16(&["Softmax"])?;

        assert_eq!(
            converted.graph()?.value_info,
            vec![
                tensor_value("h", DataType::Float16),
                shaped("s", DataType::Float16),
                tensor_value("s_input0_single", DataType::Float),
                shaped("s_single", DataType::Float),
                tensor_value("x_float16", DataType::Float16),
                tensor_value("y_float16", DataType::Float16),
            ]
        );
        Ok(())
    }

    #[rstest]
    #[case::zero(0.0, 0.0)]
    #[case::tiny_positive(1e-9, 1e-7)]
    #[case::tiny_negative(-1e-9, -1e-7)]
    #[case::large(5e4, 1e4)]
    #[case::large_negative(-5e4, -1e4)]
    #[case::infinite(f32::INFINITY, f32::INFINITY)]
    #[case::ordinary(0.3, 0.3)]
    fn clamps_weights_before_rounding(#[case] value: f32, #[case] clamped: f32) {
        assert_eq!(half(value), f16::from_f32(clamped));
    }

    #[test]
    fn refuses_an_operator_with_a_float_input_that_must_stay_single_precision() {
        let original = model(GraphProto {
            node: vec![node("Resize", &["x", "", "scales"], &["y"])],
            ..GraphProto::default()
        });

        assert_matches::assert_matches!(
            original.to_float16(&[]),
            Err(GraphError::UnsupportedOperator(operator)) if operator == "Resize"
        );
    }
}
