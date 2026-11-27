// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::{
    GraphError, Model,
    proto::{GraphProto, ValueInfoProto},
};

impl Model {
    /// Returns the part of the model that computes `outputs` from `inputs`.
    /// The new graph's inputs are `inputs`, its outputs are `outputs`, and it
    /// keeps only the nodes and weights that those outputs need, in their
    /// original order.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownTensor`] if a name is not a tensor of the
    /// graph or its type is not recorded, [`GraphError::MissingInputs`] if
    /// the outputs need tensors that are neither in `inputs` nor computed
    /// from them, and [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// let encoder = model.extract(&["pixel_values"], &["view_37", "view_40"])?;
    /// encoder.save("encoder.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn extract(&self, inputs: &[&str], outputs: &[&str]) -> Result<Self, GraphError> {
        let mut extracted = self.clone();
        let graph = extracted.graph_mut()?;
        let typed = typed_values(graph);
        let value = |name: &str| {
            typed
                .get(name)
                .cloned()
                .ok_or_else(|| GraphError::UnknownTensor(name.to_owned()))
        };
        let new_inputs = inputs
            .iter()
            .map(|&name| value(name))
            .collect::<Result<Vec<_>, _>>()?;
        let new_outputs = outputs
            .iter()
            .map(|&name| value(name))
            .collect::<Result<Vec<_>, _>>()?;

        let producers: HashMap<&str, usize> = graph
            .node
            .iter()
            .enumerate()
            .flat_map(|(index, node)| {
                node.output
                    .iter()
                    .map(move |output| (output.as_str(), index))
            })
            .collect();
        let weights: HashSet<&str> = graph
            .initializer
            .iter()
            .filter_map(|tensor| tensor.name.as_deref())
            .collect();
        let given: HashSet<&str> = inputs.iter().copied().collect();

        let mut needed_nodes = BTreeSet::new();
        let mut needed_weights = HashSet::new();
        let mut missing = BTreeSet::new();
        let mut pending: Vec<&str> = outputs.to_vec();
        let mut seen = HashSet::new();
        while let Some(tensor) = pending.pop() {
            if tensor.is_empty() || given.contains(tensor) || !seen.insert(tensor) {
                continue;
            }
            if weights.contains(tensor) {
                needed_weights.insert(tensor.to_owned());
            } else if let Some(&index) = producers.get(tensor) {
                needed_nodes.insert(index);
                pending.extend(graph.node[index].input.iter().map(String::as_str));
            } else {
                missing.insert(tensor.to_owned());
            }
        }
        if !missing.is_empty() {
            return Err(GraphError::MissingInputs(missing.into_iter().collect()));
        }

        let nodes = std::mem::take(&mut graph.node);
        graph.node = nodes
            .into_iter()
            .enumerate()
            .filter(|(index, _)| needed_nodes.contains(index))
            .map(|(_, node)| node)
            .collect();
        graph.initializer.retain(|tensor| {
            tensor
                .name
                .as_ref()
                .is_some_and(|name| needed_weights.contains(name))
        });
        let boundary: HashSet<&str> = inputs.iter().chain(outputs).copied().collect();
        let used: HashSet<String> = graph
            .node
            .iter()
            .flat_map(|node| node.input.iter().chain(&node.output).cloned())
            .collect();
        graph.value_info.retain(|value| {
            value
                .name
                .as_deref()
                .is_some_and(|name| used.contains(name) && !boundary.contains(name))
        });
        graph.input = new_inputs;
        graph.output = new_outputs;
        Ok(extracted)
    }
}

impl Model {
    /// Returns a copy of the model that also returns the tensors in
    /// `tensors`, after its own outputs, so a runtime can report their
    /// values.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownTensor`] if a name is not a tensor of the
    /// graph or its type is not recorded, and [`GraphError::MissingGraph`]
    /// if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// model.exposing(&["add_4"])?.save("exposed.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn exposing(&self, tensors: &[&str]) -> Result<Self, GraphError> {
        let mut exposed = self.clone();
        let graph = exposed.graph_mut()?;
        let typed = typed_values(graph);
        for &name in tensors {
            if graph
                .output
                .iter()
                .any(|value| value.name.as_deref() == Some(name))
            {
                continue;
            }
            let value = typed
                .get(name)
                .cloned()
                .ok_or_else(|| GraphError::UnknownTensor(name.to_owned()))?;
            graph.output.push(value);
        }
        Ok(exposed)
    }
}

impl Model {
    /// Builds a graph that runs the producers of `outputs` independently.
    /// Its inputs have their original names and its outputs are in the
    /// requested order. Weights used by the producers remain initialisers.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownTensor`] for a requested output without
    /// a producer or for a tensor with no declared type.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// let probes = model.isolating(&["val_252", "val_253"])?;
    /// probes.save("probes.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn isolating(&self, outputs: &[&str]) -> Result<Self, GraphError> {
        let source = self.graph()?;
        let typed = typed_values(source);
        let weights: HashMap<_, _> = source
            .initializer
            .iter()
            .filter_map(|weight| Some((weight.name.as_deref()?, weight)))
            .collect();
        let indices: HashMap<_, _> = outputs.iter().copied().zip(0..).collect();
        let mut prefix = "dp2_probe_".to_owned();
        while typed.keys().any(|name| name.starts_with(&prefix))
            || weights.keys().any(|name| name.starts_with(&prefix))
        {
            prefix.push('_');
        }

        let mut inputs = BTreeMap::new();
        let mut initializers = BTreeMap::new();
        let mut results = BTreeMap::new();
        let mut nodes = Vec::new();
        let mut next = outputs.len();
        for node in &source.node {
            if !node
                .output
                .iter()
                .any(|name| indices.contains_key(name.as_str()))
            {
                continue;
            }
            let mut probe = node.clone();
            for name in node.input.iter().filter(|name| !name.is_empty()) {
                if let Some(weight) = weights.get(name.as_str()) {
                    initializers.insert(name, *weight);
                    continue;
                }
                inputs.insert(name, typed_value(&typed, name)?);
            }
            for name in probe.output.iter_mut().filter(|name| !name.is_empty()) {
                if let Some(&index) = indices.get(name.as_str()) {
                    let mut value = typed_value(&typed, name)?.clone();
                    *name = format!("{prefix}{index}");
                    value.name = Some(name.clone());
                    results.insert(index, value);
                    continue;
                }
                *name = format!("{prefix}{next}");
                next += 1;
            }
            nodes.push(probe);
        }

        let mut probed = self.clone();
        *probed.graph_mut()? = GraphProto {
            name: Some("dp2_probes".to_owned()),
            input: inputs.into_values().cloned().collect(),
            output: outputs
                .iter()
                .enumerate()
                .map(|(index, name)| {
                    results
                        .remove(&index)
                        .ok_or_else(|| GraphError::UnknownTensor((*name).to_owned()))
                })
                .collect::<Result<_, _>>()?,
            initializer: initializers.into_values().cloned().collect(),
            node: nodes,
            ..GraphProto::default()
        };
        Ok(probed)
    }
}

fn typed_value<'a>(
    typed: &'a HashMap<String, ValueInfoProto>,
    name: &str,
) -> Result<&'a ValueInfoProto, GraphError> {
    typed
        .get(name)
        .ok_or_else(|| GraphError::UnknownTensor(name.to_owned()))
}

/// The graph's inputs, outputs and intermediate tensors whose type is
/// recorded, by name.
fn typed_values(graph: &GraphProto) -> HashMap<String, ValueInfoProto> {
    graph
        .input
        .iter()
        .chain(&graph.output)
        .chain(&graph.value_info)
        .filter_map(|value| Some((value.name.clone()?, value.clone())))
        .collect()
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::proto::{
        ModelProto, NodeProto, TensorProto, TypeProto, tensor_proto::DataType, type_proto,
    };

    fn value(name: &str) -> ValueInfoProto {
        ValueInfoProto {
            name: Some(name.to_owned()),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: Some(DataType::Float as i32),
                    shape: None,
                })),
                ..TypeProto::default()
            }),
            ..ValueInfoProto::default()
        }
    }

    fn node(op_type: &str, inputs: &[&str], output: &str) -> NodeProto {
        NodeProto {
            input: inputs.iter().map(|&name| name.to_owned()).collect(),
            output: vec![output.to_owned()],
            op_type: Some(op_type.to_owned()),
            ..NodeProto::default()
        }
    }

    fn weight(name: &str) -> TensorProto {
        TensorProto {
            name: Some(name.to_owned()),
            data_type: Some(DataType::Float as i32),
            float_data: vec![1.0],
            ..TensorProto::default()
        }
    }

    /// `x` goes through `a = x * w1` and `b = a + w2` to `y = b * a`, with a
    /// side branch `z = x * w3` that `y` does not use.
    fn chain() -> Model {
        Model::from_proto(ModelProto {
            graph: Some(GraphProto {
                node: vec![
                    node("Mul", &["x", "w1"], "a"),
                    node("Mul", &["x", "w3"], "z"),
                    node("Add", &["a", "w2"], "b"),
                    node("Mul", &["b", "a"], "y"),
                ],
                initializer: vec![weight("w1"), weight("w2"), weight("w3")],
                input: vec![value("x")],
                output: vec![value("y"), value("z")],
                value_info: vec![value("a"), value("b")],
                ..GraphProto::default()
            }),
            ..ModelProto::default()
        })
    }

    #[test]
    fn keeps_only_what_the_outputs_need_from_the_inputs() -> Result<(), GraphError> {
        let tail = chain().extract(&["a"], &["y"])?;

        assert_eq!(
            tail,
            Model::from_proto(ModelProto {
                graph: Some(GraphProto {
                    node: vec![
                        node("Add", &["a", "w2"], "b"),
                        node("Mul", &["b", "a"], "y")
                    ],
                    initializer: vec![weight("w2")],
                    input: vec![value("a")],
                    output: vec![value("y")],
                    value_info: vec![value("b")],
                    ..GraphProto::default()
                }),
                ..ModelProto::default()
            })
        );
        Ok(())
    }

    #[test]
    fn exposes_intermediate_tensors_after_the_outputs() -> Result<(), GraphError> {
        let exposed = chain().exposing(&["b", "y", "a"])?;

        assert_eq!(
            exposed.graph()?.output,
            vec![value("y"), value("z"), value("b"), value("a")]
        );
        Ok(())
    }

    #[test]
    fn probes_adjacent_nodes_with_independent_inputs() -> Result<(), GraphError> {
        let probes = chain().isolating(&["a", "b"])?;
        let graph = probes.graph()?;

        assert_eq!(
            (&graph.input, &graph.output, &graph.node, &graph.initializer),
            (
                &vec![value("a"), value("x")],
                &vec![value("dp2_probe_0"), value("dp2_probe_1")],
                &vec![
                    node("Mul", &["x", "w1"], "dp2_probe_0"),
                    node("Add", &["a", "w2"], "dp2_probe_1"),
                ],
                &vec![weight("w1"), weight("w2")],
            ),
        );
        Ok(())
    }

    #[test]
    fn names_the_tensors_that_the_inputs_do_not_provide() {
        assert_matches!(
            chain().extract(&["b"], &["y"]),
            Err(GraphError::MissingInputs(missing)) if missing == ["x"]
        );
    }
}
