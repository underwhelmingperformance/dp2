// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    GraphError, Model,
    proto::{
        AttributeProto, NodeProto, TensorProto,
        attribute_proto::AttributeType,
        tensor_proto::{DataLocation, DataType},
    },
};

impl Model {
    /// Transposes embedded weights that a single standard ONNX `Gemm` reads
    /// with `transB` set to 1, and sets that attribute to 0. The weight
    /// must be a two-dimensional float32 or float16 constant. WebGPU can
    /// use a faster kernel with the resulting layout.
    ///
    /// Skips weights with other consumers, graph inputs and outputs, or
    /// tensor annotations. Skips graphs that contain subgraphs.
    ///
    /// # Errors
    /// Returns [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let mut model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// model.transpose_gemm_weights()?;
    /// model.save("depthpro2-s-webgpu.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn transpose_gemm_weights(&mut self) -> Result<(), GraphError> {
        let graph = self.graph_mut()?;
        // A subgraph can read an outer constant without listing it as a node
        // input.
        if graph
            .node
            .iter()
            .flat_map(|node| &node.attribute)
            .any(|attribute| attribute.g.is_some() || !attribute.graphs.is_empty())
        {
            return Ok(());
        }

        let mut uses = BTreeMap::<String, usize>::new();
        for input in graph.node.iter().flat_map(|node| &node.input) {
            *uses.entry(input.clone()).or_default() += 1;
        }
        let mut annotated: BTreeSet<_> = graph
            .input
            .iter()
            .chain(&graph.output)
            .chain(&graph.value_info)
            .filter_map(|value| value.name.as_deref())
            .collect();
        for annotation in &graph.quantization_annotation {
            annotated.extend(annotation.tensor_name.as_deref());
            annotated.extend(
                annotation
                    .quant_parameter_tensor_names
                    .iter()
                    .filter_map(|parameter| parameter.value.as_deref()),
            );
        }

        let mut weights: BTreeMap<_, _> = graph
            .initializer
            .iter_mut()
            .filter_map(|tensor| {
                let name = tensor.name.clone()?;
                (uses.get(&name) == Some(&1) && !annotated.contains(name.as_str()))
                    .then_some((name, tensor))
            })
            .collect();

        for node in &mut graph.node {
            if let Some((weight, trans_b)) = transposed_gemm_weight(node)
                && let Some(tensor) = weights.get_mut(weight)
                && transpose_initializer(tensor).is_some()
            {
                trans_b.i = Some(0);
            }
        }
        Ok(())
    }
}

fn transposed_gemm_weight(node: &mut NodeProto) -> Option<(&str, &mut AttributeProto)> {
    if node.op_type.as_deref() != Some("Gemm")
        || !matches!(node.domain.as_deref(), None | Some("" | "ai.onnx"))
        || node
            .overload
            .as_deref()
            .is_some_and(|overload| !overload.is_empty())
        || !node.device_configurations.is_empty()
    {
        return None;
    }

    let weight = node.input.get(1)?.as_str();
    let trans_b = node.attribute.iter_mut().find(|attribute| {
        attribute.name.as_deref() == Some("transB")
            && attribute.r#type == Some(AttributeType::Int as i32)
            && attribute.i == Some(1)
    })?;
    Some((weight, trans_b))
}

fn transpose_initializer(tensor: &mut TensorProto) -> Option<()> {
    if tensor.segment.is_some()
        || !tensor.external_data.is_empty()
        || tensor.data_location.unwrap_or_default() != DataLocation::Default as i32
    {
        return None;
    }

    let [rows, columns] = tensor.dims.as_slice() else {
        return None;
    };
    let shape = MatrixShape {
        rows: usize::try_from(*rows).ok()?,
        columns: usize::try_from(*columns).ok()?,
    };
    let data_type = DataType::try_from(tensor.data_type?).ok()?;
    match (data_type, &mut tensor.raw_data) {
        (DataType::Float, Some(raw)) => *raw = shape.transpose_raw::<4>(raw)?,
        (DataType::Float16, Some(raw)) => *raw = shape.transpose_raw::<2>(raw)?,
        (DataType::Float, None) => tensor.float_data = shape.transpose(&tensor.float_data)?,
        (DataType::Float16, None) => tensor.int32_data = shape.transpose(&tensor.int32_data)?,
        _ => return None,
    }
    tensor.dims.swap(0, 1);
    Some(())
}

struct MatrixShape {
    rows: usize,
    columns: usize,
}

impl MatrixShape {
    fn transpose<T: Copy>(&self, values: &[T]) -> Option<Vec<T>> {
        if values.is_empty() || values.len() != self.rows.checked_mul(self.columns)? {
            return None;
        }
        let transposed = (0..self.columns)
            .flat_map(|column| (0..self.rows).map(move |row| values[row * self.columns + column]))
            .collect();
        Some(transposed)
    }

    fn transpose_raw<const WIDTH: usize>(&self, raw: &[u8]) -> Option<Vec<u8>> {
        let (values, remainder) = raw.as_chunks::<WIDTH>();
        if !remainder.is_empty() {
            return None;
        }
        Some(self.transpose(values)?.into_flattened())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use crate::{
        GraphError, Model,
        proto::{
            AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
            attribute_proto::AttributeType, tensor_proto::DataType,
        },
    };

    fn gemm(transpose: i64) -> NodeProto {
        NodeProto {
            op_type: Some("Gemm".into()),
            input: vec!["input".into(), "weight".into(), "bias".into()],
            output: vec!["output".into()],
            attribute: vec![
                AttributeProto {
                    name: Some("transB".into()),
                    r#type: Some(AttributeType::Int as i32),
                    i: Some(transpose),
                    ..AttributeProto::default()
                },
                AttributeProto {
                    name: Some("alpha".into()),
                    r#type: Some(AttributeType::Float as i32),
                    f: Some(0.5),
                    ..AttributeProto::default()
                },
            ],
            ..NodeProto::default()
        }
    }

    fn graph(weight: TensorProto) -> GraphProto {
        GraphProto {
            node: vec![gemm(1)],
            initializer: vec![weight],
            ..GraphProto::default()
        }
    }

    fn model(graph: GraphProto) -> Model {
        Model::from_proto(ModelProto {
            graph: Some(graph),
            ..ModelProto::default()
        })
    }

    #[rstest]
    #[case::raw_float32(DataType::Float, Some(4))]
    #[case::typed_float32(DataType::Float, None)]
    #[case::raw_float16(DataType::Float16, Some(2))]
    #[case::typed_float16(DataType::Float16, None)]
    fn transposes_weights_without_changing_other_node_attributes(
        #[case] kind: DataType,
        #[case] raw_width: Option<usize>,
    ) -> Result<(), GraphError> {
        let weight = |dims: Vec<i64>, values: [u16; 6]| {
            let mut tensor = TensorProto {
                name: Some("weight".into()),
                data_type: Some(kind as i32),
                dims,
                ..TensorProto::default()
            };
            match (kind, raw_width) {
                (_, Some(4)) => {
                    tensor.raw_data = Some(
                        values
                            .into_iter()
                            .flat_map(|x| f32::from(x).to_le_bytes())
                            .collect(),
                    );
                }
                (_, Some(2)) => {
                    tensor.raw_data = Some(values.into_iter().flat_map(u16::to_le_bytes).collect());
                }
                (DataType::Float, None) => {
                    tensor.float_data = values.into_iter().map(f32::from).collect();
                }
                (DataType::Float16, None) => {
                    tensor.int32_data = values.into_iter().map(i32::from).collect();
                }
                _ => unreachable!("unsupported test representation"),
            }
            tensor
        };
        let mut source = model(graph(weight(vec![2, 3], [1, 2, 3, 4, 5, 6])));
        let expected = model(GraphProto {
            node: vec![gemm(0)],
            initializer: vec![weight(vec![3, 2], [1, 4, 2, 5, 3, 6])],
            ..GraphProto::default()
        });

        source.transpose_gemm_weights()?;
        assert_eq!(source, expected);
        source.transpose_gemm_weights()?;
        assert_eq!(source, expected);
        Ok(())
    }

    #[derive(Debug)]
    enum Skip {
        Shared,
        Overridable,
        Annotated,
        ForeignDomain,
        External,
        Nested,
        WrongSize,
    }

    #[rstest]
    #[case::shared(Skip::Shared)]
    #[case::graph_input(Skip::Overridable)]
    #[case::annotated_weight(Skip::Annotated)]
    #[case::foreign_domain(Skip::ForeignDomain)]
    #[case::external_data(Skip::External)]
    #[case::subgraph(Skip::Nested)]
    #[case::wrong_size(Skip::WrongSize)]
    fn skips_weights_it_cannot_transpose_in_place(#[case] skip: Skip) -> Result<(), GraphError> {
        let mut graph = graph(TensorProto {
            name: Some("weight".into()),
            data_type: Some(DataType::Float as i32),
            dims: vec![2, 3],
            float_data: vec![1., 2., 3., 4., 5., 6.],
            ..TensorProto::default()
        });
        match skip {
            Skip::Shared => graph.node.push(NodeProto {
                op_type: Some("Identity".into()),
                input: vec!["weight".into()],
                output: vec!["weight_copy".into()],
                ..NodeProto::default()
            }),
            Skip::Overridable => graph.input.push(ValueInfoProto {
                name: Some("weight".into()),
                ..ValueInfoProto::default()
            }),
            Skip::Annotated => graph.value_info.push(ValueInfoProto {
                name: Some("weight".into()),
                ..ValueInfoProto::default()
            }),
            Skip::ForeignDomain => graph.node[0].domain = Some("org.example".into()),
            Skip::External => {
                graph.initializer[0].data_location =
                    Some(crate::proto::tensor_proto::DataLocation::External as i32);
            }
            Skip::Nested => graph.node.push(NodeProto {
                attribute: vec![AttributeProto {
                    g: Some(GraphProto::default()),
                    ..AttributeProto::default()
                }],
                ..NodeProto::default()
            }),
            Skip::WrongSize => graph.initializer[0].dims = vec![3, 3],
        }
        let mut source = model(graph);
        let expected = source.clone();

        source.transpose_gemm_weights()?;

        assert_eq!(source, expected);
        Ok(())
    }
}
