// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    GraphError, Model,
    model::summary,
    proto::{
        AttributeProto, GraphProto, NodeProto, OperatorSetIdProto, TensorProto,
        attribute_proto::AttributeType, tensor_proto::DataType,
    },
};

const MICROSOFT: &str = "com.microsoft";
const REAL_KEYS_PER_GROUP: i64 = 8;
const MASKED_KEYS_PER_GROUP: i64 = 16;

impl Model {
    /// Fuses single-precision attention with a head size of 64 for WebGPU.
    /// Returns the number of blocks replaced with ONNX Runtime's
    /// `com.microsoft.MultiHeadAttention`.
    ///
    /// # Errors
    /// Returns [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    /// let mut model = Model::load("in.onnx".as_ref())?;
    /// let count = model.fuse_webgpu_attention()?;
    /// model.save("fused.onnx".as_ref())?;
    /// println!("{count} fused attention blocks");
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn fuse_webgpu_attention(&mut self) -> Result<usize, GraphError> {
        self.fuse_attention(false)
    }

    /// Fuses single-precision attention for WebGPU and returns the number of
    /// fused blocks. Masked keys prevent older Dawn builds from reusing scores
    /// across key tiles.
    ///
    /// # Errors
    /// Returns [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    /// let mut model = Model::load("in.onnx".as_ref())?;
    /// model.fuse_webgpu_attention_with_key_padding()?;
    /// model.save("fused.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn fuse_webgpu_attention_with_key_padding(&mut self) -> Result<usize, GraphError> {
        self.fuse_attention(true)
    }

    fn fuse_attention(&mut self, pad_keys: bool) -> Result<usize, GraphError> {
        let graph = self.graph()?;
        let opsets = &self.proto.opset_import;
        let microsoft = opsets
            .iter()
            .find(|opset| opset.domain.as_deref() == Some(MICROSOFT));
        if !opsets.iter().any(|opset| {
            matches!(opset.domain.as_deref(), None | Some("" | "ai.onnx"))
                && opset.version.is_some_and(|version| version >= 13)
        }) || microsoft.is_some_and(|opset| opset.version != Some(1))
            || !self.proto.functions.is_empty()
            || graph
                .node
                .iter()
                .flat_map(|node| &node.attribute)
                .any(|attribute| attribute.g.is_some() || !attribute.graphs.is_empty())
        {
            return Ok(0);
        }
        let needs_import = microsoft.is_none();
        let count = AttentionGraph::new(graph).rewrite(self.graph_mut()?, pad_keys);
        if count > 0 && needs_import {
            self.proto.opset_import.push(OperatorSetIdProto {
                domain: Some(MICROSOFT.to_owned()),
                version: Some(1),
            });
        }
        Ok(count)
    }
}

struct AttentionGraph {
    outputs: BTreeMap<String, usize>,
    uses: BTreeMap<String, usize>,
    shapes: BTreeMap<String, (DataType, [i64; 4])>,
    names: BTreeSet<String>,
}

impl AttentionGraph {
    fn new(graph: &GraphProto) -> Self {
        let outputs: BTreeMap<_, _> = graph
            .node
            .iter()
            .enumerate()
            .flat_map(|(i, node)| node.output.iter().map(move |output| (output.clone(), i)))
            .collect();
        let values = graph
            .input
            .iter()
            .chain(&graph.value_info)
            .chain(&graph.output);
        let shapes = values
            .clone()
            .filter_map(|value| {
                let tensor = summary(value);
                let data_type = DataType::from_str_name(&tensor.element_type)?;
                let [Some(batch), Some(x), Some(y), Some(z)] = tensor.shape.as_slice() else {
                    return None;
                };
                Some((tensor.name, (data_type, [*batch, *x, *y, *z])))
            })
            .collect();

        let mut uses = BTreeMap::new();
        for name in graph
            .node
            .iter()
            .flat_map(|node| node.input.iter().map(String::as_str))
            .chain(
                graph
                    .input
                    .iter()
                    .chain(&graph.output)
                    .filter_map(|value| value.name.as_deref()),
            )
            .chain(graph.quantization_annotation.iter().flat_map(|annotation| {
                annotation.tensor_name.as_deref().into_iter().chain(
                    annotation
                        .quant_parameter_tensor_names
                        .iter()
                        .filter_map(|entry| entry.value.as_deref()),
                )
            }))
        {
            *uses.entry(name.to_owned()).or_insert(0) += 1;
        }

        let names = outputs
            .keys()
            .chain(uses.keys())
            .cloned()
            .chain(values.filter_map(|value| value.name.clone()))
            .chain(
                graph
                    .initializer
                    .iter()
                    .filter_map(|tensor| tensor.name.clone()),
            )
            .chain(
                graph
                    .sparse_initializer
                    .iter()
                    .filter_map(|tensor| tensor.values.as_ref()?.name.clone()),
            )
            .collect();

        Self {
            outputs,
            uses,
            shapes,
            names,
        }
    }

    fn rewrite(mut self, graph: &mut GraphProto, pad_keys: bool) -> usize {
        let mut replacements = BTreeMap::new();
        let mut remove = BTreeSet::new();
        let mut remove_info = BTreeSet::new();
        let mut padding_by_shape = BTreeMap::new();
        for (index, transpose) in graph.node.iter().enumerate() {
            let Some(block) = self.match_block(&graph.node, transpose, pad_keys) else {
                continue;
            };
            for i in block.removed.into_iter().chain(block.cast.map(|(i, _)| i)) {
                remove.insert(i);
                remove_info.insert(graph.node[i].output[0].clone());
            }
            let mut fresh = |suffix: &str| {
                (0..=self.names.len())
                    .map(|serial| format!("webgpu_attention_{index}_{serial}_{suffix}"))
                    .find(|name| self.names.insert(name.clone()))
                    .expect("the graph has a finite number of tensors")
            };
            let mut nodes = Vec::new();
            let padding = block.padding.map(|shape| {
                &*padding_by_shape
                    .entry(shape)
                    .or_insert_with(|| shape.insert(&mut fresh, &mut graph.initializer, &mut nodes))
            });
            block.fuse(&mut fresh, &mut graph.initializer, padding, &mut nodes);
            replacements.insert(index, nodes);
        }
        let count = replacements.len();
        if count > 0 {
            graph.node = std::mem::take(&mut graph.node)
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !remove.contains(i))
                .flat_map(|(i, node)| replacements.remove(&i).unwrap_or_else(|| vec![node]))
                .collect();
            graph.value_info.retain(|value| {
                value
                    .name
                    .as_ref()
                    .is_none_or(|name| !remove_info.contains(name))
            });
        }
        count
    }

    fn match_block<'a>(
        &self,
        nodes: &'a [NodeProto],
        transpose: &'a NodeProto,
        pad_keys: bool,
    ) -> Option<AttentionBlock<'a>> {
        if !standard_op(transpose, "Transpose")
            || !matches!(transpose.attribute.as_slice(), [perm] if perm.name.as_deref() == Some("perm") && perm.ints == [0, 2, 1, 3])
        {
            return None;
        }
        let ([product], [output]) = (transpose.input.as_slice(), transpose.output.as_slice())
        else {
            return None;
        };
        let cast = self.private_producer(nodes, product, "Cast");
        let (product, output_type) = match cast {
            Some((_, cast)) if matches!(cast.attribute.as_slice(), [to] if to.name.as_deref() == Some("to") && to.i == Some(i64::from(DataType::Float16 as i32))) =>
            {
                let [product] = cast.input.as_slice() else {
                    return None;
                };
                (product, DataType::Float16)
            }
            Some(_) => return None,
            None => (product, DataType::Float),
        };
        let (av, av_node) = self.private_producer(nodes, product, "MatMul")?;
        let [probabilities, v] = av_node.input.as_slice() else {
            return None;
        };
        let (softmax, softmax_node) = self.private_producer(nodes, probabilities, "Softmax")?;
        if !matches!(
            softmax_node.attribute.as_slice(),
            [] | [AttributeProto {
                name: Some(_),
                i: Some(-1 | 3),
                ..
            }]
        ) || softmax_node
            .attribute
            .first()
            .is_some_and(|attribute| attribute.name.as_deref() != Some("axis"))
        {
            return None;
        }
        let [scores] = softmax_node.input.as_slice() else {
            return None;
        };
        let (qk, qk_node) = self.private_producer(nodes, scores, "MatMul")?;
        let [q, kt] = qk_node.input.as_slice() else {
            return None;
        };
        let &(DataType::Float, [batch, heads, queries, 64]) = self.shapes.get(q)? else {
            return None;
        };
        let &(DataType::Float, [k_batch, k_heads, 64, keys]) = self.shapes.get(kt)? else {
            return None;
        };
        if batch <= 0
            || heads <= 0
            || queries <= 1
            || keys <= 0
            || (batch, heads) != (k_batch, k_heads)
            || self.shapes.get(v)? != &(DataType::Float, [batch, heads, keys, 64])
            || self.shapes.get(output)? != &(output_type, [batch, queries, heads, 64])
        {
            return None;
        }
        let padding = if pad_keys && keys > REAL_KEYS_PER_GROUP {
            let masked = ((keys - 1) / REAL_KEYS_PER_GROUP).checked_mul(MASKED_KEYS_PER_GROUP)?;
            Some(PaddingShape {
                queries,
                padded_keys: keys.checked_add(masked)?,
            })
        } else {
            None
        };
        Some(AttentionBlock {
            q,
            kt,
            v,
            output,
            heads,
            hidden: heads.checked_mul(64)?,
            padding,
            removed: [qk, softmax, av],
            cast,
        })
    }

    fn private_producer<'a>(
        &self,
        nodes: &'a [NodeProto],
        value: &str,
        op: &str,
    ) -> Option<(usize, &'a NodeProto)> {
        let &index = self.outputs.get(value)?;
        let node = &nodes[index];
        (self.uses.get(value) == Some(&1) && node.output.len() == 1 && standard_op(node, op))
            .then_some((index, node))
    }
}

struct AttentionBlock<'a> {
    q: &'a str,
    kt: &'a str,
    v: &'a str,
    output: &'a str,
    heads: i64,
    hidden: i64,
    padding: Option<PaddingShape>,
    removed: [usize; 3],
    cast: Option<(usize, &'a NodeProto)>,
}

impl AttentionBlock<'_> {
    fn fuse(
        self,
        fresh: &mut impl FnMut(&str) -> String,
        initializers: &mut Vec<TensorProto>,
        padding: Option<&KeyPadding>,
        nodes: &mut Vec<NodeProto>,
    ) {
        let q_transposed = fresh("query_transposed");
        let q_shape = fresh("query_shape");
        let q = fresh("query");
        let k = fresh("key");
        let result = fresh("result");
        let result_shape = fresh("result_shape");

        initializers.extend([
            shape_tensor(&q_shape, vec![0, 0, self.hidden]),
            shape_tensor(&result_shape, vec![0, 0, self.heads, 64]),
        ]);
        nodes.extend([
            transpose(self.q, &q_transposed, vec![0, 2, 1, 3]),
            node("Reshape", &[&q_transposed, &q_shape], &q),
            transpose(self.kt, &k, vec![0, 1, 3, 2]),
        ]);
        let mut attention = if let Some(padding) = padding {
            let padded_k = fresh("padded_key");
            let padded_v = fresh("padded_value");
            nodes.extend([
                padding.gather(&k, &padded_k),
                padding.gather(self.v, &padded_v),
            ]);
            node(
                "MultiHeadAttention",
                &[&q, &padded_k, &padded_v, "", "", &padding.bias],
                &result,
            )
        } else {
            node("MultiHeadAttention", &[&q, &k, self.v], &result)
        };
        attention.domain = Some(MICROSOFT.to_owned());
        attention.attribute = vec![
            integer_attribute("num_heads", self.heads),
            // The inputs already include any scaling. The default would scale Q
            // again.
            AttributeProto {
                name: Some("scale".into()),
                r#type: Some(AttributeType::Float as i32),
                f: Some(1.0),
                ..AttributeProto::default()
            },
        ];
        let reshaped = self.cast.map(|_| fresh("reshaped"));
        nodes.extend([
            attention,
            node(
                "Reshape",
                &[&result, &result_shape],
                reshaped.as_deref().unwrap_or(self.output),
            ),
        ]);
        if let (Some((_, cast)), Some(reshaped)) = (self.cast, reshaped) {
            let mut cast = cast.clone();
            cast.input = vec![reshaped];
            cast.output = vec![self.output.to_owned()];
            nodes.push(cast);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PaddingShape {
    queries: i64,
    padded_keys: i64,
}

impl PaddingShape {
    fn insert(
        self,
        fresh: &mut impl FnMut(&str) -> String,
        initializers: &mut Vec<TensorProto>,
        nodes: &mut Vec<NodeProto>,
    ) -> KeyPadding {
        let zero = fresh("index_zero");
        let one = fresh("index_one");
        let end = fresh("padded_keys");
        let group_size = fresh("key_group_size");
        let real_count = fresh("real_keys_per_group");
        let keep = fresh("unmasked_score");
        let mask = fresh("masked_score");
        let shape = fresh("bias_shape");
        initializers.extend([
            integer_scalar(&zero, 0),
            integer_scalar(&one, 1),
            integer_scalar(&end, self.padded_keys),
            integer_scalar(&group_size, REAL_KEYS_PER_GROUP + MASKED_KEYS_PER_GROUP),
            integer_scalar(&real_count, REAL_KEYS_PER_GROUP),
            float_scalar(&keep, 0.0),
            float_scalar(&mask, f32::NEG_INFINITY),
            shape_tensor(&shape, vec![1, 1, self.queries, self.padded_keys]),
        ]);

        let positions = fresh("key_positions");
        let offset = fresh("offset_in_group");
        let is_real = fresh("is_real_key");
        let group = fresh("key_group");
        let first = fresh("first_key_in_group");
        let unmasked = fresh("unmasked_key_indices");
        let indices = fresh("gather_indices");
        let row = fresh("bias_row");
        let bias = fresh("attention_bias");

        // Tint can reuse the previous tile's normalised weights as score
        // accumulators. With 8-key tiles, masked tiles separate real tiles.
        // With 16-key tiles, adjacent real tiles use opposite halves, so
        // the shader masks each slot before using it again.
        nodes.extend([
            node("Range", &[&zero, &end, &one], &positions),
            node("Mod", &[&positions, &group_size], &offset),
            node("Less", &[&offset, &real_count], &is_real),
            node("Div", &[&positions, &group_size], &group),
            node("Mul", &[&group, &real_count], &first),
            node("Add", &[&first, &offset], &unmasked),
            node("Where", &[&is_real, &unmasked, &zero], &indices),
            node("Where", &[&is_real, &keep, &mask], &row),
            node("Expand", &[&row, &shape], &bias),
        ]);
        KeyPadding { indices, bias }
    }
}

struct KeyPadding {
    indices: String,
    bias: String,
}

impl KeyPadding {
    fn gather(&self, input: &str, output: &str) -> NodeProto {
        let mut gather = node("Gather", &[input, &self.indices], output);
        gather.attribute.push(integer_attribute("axis", 2));
        gather
    }
}

fn standard_op(node: &NodeProto, op: &str) -> bool {
    node.op_type.as_deref() == Some(op)
        && matches!(node.domain.as_deref(), None | Some("" | "ai.onnx"))
        && node.overload.as_deref().is_none_or(str::is_empty)
        && node.device_configurations.is_empty()
}

fn node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
    NodeProto {
        op_type: Some(op.to_owned()),
        input: inputs.iter().map(|&input| input.to_owned()).collect(),
        output: vec![output.to_owned()],
        ..NodeProto::default()
    }
}

fn transpose(input: &str, output: &str, perm: Vec<i64>) -> NodeProto {
    let mut node = node("Transpose", &[input], output);
    node.attribute.push(AttributeProto {
        name: Some("perm".into()),
        r#type: Some(AttributeType::Ints as i32),
        ints: perm,
        ..AttributeProto::default()
    });
    node
}

fn shape_tensor(name: &str, values: Vec<i64>) -> TensorProto {
    TensorProto {
        name: Some(name.to_owned()),
        data_type: Some(DataType::Int64 as i32),
        dims: vec![i64::try_from(values.len()).expect("the shape has at most four dimensions")],
        int64_data: values,
        ..TensorProto::default()
    }
}

fn integer_attribute(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: Some(name.into()),
        r#type: Some(AttributeType::Int as i32),
        i: Some(value),
        ..AttributeProto::default()
    }
}

fn integer_scalar(name: &str, value: i64) -> TensorProto {
    TensorProto {
        name: Some(name.into()),
        data_type: Some(DataType::Int64 as i32),
        int64_data: vec![value],
        ..TensorProto::default()
    }
}

fn float_scalar(name: &str, value: f32) -> TensorProto {
    TensorProto {
        name: Some(name.into()),
        data_type: Some(DataType::Float as i32),
        float_data: vec![value],
        ..TensorProto::default()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::proto::{
        ModelProto, TensorShapeProto, TypeProto, ValueInfoProto, tensor_shape_proto, type_proto,
    };

    fn tensor(name: &str, shape: [i64; 4], data_type: DataType) -> ValueInfoProto {
        ValueInfoProto {
            name: Some(name.into()),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: Some(data_type as i32),
                    shape: Some(TensorShapeProto {
                        dim: shape
                            .into_iter()
                            .map(|size| tensor_shape_proto::Dimension {
                                value: Some(tensor_shape_proto::dimension::Value::DimValue(size)),
                                ..tensor_shape_proto::Dimension::default()
                            })
                            .collect(),
                    }),
                })),
                ..TypeProto::default()
            }),
            ..ValueInfoProto::default()
        }
    }

    enum Skip {
        ExposedScores,
        DifferentAxis,
        HalfPrecision,
    }

    fn attention(data_type: DataType) -> GraphProto {
        GraphProto {
            node: vec![
                node("MatMul", &["q", "kt"], "scores"),
                node("Softmax", &["scores"], "probabilities"),
                node("MatMul", &["probabilities", "v"], "product"),
                transpose("product", "output", vec![0, 2, 1, 3]),
            ],
            input: vec![
                tensor("q", [1, 2, 3, 64], data_type),
                tensor("kt", [1, 2, 64, 5], data_type),
                tensor("v", [1, 2, 5, 64], data_type),
            ],
            output: vec![tensor("output", [1, 3, 2, 64], data_type)],
            ..GraphProto::default()
        }
    }

    fn model(graph: GraphProto) -> Model {
        Model::from_proto(ModelProto {
            graph: Some(graph),
            opset_import: vec![OperatorSetIdProto {
                domain: Some(String::new()),
                version: Some(18),
            }],
            ..ModelProto::default()
        })
    }

    #[rstest]
    #[case::exposed_scores(Skip::ExposedScores)]
    #[case::different_axis(Skip::DifferentAxis)]
    #[case::half_precision(Skip::HalfPrecision)]
    fn preserves_incompatible_attention(#[case] skip: Skip) -> Result<(), GraphError> {
        let data_type = match skip {
            Skip::HalfPrecision => DataType::Float16,
            _ => DataType::Float,
        };
        let mut graph = attention(data_type);
        match skip {
            Skip::ExposedScores => graph.output.push(tensor("scores", [1, 2, 3, 5], data_type)),
            Skip::DifferentAxis => graph.node[1].attribute.push(AttributeProto {
                name: Some("axis".into()),
                r#type: Some(AttributeType::Int as i32),
                i: Some(2),
                ..AttributeProto::default()
            }),
            Skip::HalfPrecision => {}
        }
        let mut model = model(graph);
        let original = model.clone();
        assert_eq!((model.fuse_webgpu_attention()?, model), (0, original));
        Ok(())
    }

    fn attention_with_multiple_key_tiles() -> Model {
        let mut graph = attention(DataType::Float);
        graph.input[1] = tensor("kt", [1, 2, 64, 17], DataType::Float);
        graph.input[2] = tensor("v", [1, 2, 17, 64], DataType::Float);
        model(graph)
    }

    #[test]
    fn fuses_attention_without_padding_by_default() -> Result<(), GraphError> {
        let mut model = attention_with_multiple_key_tiles();
        let count = model.fuse_webgpu_attention()?;
        let graph = model.graph()?;
        let operators: Vec<_> = graph
            .node
            .iter()
            .filter_map(|node| node.op_type.as_deref())
            .collect();
        assert_eq!(
            (count, operators.as_slice()),
            (
                1,
                [
                    "Transpose",
                    "Reshape",
                    "Transpose",
                    "MultiHeadAttention",
                    "Reshape"
                ]
                .as_slice()
            ),
        );
        assert_eq!(
            graph.node[3].input,
            [
                graph.node[1].output[0].clone(),
                graph.node[2].output[0].clone(),
                "v".into()
            ],
        );
        Ok(())
    }

    #[test]
    fn separates_key_tiles_before_fused_attention() -> Result<(), GraphError> {
        let mut model = attention_with_multiple_key_tiles();
        let count = model.fuse_webgpu_attention_with_key_padding()?;
        let graph = model.graph()?;
        let operators: Vec<_> = graph
            .node
            .iter()
            .filter_map(|node| node.op_type.as_deref())
            .collect();
        assert_eq!(
            (count, operators),
            (
                1,
                vec![
                    "Range",
                    "Mod",
                    "Less",
                    "Div",
                    "Mul",
                    "Add",
                    "Where",
                    "Where",
                    "Expand",
                    "Transpose",
                    "Reshape",
                    "Transpose",
                    "Gather",
                    "Gather",
                    "MultiHeadAttention",
                    "Reshape",
                ],
            ),
        );
        let [indices] = graph.node[6].output.as_slice() else {
            panic!("expected a single index tensor");
        };
        let [bias] = graph.node[8].output.as_slice() else {
            panic!("expected a single attention bias tensor");
        };
        assert_eq!(
            (
                &graph.node[12].input,
                &graph.node[13].input,
                &graph.node[14].input,
            ),
            (
                &vec![graph.node[11].output[0].clone(), indices.clone()],
                &vec!["v".into(), indices.clone()],
                &vec![
                    graph.node[10].output[0].clone(),
                    graph.node[12].output[0].clone(),
                    graph.node[13].output[0].clone(),
                    String::new(),
                    String::new(),
                    bias.clone(),
                ],
            ),
        );
        Ok(())
    }

    #[test]
    fn moves_the_output_cast_after_fused_attention() -> Result<(), GraphError> {
        let mut graph = attention(DataType::Float);
        let mut cast = node("Cast", &["product"], "half_product");
        cast.attribute.push(AttributeProto {
            name: Some("to".into()),
            r#type: Some(AttributeType::Int as i32),
            i: Some(i64::from(DataType::Float16 as i32)),
            ..AttributeProto::default()
        });
        graph.node[3].input = vec!["half_product".into()];
        graph.node.insert(3, cast.clone());
        graph.output = vec![tensor("output", [1, 3, 2, 64], DataType::Float16)];

        let mut model = model(graph);
        let count = model.fuse_webgpu_attention()?;
        let graph = model.graph()?;
        let operators: Vec<_> = graph
            .node
            .iter()
            .filter_map(|node| node.op_type.as_deref())
            .collect();
        assert_eq!(
            operators,
            [
                "Transpose",
                "Reshape",
                "Transpose",
                "MultiHeadAttention",
                "Reshape",
                "Cast"
            ]
        );
        cast.input.clone_from(&graph.node[4].output);
        cast.output = vec!["output".into()];
        assert_eq!((count, &graph.node[5]), (1, &cast));
        assert_eq!(model.fuse_webgpu_attention()?, 0);
        Ok(())
    }
}
