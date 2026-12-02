// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, BTreeSet};

use crate::{GraphError, Model};

/// Half precision's largest finite value.
pub const HALF_MAX: f32 = 65504.0;

/// The largest magnitude that a tensor may reach during calibration and still
/// pass through half precision. A sixteenth of [`HALF_MAX`] leaves room for
/// inputs brighter or more varied than the calibration frames.
pub const CALIBRATION_LIMIT: f32 = HALF_MAX / 16.0;

/// What a half-precision variant does about a tensor that exceeded
/// [`HALF_MAX`] during calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overflow {
    /// The nodes that write and read the tensor stay single precision.
    Protected,
    /// The nodes become half precision like the others. Such a tensor
    /// overflows in every half-precision computation of the calibration
    /// frames. A backend that still returns the reference depth for those
    /// frames therefore computes the tensor in a wider type itself, as
    /// `MIGraphX` does for the attention blocks that it compiles as one
    /// kernel, and single-precision nodes around the tensor would only add
    /// casts. A variant made this way is usable only on a backend where it
    /// has passed that comparison.
    LeftToBackend,
}

impl Model {
    /// The names of the nodes that must stay single precision, given the
    /// largest magnitude of each tensor during calibration. A tensor is at
    /// risk when its magnitude exceeds [`CALIBRATION_LIMIT`] or is not a
    /// number. Every node that writes an at-risk tensor stays single
    /// precision, and so does every node that reads one, because the reader
    /// would otherwise receive the value already rounded or overflowed.
    ///
    /// With [`Overflow::LeftToBackend`], a tensor whose magnitude exceeds
    /// [`HALF_MAX`] is not at risk. A tensor between the two limits fits in
    /// half precision for the calibration frames, so those frames cannot
    /// show what a backend does when another input makes it overflow, and it
    /// stays at risk.
    ///
    /// When a `Softmax` stays single precision, the `MatMul` nodes that read
    /// its output stay single precision too. Attention computes its scores
    /// with one `MatMul`, normalises them with the `Softmax` and applies them
    /// with another `MatMul`. `MIGraphX` 2.19 compiles the three as one
    /// kernel, and it fails to compile a model in which a cast separates the
    /// `Softmax` from the `MatMul` that applies it.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnnamedNode`] if a node that must stay single
    /// precision has no name, because [`Model::to_float16`] selects nodes by
    /// name, and [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::collections::BTreeMap;
    ///
    /// use dp2_graph::{Model, Overflow};
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// let magnitudes = BTreeMap::from([("val_252".to_owned(), 2.18e6)]);
    /// let kept = model.single_precision_nodes(&magnitudes, Overflow::Protected)?;
    /// let names: Vec<&str> = kept.iter().map(String::as_str).collect();
    /// model
    ///     .to_float16(&names)?
    ///     .save("depthpro2-s-fp16.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn single_precision_nodes(
        &self,
        magnitudes: &BTreeMap<String, f32>,
        overflow: Overflow,
    ) -> Result<Vec<String>, GraphError> {
        let at_risk = |tensor: &String| {
            magnitudes.get(tensor).is_some_and(|&magnitude| {
                let magnitude = magnitude.abs();
                magnitude.is_nan()
                    || match overflow {
                        Overflow::Protected => magnitude > CALIBRATION_LIMIT,
                        Overflow::LeftToBackend => {
                            magnitude > CALIBRATION_LIMIT && magnitude <= HALF_MAX
                        }
                    }
            })
        };
        let graph = self.graph()?;
        let mut kept = BTreeSet::new();
        for node in &graph.node {
            let Some(tensor) = node.output.iter().chain(&node.input).find(|t| at_risk(t)) else {
                continue;
            };
            let name = node
                .name
                .clone()
                .filter(|name| !name.is_empty())
                .ok_or_else(|| GraphError::UnnamedNode {
                    tensor: tensor.clone(),
                })?;
            kept.insert(name);
        }

        let normalised: BTreeSet<&String> = graph
            .node
            .iter()
            .filter(|node| {
                node.op_type.as_deref() == Some("Softmax")
                    && node.name.as_ref().is_some_and(|name| kept.contains(name))
            })
            .flat_map(|node| &node.output)
            .collect();
        for node in &graph.node {
            if node.op_type.as_deref() != Some("MatMul") {
                continue;
            }
            let Some(tensor) = node.input.iter().find(|input| normalised.contains(input)) else {
                continue;
            };
            let name = node
                .name
                .clone()
                .filter(|name| !name.is_empty())
                .ok_or_else(|| GraphError::UnnamedNode {
                    tensor: tensor.clone(),
                })?;
            kept.insert(name);
        }
        Ok(kept.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;

    use crate::{
        GraphError, Model, Overflow,
        proto::{GraphProto, ModelProto, NodeProto},
    };

    fn node(name: &str, op_type: &str, inputs: &[&str], output: &str) -> NodeProto {
        NodeProto {
            name: (!name.is_empty()).then(|| name.to_owned()),
            input: inputs.iter().map(|&input| input.to_owned()).collect(),
            output: vec![output.to_owned()],
            op_type: Some(op_type.to_owned()),
            ..NodeProto::default()
        }
    }

    /// `x` goes through a `MatMul`, a `Softmax` and an `Add`, the shape of
    /// Depth Pro 2's attention logits.
    fn attention(matmul_name: &str) -> Model {
        Model::from_proto(ModelProto {
            graph: Some(GraphProto {
                node: vec![
                    node(matmul_name, "MatMul", &["x", "w"], "logits"),
                    node("softmax", "Softmax", &["logits"], "weights"),
                    node("add", "Add", &["weights", "bias"], "out"),
                ],
                ..GraphProto::default()
            }),
            ..ModelProto::default()
        })
    }

    #[test]
    fn the_writer_and_readers_of_a_large_tensor_stay_single_precision() -> Result<(), GraphError> {
        let magnitudes = BTreeMap::from([
            ("x".to_owned(), 3.0),
            ("logits".to_owned(), 2.18e6),
            ("weights".to_owned(), 1.0),
            ("out".to_owned(), f32::NAN),
        ]);

        let kept = attention("matmul").single_precision_nodes(&magnitudes, Overflow::Protected)?;

        assert_eq!(kept, ["add", "matmul", "softmax"]);
        Ok(())
    }

    #[test]
    fn a_whole_attention_block_stays_in_one_precision() -> Result<(), GraphError> {
        let model = Model::from_proto(ModelProto {
            graph: Some(GraphProto {
                node: vec![
                    node("scores", "MatMul", &["queries", "keys"], "logits"),
                    node("softmax", "Softmax", &["logits"], "weights"),
                    node("apply", "MatMul", &["weights", "values"], "attended"),
                    node("project", "MatMul", &["attended", "w"], "out"),
                ],
                ..GraphProto::default()
            }),
            ..ModelProto::default()
        });
        let magnitudes = BTreeMap::from([
            ("logits".to_owned(), 2.18e6),
            ("weights".to_owned(), 1.0),
            ("attended".to_owned(), 12.0),
        ]);

        let kept = model.single_precision_nodes(&magnitudes, Overflow::Protected)?;

        assert_eq!(kept, ["apply", "scores", "softmax"]);
        Ok(())
    }

    #[test]
    fn a_tensor_beyond_half_precision_can_be_left_to_the_backend() -> Result<(), GraphError> {
        let model = Model::from_proto(ModelProto {
            graph: Some(GraphProto {
                node: vec![
                    node("scores", "MatMul", &["queries", "keys"], "logits"),
                    node("softmax", "Softmax", &["logits"], "weights"),
                    node("apply", "MatMul", &["weights", "values"], "attended"),
                    node("scale", "Mul", &["attended", "gain"], "scaled"),
                    node("project", "MatMul", &["scaled", "w"], "out"),
                ],
                ..GraphProto::default()
            }),
            ..ModelProto::default()
        });
        // The logits overflow half precision. `scaled` fits, but with less
        // room than calibration asks for.
        let magnitudes = BTreeMap::from([
            ("logits".to_owned(), 2.18e6),
            ("weights".to_owned(), 1.0),
            ("attended".to_owned(), 12.0),
            ("scaled".to_owned(), 30_000.0),
            ("out".to_owned(), f32::NAN),
        ]);

        let kept = model.single_precision_nodes(&magnitudes, Overflow::LeftToBackend)?;

        assert_eq!(kept, ["project", "scale"]);
        Ok(())
    }

    #[test]
    fn small_tensors_keep_every_node_in_half_precision() -> Result<(), GraphError> {
        let magnitudes = BTreeMap::from([("logits".to_owned(), 4000.0)]);

        assert_eq!(
            attention("matmul").single_precision_nodes(&magnitudes, Overflow::Protected)?,
            Vec::<String>::new()
        );
        Ok(())
    }

    #[test]
    fn an_unnamed_node_at_risk_cannot_be_selected() {
        let magnitudes = BTreeMap::from([("logits".to_owned(), 2.18e6)]);

        assert_matches!(
            attention("").single_precision_nodes(&magnitudes, Overflow::Protected),
            Err(GraphError::UnnamedNode { tensor }) if tensor == "logits"
        );
    }
}
