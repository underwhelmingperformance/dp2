// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{collections::BTreeMap, fs, path::Path};

use prost::Message;

use crate::{
    GraphError,
    proto::{GraphProto, ModelProto, ValueInfoProto, tensor_proto::DataType, type_proto},
};

/// An ONNX model held in memory.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub(crate) proto: ModelProto,
}

/// The name, element type and shape of a graph input or output. A dimension
/// without a fixed size is `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSummary {
    /// The tensor's name.
    pub name: String,
    /// The ONNX name of the element type, such as `FLOAT`.
    pub element_type: String,
    /// The size of each dimension.
    pub shape: Vec<Option<i64>>,
}

/// A node of a graph: its operator, name, inputs and outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeSummary {
    /// The operator, such as `MatMul`.
    pub operator: String,
    /// The node's name, which may be empty.
    pub name: String,
    /// The names of the tensors that the node reads. An empty name is an
    /// omitted optional input.
    pub inputs: Vec<String>,
    /// The names of the tensors that the node writes.
    pub outputs: Vec<String>,
}

impl Model {
    /// Reads the model at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::Io`] if the file cannot be read and
    /// [`GraphError::Decode`] if it is not an ONNX model.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// println!("{:?}", model.operator_counts()?);
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn load(path: &Path) -> Result<Self, GraphError> {
        let bytes = fs::read(path).map_err(|source| GraphError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let proto = ModelProto::decode(bytes.as_slice()).map_err(|source| GraphError::Decode {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(Self { proto })
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::Io`] if the file cannot be written.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("in.onnx".as_ref())?;
    /// model.save("out.onnx".as_ref())?;
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn save(&self, path: &Path) -> Result<(), GraphError> {
        fs::write(path, self.encode()).map_err(|source| GraphError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    /// The model in ONNX's binary format, as [`Model::save`] writes it.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// assert_eq!(model.encode(), std::fs::read("depthpro2-s.onnx")?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.proto.encode_to_vec()
    }

    /// Counts the nodes of each operator type in the main graph.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// for (operator, count) in model.operator_counts()? {
    ///     println!("{operator} {count}");
    /// }
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn operator_counts(&self) -> Result<BTreeMap<String, usize>, GraphError> {
        let mut counts = BTreeMap::new();
        for node in &self.graph()?.node {
            *counts
                .entry(node.op_type.clone().unwrap_or_default())
                .or_default() += 1;
        }
        Ok(counts)
    }

    /// Describes the main graph's inputs and outputs.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// let (inputs, outputs) = model.interface()?;
    /// println!("{inputs:?} {outputs:?}");
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn interface(&self) -> Result<(Vec<TensorSummary>, Vec<TensorSummary>), GraphError> {
        let graph = self.graph()?;
        let summarise = |values: &[ValueInfoProto]| values.iter().map(summary).collect();
        Ok((summarise(&graph.input), summarise(&graph.output)))
    }

    #[cfg(test)]
    pub(crate) fn from_proto(proto: ModelProto) -> Self {
        Self { proto }
    }

    /// Lists the main graph's nodes in order, with their operators, names,
    /// inputs and outputs.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// for node in model.nodes()? {
    ///     println!("{} {}", node.operator, node.name);
    /// }
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn nodes(&self) -> Result<Vec<NodeSummary>, GraphError> {
        Ok(self
            .graph()?
            .node
            .iter()
            .map(|node| NodeSummary {
                operator: node.op_type.clone().unwrap_or_default(),
                name: node.name.clone().unwrap_or_default(),
                inputs: node.input.clone(),
                outputs: node.output.clone(),
            })
            .collect())
    }

    /// Describes the intermediate tensors whose type the model records.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::MissingGraph`] if the model has no graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_graph::Model;
    ///
    /// let model = Model::load("depthpro2-s.onnx".as_ref())?;
    /// println!(
    ///     "{} typed intermediate tensors",
    ///     model.intermediate_tensors()?.len()
    /// );
    /// # Ok::<(), dp2_graph::GraphError>(())
    /// ```
    pub fn intermediate_tensors(&self) -> Result<Vec<TensorSummary>, GraphError> {
        Ok(self.graph()?.value_info.iter().map(summary).collect())
    }

    pub(crate) fn graph(&self) -> Result<&GraphProto, GraphError> {
        self.proto.graph.as_ref().ok_or(GraphError::MissingGraph)
    }

    pub(crate) fn graph_mut(&mut self) -> Result<&mut GraphProto, GraphError> {
        self.proto.graph.as_mut().ok_or(GraphError::MissingGraph)
    }
}

pub(crate) fn summary(value: &ValueInfoProto) -> TensorSummary {
    let tensor = value.r#type.as_ref().and_then(|t| match &t.value {
        Some(type_proto::Value::TensorType(tensor)) => Some(tensor),
        _ => None,
    });
    let element_type = tensor
        .and_then(|tensor| tensor.elem_type)
        .and_then(|code| DataType::try_from(code).ok())
        .map_or_else(
            || "UNDEFINED".to_owned(),
            |data| data.as_str_name().to_owned(),
        );
    let shape = tensor
        .and_then(|tensor| tensor.shape.as_ref())
        .map_or_else(Vec::new, |shape| {
            shape
                .dim
                .iter()
                .map(|dim| match dim.value {
                    Some(crate::proto::tensor_shape_proto::dimension::Value::DimValue(size)) => {
                        Some(size)
                    }
                    _ => None,
                })
                .collect()
        });
    TensorSummary {
        name: value.name.clone().unwrap_or_default(),
        element_type,
        shape,
    }
}
