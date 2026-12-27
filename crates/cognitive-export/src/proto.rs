//! Zero-dependency binary Protobuf serializer conforming to the official `onnx.proto3`
//! wire schema (ONNX IR v9, Opset 17).

/// ONNX `TensorProto.DataType` enum codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum OnnxDtype {
    Float = 1,
    Int64 = 7,
}

/// Dimension entry in `TensorShapeProto`.
#[derive(Debug, Clone)]
pub enum DimSpec {
    Fixed(i64),
    Symbolic(String),
}

/// Graph input/output `ValueInfoProto`.
#[derive(Debug, Clone)]
pub struct OnnxValueInfo {
    pub name: String,
    pub dtype: OnnxDtype,
    pub dims: Vec<DimSpec>,
}

/// `AttributeProto` variants needed by Opset 17 static neural graphs.
#[derive(Debug, Clone)]
pub enum OnnxAttribute {
    Int { name: String, value: i64 },
    Ints { name: String, values: Vec<i64> },
    Float { name: String, value: f32 },
}

/// `NodeProto` representing a single ONNX operator invocation.
#[derive(Debug, Clone)]
pub struct OnnxNode {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<OnnxAttribute>,
}

/// `TensorProto` initializer embedded inside `GraphProto`.
#[derive(Debug, Clone)]
pub struct OnnxTensor {
    pub name: String,
    pub dtype: OnnxDtype,
    pub dims: Vec<i64>,
    pub raw_data: Vec<u8>,
}

impl OnnxTensor {
    #[must_use]
    pub fn from_f32(name: impl Into<String>, dims: Vec<i64>, values: &[f32]) -> Self {
        let mut raw_data = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            name: name.into(),
            dtype: OnnxDtype::Float,
            dims,
            raw_data,
        }
    }

    #[must_use]
    pub fn from_i64(name: impl Into<String>, dims: Vec<i64>, values: &[i64]) -> Self {
        let mut raw_data = Vec::with_capacity(values.len() * 8);
        for &v in values {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            name: name.into(),
            dtype: OnnxDtype::Int64,
            dims,
            raw_data,
        }
    }

    #[must_use]
    pub fn from_raw_f32(name: impl Into<String>, dims: Vec<i64>, raw_data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            dtype: OnnxDtype::Float,
            dims,
            raw_data,
        }
    }
}

/// Ergonomic builder constructing an ONNX IR v9 / Opset 17 `ModelProto`.
#[derive(Debug, Default)]
pub struct OnnxGraphBuilder {
    pub graph_name: String,
    pub inputs: Vec<OnnxValueInfo>,
    pub outputs: Vec<OnnxValueInfo>,
    pub initializers: Vec<OnnxTensor>,
    pub nodes: Vec<OnnxNode>,
    counter: usize,
}

impl OnnxGraphBuilder {
    #[must_use]
    pub fn new(graph_name: impl Into<String>) -> Self {
        Self {
            graph_name: graph_name.into(),
            ..Self::default()
        }
    }

    pub fn fresh(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("{prefix}_{}", self.counter)
    }

    pub fn add_initializer(&mut self, tensor: OnnxTensor) -> String {
        let name = tensor.name.clone();
        self.initializers.push(tensor);
        name
    }

    pub fn add_scalar_f32(&mut self, prefix: &str, value: f32) -> String {
        let name = self.fresh(prefix);
        self.add_initializer(OnnxTensor::from_f32(name, vec![], &[value]))
    }

    pub fn add_i64_1d(&mut self, prefix: &str, values: &[i64]) -> String {
        let name = self.fresh(prefix);
        self.add_initializer(OnnxTensor::from_i64(
            name,
            vec![values.len() as i64],
            values,
        ))
    }

    pub fn add_node(
        &mut self,
        op_type: &str,
        inputs: Vec<String>,
        attrs: Vec<OnnxAttribute>,
    ) -> String {
        let out = self.fresh(op_type);
        let node_name = format!("{out}_node");
        self.nodes.push(OnnxNode {
            op_type: op_type.to_string(),
            name: node_name,
            inputs,
            outputs: vec![out.clone()],
            attrs,
        });
        out
    }

    pub fn add_node_named_out(
        &mut self,
        op_type: &str,
        inputs: Vec<String>,
        output_name: impl Into<String>,
        attrs: Vec<OnnxAttribute>,
    ) -> String {
        let out = output_name.into();
        let node_name = self.fresh(op_type);
        self.nodes.push(OnnxNode {
            op_type: op_type.to_string(),
            name: node_name,
            inputs,
            outputs: vec![out.clone()],
            attrs,
        });
        out
    }

    /// Emits `SiLU(x) = x * Sigmoid(x)` using standard Opset 17 ops.
    pub fn silu(&mut self, x: &str) -> String {
        let sig = self.add_node("Sigmoid", vec![x.to_string()], vec![]);
        self.add_node("Mul", vec![x.to_string(), sig], vec![])
    }

    /// Emits `RmsNorm(x, gamma) = (x / Sqrt(ReduceMean(Pow(x, 2), [-1]) + 1e-5)) * gamma`.
    pub fn rms_norm(&mut self, x: &str, gamma_init: &str) -> String {
        let two = self.add_scalar_f32("two", 2.0);
        let eps = self.add_scalar_f32("eps", 1e-5);
        let sq = self.add_node("Pow", vec![x.to_string(), two], vec![]);
        let axes = self.add_i64_1d("rms_axes", &[-1]);
        let mean = self.add_node(
            "ReduceMean",
            vec![sq, axes],
            vec![OnnxAttribute::Int {
                name: "keepdims".into(),
                value: 1,
            }],
        );
        let var = self.add_node("Add", vec![mean, eps], vec![]);
        let rms = self.add_node("Sqrt", vec![var], vec![]);
        let norm = self.add_node("Div", vec![x.to_string(), rms], vec![]);
        self.add_node("Mul", vec![norm, gamma_init.to_string()], vec![])
    }

    /// Serializes the full `ModelProto` (IR v9, Opset 18) into binary Protobuf bytes.
    #[must_use]
    pub fn serialize_model_proto(&self) -> Vec<u8> {
        let graph_bytes = encode_graph_proto(self);
        let opset_bytes = encode_opset_id("", 18);

        let mut out = Vec::with_capacity(graph_bytes.len() + 128);
        // field 1: ir_version = 9
        write_varint_field(&mut out, 1, 9);
        // field 2: producer_name
        write_bytes_field(&mut out, 2, b"consider-cognitive-export");
        // field 3: producer_version
        write_bytes_field(&mut out, 3, b"0.2.0");
        // field 7: graph
        write_bytes_field(&mut out, 7, &graph_bytes);
        // field 8: opset_import
        write_bytes_field(&mut out, 8, &opset_bytes);
        out
    }
}

fn encode_opset_id(domain: &str, version: i64) -> Vec<u8> {
    let mut buf = Vec::new();
    if !domain.is_empty() {
        write_bytes_field(&mut buf, 1, domain.as_bytes());
    }
    write_varint_field(&mut buf, 2, version as u64);
    buf
}

fn encode_graph_proto(b: &OnnxGraphBuilder) -> Vec<u8> {
    let mut buf = Vec::new();
    for node in &b.nodes {
        let nb = encode_node_proto(node);
        write_bytes_field(&mut buf, 1, &nb);
    }
    write_bytes_field(&mut buf, 2, b.graph_name.as_bytes());
    for init in &b.initializers {
        let tb = encode_tensor_proto(init);
        write_bytes_field(&mut buf, 5, &tb);
    }
    for inp in &b.inputs {
        let vb = encode_value_info(inp);
        write_bytes_field(&mut buf, 11, &vb);
    }
    for outp in &b.outputs {
        let vb = encode_value_info(outp);
        write_bytes_field(&mut buf, 12, &vb);
    }
    buf
}

fn encode_node_proto(n: &OnnxNode) -> Vec<u8> {
    let mut buf = Vec::new();
    for i in &n.inputs {
        write_bytes_field(&mut buf, 1, i.as_bytes());
    }
    for o in &n.outputs {
        write_bytes_field(&mut buf, 2, o.as_bytes());
    }
    write_bytes_field(&mut buf, 3, n.name.as_bytes());
    write_bytes_field(&mut buf, 4, n.op_type.as_bytes());
    for attr in &n.attrs {
        let ab = encode_attribute_proto(attr);
        write_bytes_field(&mut buf, 5, &ab);
    }
    buf
}

fn encode_attribute_proto(a: &OnnxAttribute) -> Vec<u8> {
    let mut buf = Vec::new();
    match a {
        OnnxAttribute::Float { name, value } => {
            write_bytes_field(&mut buf, 1, name.as_bytes());
            // field 2: f (wire type 5 = 32-bit LE)
            write_tag(&mut buf, 2, 5);
            buf.extend_from_slice(&value.to_le_bytes());
            // field 20: type = FLOAT (1)
            write_varint_field(&mut buf, 20, 1);
        }
        OnnxAttribute::Int { name, value } => {
            write_bytes_field(&mut buf, 1, name.as_bytes());
            write_varint_field(&mut buf, 3, *value as u64);
            // field 20: type = INT (2)
            write_varint_field(&mut buf, 20, 2);
        }
        OnnxAttribute::Ints { name, values } => {
            write_bytes_field(&mut buf, 1, name.as_bytes());
            // field 8: repeated int64 (`ints` in onnx.proto3; field 7 is `floats`)
            for &v in values {
                write_varint_field(&mut buf, 8, v as u64);
            }
            // field 20: type = INTS (7)
            write_varint_field(&mut buf, 20, 7);
        }
    }
    buf
}

fn encode_tensor_proto(t: &OnnxTensor) -> Vec<u8> {
    let mut buf = Vec::with_capacity(t.raw_data.len() + 64);
    for &d in &t.dims {
        write_varint_field(&mut buf, 1, d as u64);
    }
    write_varint_field(&mut buf, 2, t.dtype as i32 as u64);
    write_bytes_field(&mut buf, 8, t.name.as_bytes());
    write_bytes_field(&mut buf, 9, &t.raw_data);
    buf
}

fn encode_value_info(v: &OnnxValueInfo) -> Vec<u8> {
    let mut shape_buf = Vec::new();
    for d in &v.dims {
        let mut dim_buf = Vec::new();
        match d {
            DimSpec::Fixed(val) => write_varint_field(&mut dim_buf, 1, *val as u64),
            DimSpec::Symbolic(sym) => write_bytes_field(&mut dim_buf, 2, sym.as_bytes()),
        }
        write_bytes_field(&mut shape_buf, 1, &dim_buf);
    }

    let mut tensor_type_buf = Vec::new();
    write_varint_field(&mut tensor_type_buf, 1, v.dtype as i32 as u64);
    write_bytes_field(&mut tensor_type_buf, 2, &shape_buf);

    let mut type_proto_buf = Vec::new();
    write_bytes_field(&mut type_proto_buf, 1, &tensor_type_buf);

    let mut vi_buf = Vec::new();
    write_bytes_field(&mut vi_buf, 1, v.name.as_bytes());
    write_bytes_field(&mut vi_buf, 2, &type_proto_buf);
    vi_buf
}

fn write_tag(buf: &mut Vec<u8>, field_num: u32, wire_type: u32) {
    write_varint(buf, u64::from((field_num << 3) | wire_type));
}

fn write_varint_field(buf: &mut Vec<u8>, field_num: u32, value: u64) {
    write_tag(buf, field_num, 0);
    write_varint(buf, value);
}

fn write_bytes_field(buf: &mut Vec<u8>, field_num: u32, data: &[u8]) {
    write_tag(buf, field_num, 2);
    write_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn write_varint(buf: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}
