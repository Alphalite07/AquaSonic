use crate::agile::AgileModel;
use crate::cnn::SpecCnnModel;
use crate::error::{AiError, AiResult};
use std::path::Path;

// Minimal zero-dependency Protobuf wire-format encoder implementing ONNX IR v7 / Opset 13 (`onnx.proto3`).
fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn write_tag(buf: &mut Vec<u8>, field_num: u32, wire_type: u8) {
    write_varint(buf, ((field_num as u64) << 3) | (wire_type as u64));
}

fn write_int64(buf: &mut Vec<u8>, field_num: u32, val: i64) {
    write_tag(buf, field_num, 0);
    write_varint(buf, val as u64);
}

fn write_bytes(buf: &mut Vec<u8>, field_num: u32, data: &[u8]) {
    write_tag(buf, field_num, 2);
    write_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn write_str(buf: &mut Vec<u8>, field_num: u32, s: &str) {
    write_bytes(buf, field_num, s.as_bytes());
}

fn encode_tensor_f32(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    // field 1: repeated int64 dims
    for &d in dims {
        write_int64(&mut b, 1, d);
    }
    // field 2: data_type = 1 (FLOAT)
    write_int64(&mut b, 2, 1);
    // field 8: name
    write_str(&mut b, 8, name);
    // field 9: raw_data (little-endian f32 bytes)
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_bytes(&mut b, 9, &raw);
    b
}

fn encode_value_info_f32(name: &str, dims: &[i64]) -> Vec<u8> {
    // TensorShapeProto: repeated Dimension dim = 1 { int64 dim_value = 1 }
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim_msg = Vec::new();
        write_int64(&mut dim_msg, 1, d);
        write_bytes(&mut shape, 1, &dim_msg);
    }
    // TypeProto.Tensor: elem_type = 1 (FLOAT), shape = 2
    let mut tensor_type = Vec::new();
    write_int64(&mut tensor_type, 1, 1);
    write_bytes(&mut tensor_type, 2, &shape);
    // TypeProto: tensor_type = 1
    let mut type_proto = Vec::new();
    write_bytes(&mut type_proto, 1, &tensor_type);
    // ValueInfoProto: name = 1, type = 2
    let mut vi = Vec::new();
    write_str(&mut vi, 1, name);
    write_bytes(&mut vi, 2, &type_proto);
    vi
}

fn encode_attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut a = Vec::new();
    write_str(&mut a, 1, name);
    write_int64(&mut a, 3, val);
    write_int64(&mut a, 20, 2); // AttributeType::INT = 2
    a
}

fn encode_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    write_str(&mut a, 1, name);
    for &v in vals {
        write_int64(&mut a, 8, v); // AttributeProto.ints = 8 (7 is floats)
    }
    write_int64(&mut a, 20, 7); // AttributeType::INTS = 7
    a
}

fn encode_node(
    name: &str,
    op_type: &str,
    inputs: &[&str],
    outputs: &[&str],
    attrs: &[Vec<u8>],
) -> Vec<u8> {
    let mut n = Vec::new();
    for &inp in inputs {
        write_str(&mut n, 1, inp);
    }
    for &out in outputs {
        write_str(&mut n, 2, out);
    }
    write_str(&mut n, 3, name);
    write_str(&mut n, 4, op_type);
    for attr in attrs {
        write_bytes(&mut n, 5, attr);
    }
    n
}

fn wrap_model_proto(
    graph_name: &str,
    nodes: &[Vec<u8>],
    initializers: &[Vec<u8>],
    inputs: &[Vec<u8>],
    outputs: &[Vec<u8>],
) -> Vec<u8> {
    let mut graph = Vec::new();
    for n in nodes {
        write_bytes(&mut graph, 1, n);
    }
    write_str(&mut graph, 2, graph_name);
    for init in initializers {
        write_bytes(&mut graph, 5, init);
    }
    for inp in inputs {
        write_bytes(&mut graph, 11, inp);
    }
    for out in outputs {
        write_bytes(&mut graph, 12, out);
    }

    // OperatorSetIdProto: domain = "" (1), version = 13 (2)
    let mut opset = Vec::new();
    write_str(&mut opset, 1, "");
    write_int64(&mut opset, 2, 13);

    let mut model = Vec::new();
    write_int64(&mut model, 1, 7); // ir_version = 7
    write_str(&mut model, 2, "AquaSonic");
    write_str(&mut model, 3, "1.0.0");
    write_bytes(&mut model, 7, &graph);
    write_bytes(&mut model, 8, &opset);
    model
}

/// Export an AquaSonic trained Agile Few-Shot MLP / Linear Probe to a valid `.onnx` binary file.
fn check_tensor(name: &str, dims: &[usize], data: &[f32]) -> AiResult<()> {
    let expected: usize = dims.iter().product();
    if dims.contains(&0) || expected != data.len() {
        return Err(AiError::InvalidInput(format!(
            "ONNX export: tensor '{}' dims {:?} need {} values, got {}",
            name,
            dims,
            expected,
            data.len()
        )));
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(AiError::InvalidInput(format!(
            "ONNX export: tensor '{}' contains NaN/inf weights",
            name
        )));
    }
    Ok(())
}

/// Encode an AquaSonic trained Agile Few-Shot MLP / Linear Probe to in-memory ONNX IR v7 / Opset 13 bytes.
/// Works identically on native desktop and WebAssembly (no filesystem required).
pub fn encode_agile_mlp_to_onnx_bytes(model: &AgileModel) -> AiResult<Vec<u8>> {
    if model.labels.is_empty() || model.input_dim == 0 {
        return Err(AiError::InvalidInput(
            "ONNX export: empty labels/input_dim".into(),
        ));
    }
    if let (Some(w1), Some(b1)) = (&model.w1, &model.b1) {
        check_tensor("w1", &[model.input_dim, b1.len()], w1)?;
        check_tensor("b1", &[b1.len()], b1)?;
        check_tensor("w2", &[b1.len(), model.labels.len()], &model.w_out)?;
    } else if model.w1.is_some() != model.b1.is_some() {
        return Err(AiError::InvalidInput(
            "ONNX export: w1/b1 must both be present or both absent".into(),
        ));
    } else {
        check_tensor(
            "w_out",
            &[model.input_dim, model.labels.len()],
            &model.w_out,
        )?;
    }
    check_tensor("b_out", &[model.labels.len()], &model.b_out)?;
    let in_dim = model.input_dim as i64;
    let out_dim = model.labels.len() as i64;
    let mut nodes = Vec::new();
    let mut inits = Vec::new();

    if let (Some(ref w1), Some(ref b1)) = (&model.w1, &model.b1) {
        let hid = b1.len() as i64;
        inits.push(encode_tensor_f32("w1", &[in_dim, hid], w1));
        inits.push(encode_tensor_f32("b1", &[hid], b1));
        inits.push(encode_tensor_f32("w2", &[hid, out_dim], &model.w_out));
        inits.push(encode_tensor_f32("b2", &[out_dim], &model.b_out));

        nodes.push(encode_node(
            "fc1",
            "Gemm",
            &["input", "w1", "b1"],
            &["h1"],
            &[],
        ));
        nodes.push(encode_node("relu1", "Relu", &["h1"], &["h1_act"], &[]));
        nodes.push(encode_node(
            "fc2",
            "Gemm",
            &["h1_act", "w2", "b2"],
            &["logits"],
            &[],
        ));
    } else {
        inits.push(encode_tensor_f32("w_out", &[in_dim, out_dim], &model.w_out));
        inits.push(encode_tensor_f32("b_out", &[out_dim], &model.b_out));
        nodes.push(encode_node(
            "fc_out",
            "Gemm",
            &["input", "w_out", "b_out"],
            &["logits"],
            &[],
        ));
    }

    nodes.push(encode_node(
        "probs_softmax",
        "Softmax",
        &["logits"],
        &["probs"],
        &[encode_attr_int("axis", 1)],
    ));

    Ok(wrap_model_proto(
        "aquasonic_agile_mlp",
        &nodes,
        &inits,
        &[encode_value_info_f32("input", &[1, in_dim])],
        &[encode_value_info_f32("probs", &[1, out_dim])],
    ))
}

pub fn export_agile_mlp_to_onnx(model: &AgileModel, path: &Path) -> AiResult<()> {
    let bytes = encode_agile_mlp_to_onnx_bytes(model)?;
    std::fs::write(path, bytes).map_err(|source| AiError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Export an AquaSonic trained 2D Spectrogram CNN to a valid `.onnx` binary file.
pub fn export_spec_cnn_to_onnx(model: &SpecCnnModel, path: &Path) -> AiResult<()> {
    if model.labels.is_empty()
        || model.in_height < 2
        || model.in_width < 2
        || model.c1 == 0
        || model.c2 == 0
    {
        return Err(AiError::InvalidInput(
            "ONNX export: invalid CNN geometry/labels".into(),
        ));
    }
    check_tensor("conv1_w", &[model.c1, 1, 3, 3], &model.conv1_w)?;
    check_tensor("conv1_b", &[model.c1], &model.conv1_b)?;
    check_tensor("conv2_w", &[model.c2, model.c1, 3, 3], &model.conv2_w)?;
    check_tensor("conv2_b", &[model.c2], &model.conv2_b)?;
    check_tensor("fc_w", &[model.c2, model.labels.len()], &model.fc_w)?;
    check_tensor("fc_b", &[model.labels.len()], &model.fc_b)?;
    let h = model.in_height as i64;
    let w = model.in_width as i64;
    let c1 = model.c1 as i64;
    let c2 = model.c2 as i64;
    let nc = model.labels.len() as i64;

    let inits = vec![
        encode_tensor_f32("conv1_w", &[c1, 1, 3, 3], &model.conv1_w),
        encode_tensor_f32("conv1_b", &[c1], &model.conv1_b),
        encode_tensor_f32("conv2_w", &[c2, c1, 3, 3], &model.conv2_w),
        encode_tensor_f32("conv2_b", &[c2], &model.conv2_b),
        encode_tensor_f32("fc_w", &[c2, nc], &model.fc_w),
        encode_tensor_f32("fc_b", &[nc], &model.fc_b),
    ];

    let conv_attrs = vec![
        encode_attr_ints("kernel_shape", &[3, 3]),
        encode_attr_ints("pads", &[1, 1, 1, 1]),
        encode_attr_ints("strides", &[1, 1]),
    ];
    let pool_attrs = vec![
        encode_attr_ints("kernel_shape", &[2, 2]),
        encode_attr_ints("strides", &[2, 2]),
    ];

    let nodes = vec![
        encode_node(
            "conv1",
            "Conv",
            &["input", "conv1_w", "conv1_b"],
            &["c1_out"],
            &conv_attrs,
        ),
        encode_node("relu1", "Relu", &["c1_out"], &["c1_act"], &[]),
        encode_node("pool1", "MaxPool", &["c1_act"], &["p1_out"], &pool_attrs),
        encode_node(
            "conv2",
            "Conv",
            &["p1_out", "conv2_w", "conv2_b"],
            &["c2_out"],
            &conv_attrs,
        ),
        encode_node("relu2", "Relu", &["c2_out"], &["c2_act"], &[]),
        encode_node("gap", "GlobalAveragePool", &["c2_act"], &["gap_out"], &[]),
        encode_node(
            "flat",
            "Flatten",
            &["gap_out"],
            &["flat_out"],
            &[encode_attr_int("axis", 1)],
        ),
        encode_node(
            "fc",
            "Gemm",
            &["flat_out", "fc_w", "fc_b"],
            &["logits"],
            &[],
        ),
        encode_node(
            "softmax",
            "Softmax",
            &["logits"],
            &["probs"],
            &[encode_attr_int("axis", 1)],
        ),
    ];

    let bytes = wrap_model_proto(
        "aquasonic_spec_cnn",
        &nodes,
        &inits,
        &[encode_value_info_f32("input", &[1, 1, h, w])],
        &[encode_value_info_f32("probs", &[1, nc])],
    );
    std::fs::write(path, bytes).map_err(|source| AiError::Io {
        path: path.to_path_buf(),
        source,
    })
}
