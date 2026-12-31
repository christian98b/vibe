use super::*;

enum Value<'a> {
    Text(&'a str),
    Texts(&'a [&'a str]),
    Count(u32),
    Ratio(f32),
    Flag(bool),
    Ids(&'a [i32]),
    Bytes(&'a [u8]),
}

/// A GGUF v3 file holding only metadata: everything `Model::metadata` reads.
fn gguf(pairs: &[(&str, Value)]) -> tempfile::NamedTempFile {
    fn text(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend((pairs.len() as u64).to_le_bytes());
    for (key, value) in pairs {
        text(&mut bytes, key);
        let (kind, inner) = match value {
            Value::Text(_) => (8u32, 0u32),
            Value::Count(_) => (4, 0),
            Value::Ratio(_) => (6, 0),
            Value::Flag(_) => (7, 0),
            Value::Texts(_) => (9, 8),
            Value::Ids(_) => (9, 5),
            Value::Bytes(_) => (9, 0),
        };
        bytes.extend(kind.to_le_bytes());
        match value {
            Value::Text(value) => text(&mut bytes, value),
            Value::Count(count) => bytes.extend(count.to_le_bytes()),
            Value::Ratio(ratio) => bytes.extend(ratio.to_le_bytes()),
            Value::Flag(flag) => bytes.extend([*flag as u8]),
            Value::Texts(values) => {
                bytes.extend(inner.to_le_bytes());
                bytes.extend((values.len() as u64).to_le_bytes());
                values.iter().for_each(|value| text(&mut bytes, value));
            }
            Value::Ids(ids) => {
                bytes.extend(inner.to_le_bytes());
                bytes.extend((ids.len() as u64).to_le_bytes());
                ids.iter().for_each(|id| bytes.extend(id.to_le_bytes()));
            }
            Value::Bytes(values) => {
                bytes.extend(inner.to_le_bytes());
                bytes.extend((values.len() as u64).to_le_bytes());
                bytes.extend(*values);
            }
        }
    }
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), bytes).unwrap();
    file
}

/// The keys of the real conversion, with a two-layer encoder so the catalog
/// stays short.
fn cohere_header(ctc_layer: u32) -> Vec<(&'static str, Value<'static>)> {
    const VOCAB: &[&str] = &["<unk>", "<0x00>", "\u{2581}de"];
    vec![
        ("general.architecture", Value::Text("cohere_v2")),
        ("general.languages", Value::Texts(&["de", "en"])),
        ("stt.variant", Value::Text("cohere-transcribe-2.0-nano")),
        ("stt.capability.lang_detect", Value::Flag(true)),
        (
            "tokenizer.ggml.tokens",
            Value::Texts(&["<unk>", "<0x00>", "\u{2581}de", "\u{2581}en", "<|startofcontext|>"]),
        ),
        ("tokenizer.ggml.merges", Value::Texts(&["\u{2581} d", "\u{2581} e"])),
        ("tokenizer.ggml.precompiled_charsmap", Value::Bytes(&[0, 1, 2])),
        ("tokenizer.ggml.eos_token_id", Value::Count(3)),
        ("stt.cohere_v2.encoder.d_model", Value::Count(8)),
        ("stt.cohere_v2.encoder.n_layers", Value::Count(2)),
        ("stt.cohere_v2.encoder.n_heads", Value::Count(2)),
        ("stt.cohere_v2.encoder.head_dim", Value::Count(4)),
        ("stt.cohere_v2.encoder.d_ff", Value::Count(16)),
        ("stt.cohere_v2.encoder.conv_kernel", Value::Count(9)),
        ("stt.cohere_v2.encoder.subsampling_channels", Value::Count(8)),
        ("stt.cohere_v2.encoder.subsampling_factor", Value::Count(8)),
        ("stt.cohere_v2.encoder.subsampling_kernel", Value::Count(3)),
        ("stt.cohere_v2.encoder.subsampling_stride", Value::Count(2)),
        ("stt.cohere_v2.encoder.mlp_bias", Value::Flag(true)),
        ("stt.cohere_v2.encoder.attention_bias", Value::Flag(false)),
        ("stt.cohere_v2.encoder.attention_output_bias", Value::Flag(true)),
        ("stt.cohere_v2.encoder.qk_norm", Value::Flag(true)),
        ("stt.cohere_v2.encoder.ffn_residual_scale", Value::Ratio(0.5)),
        ("stt.cohere_v2.encoder.rms_norm_eps", Value::Ratio(2.44e-10)),
        ("stt.cohere_v2.encoder.conv_bn_eps", Value::Ratio(1.0e-5)),
        ("stt.cohere_v2.encoder.rope_theta", Value::Ratio(10_000.0)),
        ("stt.cohere_v2.encoder.num_mel_bins", Value::Count(128)),
        ("stt.frontend.sample_rate", Value::Count(16_000)),
        ("stt.frontend.n_fft", Value::Count(512)),
        ("stt.frontend.win_length", Value::Count(400)),
        ("stt.frontend.hop_length", Value::Count(160)),
        ("stt.frontend.num_mels", Value::Count(128)),
        ("stt.frontend.pre_emphasis", Value::Ratio(0.97)),
        ("stt.cohere_v2.frontend.log_zero_guard", Value::Ratio(5.96e-8)),
        ("stt.cohere_v2.frontend.normalize_eps", Value::Ratio(1.0e-5)),
        ("stt.cohere_v2.decoder.d_model", Value::Count(16)),
        ("stt.cohere_v2.decoder.n_layers", Value::Count(1)),
        ("stt.cohere_v2.decoder.n_heads", Value::Count(2)),
        ("stt.cohere_v2.decoder.n_kv_heads", Value::Count(1)),
        ("stt.cohere_v2.decoder.head_dim", Value::Count(8)),
        ("stt.cohere_v2.decoder.d_ff", Value::Count(16)),
        ("stt.cohere_v2.decoder.vocab_size", Value::Count(5)),
        ("stt.cohere_v2.decoder.encoder_d_model", Value::Count(8)),
        ("stt.cohere_v2.decoder.tied_head", Value::Flag(true)),
        ("stt.cohere_v2.decoder.qk_norm", Value::Flag(true)),
        ("stt.cohere_v2.decoder.rms_norm_eps", Value::Ratio(2.44e-10)),
        ("stt.cohere_v2.decoder.rope_theta", Value::Ratio(10_000.0)),
        ("stt.cohere_v2.decoder.max_position_embeddings", Value::Count(4096)),
        ("stt.cohere_v2.generation.max_length", Value::Count(512)),
        ("stt.cohere_v2.prompt.prefix_token_ids", Value::Ids(&[4, 7])),
        ("stt.cohere_v2.prompt.transcript_style_token_ids", Value::Ids(&[1, 2])),
        ("stt.cohere_v2.prompt.transcript_styles", Value::Texts(&["verbatim", "clean"])),
        ("stt.cohere_v2.prompt.default_transcript_style", Value::Text("verbatim")),
        ("stt.cohere_v2.prompt.languages", Value::Texts(&["de", "en"])),
        ("stt.cohere_v2.prompt.language_token_ids", Value::Ids(&[2, 3])),
        ("stt.cohere_v2.prompt.auto_language_token_id", Value::Count(0)),
        ("stt.cohere_v2.no_space_languages", Value::Texts(&["ja", "zh"])),
        ("stt.cohere_v2.chunk.max_audio_clip_s", Value::Ratio(35.0)),
        ("stt.cohere_v2.chunk.overlap_s", Value::Ratio(5.0)),
        ("stt.cohere_v2.ts.ctc.layer", Value::Count(ctc_layer)),
        ("stt.cohere_v2.ts.ctc.n_classes", Value::Count(VOCAB.len() as u32 + 1)),
        ("stt.cohere_v2.ctc.blank_id", Value::Count(VOCAB.len() as u32)),
        ("stt.cohere_v2.ctc.vocab", Value::Texts(VOCAB)),
        ("stt.cohere_v2.ctc.token_to_label", Value::Ids(&[0, -2, 1, -1, -1])),
        ("stt.cohere_v2.ts.boundary.layer", Value::Count(1)),
        ("stt.cohere_v2.ts.boundary.hidden_size", Value::Count(8)),
        ("stt.cohere_v2.ts.boundary.kernel_size", Value::Count(5)),
        ("stt.cohere_v2.ts.boundary.dilations", Value::Ids(&[1, 2])),
        ("stt.cohere_v2.ts.boundary.mel_proj_kernel", Value::Count(5)),
        ("stt.cohere_v2.ts.boundary.group_norm_groups", Value::Count(1)),
        ("stt.cohere_v2.ts.boundary.group_norm_eps", Value::Ratio(1.0e-5)),
        ("stt.cohere_v2.ts.window_frames", Value::Count(48)),
        ("stt.cohere_v2.ts.min_duration_frames", Value::Count(6)),
        ("stt.cohere_v2.ts.penalty", Value::Ratio(0.05)),
        ("stt.cohere_v2.ts.subsampling_factor", Value::Count(8)),
    ]
}

#[test]
fn a_foreign_cohere_conversion_is_refused_by_name() {
    for (architecture, hint) in [
        ("cohere_asr", "03-2026"),
        ("cohere_transcribe", "03-2026"),
        ("cohere_transcribe_v2", "CrispASR"),
        ("cohere_asr_v2", "mmproj"),
    ] {
        let file = gguf(&[("general.architecture", Value::Text(architecture))]);
        let error = Model::metadata(file.path()).unwrap_err();
        assert!(
            matches!(error, Error::UnsupportedArchitecture(ref name) if name.starts_with(architecture)),
            "{error}"
        );
        assert!(error.to_string().contains(hint), "{error}");
    }
    let file = gguf(&[("general.architecture", Value::Text("whisper"))]);
    let error = Model::metadata(file.path()).unwrap_err();
    assert!(
        matches!(error, Error::UnsupportedArchitecture(ref name) if name == "whisper"),
        "{error}"
    );
}

#[test]
fn reads_the_metadata_of_a_cohere_v2_file() {
    let info = Model::metadata(gguf(&cohere_header(1)).path()).unwrap();
    assert_eq!(info.architecture, "cohere_v2");
    assert_eq!(info.variant, "cohere-transcribe-2.0-nano");
    assert_eq!(info.languages, ["de", "en"]);
    assert!(info.language_detection);
    assert_eq!(info.vocab_size, 5);
    assert_eq!(
        (info.encoder.d_model, info.encoder.n_layers, info.encoder.head_dim),
        (8, 2, 4)
    );
    assert_eq!((info.encoder.num_mel_bins, info.decoder.n_kv_heads), (128, 1));
    assert_eq!(info.timestamp.ctc_layer, 1);
    assert_eq!(info.timestamp.boundary_dilations, [1, 2]);
    assert_eq!((info.timestamp.ctc_classes, info.timestamp.ctc_blank_id), (4, 3));
    assert_eq!(info.timestamp.ctc_token_to_label, [0, -2, 1, -1, -1]);
    assert_eq!(info.prompt.tokens(Some("en"), None).unwrap(), [4, 7, 1, 3]);
    assert_eq!(info.prompt.tokens(Some("auto"), None).unwrap(), [4, 7, 1, 0]);
    assert_eq!(info.frontend.no_space_languages, ["ja", "zh"]);
    assert_eq!((info.chunk.max_audio_clip_seconds, info.chunk.overlap_seconds), (35.0, 5.0));
    assert!((info.encoder.ffn_residual_scale - 0.5).abs() < 1.0e-6);
}

#[test]
fn a_missing_or_mistyped_key_is_named() {
    let mut pairs = cohere_header(1);
    pairs.retain(|(key, _)| *key != "stt.cohere_v2.encoder.d_ff");
    let error = Model::metadata(gguf(&pairs).path()).unwrap_err();
    assert!(
        matches!(error, Error::MissingMetadata(key) if key == "stt.cohere_v2.encoder.d_ff"),
        "{error}"
    );

    let mut pairs = cohere_header(1);
    pairs.retain(|(key, _)| *key != "stt.cohere_v2.encoder.n_heads");
    pairs.push(("stt.cohere_v2.encoder.n_heads", Value::Text("two")));
    let error = Model::metadata(gguf(&pairs).path()).unwrap_err();
    assert!(error.to_string().contains("expected u32, found string"), "{error}");
}

#[test]
fn a_tap_layer_outside_the_encoder_stack_is_refused() {
    let error = Model::metadata(gguf(&cohere_header(2)).path()).unwrap_err();
    assert!(error.to_string().contains("ts.ctc.layer"), "{error}");
    assert!(error.to_string().contains("layer 2 of 2"), "{error}");
}

/// Every catalog tensor present as an f32 vector: presence and the type
/// check both pass. Overrides return a different type or shape per name.
fn present(_: &str) -> Option<(sys::ggml_type, [i64; 4])> {
    Some((sys::ggml_type_GGML_TYPE_F32, [8, 1, 1, 1]))
}

#[test]
fn the_catalog_holds_every_tensor_and_names_what_is_missing() {
    let info = Model::metadata(gguf(&cohere_header(1)).path()).unwrap();
    let names = catalog(&info);
    // 17 fixed, 5x2 pre-encode, 33 per encoder block, 18 per decoder block,
    // 6 per boundary block.
    assert_eq!(names.len(), 17 + 10 + 33 * 2 + 18 + 6 * 2);
    assert!(names.contains(&"enc.blocks.1.conv.bn.running_mean".to_owned()));
    assert!(names.contains(&"dec.blocks.0.cross_attn.q_norm.weight".to_owned()));
    assert!(names.contains(&"enc.pre_encode.conv.5.bias".to_owned()));
    assert!(check_catalog(&info, &present).is_ok());
    let error = check_catalog(&info, &|name| {
        if name == "enc.final_norm.weight" || name == "ts.ctc.bias" {
            None
        } else {
            present(name)
        }
    })
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "model is missing required tensor enc.final_norm.weight, ts.ctc.bias"
    );
}

#[test]
fn a_catalog_without_mlp_bias_skips_the_optional_biases() {
    let pairs: Vec<_> = cohere_header(1)
        .into_iter()
        .map(|(key, value)| {
            if key == "stt.cohere_v2.encoder.mlp_bias" {
                (key, Value::Flag(false))
            } else {
                (key, value)
            }
        })
        .collect();
    let info = Model::metadata(gguf(&pairs).path()).unwrap();
    let names = catalog(&info);
    // 9 optional biases drop out of each encoder block: 33 - 9 = 24 remain.
    assert_eq!(names.len(), 17 + 10 + 24 * 2 + 18 + 6 * 2);
    assert!(!names.contains(&"enc.blocks.0.ff1.gate_proj.bias".to_owned()));
    assert!(!names.contains(&"enc.blocks.1.conv.depthwise.bias".to_owned()));
    assert!(!names.contains(&"enc.blocks.0.ff2.down_proj.bias".to_owned()));
    // BatchNorm and the attention output bias keep their own flags.
    assert!(names.contains(&"enc.blocks.0.conv.bn.bias".to_owned()));
    assert!(names.contains(&"enc.blocks.0.attn.linear_out.bias".to_owned()));
    assert!(names.contains(&"enc.blocks.0.ff1.gate_proj.weight".to_owned()));
}

#[test]
fn an_attention_bias_the_graph_cannot_place_is_refused() {
    let pairs: Vec<_> = cohere_header(1)
        .into_iter()
        .map(|(key, value)| {
            if key == "stt.cohere_v2.encoder.attention_bias" {
                (key, Value::Flag(true))
            } else {
                (key, value)
            }
        })
        .collect();
    let info = Model::metadata(gguf(&pairs).path()).unwrap();
    let error = check_catalog(&info, &present).unwrap_err();
    assert!(
        matches!(error, Error::InvalidMetadata { key, .. } if key == "stt.cohere_v2.encoder.attention_bias"),
        "{error}"
    );
    assert!(error.to_string().contains("no q/k/v bias slots"), "{error}");
}

#[test]
fn a_catalog_without_qk_norm_skips_the_norm_weights() {
    let pairs: Vec<_> = cohere_header(1)
        .into_iter()
        .map(|(key, value)| {
            if key == "stt.cohere_v2.encoder.qk_norm" || key == "stt.cohere_v2.decoder.qk_norm" {
                (key, Value::Flag(false))
            } else {
                (key, value)
            }
        })
        .collect();
    let info = Model::metadata(gguf(&pairs).path()).unwrap();
    let names = catalog(&info);
    // 2 q/k norms drop out of each encoder block (33 - 2 = 31), 4 out of the
    // decoder block (18 - 4 = 14).
    assert_eq!(names.len(), 17 + 10 + 31 * 2 + 14 + 6 * 2);
    assert!(!names.contains(&"enc.blocks.0.attn.q_norm.weight".to_owned()));
    assert!(!names.contains(&"enc.blocks.1.attn.k_norm.weight".to_owned()));
    assert!(!names.contains(&"dec.blocks.0.self_attn.q_norm.weight".to_owned()));
    assert!(!names.contains(&"dec.blocks.0.cross_attn.k_norm.weight".to_owned()));
    // The attention output bias keeps its own flag.
    assert!(names.contains(&"enc.blocks.0.attn.linear_out.bias".to_owned()));
    assert!(check_catalog(&info, &present).is_ok());
}

#[test]
fn a_catalog_without_attention_output_bias_skips_the_output_bias() {
    let pairs: Vec<_> = cohere_header(1)
        .into_iter()
        .map(|(key, value)| {
            if key == "stt.cohere_v2.encoder.attention_output_bias" {
                (key, Value::Flag(false))
            } else {
                (key, value)
            }
        })
        .collect();
    let info = Model::metadata(gguf(&pairs).path()).unwrap();
    let names = catalog(&info);
    // One bias drops out of each encoder block: 33 - 1 = 32.
    assert_eq!(names.len(), 17 + 10 + 32 * 2 + 18 + 6 * 2);
    assert!(!names.contains(&"enc.blocks.0.attn.linear_out.bias".to_owned()));
    assert!(names.contains(&"enc.blocks.0.attn.linear_out.weight".to_owned()));
    assert!(names.contains(&"enc.blocks.0.attn.q_norm.weight".to_owned()));
}

#[test]
fn a_quantized_tensor_is_refused_by_name_instead_of_aborting() {
    let info = Model::metadata(gguf(&cohere_header(1)).path()).unwrap();
    // Everything present as f32 passes, and a quantized 2-D matrix is allowed.
    assert!(check_catalog(&info, &present).is_ok());
    let matrix = |name: &str| {
        if name == "enc.blocks.0.ff1.gate_proj.weight" {
            Some((sys::ggml_type_GGML_TYPE_Q4_K, [256, 16, 1, 1]))
        } else {
            present(name)
        }
    };
    assert!(check_catalog(&info, &matrix).is_ok());
    // A quantized conv weight is refused, naming the tensor.
    let conv = |name: &str| {
        if name == "enc.pre_encode.conv.0.weight" {
            Some((sys::ggml_type_GGML_TYPE_Q4_K, [256, 3, 3, 1]))
        } else {
            present(name)
        }
    };
    let error = check_catalog(&info, &conv).unwrap_err();
    assert!(
        matches!(error, Error::UnsupportedTensor { ref name, .. } if name == "enc.pre_encode.conv.0.weight"),
        "{error}"
    );
    // So are a quantized norm vector and a quantized subframe embedding,
    // which is 2-D but read by element-wise ops.
    for (name, ne) in [
        ("enc.blocks.0.norm_ff1.weight", [32, 1, 1, 1]),
        ("ts.boundary.subframe_emb", [32, 8, 1, 1]),
        ("ts.boundary.mel_proj.weight", [32, 8, 4, 1]),
    ] {
        let quantized = |n: &str| {
            if n == name {
                Some((sys::ggml_type_GGML_TYPE_Q8_0, ne))
            } else {
                present(n)
            }
        };
        let error = check_catalog(&info, &quantized).unwrap_err();
        assert!(
            matches!(error, Error::UnsupportedTensor { name: ref found, .. } if found == name),
            "{error}"
        );
    }
}

#[test]
fn an_overlap_at_the_clip_limit_is_refused() {
    let pairs: Vec<_> = cohere_header(1)
        .into_iter()
        .map(|(key, value)| {
            if key == "stt.cohere_v2.chunk.overlap_s" {
                (key, Value::Ratio(35.0))
            } else {
                (key, value)
            }
        })
        .collect();
    let error = Model::metadata(gguf(&pairs).path()).unwrap_err();
    assert!(error.to_string().contains("stt.cohere_v2.chunk.overlap_s"), "{error}");
    assert!(error.to_string().contains("max_audio_clip_s"), "{error}");
}

#[test]
fn a_subsampling_factor_mismatch_is_refused() {
    let pairs: Vec<_> = cohere_header(1)
        .into_iter()
        .map(|(key, value)| {
            if key == "stt.cohere_v2.ts.subsampling_factor" {
                (key, Value::Count(4))
            } else {
                (key, value)
            }
        })
        .collect();
    let error = Model::metadata(gguf(&pairs).path()).unwrap_err();
    assert!(error.to_string().contains("stt.cohere_v2.ts.subsampling_factor"), "{error}");
    assert!(
        error.to_string().contains("stt.cohere_v2.encoder.subsampling_factor"),
        "{error}"
    );
}

fn device(index: usize, kind: sys::ggml_backend_dev_type, registry_name: &str) -> DeviceInfo {
    DeviceInfo {
        index,
        kind,
        registry_name: registry_name.to_owned(),
    }
}

#[test]
fn gpu_selection_uses_raw_registry_indices_and_rejects_invalid_devices() {
    let devices = vec![
        device(0, sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_CPU, "CPU"),
        device(1, sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU, "OpenCL"),
        device(2, sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU, "Vulkan"),
    ];
    assert_eq!(select_device(&devices, 1).unwrap().index, 1);
    assert_eq!(select_device(&devices, 2).unwrap().index, 2);

    let error = select_device(&devices, 0).unwrap_err();
    assert!(matches!(error, Error::Backend(message) if message.contains("not a GPU or IGPU")));
    let error = select_device(&devices, 3).unwrap_err();
    assert!(matches!(error, Error::Backend(message) if message.contains("invalid GPU device registry index")));
}

#[test]
fn automatic_gpu_selection_preserves_gpu_then_igpu_order() {
    let devices = vec![
        device(0, sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU, "OpenCL"),
        device(1, sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_CPU, "CPU"),
        device(2, sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU, "Vulkan"),
        device(3, sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU, "CUDA"),
    ];
    let candidates = automatic_candidates(&devices);
    assert_eq!(candidates.iter().map(|device| device.index).collect::<Vec<_>>(), [2, 0]);

    let integrated = &devices[..2];
    assert_eq!(
        automatic_candidates(integrated)
            .iter()
            .map(|device| device.index)
            .collect::<Vec<_>>(),
        [0]
    );
    assert!(automatic_candidates(&[]).is_empty());
}

#[test]
fn only_the_exact_opencl_registry_name_uses_the_hybrid_decoder() {
    assert!(opencl_hybrid("OpenCL"));
    for name in ["opencl", "OPENCL", "OpenCL ", "Vulkan", "CUDA", ""] {
        assert!(!opencl_hybrid(name), "{name}");
    }
}
