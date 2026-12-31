//! Getting a `cohere_v2` GGUF off disk and into a [`Model`]: the metadata keys,
//! the two mel tensors, the tokenizer, the tensor catalog and the copy of the
//! weights to a GPU backend.
//!
//! Inference itself lives in [`crate::model`]; nothing here runs a graph.

use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;
use std::time::Instant;

use crate::decoder::Decoder;
use crate::mel::{MelConfig, MelFrontend};
use crate::meta::{read_info, Metadata};
use crate::model::{max_encoder_frames, DeviceWeights, Model, ModelInfo};
use crate::tokenizer::Tokenizer;
use crate::{sys, Error, Result};

/// The tensors every encoder block carries, in graph order.
const ENCODER_BLOCK: [&str; 33] = [
    "norm_ff1.weight",
    "ff1.gate_proj.weight",
    "ff1.gate_proj.bias",
    "ff1.up_proj.weight",
    "ff1.up_proj.bias",
    "ff1.down_proj.weight",
    "ff1.down_proj.bias",
    "norm_ff2.weight",
    "ff2.gate_proj.weight",
    "ff2.gate_proj.bias",
    "ff2.up_proj.weight",
    "ff2.up_proj.bias",
    "ff2.down_proj.weight",
    "ff2.down_proj.bias",
    "norm_attn.weight",
    "attn.linear_q.weight",
    "attn.linear_k.weight",
    "attn.linear_v.weight",
    "attn.linear_out.weight",
    "attn.linear_out.bias",
    "attn.q_norm.weight",
    "attn.k_norm.weight",
    "norm_conv.weight",
    "conv.pointwise1.weight",
    "conv.pointwise1.bias",
    "conv.depthwise.weight",
    "conv.depthwise.bias",
    "conv.bn.weight",
    "conv.bn.bias",
    "conv.bn.running_mean",
    "conv.bn.running_var",
    "conv.pointwise2.weight",
    "conv.pointwise2.bias",
];

/// The tensors every decoder block carries. No biases: the conversion stores the
/// decoder without them.
const DECODER_BLOCK: [&str; 18] = [
    "norm_self.weight",
    "self_attn.q.weight",
    "self_attn.k.weight",
    "self_attn.v.weight",
    "self_attn.out.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "norm_cross.weight",
    "cross_attn.q.weight",
    "cross_attn.k.weight",
    "cross_attn.v.weight",
    "cross_attn.out.weight",
    "cross_attn.q_norm.weight",
    "cross_attn.k_norm.weight",
    "norm_ff.weight",
    "ffn.gate_proj.weight",
    "ffn.up_proj.weight",
    "ffn.down_proj.weight",
];

/// One word-boundary block: group norm, dilated conv, pointwise projection.
const BOUNDARY_BLOCK: [&str; 6] = ["norm.weight", "norm.bias", "conv.weight", "conv.bias", "pw.weight", "pw.bias"];

/// The convolution stages the 8x subsampling runs; the odd indices are the
/// activations between them.
const PRE_ENCODE_STAGES: [usize; 5] = [0, 2, 3, 5, 6];

impl Model {
    /// Read model metadata without allocating or uploading tensor data.
    pub fn metadata(path: impl AsRef<Path>) -> Result<ModelInfo> {
        let (gguf, tensors) = open(path.as_ref(), true)?;
        let info = unsafe { read_info(gguf) };
        unsafe { close(gguf, tensors) };
        info
    }

    /// Loads the metadata, the tokenizer, the mel tensors and the weights.
    /// `use_gpu = false` keeps every tensor in the mapped file. `gpu_device` is
    /// the raw registry index printed by `vibe-server devices`; negative selects
    /// the first GPU, then the first IGPU. Raw index == GPU ordinal under the
    /// current registration order; recheck this when backends change.
    pub fn load_with(path: impl AsRef<Path>, use_gpu: bool, gpu_device: i32) -> Result<Self> {
        let started = Instant::now();
        let (gguf, weights) = open(path.as_ref(), false)?;
        // Only for a file this engine would run: a foreign container is refused
        // by `read_info` before its tensors are read or the tokenizer is built.
        // From here on the model owns both contexts and frees them on error.
        let mut model = match unsafe { prepare(gguf, weights) } {
            Ok(model) => model,
            Err(error) => {
                unsafe { close(gguf, weights) };
                return Err(error);
            }
        };
        model.device = unsafe { DeviceWeights::load(model.weights, use_gpu, gpu_device)? };
        let hybrid = model
            .device
            .as_ref()
            .is_some_and(|device| opencl_hybrid(&device.registry_name));
        if model.device.is_none() || hybrid {
            model.cpu_backend = crate::runtime::cpu_backend()?;
        }
        // OpenCL keeps the encoder and heads on the device, but the decoder uses
        // the mapped weights and a dedicated CPU backend for weights, caches and graphs.
        let (host, decoder_backend) = match &model.device {
            Some(_) if hybrid => (model.weights, model.cpu_backend),
            Some(device) => (device.ctx, device.backend),
            None => (model.weights, model.cpu_backend),
        };
        // The cross cache is allocated once for the longest region the
        // chunker can produce, so regions of different lengths share it.
        let max_frames = max_encoder_frames(&model.info, &model.mel);
        let decoder = Decoder::new(
            &model.info.decoder,
            |name| lookup_tensor(host, name),
            decoder_backend,
            max_frames,
        )?;
        *model.decoder.get_mut().unwrap_or_else(|error| error.into_inner()) = Some(decoder);
        let backend_name = model.device.as_ref().map_or("cpu", |device| device.registry_name.as_str());
        let decoder_backend_name = if hybrid || model.device.is_none() {
            "cpu"
        } else {
            backend_name
        };
        tracing::debug!(
            "done elapsed_ms={} variant={} tensors={} backend={} decoder={}",
            started.elapsed().as_millis(),
            model.info.variant,
            unsafe { sys::gguf_get_n_tensors(gguf) },
            backend_name,
            decoder_backend_name
        );
        Ok(model)
    }
}

fn open(path: &Path, no_alloc: bool) -> Result<(*mut sys::gguf_context, *mut sys::ggml_context)> {
    let c_path = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| Error::InvalidPath)?;
    let mut tensors = ptr::null_mut();
    let gguf = unsafe {
        sys::gguf_init_from_file(
            c_path.as_ptr(),
            sys::gguf_init_params {
                no_alloc,
                ctx: &mut tensors,
            },
        )
    };
    if gguf.is_null() {
        return Err(Error::Load(path.to_string_lossy().into_owned()));
    }
    Ok((gguf, tensors))
}

/// Reads the metadata, the tokenizer and the mel tensors and checks the catalog,
/// without touching the device.
unsafe fn prepare(gguf: *mut sys::gguf_context, weights: *mut sys::ggml_context) -> Result<Model> {
    let metadata = Metadata(gguf);
    let info = read_info(gguf)?;
    let tokenizer = Tokenizer::from_arrays(
        metadata.strings("tokenizer.ggml.tokens")?,
        &metadata.strings("tokenizer.ggml.merges")?,
        &metadata.bytes("tokenizer.ggml.precompiled_charsmap")?,
    )?;
    let window = f32_tensor(weights, "frontend.window", info.frontend.win_length)?;
    let filterbank = f32_tensor(
        weights,
        "frontend.mel_filterbank",
        info.frontend.num_mel_bins * (info.frontend.n_fft / 2 + 1),
    )?;
    let mel = MelFrontend::from_tensors(
        MelConfig {
            sample_rate: info.frontend.sample_rate,
            n_fft: info.frontend.n_fft,
            win_length: info.frontend.win_length,
            hop_length: info.frontend.hop_length,
            num_mel_bins: info.frontend.num_mel_bins,
            pre_emphasis: info.frontend.pre_emphasis,
        },
        &window,
        &filterbank,
        info.frontend.log_zero_guard,
        info.frontend.normalize_eps,
    )?;
    check_catalog(&info, &|name| {
        lookup_tensor(weights, name).map(|tensor| unsafe { ((*tensor).type_, (*tensor).ne) })
    })?;
    Ok(Model {
        gguf,
        weights,
        info,
        tokenizer,
        device: None,
        mel,
        cpu_backend: ptr::null_mut(),
        decoder: Mutex::new(None),
    })
}

unsafe fn close(gguf: *mut sys::gguf_context, tensors: *mut sys::ggml_context) {
    if !tensors.is_null() {
        sys::ggml_free(tensors);
    }
    sys::gguf_free(gguf);
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DeviceInfo {
    index: usize,
    kind: sys::ggml_backend_dev_type,
    registry_name: String,
}

fn is_gpu(kind: sys::ggml_backend_dev_type) -> bool {
    kind == sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU
        || kind == sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU
}

fn opencl_hybrid(registry_name: &str) -> bool {
    registry_name == "OpenCL"
}

fn select_device(devices: &[DeviceInfo], index: usize) -> Result<DeviceInfo> {
    let device = devices
        .iter()
        .find(|device| device.index == index)
        .cloned()
        .ok_or(Error::Backend("invalid GPU device registry index"))?;
    if !is_gpu(device.kind) {
        return Err(Error::Backend("GPU device registry index is not a GPU or IGPU"));
    }
    Ok(device)
}

fn automatic_candidates(devices: &[DeviceInfo]) -> Vec<DeviceInfo> {
    // Preserve the old init_by_type order: first dedicated GPU, first IGPU, then CPU.
    [
        sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU,
        sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU,
    ]
    .into_iter()
    .filter_map(|kind| devices.iter().find(|device| device.kind == kind).cloned())
    .collect()
}

unsafe fn init_device(selected: &DeviceInfo, pinned: bool) -> Result<Option<sys::ggml_backend_t>> {
    // The index was checked before dev_get, whose C API asserts on out-of-range
    // access. Automatic selection skips a device that disappeared or fails init;
    // an explicitly pinned device must report the error instead.
    let device = sys::ggml_backend_dev_get(selected.index);
    if device.is_null() {
        return if pinned {
            Err(Error::Backend("invalid GPU device registry index"))
        } else {
            Ok(None)
        };
    }
    if !is_gpu(sys::ggml_backend_dev_type(device)) {
        return if pinned {
            Err(Error::Backend("GPU device registry index is not a GPU or IGPU"))
        } else {
            Ok(None)
        };
    }
    let backend = sys::ggml_backend_dev_init(device, ptr::null());
    if backend.is_null() {
        return if pinned {
            Err(Error::Backend("GPU device init"))
        } else {
            Ok(None)
        };
    }
    Ok(Some(backend))
}

unsafe fn registry_devices() -> Vec<DeviceInfo> {
    let mut devices = Vec::new();
    for index in 0..sys::ggml_backend_dev_count() {
        let device = sys::ggml_backend_dev_get(index);
        if device.is_null() {
            continue;
        }
        let registry = sys::ggml_backend_dev_backend_reg(device);
        let name = if registry.is_null() {
            ptr::null()
        } else {
            sys::ggml_backend_reg_name(registry)
        };
        let registry_name = if name.is_null() {
            String::new()
        } else {
            CStr::from_ptr(name).to_string_lossy().into_owned()
        };
        devices.push(DeviceInfo {
            index,
            kind: sys::ggml_backend_dev_type(device),
            registry_name,
        });
    }
    devices
}

impl DeviceWeights {
    pub(crate) unsafe fn load(source: *mut sys::ggml_context, use_gpu: bool, gpu_device: i32) -> Result<Option<Self>> {
        if !use_gpu || std::env::var_os("COHERE_CPU").is_some() {
            return Ok(None);
        }
        sys::ggml_backend_load_all();
        let devices = registry_devices();
        let candidates = if gpu_device >= 0 {
            vec![select_device(&devices, gpu_device as usize)?]
        } else {
            automatic_candidates(&devices)
        };
        let mut initialized = None;
        for candidate in &candidates {
            if let Some(backend) = init_device(candidate, gpu_device >= 0)? {
                initialized = Some((candidate.clone(), backend));
                break;
            }
        }
        let Some((selected, backend)) = initialized else {
            return Ok(None);
        };
        let mut count = 0usize;
        let mut tensor = sys::ggml_get_first_tensor(source);
        while !tensor.is_null() {
            count += 1;
            tensor = sys::ggml_get_next_tensor(source, tensor);
        }
        let ctx = sys::ggml_init(sys::ggml_init_params {
            mem_size: sys::ggml_tensor_overhead() * (count + 32),
            mem_buffer: ptr::null_mut(),
            no_alloc: true,
        });
        if ctx.is_null() {
            sys::ggml_backend_free(backend);
            return Err(Error::Ggml("device weight context"));
        }
        tensor = sys::ggml_get_first_tensor(source);
        while !tensor.is_null() {
            let copy = sys::ggml_dup_tensor(ctx, tensor);
            sys::ggml_set_name(copy, sys::ggml_get_name(tensor));
            tensor = sys::ggml_get_next_tensor(source, tensor);
        }
        let buffer = sys::ggml_backend_alloc_ctx_tensors(ctx, backend);
        let mut source_tensor = sys::ggml_get_first_tensor(source);
        let mut failed = buffer.is_null();
        while !failed && !source_tensor.is_null() {
            let destination = sys::ggml_get_tensor(ctx, sys::ggml_get_name(source_tensor));
            failed = destination.is_null();
            if !failed {
                sys::ggml_backend_tensor_set(destination, (*source_tensor).data, 0, sys::ggml_nbytes(source_tensor));
            }
            source_tensor = sys::ggml_get_next_tensor(source, source_tensor);
        }
        if failed {
            if !buffer.is_null() {
                sys::ggml_backend_buffer_free(buffer);
            }
            sys::ggml_free(ctx);
            sys::ggml_backend_free(backend);
            return Err(Error::Backend("device weight buffer"));
        }
        tracing::debug!("uploaded_tensors={count} backend={}", selected.registry_name);
        Ok(Some(Self {
            ctx,
            buffer,
            backend,
            registry_name: selected.registry_name,
        }))
    }
}

/// The encoder biases `mlp_bias` governs: the feed-forward and convolution
/// biases the graph reads through `optional()`. BatchNorm keeps its affine
/// pair; the attention output bias and the q/k norms have their own flags.
fn is_mlp_bias(suffix: &str) -> bool {
    matches!(
        suffix,
        "ff1.gate_proj.bias"
            | "ff1.up_proj.bias"
            | "ff1.down_proj.bias"
            | "ff2.gate_proj.bias"
            | "ff2.up_proj.bias"
            | "ff2.down_proj.bias"
            | "conv.pointwise1.bias"
            | "conv.depthwise.bias"
            | "conv.pointwise2.bias"
    )
}

/// The encoder q/k norm weights `encoder.qk_norm` governs: `head_norm` reads
/// them only when the flag is true, so the catalog requires them only then.
fn is_encoder_qk_norm(suffix: &str) -> bool {
    matches!(suffix, "attn.q_norm.weight" | "attn.k_norm.weight")
}

/// The decoder q/k norm weights `decoder.qk_norm` governs: the decoder's
/// weight loader stores null without the flag.
fn is_decoder_qk_norm(suffix: &str) -> bool {
    matches!(
        suffix,
        "self_attn.q_norm.weight" | "self_attn.k_norm.weight" | "cross_attn.q_norm.weight" | "cross_attn.k_norm.weight"
    )
}

/// The tensor names the graphs read, in the order they belong to the model.
fn catalog(info: &ModelInfo) -> Vec<String> {
    let mut names = [
        "frontend.mel_filterbank",
        "frontend.window",
        "enc.pre_encode.out.weight",
        "enc.pre_encode.out.bias",
        "enc.final_norm.weight",
        "enc_dec_proj.weight",
        "dec.embed.token.weight",
        "dec.final_norm.weight",
        "ts.ctc.weight",
        "ts.ctc.bias",
        "ts.boundary.enc_proj.weight",
        "ts.boundary.enc_proj.bias",
        "ts.boundary.subframe_emb",
        "ts.boundary.mel_proj.weight",
        "ts.boundary.mel_proj.bias",
        "ts.boundary.classifier.weight",
        "ts.boundary.classifier.bias",
    ]
    .map(str::to_owned)
    .to_vec();
    for stage in PRE_ENCODE_STAGES {
        for suffix in ["weight", "bias"] {
            names.push(format!("enc.pre_encode.conv.{stage}.{suffix}"));
        }
    }
    for layer in 0..info.encoder.n_layers {
        for suffix in ENCODER_BLOCK {
            if !info.encoder.mlp_bias && is_mlp_bias(suffix) {
                continue;
            }
            if !info.encoder.qk_norm && is_encoder_qk_norm(suffix) {
                continue;
            }
            if !info.encoder.attention_output_bias && suffix == "attn.linear_out.bias" {
                continue;
            }
            names.push(format!("enc.blocks.{layer}.{suffix}"));
        }
    }
    for layer in 0..info.decoder.n_layers {
        for suffix in DECODER_BLOCK {
            if !info.decoder.qk_norm && is_decoder_qk_norm(suffix) {
                continue;
            }
            names.push(format!("dec.blocks.{layer}.{suffix}"));
        }
    }
    for block in 0..info.timestamp.boundary_dilations.len() {
        for suffix in BOUNDARY_BLOCK {
            names.push(format!("ts.boundary.blocks.{block}.{suffix}"));
        }
    }
    names
}

/// Reports every missing tensor at once, so a truncated download names all of
/// them instead of the first, and refuses a tensor whose ggml type its class
/// cannot run: a quantized conv weight or norm would hit a ggml type assert
/// and abort the whole process instead of failing the load (review finding 4).
/// `lookup` returns the tensor's stored type and shape, or None when absent.
fn check_catalog(info: &ModelInfo, lookup: &dyn Fn(&str) -> Option<(sys::ggml_type, [i64; 4])>) -> Result<()> {
    if info.encoder.attention_bias {
        // The attention graph has no q/k/v bias slots, so such a file cannot run.
        return Err(Error::InvalidMetadata {
            key: "stt.cohere_v2.encoder.attention_bias",
            message: "the attention graph has no q/k/v bias slots".into(),
        });
    }
    let mut missing = Vec::new();
    let mut mistyped = None;
    for name in catalog(info) {
        match lookup(&name) {
            None => missing.push(name),
            Some((kind, ne)) => {
                if mistyped.is_none() {
                    mistyped = check_type(&name, kind, &ne).err();
                }
            }
        }
    }
    if !missing.is_empty() {
        return Err(Error::MissingTensor(missing.join(", ")));
    }
    match mistyped {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// The type check of one catalog tensor. Convolution weights and vectors —
/// norms, biases, running mean/var, the subframe embedding — must be f32: the
/// convolution and element-wise ops refuse anything else. A 2-D matrix may be
/// f32 or one of the quants `ggml_mul_mat` runs here; anything else (a higher
/// dimensional non-conv tensor) stays f32 only.
fn check_type(name: &str, kind: sys::ggml_type, ne: &[i64; 4]) -> Result<()> {
    let conv = (name.starts_with("enc.pre_encode.conv.") && name.ends_with(".weight"))
        || name.ends_with("conv.depthwise.weight")
        || (name.starts_with("ts.boundary.") && name.ends_with(".conv.weight"))
        || name == "ts.boundary.mel_proj.weight";
    let matrix = !conv && name != "ts.boundary.subframe_emb" && ne[1] > 1 && ne[2] == 1 && ne[3] == 1;
    let allowed: &[sys::ggml_type] = if matrix {
        &[
            sys::ggml_type_GGML_TYPE_F32,
            sys::ggml_type_GGML_TYPE_Q4_K,
            sys::ggml_type_GGML_TYPE_Q5_K,
            sys::ggml_type_GGML_TYPE_Q6_K,
            sys::ggml_type_GGML_TYPE_Q8_0,
        ]
    } else {
        &[sys::ggml_type_GGML_TYPE_F32]
    };
    if allowed.contains(&kind) {
        return Ok(());
    }
    Err(Error::UnsupportedTensor {
        name: name.to_owned(),
        message: format!(
            "stored as ggml type {kind}, expected {}",
            if matrix {
                "f32 or a supported quant (Q4_K, Q5_K, Q6_K, Q8_0)"
            } else {
                "f32"
            }
        ),
    })
}

pub(crate) fn lookup_tensor(ctx: *mut sys::ggml_context, name: &str) -> Option<*mut sys::ggml_tensor> {
    let name = CString::new(name).ok()?;
    let tensor = unsafe { sys::ggml_get_tensor(ctx, name.as_ptr()) };
    (!tensor.is_null()).then_some(tensor)
}

/// Reads an f32 tensor the front end is built from.
unsafe fn f32_tensor(ctx: *mut sys::ggml_context, name: &str, expected: usize) -> Result<Vec<f32>> {
    let tensor = lookup_tensor(ctx, name).ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
    let unsupported = |message: String| Error::UnsupportedTensor {
        name: name.to_owned(),
        message,
    };
    if (*tensor).type_ != sys::ggml_type_GGML_TYPE_F32 {
        return Err(unsupported(format!(
            "stored as ggml type {}, the front end needs f32",
            (*tensor).type_
        )));
    }
    let count = sys::ggml_nelements(tensor) as usize;
    if count != expected {
        return Err(unsupported(format!("holds {count} values, the model says {expected}")));
    }
    // The weights still live in the mapped file here: nothing has been uploaded
    // to a backend yet, and `ggml_backend_tensor_get` would abort on a tensor
    // without a buffer.
    let mut values = vec![0.0f32; count];
    std::ptr::copy_nonoverlapping((*tensor).data.cast::<f32>(), values.as_mut_ptr(), count);
    Ok(values)
}

#[cfg(test)]
mod tests;
