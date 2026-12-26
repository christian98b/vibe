//! Reading a `cohere_v2` header: the `stt.cohere_v2.*` keys by type, the config
//! structs they fill, and the checks that the numbers describe a graph this
//! engine can run.
//!
//! Split from [`crate::load`], which opens the file and moves the weights: one
//! module answers "what does this file say it is", the other "get it ready".

use std::ffi::{CStr, CString};

use crate::model::{ChunkConfig, DecoderConfig, EncoderConfig, FrontendConfig, ModelInfo, PromptTable, TimestampConfig};
use crate::{sys, Error, Result};

/// The one architecture this engine runs. Every other `general.architecture` in
/// the Cohere family is a different graph or a different container.
pub(crate) const ARCHITECTURE: &str = "cohere_v2";

/// Conversions people actually download, each refused with what the file is.
pub(crate) const FOREIGN_ARCHITECTURES: [(&str, &str); 4] = [
    ("cohere_asr", "Cohere Transcribe 03-2026, which has no word timestamps; take a cohere_v2 build of Cohere Transcribe 2.0"),
    ("cohere_transcribe", "the CrispASR container of Cohere Transcribe 03-2026, which has no word timestamps; take a cohere_v2 build of Cohere Transcribe 2.0"),
    ("cohere_transcribe_v2", "the CrispASR container of Cohere Transcribe 2.0; take a cohere_v2 build"),
    ("cohere_asr_v2", "llama.cpp's split repackaging of Cohere Transcribe 2.0 (model plus mmproj); take a cohere_v2 build"),
];

pub(crate) fn invalid(key: &'static str, message: impl Into<String>) -> Error {
    Error::InvalidMetadata {
        key,
        message: message.into(),
    }
}

/// The metadata keys, read by type: ggml aborts on a read of the wrong type, so

pub(crate) struct Metadata(pub(crate) *const sys::gguf_context);

impl Metadata {
    fn find(&self, name: &str) -> Option<i64> {
        let name = CString::new(name).ok()?;
        let id = unsafe { sys::gguf_find_key(self.0, name.as_ptr()) };
        (id >= 0).then_some(id)
    }

    fn id(&self, name: &'static str) -> Result<i64> {
        self.find(name).ok_or(Error::MissingMetadata(name))
    }

    fn typed(&self, name: &'static str, expected: sys::gguf_type) -> Result<i64> {
        let id = self.id(name)?;
        let found = unsafe { sys::gguf_get_kv_type(self.0, id) };
        if found != expected {
            return Err(invalid(
                name,
                format!("expected {}, found {}", type_label(expected), type_label(found)),
            ));
        }
        Ok(id)
    }

    /// An array key and the type of its elements.
    fn array(&self, name: &'static str) -> Result<(i64, sys::gguf_type)> {
        let id = self.typed(name, sys::gguf_type_GGUF_TYPE_ARRAY)?;
        Ok((id, unsafe { sys::gguf_get_arr_type(self.0, id) }))
    }

    fn array_type(&self, name: &'static str, expected: sys::gguf_type) -> Result<i64> {
        let (id, found) = self.array(name)?;
        if found != expected {
            return Err(invalid(
                name,
                format!("expected an array of {}, found {}", type_label(expected), type_label(found)),
            ));
        }
        Ok(id)
    }

    fn string(&self, name: &'static str) -> Result<String> {
        let id = self.typed(name, sys::gguf_type_GGUF_TYPE_STRING)?;
        let value = unsafe { sys::gguf_get_val_str(self.0, id) };
        (!value.is_null())
            .then(|| unsafe { CStr::from_ptr(value) }.to_string_lossy().into_owned())
            .ok_or_else(|| invalid(name, "null string"))
    }

    pub(crate) fn strings(&self, name: &'static str) -> Result<Vec<String>> {
        let id = self.array_type(name, sys::gguf_type_GGUF_TYPE_STRING)?;
        let count = unsafe { sys::gguf_get_arr_n(self.0, id) };
        (0..count)
            .map(|index| {
                let value = unsafe { sys::gguf_get_arr_str(self.0, id, index) };
                (!value.is_null())
                    .then(|| unsafe { CStr::from_ptr(value) }.to_string_lossy().into_owned())
                    .ok_or_else(|| invalid(name, format!("null string at {index}")))
            })
            .collect()
    }

    /// `Ok(None)` only when the key is absent; a key of the wrong type is an
    /// error, not a default, or a mistyped file would load with silent values.
    fn strings_optional(&self, name: &'static str) -> Result<Option<Vec<String>>> {
        match self.strings(name) {
            Ok(values) => Ok(Some(values)),
            Err(Error::MissingMetadata(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// A byte array: the serialized SentencePiece normalizer table.
    pub(crate) fn bytes(&self, name: &'static str) -> Result<Vec<u8>> {
        let id = self.array_type(name, sys::gguf_type_GGUF_TYPE_UINT8)?;
        let count = unsafe { sys::gguf_get_arr_n(self.0, id) };
        let data = unsafe { sys::gguf_get_arr_data(self.0, id) }.cast::<u8>();
        (!data.is_null())
            .then(|| unsafe { std::slice::from_raw_parts(data, count) }.to_vec())
            .ok_or_else(|| invalid(name, "null array"))
    }

    /// Token ids a converter stored either signed or unsigned. ggml aborts on a
    /// read of the wrong type, so both layouts are accepted and negatives refused.
    fn token_ids(&self, name: &'static str) -> Result<Vec<u32>> {
        let (id, kind) = self.array(name)?;
        let count = unsafe { sys::gguf_get_arr_n(self.0, id) };
        let data = unsafe { sys::gguf_get_arr_data(self.0, id) };
        if data.is_null() {
            return Err(invalid(name, "null array"));
        }
        match kind {
            sys::gguf_type_GGUF_TYPE_UINT32 => Ok(unsafe { std::slice::from_raw_parts(data.cast::<u32>(), count) }.to_vec()),
            sys::gguf_type_GGUF_TYPE_INT32 => unsafe { std::slice::from_raw_parts(data.cast::<i32>(), count) }
                .iter()
                .map(|value| u32::try_from(*value).map_err(|_| invalid(name, format!("negative id {value}"))))
                .collect(),
            other => Err(invalid(
                name,
                format!("expected an array of ids, found {}", type_label(other)),
            )),
        }
    }

    /// Dimensions such as the boundary dilations, stored as signed integers.
    fn sizes(&self, name: &'static str) -> Result<Vec<usize>> {
        Ok(self.token_ids(name)?.into_iter().map(|value| value as usize).collect())
    }

    fn u32(&self, name: &'static str) -> Result<u32> {
        let id = self.typed(name, sys::gguf_type_GGUF_TYPE_UINT32)?;
        Ok(unsafe { sys::gguf_get_val_u32(self.0, id) })
    }

    fn f32(&self, name: &'static str) -> Result<f32> {
        let id = self.typed(name, sys::gguf_type_GGUF_TYPE_FLOAT32)?;
        Ok(unsafe { sys::gguf_get_val_f32(self.0, id) })
    }

    fn bool(&self, name: &'static str) -> Result<bool> {
        let id = self.typed(name, sys::gguf_type_GGUF_TYPE_BOOL)?;
        Ok(unsafe { sys::gguf_get_val_bool(self.0, id) })
    }

    fn bool_optional(&self, name: &'static str) -> Result<Option<bool>> {
        match self.bool(name) {
            Ok(value) => Ok(Some(value)),
            Err(Error::MissingMetadata(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn i32_array(&self, name: &'static str) -> Result<Vec<i32>> {
        let id = self.array_type(name, sys::gguf_type_GGUF_TYPE_INT32)?;
        let count = unsafe { sys::gguf_get_arr_n(self.0, id) };
        let data = unsafe { sys::gguf_get_arr_data(self.0, id) }.cast::<i32>();
        (!data.is_null())
            .then(|| unsafe { std::slice::from_raw_parts(data, count) }.to_vec())
            .ok_or_else(|| invalid(name, "null array"))
    }
}

pub(crate) fn type_label(kind: sys::gguf_type) -> &'static str {
    match kind {
        sys::gguf_type_GGUF_TYPE_UINT8 => "u8",
        sys::gguf_type_GGUF_TYPE_UINT32 => "u32",
        sys::gguf_type_GGUF_TYPE_INT32 => "i32",
        sys::gguf_type_GGUF_TYPE_FLOAT32 => "f32",
        sys::gguf_type_GGUF_TYPE_BOOL => "bool",
        sys::gguf_type_GGUF_TYPE_STRING => "string",
        sys::gguf_type_GGUF_TYPE_ARRAY => "array",
        _ => "another type",
    }
}

pub(crate) unsafe fn read_info(ctx: *const sys::gguf_context) -> Result<ModelInfo> {
    let metadata = Metadata(ctx);
    let architecture = metadata.string("general.architecture")?;
    if architecture != ARCHITECTURE {
        let labelled = FOREIGN_ARCHITECTURES
            .iter()
            .find(|(name, _)| *name == architecture)
            .map(|(_, label)| format!("{architecture}: {label}"));
        return Err(Error::UnsupportedArchitecture(labelled.unwrap_or(architecture)));
    }
    let decoder = decoder_config(&metadata)?;
    let prompt = prompt_table(&metadata)?;
    let info = ModelInfo {
        architecture,
        variant: metadata
            .string("stt.variant")
            .or_else(|_| metadata.string("general.name"))
            .unwrap_or_else(|_| "cohere-transcribe-2.0".to_owned()),
        languages: metadata
            .strings_optional("general.languages")?
            .unwrap_or_else(|| prompt.languages.clone()),
        language_detection: metadata.bool_optional("stt.capability.lang_detect")?.unwrap_or(false),
        vocab_size: decoder.vocab_size,
        encoder: encoder_config(&metadata)?,
        decoder,
        frontend: frontend_config(&metadata)?,
        prompt,
        timestamp: timestamp_config(&metadata)?,
        chunk: ChunkConfig {
            max_audio_clip_seconds: metadata.f32("stt.cohere_v2.chunk.max_audio_clip_s")?,
            overlap_seconds: metadata.f32("stt.cohere_v2.chunk.overlap_s")?,
        },
    };
    validate(&info)?;
    Ok(info)
}

pub(crate) fn encoder_config(metadata: &Metadata) -> Result<EncoderConfig> {
    Ok(EncoderConfig {
        d_model: metadata.u32("stt.cohere_v2.encoder.d_model")? as usize,
        n_layers: metadata.u32("stt.cohere_v2.encoder.n_layers")? as usize,
        n_heads: metadata.u32("stt.cohere_v2.encoder.n_heads")? as usize,
        head_dim: metadata.u32("stt.cohere_v2.encoder.head_dim")? as usize,
        d_ff: metadata.u32("stt.cohere_v2.encoder.d_ff")? as usize,
        conv_kernel: metadata.u32("stt.cohere_v2.encoder.conv_kernel")? as usize,
        subsampling_channels: metadata.u32("stt.cohere_v2.encoder.subsampling_channels")? as usize,
        subsampling_factor: metadata.u32("stt.cohere_v2.encoder.subsampling_factor")? as usize,
        subsampling_kernel: metadata.u32("stt.cohere_v2.encoder.subsampling_kernel")? as usize,
        subsampling_stride: metadata.u32("stt.cohere_v2.encoder.subsampling_stride")? as usize,
        mlp_bias: metadata.bool("stt.cohere_v2.encoder.mlp_bias")?,
        attention_bias: metadata.bool("stt.cohere_v2.encoder.attention_bias")?,
        attention_output_bias: metadata.bool("stt.cohere_v2.encoder.attention_output_bias")?,
        qk_norm: metadata.bool("stt.cohere_v2.encoder.qk_norm")?,
        ffn_residual_scale: metadata.f32("stt.cohere_v2.encoder.ffn_residual_scale")?,
        rms_norm_eps: metadata.f32("stt.cohere_v2.encoder.rms_norm_eps")?,
        conv_bn_eps: metadata.f32("stt.cohere_v2.encoder.conv_bn_eps")?,
        rope_theta: metadata.f32("stt.cohere_v2.encoder.rope_theta")?,
        num_mel_bins: metadata.u32("stt.cohere_v2.encoder.num_mel_bins")? as usize,
    })
}

pub(crate) fn decoder_config(metadata: &Metadata) -> Result<DecoderConfig> {
    Ok(DecoderConfig {
        d_model: metadata.u32("stt.cohere_v2.decoder.d_model")? as usize,
        n_layers: metadata.u32("stt.cohere_v2.decoder.n_layers")? as usize,
        n_heads: metadata.u32("stt.cohere_v2.decoder.n_heads")? as usize,
        n_kv_heads: metadata.u32("stt.cohere_v2.decoder.n_kv_heads")? as usize,
        head_dim: metadata.u32("stt.cohere_v2.decoder.head_dim")? as usize,
        d_ff: metadata.u32("stt.cohere_v2.decoder.d_ff")? as usize,
        vocab_size: metadata.u32("stt.cohere_v2.decoder.vocab_size")? as usize,
        encoder_d_model: metadata.u32("stt.cohere_v2.decoder.encoder_d_model")? as usize,
        tied_head: metadata.bool("stt.cohere_v2.decoder.tied_head")?,
        qk_norm: metadata.bool("stt.cohere_v2.decoder.qk_norm")?,
        rms_norm_eps: metadata.f32("stt.cohere_v2.decoder.rms_norm_eps")?,
        rope_theta: metadata.f32("stt.cohere_v2.decoder.rope_theta")?,
        max_position_embeddings: metadata.u32("stt.cohere_v2.decoder.max_position_embeddings")? as usize,
        eos_token_id: metadata.u32("tokenizer.ggml.eos_token_id")?,
        max_length: metadata.u32("stt.cohere_v2.generation.max_length")? as usize,
    })
}

pub(crate) fn frontend_config(metadata: &Metadata) -> Result<FrontendConfig> {
    Ok(FrontendConfig {
        // Geometry under the shared `stt.frontend.*` keys, the epsilons under the
        // family namespace: the file is not self-consistent about the prefix.
        sample_rate: metadata.u32("stt.frontend.sample_rate")?,
        n_fft: metadata.u32("stt.frontend.n_fft")? as usize,
        win_length: metadata.u32("stt.frontend.win_length")? as usize,
        hop_length: metadata.u32("stt.frontend.hop_length")? as usize,
        num_mel_bins: metadata.u32("stt.frontend.num_mels")? as usize,
        pre_emphasis: metadata.f32("stt.frontend.pre_emphasis")?,
        log_zero_guard: metadata.f32("stt.cohere_v2.frontend.log_zero_guard")?,
        normalize_eps: metadata.f32("stt.cohere_v2.frontend.normalize_eps")?,
        no_space_languages: metadata
            .strings_optional("stt.cohere_v2.no_space_languages")?
            .unwrap_or_default(),
    })
}

pub(crate) fn prompt_table(metadata: &Metadata) -> Result<PromptTable> {
    Ok(PromptTable {
        prefix_token_ids: metadata.token_ids("stt.cohere_v2.prompt.prefix_token_ids")?,
        style_token_ids: metadata.token_ids("stt.cohere_v2.prompt.transcript_style_token_ids")?,
        styles: metadata.strings("stt.cohere_v2.prompt.transcript_styles")?,
        default_style: metadata.string("stt.cohere_v2.prompt.default_transcript_style")?,
        languages: metadata.strings("stt.cohere_v2.prompt.languages")?,
        language_token_ids: metadata.token_ids("stt.cohere_v2.prompt.language_token_ids")?,
        auto_language_token_id: metadata.u32("stt.cohere_v2.prompt.auto_language_token_id")?,
    })
}

pub(crate) fn timestamp_config(metadata: &Metadata) -> Result<TimestampConfig> {
    Ok(TimestampConfig {
        ctc_layer: metadata.u32("stt.cohere_v2.ts.ctc.layer")? as usize,
        boundary_layer: metadata.u32("stt.cohere_v2.ts.boundary.layer")? as usize,
        ctc_classes: metadata.u32("stt.cohere_v2.ts.ctc.n_classes")? as usize,
        ctc_blank_id: metadata.u32("stt.cohere_v2.ctc.blank_id")?,
        ctc_vocab: metadata.strings("stt.cohere_v2.ctc.vocab")?,
        ctc_token_to_label: metadata.i32_array("stt.cohere_v2.ctc.token_to_label")?,
        boundary_hidden: metadata.u32("stt.cohere_v2.ts.boundary.hidden_size")? as usize,
        boundary_kernel: metadata.u32("stt.cohere_v2.ts.boundary.kernel_size")? as usize,
        boundary_dilations: metadata.sizes("stt.cohere_v2.ts.boundary.dilations")?,
        boundary_mel_kernel: metadata.u32("stt.cohere_v2.ts.boundary.mel_proj_kernel")? as usize,
        boundary_group_norm_groups: metadata.u32("stt.cohere_v2.ts.boundary.group_norm_groups")? as usize,
        boundary_group_norm_eps: metadata.f32("stt.cohere_v2.ts.boundary.group_norm_eps")?,
        boundary_window_frames: metadata.u32("stt.cohere_v2.ts.window_frames")? as usize,
        boundary_min_duration_frames: metadata.u32("stt.cohere_v2.ts.min_duration_frames")? as usize,
        boundary_penalty: metadata.f32("stt.cohere_v2.ts.penalty")?,
        subsampling_factor: metadata.u32("stt.cohere_v2.ts.subsampling_factor")? as usize,
    })
}

/// Numbers the graphs rely on but cannot check at run time: a head whose class
/// count disagrees with its vocabulary, a tap layer that does not exist, or two
/// prompt tables of different length would each read past the end of their own
/// table. Widths the block builders already validate are left to them.
pub(crate) fn validate(info: &ModelInfo) -> Result<()> {
    let layers = info.encoder.n_layers;
    let mut problems: Vec<(&'static str, String)> = Vec::new();
    for (key, layer) in [
        ("stt.cohere_v2.ts.ctc.layer", info.timestamp.ctc_layer),
        ("stt.cohere_v2.ts.boundary.layer", info.timestamp.boundary_layer),
    ] {
        if layer >= layers {
            problems.push((key, format!("layer {layer} of {layers}")));
        }
    }
    if info.encoder.num_mel_bins != info.frontend.num_mel_bins {
        let message = format!(
            "{} mel bins against {} at the front end",
            info.encoder.num_mel_bins, info.frontend.num_mel_bins
        );
        problems.push(("stt.cohere_v2.encoder.num_mel_bins", message));
    }
    if info.timestamp.ctc_classes != info.timestamp.ctc_vocab.len() + 1 {
        let message = format!(
            "{} classes for {} labels plus the blank",
            info.timestamp.ctc_classes,
            info.timestamp.ctc_vocab.len()
        );
        problems.push(("stt.cohere_v2.ts.ctc.n_classes", message));
    }
    if info.timestamp.ctc_token_to_label.len() != info.vocab_size {
        let message = format!(
            "{} labels for a vocabulary of {}",
            info.timestamp.ctc_token_to_label.len(),
            info.vocab_size
        );
        problems.push(("stt.cohere_v2.ctc.token_to_label", message));
    }
    let (styles, tokens) = (info.prompt.styles.len(), info.prompt.style_token_ids.len());
    if styles != tokens {
        problems.push((
            "stt.cohere_v2.prompt.transcript_styles",
            format!("{styles} styles for {tokens} tokens"),
        ));
    }
    let (languages, tokens) = (info.prompt.languages.len(), info.prompt.language_token_ids.len());
    if languages != tokens {
        problems.push((
            "stt.cohere_v2.prompt.languages",
            format!("{languages} languages for {tokens} tokens"),
        ));
    }
    if !info.prompt.styles.iter().any(|style| *style == info.prompt.default_style) {
        let message = format!("{:?} is not one of the styles", info.prompt.default_style);
        problems.push(("stt.cohere_v2.prompt.default_transcript_style", message));
    }
    // The chunker steps by clip minus overlap: an overlap at or above the clip
    // would leave no step, and the boundary head times subframes of
    // `ts.subsampling_factor` against encoder frames of the encoder's own
    // factor, so the two must agree (review finding 7).
    if info.chunk.overlap_seconds >= info.chunk.max_audio_clip_seconds {
        let message = format!(
            "overlap {} s is not shorter than stt.cohere_v2.chunk.max_audio_clip_s {} s",
            info.chunk.overlap_seconds, info.chunk.max_audio_clip_seconds
        );
        problems.push(("stt.cohere_v2.chunk.overlap_s", message));
    }
    if info.timestamp.subsampling_factor != info.encoder.subsampling_factor {
        let message = format!(
            "{} against stt.cohere_v2.encoder.subsampling_factor {}",
            info.timestamp.subsampling_factor, info.encoder.subsampling_factor
        );
        problems.push(("stt.cohere_v2.ts.subsampling_factor", message));
    }
    match problems.into_iter().next() {
        None => Ok(()),
        Some((key, message)) => Err(invalid(key, message)),
    }
}
