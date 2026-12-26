//! The public model types. The graph lives in `encoder`, `decoder` and `align`;
//! this module owns the pipeline that ties them together: mel features, encoder,
//! greedy decode, word alignment, one VAD region at a time.
//!
//! Loading a GGUF into a [`Model`] — metadata, tensors, GPU upload — lives in
//! [`crate::load`].

use std::sync::Mutex;
use std::time::Instant;

use crate::align::{self, BoundaryWeights, CtcWeights};
use crate::decoder::Decoder;
use crate::encoder;
use crate::load::lookup_tensor;
use crate::mel::MelFrontend;
use crate::runtime::{Graph, Runtime};
use crate::segment;
use crate::tokenizer::Tokenizer;
use crate::{sys, Error, Result};

/// One recognised word with its span in centiseconds, from the boundary head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub start: i64,
    pub end: i64,
    pub text: String,
}

/// One VAD region or chunk: the text of that region and its words.
#[derive(Debug, Clone, Default)]
pub struct Transcription {
    pub text: String,
    pub words: Vec<Word>,
}

impl Transcription {
    /// Builds the region's report from its words: the text joins them the
    /// language's way, and each word keeps the leading space that join puts
    /// before it, so concatenating the word texts rebuilds the text. The
    /// server's speaker attribution splits a diarized segment on its words
    /// and rebuilds each run's text from them, and relies on that shape.
    fn from_words(words: Vec<Word>, no_space: bool) -> Transcription {
        let words = segment::with_leading_spaces(words, no_space);
        let text = segment::text_from_words(&words, no_space);
        Transcription { text, words }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LongFormTranscription {
    pub segments: Vec<Transcription>,
}

/// Everything the graphs need, read from `stt.cohere_v2.*` at load time.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub architecture: String,
    pub variant: String,
    pub languages: Vec<String>,
    pub language_detection: bool,
    pub encoder: EncoderConfig,
    pub decoder: DecoderConfig,
    pub frontend: FrontendConfig,
    pub prompt: PromptTable,
    pub timestamp: TimestampConfig,
    pub chunk: ChunkConfig,
    pub vocab_size: usize,
}

#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub conv_kernel: usize,
    pub subsampling_channels: usize,
    pub subsampling_factor: usize,
    pub subsampling_kernel: usize,
    pub subsampling_stride: usize,
    pub mlp_bias: bool,
    pub attention_bias: bool,
    pub attention_output_bias: bool,
    pub qk_norm: bool,
    pub ffn_residual_scale: f32,
    pub rms_norm_eps: f32,
    pub conv_bn_eps: f32,
    pub rope_theta: f32,
    pub num_mel_bins: usize,
}

#[derive(Debug, Clone)]
pub struct DecoderConfig {
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub vocab_size: usize,
    pub encoder_d_model: usize,
    pub tied_head: bool,
    pub qk_norm: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    /// `tokenizer.ggml.eos_token_id`: the token that ends a generation.
    pub eos_token_id: u32,
    pub max_length: usize,
}

#[derive(Debug, Clone)]
pub struct FrontendConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub num_mel_bins: usize,
    /// `stt.frontend.pre_emphasis`; the reference high-passes the waveform with it.
    pub pre_emphasis: f32,
    pub log_zero_guard: f32,
    pub normalize_eps: f32,
    /// Languages written without spaces between words (ja, zh).
    pub no_space_languages: Vec<String>,
}

/// `prompt.template` resolved to token ids: `▁ <|startofcontext|> <|startoftranscript|>
/// <|pnc|> <|verbatim|clean|> <|lang|>`.
#[derive(Debug, Clone)]
pub struct PromptTable {
    pub prefix_token_ids: Vec<u32>,
    pub style_token_ids: Vec<u32>,
    pub styles: Vec<String>,
    pub default_style: String,
    /// Parallel to `languages`, sorted as the GGUF stores it.
    pub languages: Vec<String>,
    pub language_token_ids: Vec<u32>,
    pub auto_language_token_id: u32,
}

impl PromptTable {
    /// The prompt for a language hint (`None` = auto) and transcript style.
    ///
    /// The model never emits a language token, so `auto` is the unknown-language
    /// token the file names rather than a detection result.
    pub fn tokens(&self, language: Option<&str>, style: Option<&str>) -> Result<Vec<u32>> {
        let style = style.unwrap_or(&self.default_style);
        let style_index = self
            .styles
            .iter()
            .position(|candidate| candidate == style)
            .ok_or_else(|| Error::InvalidMetadata {
                key: "stt.cohere_v2.prompt.transcript_styles",
                message: format!("{style:?} is not one of {:?}", self.styles),
            })?;
        let style_token = self.style_token_ids.get(style_index).copied().ok_or(Error::InvalidMetadata {
            key: "stt.cohere_v2.prompt.transcript_style_token_ids",
            message: format!("{} styles for {} tokens", self.styles.len(), self.style_token_ids.len()),
        })?;
        let language_token = match language {
            None | Some("auto") => self.auto_language_token_id,
            Some(language) => {
                let index = self
                    .languages
                    .iter()
                    .position(|candidate| candidate == language)
                    .ok_or_else(|| Error::UnsupportedLanguage(language.to_owned()))?;
                *self.language_token_ids.get(index).ok_or(Error::InvalidMetadata {
                    key: "stt.cohere_v2.prompt.language_token_ids",
                    message: format!(
                        "{} languages for {} tokens",
                        self.languages.len(),
                        self.language_token_ids.len()
                    ),
                })?
            }
        };
        let mut tokens = Vec::with_capacity(self.prefix_token_ids.len() + 2);
        tokens.extend_from_slice(&self.prefix_token_ids);
        tokens.push(style_token);
        tokens.push(language_token);
        Ok(tokens)
    }
}

#[derive(Debug, Clone)]
pub struct TimestampConfig {
    /// Encoder layer the CTC head reads; 0-based, it indexes `enc.blocks.N` as
    /// the file stores it.
    pub ctc_layer: usize,
    /// Encoder layer the word-boundary head reads.
    pub boundary_layer: usize,
    pub ctc_classes: usize,
    pub ctc_blank_id: u32,
    pub ctc_vocab: Vec<String>,
    /// `ctc.token_to_label`: BPE token id -> CTC label, -1 = not an output, -2 = blank.
    pub ctc_token_to_label: Vec<i32>,
    pub boundary_hidden: usize,
    pub boundary_kernel: usize,
    pub boundary_dilations: Vec<usize>,
    pub boundary_mel_kernel: usize,
    /// `ts.boundary.group_norm_groups` / `…group_norm_eps`: the head normalises
    /// with them, so they are read rather than assumed.
    pub boundary_group_norm_groups: usize,
    pub boundary_group_norm_eps: f32,
    pub boundary_window_frames: usize,
    pub boundary_min_duration_frames: usize,
    pub boundary_penalty: f32,
    pub subsampling_factor: usize,
}

#[derive(Debug, Clone)]
pub struct ChunkConfig {
    pub max_audio_clip_seconds: f32,
    pub overlap_seconds: f32,
}

/// The loaded GGUF: metadata, the tokenizer, the mel front end, the tensor
/// storage and the two things that keep state across regions — the decode
/// backend and its KV caches.
///
/// The GGML contexts own the tensor data and must outlive every pointer the
/// graphs take, so they live here beside the mapped file.
pub struct Model {
    pub(crate) gguf: *mut sys::gguf_context,
    pub(crate) weights: *mut sys::ggml_context,
    pub(crate) info: ModelInfo,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) device: Option<DeviceWeights>,
    pub(crate) mel: MelFrontend,
    /// CPU backend hosting the weights and the decoder when nothing was uploaded;
    /// null when the device weights own it instead.
    pub(crate) cpu_backend: sys::ggml_backend_t,
    /// Built at load time, replaced by `None` only while the model is built.
    pub(crate) decoder: Mutex<Option<Decoder>>,
}

/// The weight copy on a GPU backend and the buffer that holds it.
pub(crate) struct DeviceWeights {
    pub(crate) ctx: *mut sys::ggml_context,
    pub(crate) buffer: sys::ggml_backend_buffer_t,
    pub(crate) backend: sys::ggml_backend_t,
}

impl Drop for DeviceWeights {
    fn drop(&mut self) {
        unsafe {
            sys::ggml_backend_buffer_free(self.buffer);
            sys::ggml_free(self.ctx);
            sys::ggml_backend_free(self.backend);
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // The decoder's scheduler and the device buffer both reference a backend
        // and the weights, so they go before those: taking the fields out drops
        // them here rather than after this body.
        let _ = self.decoder.get_mut().unwrap_or_else(|error| error.into_inner()).take();
        let _ = self.device.take();
        unsafe {
            if !self.cpu_backend.is_null() {
                sys::ggml_backend_free(self.cpu_backend);
            }
            sys::ggml_free(self.weights);
            sys::gguf_free(self.gguf);
        }
    }
}

unsafe impl Send for Model {}

impl Model {
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Whether the weights and the graphs run on a GPU backend.
    pub fn on_gpu(&self) -> bool {
        self.device.is_some()
    }

    /// Transcribes `samples` region by region, the way the VAD cut them, and
    /// reports each finished region through `on_segment`.
    pub fn transcribe_with(
        &self,
        vad: &mut vad_rs::Vad,
        samples: &[f32],
        language: &str,
        mut should_abort: impl FnMut() -> bool,
        mut on_segment: impl FnMut(&Transcription),
        mut on_progress: impl FnMut(i32),
    ) -> Result<LongFormTranscription> {
        let started = Instant::now();
        // The prompt is the same for every region, and building it is what
        // rejects a language this model does not know.
        let prompt = self.info.prompt.tokens(Some(language), None)?;
        let no_space = joins_without_space(&self.info.frontend.no_space_languages, language);
        // `auto` leaves the word spacing to each region's own text: the model
        // never reports the language it detected (review finding 2).
        let auto = language == "auto";
        let ranges = vad.segments(samples)?;
        let sample_rate = vad_rs::SAMPLE_RATE;
        let limit = region_limit(self.info.chunk.max_audio_clip_seconds);
        let overlap = (self.info.chunk.overlap_seconds.max(0.0) * sample_rate as f32) as usize;
        // Each piece carries whether it is the last of its VAD region: only pieces
        // of one region overlap, so the seam dedupe stops at each region's end.
        let regions = ranges
            .into_iter()
            .flat_map(|range| {
                let pieces = segment::split_region(range, limit, overlap);
                let last = pieces.len().saturating_sub(1);
                pieces
                    .into_iter()
                    .enumerate()
                    .map(move |(index, piece)| (piece, index == last))
            })
            .collect::<Vec<_>>();
        let total = regions
            .iter()
            .map(|(region, _)| region.end_sample.saturating_sub(region.start_sample))
            .sum::<usize>()
            .max(1);
        tracing::debug!(
            "regions={} audio_s={:.3}",
            regions.len(),
            samples.len() as f64 / sample_rate as f64
        );
        let boundary = BoundaryWeights::resolve(|name| self.require(name), &self.info.timestamp)?;
        let ctc = CtcWeights::resolve(|name| self.require(name))?;
        let runtime = self.runtime()?;
        on_progress(0);
        let mut result = LongFormTranscription {
            segments: Vec::with_capacity(regions.len()),
        };
        let mut processed = 0usize;
        for (index, (region, last)) in regions.iter().enumerate() {
            if should_abort() {
                return Err(Error::Aborted);
            }
            let offset_cs = (region.start_sample as i64 * 100) / sample_rate as i64;
            let end_cs = (region.end_sample as i64 * 100) / sample_rate as i64;
            let (words, region_no_space) = self.transcribe_region(
                &samples[region.start_sample..region.end_sample],
                &prompt,
                &ctc,
                &boundary,
                &runtime,
                no_space,
                auto,
            )?;
            let words = segment::place(words, offset_cs, end_cs);
            // Drop the words this piece shares with the next, so each is emitted once.
            let overlap_cs = (overlap as i64 * 100) / sample_rate as i64;
            let words = segment::drop_seam_words(words, end_cs, overlap_cs, *last);
            processed += region.end_sample.saturating_sub(region.start_sample);
            on_progress(((processed * 100) / total).min(100) as i32);
            if words.is_empty() {
                tracing::debug!("{index} words=0 start={} end={}", region.start_sample, region.end_sample);
                continue;
            }
            let transcription = Transcription::from_words(words, region_no_space);
            tracing::debug!(
                "{index} words={} start={} end={}",
                transcription.words.len(),
                region.start_sample,
                region.end_sample
            );
            on_segment(&transcription);
            result.segments.push(transcription);
        }
        tracing::debug!(
            "total_ms={} regions={} segments={} rtf={:.4}",
            started.elapsed().as_millis(),
            regions.len(),
            result.segments.len(),
            started.elapsed().as_secs_f64() / (samples.len() as f64 / sample_rate as f64).max(0.001)
        );
        Ok(result)
    }

    /// One region, end to end: features, one graph for the encoder and both
    /// timestamp heads, greedy decode, alignment. The words come back relative
    /// to the region, in centiseconds, with the word-spacing flag the region
    /// was transcribed with.
    fn transcribe_region(
        &self,
        samples: &[f32],
        prompt: &[u32],
        ctc: &CtcWeights,
        boundary: &BoundaryWeights,
        runtime: &Runtime,
        no_space: bool,
        auto: bool,
    ) -> Result<(Vec<Word>, bool)> {
        let started = Instant::now();
        let frames = self.mel.frame_count(samples.len());
        // Frame-major `[frames][num_mel_bins]`, which is the mel-major layout of
        // the `[num_mel_bins, frames]` tensor the encoder and the head read.
        let features = crate::mel::mel_spectrogram(&self.mel, samples)?;
        let mel_ms = started.elapsed().as_millis();
        unsafe {
            let mut graph = Graph::new()?;
            let mels = self.info.frontend.num_mel_bins as i64;
            let mel = sys::ggml_new_tensor_2d(graph.ctx, sys::ggml_type_GGML_TYPE_F32, mels, frames as i64);
            let weights = |name: &str| self.tensor(name);
            let encoded = encoder::build_encoder(
                graph.ctx,
                &self.info.encoder,
                &weights,
                mel,
                self.info.timestamp.ctc_layer,
                self.info.timestamp.boundary_layer,
            )?;
            // The CTC head reads the first tap: `ts.ctc.weight` is `[d_model, classes]`.
            let logits = align::build_ctc(graph.ctx, ctc, encoded.ctc, &self.info.timestamp)?;
            let boundary_logits = align::build_boundary(graph.ctx, boundary, mel, encoded.boundary, &self.info.timestamp)?;
            for tensor in [encoded.output, logits, boundary_logits] {
                graph.output(tensor);
            }
            let encoder_frames = encoded.frames;
            runtime.execute(&mut graph, &[(mel, &features)])?;
            let hidden = read(encoded.output);
            let logits = read(logits);
            let boundary_logits = read(boundary_logits);
            let encoder_ms = started.elapsed().as_millis();
            let tokens = {
                let mut guard = self.decoder.lock().map_err(|_| Error::Ggml("decoder lock"))?;
                let decoder = guard.as_mut().ok_or(Error::Ggml("decoder"))?;
                decoder.generate(&hidden, prompt)?
            };
            // Under `auto` the spacing is guessed from the region's own decoded
            // text, which is how ja and zh are recognised (review finding 2).
            let no_space = region_no_space(auto, no_space, &self.tokenizer.decode(&tokens));
            let decoded_ms = started.elapsed().as_millis();
            // The head's two classes, deinterleaved from the frame-major
            // read-back: class 0 word-start, class 1 word-end.
            let (start_logits, end_logits): (Vec<f32>, Vec<f32>) =
                boundary_logits.chunks_exact(2).map(|pair| (pair[0], pair[1])).unzip();
            // `frames` is the region's spectrogram frame count: the cap every
            // word time is held to (review finding 1).
            let words = align::words(
                self,
                &tokens,
                &logits,
                encoder_frames,
                frames,
                &start_logits,
                &end_logits,
                no_space,
            );
            tracing::debug!(
                "mel_ms={mel_ms} encoder_ms={} decode_ms={} align_ms={} mel_frames={frames} frames={encoder_frames} tokens={} words={}",
                encoder_ms - mel_ms,
                decoded_ms - encoder_ms,
                started.elapsed().as_millis() - decoded_ms,
                tokens.len(),
                words.len()
            );
            Ok((words, no_space))
        }
    }

    /// A weight as the graphs read it: on the device when the model was
    /// uploaded, otherwise in the mapped file.
    pub(crate) fn tensor(&self, name: &str) -> Option<*mut sys::ggml_tensor> {
        match &self.device {
            Some(device) => lookup_tensor(device.ctx, name),
            None => self.cpu_tensor(name),
        }
    }

    pub(crate) fn cpu_tensor(&self, name: &str) -> Option<*mut sys::ggml_tensor> {
        lookup_tensor(self.weights, name)
    }

    pub(crate) fn require(&self, name: &str) -> Result<*mut sys::ggml_tensor> {
        self.tensor(name).ok_or_else(|| Error::MissingTensor(name.to_owned()))
    }

    /// The backend hosting the weights: the decoder allocates its caches on it.
    pub(crate) fn backend(&self) -> sys::ggml_backend_t {
        match &self.device {
            Some(device) => device.backend,
            None => self.cpu_backend,
        }
    }

    /// A runtime for the encoder graph: the device with a CPU fallback, or the
    /// CPU alone when nothing was uploaded.
    fn runtime(&self) -> Result<Runtime> {
        match &self.device {
            Some(device) => crate::runtime::accelerated_runtime(Some(device.backend)),
            None => Runtime::new(),
        }
    }
}

/// Reads a whole tensor back after the graph ran.
///
/// # Safety
/// `tensor` must be an output of a graph that has already been computed.
unsafe fn read(tensor: *mut sys::ggml_tensor) -> Vec<f32> {
    let count = sys::ggml_nelements(tensor) as usize;
    let mut values = vec![0.0f32; count];
    sys::ggml_backend_tensor_get(tensor, values.as_mut_ptr().cast(), 0, count * std::mem::size_of::<f32>());
    values
}

/// Samples a region may hold. The VAD chunker works in milliseconds and knows
/// nothing about the model's clip limit, so both limits apply.
pub(crate) fn region_limit(max_audio_clip_seconds: f32) -> usize {
    (max_audio_clip_seconds.max(0.5) * vad_rs::SAMPLE_RATE as f32) as usize
}

/// Encoder frames the longest region can produce: the mel frames of a clip at
/// the chunk limit after the three strided subsampling stages, plus a margin
/// for the padding arithmetic. The decoder sizes its cross cache once by this,
/// so regions of different lengths share the allocation (review finding 5).
pub(crate) fn max_encoder_frames(info: &ModelInfo, mel: &MelFrontend) -> usize {
    let mel_frames = mel.frame_count(region_limit(info.chunk.max_audio_clip_seconds));
    let stride = info.encoder.subsampling_stride.max(1);
    mel_frames.div_ceil(stride.saturating_pow(3).max(1)) + 4
}

/// The word-spacing flag of one region: the language list's, or — under
/// `auto`, where the model does not report the language it detected — guessed
/// from the region's decoded text (review finding 2).
fn region_no_space(auto: bool, listed: bool, text: &str) -> bool {
    if auto {
        align::is_chinese_or_japanese_script(text)
    } else {
        listed
    }
}

fn joins_without_space(no_space_languages: &[String], language: &str) -> bool {
    no_space_languages.iter().any(|candidate| candidate == language)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt_table() -> PromptTable {
        PromptTable {
            prefix_token_ids: vec![13764, 7, 4, 5],
            style_token_ids: vec![221, 222],
            styles: vec!["verbatim".into(), "clean".into()],
            default_style: "verbatim".into(),
            languages: vec!["ar".into(), "de".into(), "en".into(), "fr".into()],
            language_token_ids: vec![28, 76, 62, 69],
            auto_language_token_id: 21,
        }
    }

    #[test]
    fn the_prompt_is_prefix_style_language() {
        let table = prompt_table();
        assert_eq!(table.tokens(Some("fr"), None).unwrap(), [13764, 7, 4, 5, 221, 69]);
        assert_eq!(table.tokens(Some("de"), Some("clean")).unwrap(), [13764, 7, 4, 5, 222, 76]);
        assert_eq!(table.tokens(None, None).unwrap(), [13764, 7, 4, 5, 221, 21]);
    }

    #[test]
    fn auto_is_the_unknown_language_token() {
        let table = prompt_table();
        assert_eq!(table.tokens(Some("auto"), None).unwrap(), table.tokens(None, None).unwrap());
        assert_eq!(*table.tokens(Some("auto"), None).unwrap().last().unwrap(), 21);
    }

    #[test]
    fn a_language_or_style_the_model_does_not_know_is_refused() {
        let table = prompt_table();
        let error = table.tokens(Some("xx"), None).unwrap_err();
        assert!(
            matches!(error, Error::UnsupportedLanguage(ref language) if language == "xx"),
            "{error}"
        );
        let error = table.tokens(Some("en"), Some("fancy")).unwrap_err();
        assert!(error.to_string().contains("transcript_styles"), "{error}");
    }

    #[test]
    fn a_short_token_table_is_reported_rather_than_indexed() {
        let mut table = prompt_table();
        table.style_token_ids = Vec::new();
        let error = table.tokens(Some("en"), None).unwrap_err();
        assert!(error.to_string().contains("transcript_style_token_ids"), "{error}");
        let mut table = prompt_table();
        table.language_token_ids = vec![28];
        let error = table.tokens(Some("de"), None).unwrap_err();
        assert!(error.to_string().contains("language_token_ids"), "{error}");
    }

    #[test]
    fn a_region_stops_at_the_models_clip_limit() {
        assert_eq!(region_limit(35.0), 35 * 16_000);
        assert_eq!(region_limit(0.0), 8_000);
        assert_eq!(region_limit(30.0), 480_000);
    }

    #[test]
    fn languages_without_word_spacing_are_known_by_name() {
        let no_space = vec!["ja".to_owned(), "zh".to_owned()];
        assert!(joins_without_space(&no_space, "ja"));
        assert!(joins_without_space(&no_space, "zh"));
        assert!(!joins_without_space(&no_space, "fr"));
        assert!(!joins_without_space(&[], "ja"));
        assert!(!joins_without_space(&no_space, "auto"));
    }

    #[test]
    fn auto_guesses_the_word_spacing_from_the_regions_text() {
        // `auto` decides per region from the decoded text, whatever the
        // language list says; a named language keeps the list's flag.
        assert!(region_no_space(true, false, "こんにちは世界"));
        assert!(region_no_space(true, false, "你好世界"));
        assert!(!region_no_space(true, true, "hallo welt"));
        assert!(!region_no_space(true, false, ""));
        assert!(region_no_space(false, true, "hallo welt"));
        assert!(!region_no_space(false, false, "こんにちは"));
    }

    #[test]
    fn a_transcriptions_words_spell_its_text() {
        let words = || {
            vec![
                Word {
                    start: 0,
                    end: 8,
                    text: "hello".into(),
                },
                Word {
                    start: 8,
                    end: 20,
                    text: "world".into(),
                },
            ]
        };
        // Space-separated: every word carries its leading space, and joining
        // the word texts rebuilds the text (up to the ends' trimming).
        let transcription = Transcription::from_words(words(), false);
        assert_eq!(transcription.text, "hello world");
        let joined = transcription.words.iter().map(|word| word.text.as_str()).collect::<String>();
        assert_eq!(joined.trim(), transcription.text);
        // No word spacing: the words join with nothing, as the text does.
        let transcription = Transcription::from_words(words(), true);
        assert_eq!(transcription.text, "helloworld");
        let joined = transcription.words.iter().map(|word| word.text.as_str()).collect::<String>();
        assert_eq!(joined, transcription.text);
    }
}
