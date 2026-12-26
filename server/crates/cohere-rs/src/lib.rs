//! Native Cohere Transcribe (`cohere_v2`) inference built on the shared GGML runtime.
//!
//! One GGUF file carries everything: a FastConformer encoder, a GQA decoder, a
//! CTC head and a word-boundary head, plus the mel filterbank, the BPE tokenizer
//! and the prompt table. Nothing about the model is hardcoded here — the numbers
//! come from `stt.cohere_v2.*` in the file, so a re-quant or a fine-tune of the
//! same converter is the same model to this crate.

mod align;
mod boundary;
mod decoder;
mod encoder;
mod load;
mod mel;
mod meta;
mod model;
mod ops;
mod placement;
mod runtime;
mod segment;
mod tokenizer;

pub use ggml_rs_sys as sys;
pub use mel::{MelConfig, MelFrontend};
pub use model::{LongFormTranscription, Model, ModelInfo, Transcription, Word};
pub use tokenizer::Tokenizer;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model path contains an interior NUL")]
    InvalidPath,
    #[error("failed to load GGUF model: {0}")]
    Load(String),
    #[error("missing GGUF metadata key: {0}")]
    MissingMetadata(&'static str),
    #[error("invalid GGUF metadata {key}: {message}")]
    InvalidMetadata { key: &'static str, message: String },
    #[error("unsupported model architecture {0:?}; expected cohere_v2")]
    UnsupportedArchitecture(String),
    #[error("model is missing required tensor {0}")]
    MissingTensor(String),
    #[error("unsupported model tensor {name}: {message}")]
    UnsupportedTensor { name: String, message: String },
    #[error("unsupported transcription language {0:?}")]
    UnsupportedLanguage(String),
    #[error("GGML operation failed: {0}")]
    Ggml(&'static str),
    /// A backend refused a graph or failed to compute it: the device's fault
    /// rather than the model's or the request's, so a caller can retry on the CPU.
    #[error("GGML backend failed: {0}")]
    Backend(&'static str),
    #[error("VAD failed")]
    Vad(#[from] vad_rs::Error),
    #[error("transcription aborted")]
    Aborted,
}

pub type Result<T> = std::result::Result<T, Error>;

/// Confirms that the shared GGML backend registry is available.
pub fn backend_device_count() -> usize {
    unsafe { sys::ggml_backend_dev_count() }
}

#[cfg(test)]
mod tests {
    #[test]
    fn shares_the_ggml_runtime() {
        let _ = super::backend_device_count();
    }
}
