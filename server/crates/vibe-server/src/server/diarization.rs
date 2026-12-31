#[derive(Debug, Clone, serde::Serialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub speaker_id: usize,
}

#[cfg(feature = "diarize")]
pub fn diarize(model_path: &str, samples: &[f32], no_gpu: bool) -> Vec<Segment> {
    // A session loaded on the CPU stays off the GPU here too; Windows/aarch64
    // forces diarization onto the CPU even when Cohere is allowed its hybrid GPU.
    let no_gpu = crate::runtime_policy::no_gpu(no_gpu, false);
    match nemotron_diarize_rs::Diarizer::new_with(model_path, !no_gpu).and_then(|mut diarizer| diarizer.diarize_samples(samples))
    {
        Ok(segments) => segments
            .into_iter()
            .map(|segment| Segment {
                start: segment.start,
                end: segment.end,
                speaker_id: segment.speaker_id,
            })
            .collect(),
        Err(err) => {
            tracing::warn!("diarization failed, skipping speakers: {err}");
            Vec::new()
        }
    }
}

#[cfg(not(feature = "diarize"))]
pub fn diarize(model_path: &str, _samples: &[f32], _no_gpu: bool) -> Vec<Segment> {
    tracing::warn!("diarization support is not enabled, skipping model: {model_path}");
    Vec::new()
}

#[cfg(all(test, feature = "diarize"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs VIBE_TEST_DIARIZATION_MODEL and VIBE_TEST_AUDIO"]
    fn real_diarization_uses_the_platform_cpu_policy() {
        let model = std::env::var("VIBE_TEST_DIARIZATION_MODEL").expect("set VIBE_TEST_DIARIZATION_MODEL");
        let audio = std::env::var("VIBE_TEST_AUDIO").expect("set VIBE_TEST_AUDIO");
        if cfg!(all(windows, target_arch = "aarch64")) {
            assert!(crate::runtime_policy::no_gpu(false, false));
        }
        let _ = tracing_subscriber::fmt().with_env_filter("debug").try_init();
        let samples = crate::audio::read_file_with_options(audio, Default::default()).unwrap();
        let segments = diarize(&model, &samples, false);
        assert!(!segments.is_empty(), "the hardware fixture should produce a speaker segment");
    }
}
