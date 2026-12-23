//! Log-mel front end.
//!
//! Cohere's conversion stores both the Slaney filterbank and the analysis window
//! as tensors (`frontend.mel_filterbank`, `frontend.window`), so this module
//! builds no filterbank of its own: it pre-emphasises the audio, frames it,
//! applies the stored window, runs the FFT, projects with the stored filterbank
//! and normalises with the epsilons the file provides. There is no dither: the
//! reference draws it for numerical parity only, and `stt.frontend.dither` is
//! zero in every conversion.

use std::sync::Arc;

use rayon::prelude::*;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub num_mel_bins: usize,
    /// `stt.frontend.pre_emphasis`: the first-order high pass the reference runs
    /// over the waveform before framing. `0.0` switches it off.
    pub pre_emphasis: f32,
}

impl Default for MelConfig {
    /// The values every cohere_v2 conversion carries; the loader overrides them
    /// from the GGUF and rejects a file whose front end this code cannot run.
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            num_mel_bins: 128,
            pre_emphasis: 0.97,
        }
    }
}

impl MelConfig {
    pub(crate) fn num_freq(&self) -> usize {
        self.n_fft / 2 + 1
    }
}

/// The first-order high pass the reference runs over the whole waveform before
/// framing: `y[0] = x[0]` and `y[n] = x[n] - coeff · x[n-1]`, the identity for
/// `coeff == 0`. Skipping it tilts the spectrum by up to 20 dB towards the low
/// bins, which costs the encoder more than the decoder's tolerance hides.
fn pre_emphasise(samples: &[f32], coeff: f32) -> Vec<f32> {
    if coeff == 0.0 {
        return samples.to_vec();
    }
    let mut out = samples.to_vec();
    for index in 1..out.len() {
        out[index] -= coeff * samples[index - 1];
    }
    out
}

pub struct MelFrontend {
    config: MelConfig,
    /// The stored window, zero-padded to `n_fft` the way the reference STFT pads it.
    window: Vec<f32>,
    /// `frontend.mel_filterbank`, `num_mel_bins` rows of `num_freq` weights.
    filterbank: Vec<f32>,
    log_zero_guard: f32,
    normalize_eps: f32,
    pre_emphasis: f32,
    fft: Arc<dyn Fft<f32>>,
}

impl MelFrontend {
    /// Builds the front end from the two GGUF tensors and the loader's epsilons.
    pub(crate) fn from_tensors(
        config: MelConfig,
        window: &[f32],
        filterbank: &[f32],
        log_zero_guard: f32,
        normalize_eps: f32,
    ) -> Result<Self> {
        if config.n_fft < 2
            || !config.n_fft.is_power_of_two()
            || config.win_length == 0
            || config.win_length > config.n_fft
            || config.hop_length == 0
            || config.num_mel_bins == 0
            || !(0.0..1.0).contains(&config.pre_emphasis)
        {
            return Err(Error::InvalidMetadata {
                key: "stt.cohere_v2.frontend",
                message: format!(
                    "cannot run n_fft {} with win_length {} and hop_length {}",
                    config.n_fft, config.win_length, config.hop_length
                ),
            });
        }
        if window.len() != config.win_length {
            return Err(Error::InvalidMetadata {
                key: "frontend.window",
                message: format!("{} values, the front end needs {}", window.len(), config.win_length),
            });
        }
        let num_freq = config.num_freq();
        if filterbank.len() != config.num_mel_bins * num_freq {
            return Err(Error::InvalidMetadata {
                key: "frontend.mel_filterbank",
                message: format!(
                    "{} values, {} mel bins of {} frequencies need {}",
                    filterbank.len(),
                    config.num_mel_bins,
                    num_freq,
                    config.num_mel_bins * num_freq
                ),
            });
        }
        if !(log_zero_guard > 0.0) || !(normalize_eps > 0.0) {
            return Err(Error::InvalidMetadata {
                key: "stt.cohere_v2.frontend",
                message: format!("log_zero_guard {log_zero_guard} and normalize_eps {normalize_eps} must be positive"),
            });
        }
        let offset = (config.n_fft - config.win_length) / 2;
        let mut padded = vec![0.0f32; config.n_fft];
        padded[offset..offset + config.win_length].copy_from_slice(window);
        let fft = FftPlanner::<f32>::new().plan_fft_forward(config.n_fft);
        Ok(Self {
            config,
            window: padded,
            filterbank: filterbank.to_vec(),
            log_zero_guard,
            normalize_eps,
            pre_emphasis: config.pre_emphasis,
            fft,
        })
    }

    pub fn config(&self) -> &MelConfig {
        &self.config
    }

    pub fn num_mel_bins(&self) -> usize {
        self.config.num_mel_bins
    }

    /// Frames the input produces. `n_fft / 2` zeros are padded on both sides, so
    /// a frame starts every hop and the last one starts at `samples / hop`.
    pub fn frame_count(&self, samples: usize) -> usize {
        samples / self.config.hop_length + 1
    }

    /// Log-mel features without the per-bin normalisation, row-major
    /// `[frames][num_mel_bins]`.
    pub(crate) fn log_mel(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let config = self.config;
        let frames = self.frame_count(samples.len());
        let num_freq = config.num_freq();
        let pad = config.n_fft / 2;
        let samples = pre_emphasise(samples, self.pre_emphasis);
        // Center padding with zeros: `pad_mode = "constant"` in the conversion.
        let mut padded = vec![0.0f32; samples.len() + 2 * pad];
        padded[pad..pad + samples.len()].copy_from_slice(&samples);
        let mut output = vec![0.0f32; frames * config.num_mel_bins];
        output.par_chunks_mut(config.num_mel_bins).enumerate().for_each_init(
            || (vec![Complex32::default(); config.n_fft], vec![0.0f32; num_freq]),
            |(frame, power), (index, row)| {
                let start = index * config.hop_length;
                for (value, (sample, window)) in frame
                    .iter_mut()
                    .zip(padded[start..start + config.n_fft].iter().zip(self.window.iter()))
                {
                    *value = Complex32::new(sample * window, 0.0);
                }
                self.fft.process(frame);
                for (power, value) in power.iter_mut().zip(frame.iter()) {
                    *power = value.norm_sqr();
                }
                for (mel, weights) in row.iter_mut().zip(self.filterbank.chunks_exact(num_freq)) {
                    let energy = weights
                        .iter()
                        .zip(power.iter())
                        .map(|(weight, value)| weight * value)
                        .sum::<f32>();
                    *mel = energy.max(self.log_zero_guard).ln();
                }
            },
        );
        Ok(output)
    }

    /// Per-bin normalisation over time, `normalize = "per_feature"`: sample
    /// variance with Bessel correction, epsilon added to the deviation.
    fn normalize(&self, features: &mut [f32], frames: usize) {
        let mels = self.config.num_mel_bins;
        let denominator = frames.saturating_sub(1).max(1) as f64;
        for mel in 0..mels {
            let column = features.iter().skip(mel).step_by(mels);
            let (mut sum, mut sum_of_squares, mut count) = (0.0f64, 0.0f64, 0usize);
            for value in column {
                sum += f64::from(*value);
                sum_of_squares += f64::from(*value) * f64::from(*value);
                count += 1;
            }
            let mean = sum / count as f64;
            let variance = ((sum_of_squares / count as f64) - mean * mean).max(0.0) * count as f64 / denominator;
            let scale = 1.0 / (variance.sqrt() as f32 + self.normalize_eps);
            let mean = mean as f32;
            for value in features.iter_mut().skip(mel).step_by(mels) {
                *value = (*value - mean) * scale;
            }
        }
    }

    /// Log-mel features for `samples`, one row of `num_mel_bins` per frame.
    pub fn compute(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let frames = self.frame_count(samples.len());
        let mut features = self.log_mel(samples)?;
        self.normalize(&mut features, frames);
        Ok(features)
    }
}

/// Computes log-mel features for `samples`, one row of `num_mel_bins` per frame.
pub fn mel_spectrogram(frontend: &MelFrontend, samples: &[f32]) -> Result<Vec<f32>> {
    frontend.compute(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Symmetric Hann of `win_length`, the window the conversion stores.
    fn hann(win_length: usize) -> Vec<f32> {
        (0..win_length)
            .map(|index| {
                let angle = 2.0 * std::f64::consts::PI * index as f64 / (win_length - 1) as f64;
                (0.5 - 0.5 * angle.cos()) as f32
            })
            .collect()
    }

    /// Slaney mel scale, the filterbank the conversion stores.
    fn slaney_filterbank(config: MelConfig) -> Vec<f32> {
        const F_SP: f64 = 200.0 / 3.0;
        const MIN_LOG_HZ: f64 = 1000.0;
        fn log_step() -> f64 {
            (6.4f64).ln() / 27.0
        }
        fn hz_to_mel(hz: f64) -> f64 {
            if hz < MIN_LOG_HZ {
                hz / F_SP
            } else {
                MIN_LOG_HZ / F_SP + (hz / MIN_LOG_HZ).ln() / log_step()
            }
        }
        fn mel_to_hz(mel: f64) -> f64 {
            let min_log_mel = MIN_LOG_HZ / F_SP;
            if mel < min_log_mel {
                mel * F_SP
            } else {
                MIN_LOG_HZ * ((mel - min_log_mel) * log_step()).exp()
            }
        }
        let f_max = f64::from(config.sample_rate) / 2.0;
        let (low, high) = (hz_to_mel(0.0), hz_to_mel(f_max));
        let bounds = (0..config.num_mel_bins + 2)
            .map(|index| mel_to_hz(low + (high - low) * index as f64 / (config.num_mel_bins + 1) as f64))
            .collect::<Vec<_>>();
        let mut filterbank = vec![0.0f32; config.num_mel_bins * config.num_freq()];
        for mel in 0..config.num_mel_bins {
            let (left, center, right) = (bounds[mel], bounds[mel + 1], bounds[mel + 2]);
            let scale = 2.0 / (right - left);
            for bin in 0..config.num_freq() {
                let hz = f64::from(config.sample_rate) * bin as f64 / config.n_fft as f64;
                let lower = (hz - left) / (center - left);
                let upper = (right - hz) / (right - center);
                filterbank[mel * config.num_freq() + bin] = (lower.min(upper).max(0.0) * scale) as f32;
            }
        }
        filterbank
    }

    #[test]
    fn pre_emphasis_differences_the_waveform() {
        // A constant signal is what the high pass takes away: only its first
        // sample survives, every later one keeps `1 - coeff` of nothing.
        let flattened = pre_emphasise(&[1.0, 1.0, 1.0, 1.0], 0.97);
        assert_eq!(flattened[0], 1.0);
        for value in &flattened[1..] {
            assert!((value - 0.03).abs() < 1e-6, "{value} is not the remainder of a constant");
        }
        // A ramp keeps its slope: consecutive differences are 1.
        assert_eq!(pre_emphasise(&[0.0, 1.0, 2.0], 1.0), [0.0, 1.0, 1.0]);
        // Without a coefficient the waveform passes through untouched.
        assert_eq!(pre_emphasise(&[0.25, -0.5], 0.0), [0.25, -0.5]);

        // And the front end applies it: the same tone reaches the mel bins some
        // three nats quieter once the flat part of it is gone.
        let plain = MelConfig {
            pre_emphasis: 0.0,
            ..MelConfig::default()
        };
        let unshaped =
            MelFrontend::from_tensors(plain, &hann(plain.win_length), &slaney_filterbank(plain), 5.96e-8, 1.0e-5).unwrap();
        let shaped = frontend();
        let tone = vec![0.5f32; 3_200];
        let before = unshaped.log_mel(&tone).unwrap();
        let after = shaped.log_mel(&tone).unwrap();
        let mels = shaped.num_mel_bins();
        let late = 2 * shaped.frame_count(tone.len()) / 3 * mels;
        assert!(
            before[late] - after[late] > 3.0,
            "the shaped front end still sees {} against {}",
            after[late],
            before[late]
        );
    }

    fn frontend() -> MelFrontend {
        let config = MelConfig::default();
        MelFrontend::from_tensors(config, &hann(config.win_length), &slaney_filterbank(config), 5.96e-8, 1.0e-5).unwrap()
    }

    fn tone(frequency: f64, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|index| (2.0 * std::f64::consts::PI * frequency * index as f64 / 16_000.0).sin() as f32 * 0.5)
            .collect()
    }

    #[test]
    fn frames_follow_the_reference_framing() {
        let frontend = frontend();
        assert_eq!(frontend.frame_count(0), 1);
        assert_eq!(frontend.frame_count(15_999), 100);
        assert_eq!(frontend.frame_count(16_000), 101);
    }

    #[test]
    fn a_440_hz_tone_peaks_in_the_expected_mel_bin() {
        let frontend = frontend();
        let samples = tone(440.0, 16_000);
        let features = frontend.log_mel(&samples).unwrap();
        assert_eq!(features.len(), 101 * 128);
        let frame = &features[50 * 128..51 * 128];
        let peak = (0..128).max_by(|a, b| frame[*a].total_cmp(&frame[*b])).unwrap();
        // 440 Hz sits at mel 6.6 of 45.24, which is bin 18 of 128.
        assert_eq!(peak, 18);
        assert!(frame[18] > frame[17] && frame[18] > frame[19]);
        assert!(features.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn normalization_standardizes_every_mel_bin_over_time() {
        let frontend = frontend();
        let features = frontend.compute(&tone(440.0, 16_000)).unwrap();
        for mel in 0..128 {
            let column = features.iter().skip(mel).step_by(128).copied().collect::<Vec<_>>();
            let mean = column.iter().sum::<f32>() / column.len() as f32;
            let variance = column.iter().map(|value| (value - mean) * (value - mean)).sum::<f32>() / column.len() as f32;
            assert!(mean.abs() < 1.0e-4, "mel {mel} keeps mean {mean}");
            assert!(
                variance.sqrt() > 0.9 && variance.sqrt() < 1.1,
                "mel {mel} keeps std {}",
                variance.sqrt()
            );
        }
    }

    #[test]
    fn rejects_a_filterbank_or_window_the_front_end_cannot_use() {
        let config = MelConfig::default();
        let window = hann(config.win_length);
        let filterbank = slaney_filterbank(config);
        let error = MelFrontend::from_tensors(config, &window, &filterbank[..100], 5.96e-8, 1.0e-5)
            .err()
            .expect("front end rejected");
        assert!(error.to_string().contains("frontend.mel_filterbank"), "{error}");
        let error = MelFrontend::from_tensors(config, &window[..399], &filterbank, 5.96e-8, 1.0e-5)
            .err()
            .expect("front end rejected");
        assert!(error.to_string().contains("frontend.window"), "{error}");
        let error = MelFrontend::from_tensors(config, &window, &filterbank, 0.0, 1.0e-5)
            .err()
            .expect("front end rejected");
        assert!(error.to_string().contains("log_zero_guard"), "{error}");
    }
}
