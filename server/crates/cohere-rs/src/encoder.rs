//! The Cohere FastConformer encoder: 8x subsampling, n Conformer blocks, and
//! the two intermediate states the timestamp heads read.
//!
//! The subsampler is three strided convolutions over (frames x mel bins) with a
//! pointwise convolution after each depthwise one, the blocks are macaron
//! Conformer blocks without a per-block output norm, and the final RMSNorm runs
//! after the last block. The taps are the block outputs *before* that norm,
//! which is what the CTC head and the word-boundary head read.

use crate::model::EncoderConfig;
use crate::ops::{self, Attention, AttentionParams, Context, ConvModule, Lookup, SwiGlu, Tensor};
use crate::sys;
use crate::{Error, Result};

/// What the encoder hands to the pipeline.
pub(crate) struct EncoderGraph {
    /// `[d_model, frames, 1]`, after `enc.final_norm`.
    pub output: Tensor,
    /// Output of block `ctc_tap`, before the final norm.
    pub ctc: Tensor,
    /// Output of block `boundary_tap`, before the final norm.
    pub boundary: Tensor,
    /// Encoder frames the mel frames subsampled to.
    pub frames: usize,
}

/// Builds the encoder graph for one clip (batch one).
///
/// `mel` is `[num_mel_bins, frames]`. `ctc_tap` and `boundary_tap` are the
/// 0-based block indices from `ts.ctc.layer` and `ts.boundary.layer`, taken as
/// stored: the reference reads `encoder_hidden_states[layer + 1]`, where index 0
/// is the subsampler output, so the value is the block index and must not be
/// shifted. An index outside the stack is refused at load by `meta::validate`.
pub(crate) unsafe fn build_encoder(
    ctx: Context,
    config: &EncoderConfig,
    weights: Lookup<'_>,
    mel: Tensor,
    ctc_tap: usize,
    boundary_tap: usize,
) -> Result<EncoderGraph> {
    validate(config)?;
    let encoder = Encoder { ctx, config, weights };
    let mut hidden = encoder.pre_encode(mel)?;
    let mut ctc = std::ptr::null_mut();
    let mut boundary = std::ptr::null_mut();
    let mut last = std::ptr::null_mut();
    for layer in 0..config.n_layers {
        hidden = encoder.block(hidden, layer)?;
        if layer == ctc_tap {
            ctc = hidden;
        }
        if layer == boundary_tap {
            boundary = hidden;
        }
        last = hidden;
    }
    // Out-of-stack taps never reach here: meta::validate refuses them at load.
    debug_assert!(!ctc.is_null() && !boundary.is_null(), "tap outside the encoder stack");
    let output = ops::rms_norm(ctx, last, encoder.require("enc.final_norm.weight")?, config.rms_norm_eps);
    Ok(EncoderGraph {
        output,
        ctc,
        boundary,
        frames: (*output).ne[1] as usize,
    })
}

fn validate(config: &EncoderConfig) -> Result<()> {
    if config.n_layers == 0 {
        return Err(Error::InvalidMetadata {
            key: "encoder.n_layers",
            message: "the encoder needs at least one block".into(),
        });
    }
    if config.n_heads == 0 || config.head_dim == 0 || config.n_heads * config.head_dim != config.d_model {
        return Err(Error::InvalidMetadata {
            key: "encoder.head_dim",
            message: format!(
                "{} heads of {} do not make up d_model {}",
                config.n_heads, config.head_dim, config.d_model
            ),
        });
    }
    if config.subsampling_factor == 0
        || config.subsampling_stride == 0
        || config.subsampling_kernel == 0
        || config.num_mel_bins % config.subsampling_factor != 0
    {
        return Err(Error::InvalidMetadata {
            key: "encoder.subsampling_factor",
            message: format!(
                "{} mel bins do not divide by the subsampling factor {}",
                config.num_mel_bins, config.subsampling_factor
            ),
        });
    }
    if config.conv_kernel == 0 || config.conv_kernel % 2 == 0 {
        return Err(Error::InvalidMetadata {
            key: "encoder.conv_kernel",
            message: format!("the depthwise kernel {} has to be odd", config.conv_kernel),
        });
    }
    Ok(())
}

struct Encoder<'a> {
    ctx: Context,
    config: &'a EncoderConfig,
    weights: Lookup<'a>,
}

impl Encoder<'_> {
    fn require(&self, name: &str) -> Result<Tensor> {
        (self.weights)(name).ok_or_else(|| Error::MissingTensor(name.to_owned()))
    }

    /// Biases the model may not store: absent stays null and the ops skip it.
    fn optional(&self, name: &str) -> Tensor {
        (self.weights)(name).unwrap_or(std::ptr::null_mut())
    }

    fn head_norm(&self, name: &str) -> Result<Tensor> {
        if !self.config.qk_norm {
            return Ok(std::ptr::null_mut());
        }
        self.require(name)
    }

    fn swiglu(&self, prefix: &str) -> Result<SwiGlu> {
        Ok(SwiGlu {
            gate: self.require(&format!("{prefix}gate_proj.weight"))?,
            gate_bias: self.optional(&format!("{prefix}gate_proj.bias")),
            up: self.require(&format!("{prefix}up_proj.weight"))?,
            up_bias: self.optional(&format!("{prefix}up_proj.bias")),
            down: self.require(&format!("{prefix}down_proj.weight"))?,
            down_bias: self.optional(&format!("{prefix}down_proj.bias")),
        })
    }

    /// 3x2D convolution, 2x pointwise, then `enc.pre_encode.out` (4096 -> d_model).
    ///
    /// The reference flattens (channel, mel bin) with the bin innermost, which is
    /// what the permutation before the projection produces.
    unsafe fn pre_encode(&self, mel: Tensor) -> Result<Tensor> {
        let ctx = self.ctx;
        let config = self.config;
        let bins = (*mel).ne[0];
        let frames = (*mel).ne[1];
        let stride = config.subsampling_stride as i32;
        let pad = (config.subsampling_kernel as i32 - 1) / 2;
        let conv = |x: Tensor, index: usize, stride: i32, pad: i32| -> Result<Tensor> {
            let name = format!("enc.pre_encode.conv.{index}");
            Ok(ops::conv2d(
                ctx,
                x,
                self.require(&format!("{name}.weight"))?,
                self.optional(&format!("{name}.bias")),
                stride,
                pad,
            ))
        };
        let depthwise = |x: Tensor, index: usize, stride: i32, pad: i32| -> Result<Tensor> {
            let name = format!("enc.pre_encode.conv.{index}");
            Ok(ops::conv2d_depthwise(
                ctx,
                x,
                self.require(&format!("{name}.weight"))?,
                self.optional(&format!("{name}.bias")),
                stride,
                pad,
            ))
        };

        // [bins, frames] -> [bins, frames, 1, 1]: ggml width is the mel axis and
        // height is time, which is the orientation the reference Conv2d sees
        // ([B, 1, time, mel]). The stored kernel ne = [kw, kh, in, out] has kw on
        // ne[0], so ne[0] must be the mel axis or every kernel is applied
        // transposed (verified bit-exactly against the original checkpoint in
        // plans/cohere-transcribe/ctccheck/axes.py).
        let mut x = sys::ggml_reshape_4d(ctx, mel, bins, frames, 1, 1);
        x = conv(x, 0, stride, pad)?;
        x = ops::silu(ctx, x);
        x = depthwise(x, 2, stride, pad)?;
        x = conv(x, 3, 1, 0)?;
        x = ops::silu(ctx, x);
        x = depthwise(x, 5, stride, pad)?;
        x = conv(x, 6, 1, 0)?;
        x = ops::silu(ctx, x);

        // [bins, frames, channels, batch] -> [bins, channels, frames, batch], so
        // the flattened feature index is bin + bins * channel: channel-major with
        // the mel bin fastest, which is the order the reference reshape produces.
        x = sys::ggml_cont(ctx, sys::ggml_permute(ctx, x, 0, 2, 1, 3));
        let features = (*x).ne[0] * (*x).ne[1];
        let frames = (*x).ne[2];
        let batch = (*x).ne[3];
        let x = sys::ggml_reshape_3d(ctx, x, features, frames, batch);

        let weight = self.require("enc.pre_encode.out.weight")?;
        if (*weight).ne[0] != features {
            return Err(Error::UnsupportedTensor {
                name: "enc.pre_encode.out.weight".into(),
                message: format!(
                    "expects {} subsampled features, the convolutions produce {}",
                    (*weight).ne[0],
                    features
                ),
            });
        }
        Ok(ops::linear(ctx, x, weight, self.optional("enc.pre_encode.out.bias")))
    }

    /// feed-forward, attention, convolution, feed-forward, all pre-RMSNorm.
    unsafe fn block(&self, x: Tensor, layer: usize) -> Result<Tensor> {
        let ctx = self.ctx;
        let config = self.config;
        let name = |suffix: &str| format!("enc.blocks.{layer}.{suffix}");

        let x = ops::macaron(
            ctx,
            x,
            self.require(&name("norm_ff1.weight"))?,
            config.rms_norm_eps,
            &self.swiglu(&name("ff1."))?,
            config.ffn_residual_scale,
        );

        let attention = Attention {
            q: self.require(&name("attn.linear_q.weight"))?,
            k: self.require(&name("attn.linear_k.weight"))?,
            v: self.require(&name("attn.linear_v.weight"))?,
            out: self.require(&name("attn.linear_out.weight"))?,
            out_bias: self.optional(&name("attn.linear_out.bias")),
            q_norm: self.head_norm(&name("attn.q_norm.weight"))?,
            k_norm: self.head_norm(&name("attn.k_norm.weight"))?,
        };
        let params = AttentionParams {
            heads: config.n_heads as i64,
            head_dim: config.head_dim as i64,
            rope_theta: config.rope_theta,
            eps: config.rms_norm_eps,
        };
        let x = ops::attention_block(ctx, x, self.require(&name("norm_attn.weight"))?, &params, &attention);

        let conv = ConvModule {
            pointwise1: self.require(&name("conv.pointwise1.weight"))?,
            pointwise1_bias: self.optional(&name("conv.pointwise1.bias")),
            depthwise: self.require(&name("conv.depthwise.weight"))?,
            depthwise_bias: self.optional(&name("conv.depthwise.bias")),
            norm_weight: self.require(&name("conv.bn.weight"))?,
            norm_bias: self.require(&name("conv.bn.bias"))?,
            running_mean: self.require(&name("conv.bn.running_mean"))?,
            running_var: self.require(&name("conv.bn.running_var"))?,
            pointwise2: self.require(&name("conv.pointwise2.weight"))?,
            pointwise2_bias: self.optional(&name("conv.pointwise2.bias")),
        };
        let x = ops::conv_block(
            ctx,
            x,
            self.require(&name("norm_conv.weight"))?,
            config.rms_norm_eps,
            &conv,
            config.conv_bn_eps,
        );

        Ok(ops::macaron(
            ctx,
            x,
            self.require(&name("norm_ff2.weight"))?,
            config.rms_norm_eps,
            &self.swiglu(&name("ff2."))?,
            config.ffn_residual_scale,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::tests::{finite, noise, shape, Device, Graph, Init, Weights};

    /// Small enough to run in a test, shaped like the real model.
    fn mini_config() -> EncoderConfig {
        EncoderConfig {
            d_model: 16,
            n_layers: 3,
            n_heads: 2,
            head_dim: 8,
            d_ff: 24,
            conv_kernel: 9,
            subsampling_channels: 8,
            subsampling_factor: 8,
            subsampling_kernel: 3,
            subsampling_stride: 2,
            mlp_bias: true,
            attention_bias: false,
            attention_output_bias: true,
            qk_norm: true,
            ffn_residual_scale: 0.5,
            rms_norm_eps: 2.441_406_25e-10,
            conv_bn_eps: 1e-5,
            rope_theta: 10_000.0,
            num_mel_bins: 16,
        }
    }

    /// Every tensor the encoder asks for, with the shapes the GGUF stores.
    fn mini_weights(weights: &mut Weights, config: &EncoderConfig) {
        let d = config.d_model as i64;
        let ff = config.d_ff as i64;
        let head = (config.n_heads * config.head_dim) as i64;
        let kernel = config.subsampling_kernel as i64;
        let channels = config.subsampling_channels as i64;
        let bins = (config.num_mel_bins / config.subsampling_factor) as i64;

        weights.add("enc.pre_encode.conv.0.weight", &[kernel, kernel, 1, channels], Init::Noise);
        weights.add("enc.pre_encode.conv.0.bias", &[channels], Init::Noise);
        for index in [2, 5] {
            weights.add(
                &format!("enc.pre_encode.conv.{index}.weight"),
                &[kernel, kernel, 1, channels],
                Init::Noise,
            );
            weights.add(&format!("enc.pre_encode.conv.{index}.bias"), &[channels], Init::Noise);
        }
        for index in [3, 6] {
            weights.add(
                &format!("enc.pre_encode.conv.{index}.weight"),
                &[1, 1, channels, channels],
                Init::Noise,
            );
            weights.add(&format!("enc.pre_encode.conv.{index}.bias"), &[channels], Init::Noise);
        }
        weights.add("enc.pre_encode.out.weight", &[bins * channels, d], Init::Noise);
        weights.add("enc.pre_encode.out.bias", &[d], Init::Noise);

        for layer in 0..config.n_layers {
            let name = |suffix: &str| format!("enc.blocks.{layer}.{suffix}");
            weights.add(&name("norm_ff1.weight"), &[d], Init::One);
            weights.add(&name("norm_ff2.weight"), &[d], Init::One);
            weights.add(&name("norm_attn.weight"), &[d], Init::One);
            weights.add(&name("norm_conv.weight"), &[d], Init::One);
            for prefix in ["ff1.", "ff2."] {
                weights.add(&name(&format!("{prefix}gate_proj.weight")), &[d, ff], Init::Noise);
                weights.add(&name(&format!("{prefix}gate_proj.bias")), &[ff], Init::Noise);
                weights.add(&name(&format!("{prefix}up_proj.weight")), &[d, ff], Init::Noise);
                weights.add(&name(&format!("{prefix}up_proj.bias")), &[ff], Init::Noise);
                weights.add(&name(&format!("{prefix}down_proj.weight")), &[ff, d], Init::Noise);
                weights.add(&name(&format!("{prefix}down_proj.bias")), &[d], Init::Noise);
            }
            for projection in ["linear_q", "linear_k", "linear_v", "linear_out"] {
                weights.add(&name(&format!("attn.{projection}.weight")), &[d, head], Init::Noise);
            }
            weights.add(&name("attn.linear_out.bias"), &[d], Init::Noise);
            weights.add(&name("attn.q_norm.weight"), &[config.head_dim as i64], Init::One);
            weights.add(&name("attn.k_norm.weight"), &[config.head_dim as i64], Init::One);

            weights.add(&name("conv.pointwise1.weight"), &[d, 2 * d], Init::Noise);
            weights.add(&name("conv.pointwise1.bias"), &[2 * d], Init::Noise);
            weights.add(
                &name("conv.depthwise.weight"),
                &[config.conv_kernel as i64, 1, d],
                Init::Noise,
            );
            weights.add(&name("conv.depthwise.bias"), &[d], Init::Noise);
            weights.add(&name("conv.bn.weight"), &[d], Init::One);
            weights.add(&name("conv.bn.bias"), &[d], Init::Noise);
            weights.add(&name("conv.bn.running_mean"), &[d], Init::Noise);
            weights.add(&name("conv.bn.running_var"), &[d], Init::Positive);
            weights.add(&name("conv.pointwise2.weight"), &[d, d], Init::Noise);
            weights.add(&name("conv.pointwise2.bias"), &[d], Init::Noise);
        }
        weights.add("enc.final_norm.weight", &[d], Init::One);
    }

    fn graph_for<'a>(device: &'a Device, config: &'a EncoderConfig) -> (Weights<'a>, Graph<'a>) {
        let mut weights = Weights::new(device);
        mini_weights(&mut weights, config);
        weights.seal();
        (weights, Graph::new(device))
    }

    #[test]
    fn subsampling_compresses_frames_and_mel_bins_by_eight() {
        let device = Device::new();
        let config = mini_config();
        let (weights, mut graph) = graph_for(&device, &config);
        let lookup = weights.lookup();
        let mel_frames = 64i64;
        let mel = graph.input(
            &[config.num_mel_bins as i64, mel_frames],
            noise((config.num_mel_bins as i64 * mel_frames) as usize, 21),
        );
        let encoder = Encoder {
            ctx: graph.ctx,
            config: &config,
            weights: &lookup,
        };
        let pre_encoded = unsafe { encoder.pre_encode(mel).unwrap() };

        graph.output(pre_encoded);
        graph.compute().unwrap();
        assert_eq!(shape(pre_encoded), vec![config.d_model as i64, 8, 1, 1]);
        finite(&graph.read(pre_encoded));
    }

    #[test]
    fn encoder_output_and_taps_are_finite() {
        let device = Device::new();
        let config = mini_config();
        let (weights, mut graph) = graph_for(&device, &config);
        let lookup = weights.lookup();
        let mel_frames = 64i64;
        let mel = graph.input(
            &[config.num_mel_bins as i64, mel_frames],
            noise((config.num_mel_bins as i64 * mel_frames) as usize, 23),
        );
        let (ctc_tap, boundary_tap) = (1, 2);
        let encoder = unsafe { build_encoder(graph.ctx, &config, &lookup, mel, ctc_tap, boundary_tap).unwrap() };

        assert_eq!(encoder.frames, 8);
        for tensor in [encoder.output, encoder.ctc, encoder.boundary] {
            assert_eq!(shape(tensor), vec![config.d_model as i64, 8, 1, 1]);
            graph.output(tensor);
        }
        graph.compute().unwrap();

        let output = graph.read(encoder.output);
        let ctc = graph.read(encoder.ctc);
        let boundary = graph.read(encoder.boundary);
        finite(&output);
        finite(&ctc);
        finite(&boundary);
        // Three different states: the taps are not the final norm, and the two
        // taps are different blocks.
        assert_ne!(ctc, boundary);
        assert_ne!(ctc, output);
        assert_ne!(boundary, output);
        // The taps read the block output before `enc.final_norm`, so they still
        // carry the channel-wise scale of the residual stream.
        assert!(output.iter().any(|value| value.abs() > 1e-6));
    }

    #[test]
    fn a_missing_tensor_is_reported_by_name() {
        let device = Device::new();
        let config = mini_config();
        let (weights, mut graph) = graph_for(&device, &config);
        let missing = "enc.blocks.1.conv.bn.running_var";
        let inner = weights.lookup();
        let lookup = |name: &str| if name == missing { None } else { inner(name) };
        let mel = graph.input(&[config.num_mel_bins as i64, 32], noise(16 * 32, 27));

        let built = unsafe { build_encoder(graph.ctx, &config, &lookup, mel, 0, 1) };
        match built {
            Err(Error::MissingTensor(name)) => assert_eq!(name, missing),
            Ok(_) => panic!("the graph was built without {missing}"),
            Err(error) => panic!("unexpected error: {error}"),
        }
    }
}
