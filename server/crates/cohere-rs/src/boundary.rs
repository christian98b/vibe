//! The word-boundary timestamp head: the graph builder over `ts.boundary.*`.
//!
//! The head refines the coarse CTC grid of [`crate::align`] onto the 10 ms
//! subframe grid: a convolution over the mel frames plus the projected encoder
//! tap and the subframe embedding, then one dilated conv block per
//! `ts.boundary.dilations` entry, then a two-class classifier read back raw:
//! class 0 scores a word starting at the frame, class 1 a word ending there.
//!
//! Every shape and hyperparameter comes from the file: the block kernel from
//! `ts.boundary.kernel_size`, the mel projection kernel from
//! `ts.boundary.mel_proj_kernel`, and the GroupNorm group count and epsilon
//! from `ts.boundary.group_norm_groups` / `ts.boundary.group_norm_eps`.

use crate::align::{add_row_bias, matrix, Context, Tensor};
use crate::model::TimestampConfig;
use crate::{sys, Error, Result};

/// The four dilated convolution blocks of the head, one entry per
/// `ts.boundary.dilations` element.
pub(crate) struct BoundaryBlock {
    norm_weight: Tensor,
    norm_bias: Tensor,
    conv_weight: Tensor,
    conv_bias: Tensor,
    pointwise_weight: Tensor,
    pointwise_bias: Tensor,
}

/// `ts.boundary.*` resolved once per load. The loader keeps ownership of the
/// weights; this only holds the pointers for the graph builder.
pub(crate) struct BoundaryWeights {
    enc_proj: Tensor,
    enc_proj_bias: Tensor,
    subframe_emb: Tensor,
    mel_proj: Tensor,
    mel_proj_bias: Tensor,
    blocks: Vec<BoundaryBlock>,
    classifier: Tensor,
    classifier_bias: Tensor,
}

impl BoundaryWeights {
    /// Resolves the head through the loader's tensor table, in the naming scheme
    /// of `cohere_v2` (`ts.boundary.*`).
    pub(crate) fn resolve(mut tensor: impl FnMut(&str) -> Result<Tensor>, ts: &TimestampConfig) -> Result<Self> {
        let mut blocks = Vec::with_capacity(ts.boundary_dilations.len().max(1));
        for index in 0..ts.boundary_dilations.len().max(1) {
            let name = |suffix: &str| format!("ts.boundary.blocks.{index}.{suffix}");
            blocks.push(BoundaryBlock {
                norm_weight: tensor(&name("norm.weight"))?,
                norm_bias: tensor(&name("norm.bias"))?,
                conv_weight: tensor(&name("conv.weight"))?,
                conv_bias: tensor(&name("conv.bias"))?,
                pointwise_weight: tensor(&name("pw.weight"))?,
                pointwise_bias: tensor(&name("pw.bias"))?,
            });
        }
        Ok(Self {
            enc_proj: tensor("ts.boundary.enc_proj.weight")?,
            enc_proj_bias: tensor("ts.boundary.enc_proj.bias")?,
            subframe_emb: tensor("ts.boundary.subframe_emb")?,
            mel_proj: tensor("ts.boundary.mel_proj.weight")?,
            mel_proj_bias: tensor("ts.boundary.mel_proj.bias")?,
            blocks,
            classifier: tensor("ts.boundary.classifier.weight")?,
            classifier_bias: tensor("ts.boundary.classifier.bias")?,
        })
    }
}

/// Adds a bias along the second axis of a `(*, columns)` tensor.
unsafe fn add_column_bias(ctx: Context, x: Tensor, bias: Tensor, columns: i64) -> Tensor {
    sys::ggml_add(ctx, x, sys::ggml_reshape_3d(ctx, bias, 1, columns, 1))
}

/// Cuts or zero-pads the time axis of a `(rows, time)` tensor to `columns` columns.
unsafe fn fit_columns(ctx: Context, x: Tensor, columns: i64) -> Tensor {
    let have = (*x).ne[1];
    if have >= columns {
        sys::ggml_view_2d(ctx, x, (*x).ne[0], columns, (*x).nb[1], 0)
    } else {
        sys::ggml_pad(ctx, x, 0, (columns - have) as i32, 0, 0)
    }
}

/// GroupNorm over the `(channels, time)` layout with the file's group count and
/// epsilon, plus its affine.
unsafe fn group_norm(ctx: Context, x: Tensor, weight: Tensor, bias: Tensor, channels: i64, groups: i32, eps: f32) -> Tensor {
    let normalized = sys::ggml_group_norm(ctx, x, groups, eps);
    let scaled = sys::ggml_mul(ctx, normalized, sys::ggml_reshape_2d(ctx, weight, channels, 1));
    sys::ggml_add(ctx, scaled, sys::ggml_reshape_2d(ctx, bias, channels, 1))
}

/// Convolution over time with dilation, `(channels, time)` in and out.
///
/// The file stores `ts.boundary.blocks.N.conv.weight` as `[taps, in, out]` with
/// every input feeding every output — a plain `Conv1d`, not a depthwise one —
/// so each tap is a matrix product with one shifted window.
unsafe fn conv1d(ctx: Context, x: Tensor, weight: Tensor, bias: Tensor, channels: i64, dilation: i32) -> Result<Tensor> {
    let (kernel, inputs, outputs) = ((*weight).ne[0], (*weight).ne[1], (*weight).ne[2]);
    if kernel <= 0 || inputs != channels || outputs <= 0 {
        return Err(Error::UnsupportedTensor {
            name: "ts.boundary.blocks.N.conv.weight".into(),
            message: format!("{kernel} taps, {inputs} in and {outputs} out, expected {channels} in"),
        });
    }
    // `[taps, in, out]` with taps fastest is permuted once into a dense
    // `[in, out, taps]`: a view always sets nb[0] to the element size, so a tap
    // reads as an `[in, out]` matrix only once the input axis is the contiguous
    // one. The permute arguments follow the crate's convention, dst
    // ne[axis_i] = src ne[i] (as in `ops::conv1d_depthwise`), so source axis 0
    // (taps) lands on destination axis 2 and each tap is `in * out` contiguous
    // elements.
    let weight = sys::ggml_cont(ctx, sys::ggml_permute(ctx, weight, 2, 0, 1, 3));
    let time = (*x).ne[1];
    let pad = ((kernel - 1) * dilation as i64) / 2;
    let mut padded = x;
    if pad > 0 {
        let edge = sys::ggml_fill(
            ctx,
            sys::ggml_new_tensor_2d(ctx, sys::ggml_type_GGML_TYPE_F32, channels, pad),
            0.0,
        );
        padded = sys::ggml_concat(ctx, edge, x, 1);
        padded = sys::ggml_concat(ctx, padded, edge, 1);
    }
    let mut output: Tensor = std::ptr::null_mut();
    for tap in 0..kernel {
        let shift = tap as i64 * dilation as i64;
        let window = sys::ggml_view_2d(ctx, padded, channels, time, (*padded).nb[1], shift as usize * (*padded).nb[1]);
        // One tap of the dense `[in, out, taps]` weight: `in * out` elements from
        // `tap * nb[2]`, the input rows `nb[1]` apart.
        let slice = sys::ggml_view_3d(
            ctx,
            weight,
            inputs,
            outputs,
            1,
            (*weight).nb[1],
            (*weight).nb[2],
            tap as usize * (*weight).nb[2],
        );
        let term = sys::ggml_mul_mat(ctx, slice, window);
        output = if output.is_null() {
            term
        } else {
            sys::ggml_add(ctx, output, term)
        };
    }
    Ok(add_row_bias(ctx, output, bias, outputs))
}

/// Builds the word-boundary head and returns its raw two-class logits as a
/// `(2, subframes)` `f32` tensor, `subsampling_factor` frames per encoder
/// frame: class 0 scores a word start, class 1 a word end, read back
/// frame-major with the class fastest (the layout of the CTC logits).
///
/// The head is a reconstruction from the tensor shapes in
/// `plans/cohere-transcribe/contract.md`, since the reference is not part of this
/// repository. The shapes pin down: `mel_proj` is a convolution over the mel
/// frames with the file's `ts.boundary.mel_proj_kernel`, `enc_proj` projects the
/// encoder tap to the hidden width, `subframe_emb` holds one embedding per
/// subframe, the blocks dilate `ts.boundary.kernel_size` with GroupNorm and
/// GELU-Erf, and a two-class classifier. Assumed and only decidable by the P5
/// parity run: each block forms `x + pw(gelu(conv(norm(x))))`. The classifier's
/// classes are not guessed: the reference names class 0 word-start and class 1
/// word-end (`scores[:, 0]` / `scores[:, 1]` in `_time_words`).
pub(crate) unsafe fn build_boundary(
    ctx: Context,
    weights: &BoundaryWeights,
    mel: Tensor,
    encoder_tap: Tensor,
    ts: &TimestampConfig,
) -> Result<Tensor> {
    let hidden = ts.boundary_hidden as i64;
    let sub = ts.subsampling_factor.max(1) as i64;
    let kernel = ts.boundary_kernel as i64;
    let mel_kernel = ts.boundary_mel_kernel as i64;
    if hidden <= 0 || kernel <= 0 {
        return Err(Error::UnsupportedTensor {
            name: "ts.boundary.hidden_size".into(),
            message: format!("hidden {hidden}, kernel {kernel}"),
        });
    }
    if mel_kernel <= 0 {
        return Err(Error::UnsupportedTensor {
            name: "ts.boundary.mel_proj_kernel".into(),
            message: format!("mel kernel {mel_kernel}"),
        });
    }
    let groups = ts.boundary_group_norm_groups;
    let eps = ts.boundary_group_norm_eps;
    if groups < 1 || !(eps > 0.0) {
        return Err(Error::UnsupportedTensor {
            name: "ts.boundary.group_norm_groups".into(),
            message: format!("groups {groups}, eps {eps}"),
        });
    }
    let encoder_frames = (*encoder_tap).ne[1];
    if encoder_frames <= 0 {
        return Err(Error::UnsupportedTensor {
            name: "encoder tap".into(),
            message: "no frames".into(),
        });
    }
    let subframes = encoder_frames * sub;
    let mel_bins = (*mel).ne[0];
    if (*weights.mel_proj).ne[0] != mel_kernel || (*weights.mel_proj).ne[1] != mel_bins || (*weights.mel_proj).ne[2] != hidden {
        return Err(Error::UnsupportedTensor {
            name: "ts.boundary.mel_proj.weight".into(),
            message: format!("expected {mel_kernel}×{mel_bins}×{hidden}"),
        });
    }
    if (*weights.subframe_emb).ne[0] != hidden || (*weights.subframe_emb).ne[1] != sub {
        return Err(Error::UnsupportedTensor {
            name: "ts.boundary.subframe_emb".into(),
            message: format!("expected {hidden}×{sub}"),
        });
    }

    // Mel side: conv over the 10 ms frames, then the encoder frames on top.
    let mel_time = sys::ggml_cont(ctx, sys::ggml_permute(ctx, mel, 1, 0, 2, 3));
    let mel_time = sys::ggml_reshape_3d(ctx, mel_time, (*mel_time).ne[0], mel_bins, 1);
    let pad = ((mel_kernel - 1) / 2) as i32;
    let projected = sys::ggml_conv_1d(ctx, weights.mel_proj, mel_time, 1, pad, 1);
    let projected = add_column_bias(ctx, projected, weights.mel_proj_bias, hidden);
    let projected = sys::ggml_reshape_2d(ctx, projected, (*projected).ne[0], hidden);
    let projected = sys::ggml_cont(ctx, sys::ggml_permute(ctx, projected, 1, 0, 2, 3));
    let projected = fit_columns(ctx, projected, subframes);

    // Encoder side: one hidden vector per encoder frame, repeated over its
    // subframes, plus the learned subframe position.
    let d_model = (*encoder_tap).ne[0];
    let projection = matrix(ctx, weights.enc_proj, "ts.boundary.enc_proj.weight", d_model, hidden)?;
    let encoder = sys::ggml_mul_mat(ctx, projection, encoder_tap);
    let encoder = add_row_bias(ctx, encoder, weights.enc_proj_bias, hidden);
    let tiled = sys::ggml_new_tensor_3d(ctx, sys::ggml_type_GGML_TYPE_F32, hidden, sub, encoder_frames);
    let encoder = sys::ggml_repeat(ctx, sys::ggml_reshape_3d(ctx, encoder, hidden, 1, encoder_frames), tiled);
    let embedding = sys::ggml_repeat(ctx, sys::ggml_reshape_3d(ctx, weights.subframe_emb, hidden, sub, 1), tiled);
    let combined = sys::ggml_add(ctx, encoder, embedding);
    let mut x = sys::ggml_add(ctx, projected, sys::ggml_reshape_2d(ctx, combined, hidden, subframes));

    for (index, block) in weights.blocks.iter().enumerate() {
        let dilation = ts.boundary_dilations.get(index).copied().unwrap_or(1).max(1) as i32;
        let y = group_norm(ctx, x, block.norm_weight, block.norm_bias, hidden, groups as i32, eps);
        let y = conv1d(ctx, y, block.conv_weight, block.conv_bias, hidden, dilation)?;
        let y = sys::ggml_gelu_erf(ctx, y);
        let pointwise = matrix(ctx, block.pointwise_weight, "ts.boundary.blocks.N.pw.weight", hidden, hidden)?;
        let y = sys::ggml_mul_mat(ctx, pointwise, y);
        let y = add_row_bias(ctx, y, block.pointwise_bias, hidden);
        x = sys::ggml_add(ctx, x, y);
    }

    let classifier = matrix(ctx, weights.classifier, "ts.boundary.classifier.weight", hidden, 2)?;
    let logits = sys::ggml_mul_mat(ctx, classifier, x);
    Ok(add_row_bias(ctx, logits, weights.classifier_bias, 2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{Graph, Runtime};
    use std::collections::HashMap;

    fn config() -> TimestampConfig {
        TimestampConfig {
            ctc_layer: 8,
            boundary_layer: 24,
            ctc_classes: 6,
            ctc_blank_id: 5,
            ctc_vocab: Vec::new(),
            ctc_token_to_label: vec![-1, 0, 1, 2, 3, 4, -2],
            boundary_hidden: 256,
            boundary_kernel: 5,
            boundary_dilations: vec![1, 2, 4, 8],
            boundary_mel_kernel: 5,
            boundary_group_norm_groups: 1,
            boundary_group_norm_eps: 1.0e-5,
            boundary_window_frames: 48,
            boundary_min_duration_frames: 6,
            boundary_penalty: 0.05,
            subsampling_factor: 8,
        }
    }

    #[test]
    fn boundary_head_names_are_complete() {
        let ts = config();
        let mut table: HashMap<String, usize> = HashMap::new();
        let mut names = vec![
            "ts.boundary.enc_proj.weight",
            "ts.boundary.enc_proj.bias",
            "ts.boundary.subframe_emb",
            "ts.boundary.mel_proj.weight",
            "ts.boundary.mel_proj.bias",
            "ts.boundary.classifier.weight",
            "ts.boundary.classifier.bias",
        ];
        for block in 0..4 {
            for suffix in ["norm.weight", "norm.bias", "conv.weight", "conv.bias", "pw.weight", "pw.bias"] {
                names.push(Box::leak(format!("ts.boundary.blocks.{block}.{suffix}").into_boxed_str()));
            }
        }
        for (index, name) in names.iter().enumerate() {
            table.insert((*name).to_owned(), index + 1);
        }
        let lookup = |name: &str| {
            table
                .get(name)
                .map(|value| *value as usize as Tensor)
                .ok_or_else(|| Error::MissingTensor(name.to_owned()))
        };
        let weights = BoundaryWeights::resolve(lookup, &ts).expect("all names");
        assert_eq!(weights.blocks.len(), 4);
        // A missing block is reported with its name, not with a null tensor.
        let ts = TimestampConfig {
            boundary_dilations: vec![1, 2],
            ..config()
        };
        assert!(BoundaryWeights::resolve(|name| lookup(name), &ts).is_ok());
        assert!(BoundaryWeights::resolve(|_| Err(Error::MissingTensor("ts.boundary.mel_proj.weight".into())), &ts).is_err());
    }

    /// Runs `conv1d` on one CPU graph and reads the `(outputs, time)` result
    /// back. `x` is the flat `(channels, time)` input, `weight` the stored flat
    /// `[taps, in, out]`, both fastest axis first, as the file keeps them.
    fn run_conv1d(
        x: &[f32],
        channels: i64,
        time: i64,
        weight: &[f32],
        kernel: i64,
        outputs: i64,
        bias: &[f32],
        dilation: i32,
    ) -> Vec<f32> {
        unsafe {
            let runtime = Runtime::new().expect("cpu backend");
            let mut graph = Graph::new().expect("graph context");
            let x_tensor = sys::ggml_new_tensor_2d(graph.ctx, sys::ggml_type_GGML_TYPE_F32, channels, time);
            let w_tensor = sys::ggml_new_tensor_3d(graph.ctx, sys::ggml_type_GGML_TYPE_F32, kernel, channels, outputs);
            let b_tensor = sys::ggml_new_tensor_1d(graph.ctx, sys::ggml_type_GGML_TYPE_F32, outputs);
            let out = conv1d(graph.ctx, x_tensor, w_tensor, b_tensor, channels, dilation).expect("conv1d shapes");
            graph.output(out);
            runtime
                .execute(&mut graph, &[(x_tensor, x), (w_tensor, weight), (b_tensor, bias)])
                .expect("graph compute");
            let mut values = vec![0.0f32; (outputs * time) as usize];
            sys::ggml_backend_tensor_get(out, values.as_mut_ptr().cast(), 0, std::mem::size_of_val(values.as_slice()));
            values
        }
    }

    /// Hand-computed check of `conv1d` against the direct sum, small enough to
    /// verify by hand: 2 in, 3 out, kernel 3, four frames, dilation 1 and 2.
    ///
    /// The weight is stored `[taps, in, out]` with taps fastest, so the flat
    /// index of `(tap, i, o)` is `tap + 3 * i + 6 * o`; the values
    /// `w(tap, i, o) = 1 + 2 * tap + i + 6 * o` are all distinct, so a wrong
    /// stride cannot cancel out. `x(c, t)` is `t + 1` on channel 0 and
    /// `10 * (t + 1)` on channel 1 (flat index `c + 2 * t`), `bias(o) = o + 1`.
    #[test]
    fn conv1d_matches_the_direct_sum() {
        let (channels, outputs, kernel, time) = (2usize, 3usize, 3usize, 4usize);
        let mut x = vec![0.0f32; channels * time];
        for t in 0..time {
            x[channels * t] = (t + 1) as f32;
            x[channels * t + 1] = 10.0 * (t + 1) as f32;
        }
        let mut weight = vec![0.0f32; kernel * channels * outputs];
        for tap in 0..kernel {
            for i in 0..channels {
                for o in 0..outputs {
                    weight[tap + kernel * i + kernel * channels * o] = (1 + 2 * tap + i + 6 * o) as f32;
                }
            }
        }
        let bias: Vec<f32> = (0..outputs).map(|o| (o + 1) as f32).collect();

        for dilation in [1i32, 2] {
            let got = run_conv1d(
                &x,
                channels as i64,
                time as i64,
                &weight,
                kernel as i64,
                outputs as i64,
                &bias,
                dilation,
            );
            // The direct sum: out(o, t) = bias(o) + the sum over taps and inputs
            // of w(tap, i, o) * x(i, t + tap * dilation - pad), zero outside the
            // input; out is flat `(outputs, time)`, index `o + outputs * t`.
            let pad = (kernel - 1) * dilation as usize / 2;
            let mut expected = vec![0.0f32; outputs * time];
            for o in 0..outputs {
                for t in 0..time {
                    let mut sum = bias[o];
                    for tap in 0..kernel {
                        for i in 0..channels {
                            let u = t as i64 + tap as i64 * dilation as i64 - pad as i64;
                            let value = if u >= 0 && (u as usize) < time {
                                x[i + channels * u as usize]
                            } else {
                                0.0
                            };
                            sum += weight[tap + kernel * i + kernel * channels * o] * value;
                        }
                    }
                    expected[o + outputs * t] = sum;
                }
            }
            assert_eq!(got, expected, "dilation {dilation}");

            // Spot checks computed by hand from the formula above, so an error
            // in the reference loop cannot hide behind itself.
            let at = |o: usize, t: usize| o + outputs * t;
            if dilation == 1 {
                // pad 1: out(0, 0) = 1 + (3*1 + 4*10) + (5*2 + 6*20)
                assert_eq!(got[at(0, 0)], 174.0);
                // out(0, 1) = 1 + (1*1 + 2*10) + (3*2 + 4*20) + (5*3 + 6*30)
                assert_eq!(got[at(0, 1)], 303.0);
                assert_eq!(got[at(0, 2)], 432.0);
                assert_eq!(got[at(0, 3)], 236.0);
                // out(1, 0) = 2 + (9*1 + 10*10) + (11*2 + 12*20)
                assert_eq!(got[at(1, 0)], 373.0);
                // out(2, 3) = 3 + (13*3 + 14*30) + (15*4 + 16*40)
                assert_eq!(got[at(2, 3)], 1162.0);
            } else {
                // pad 2: out(0, 0) = 1 + (3*1 + 4*10) + (5*3 + 6*30)
                assert_eq!(got[at(0, 0)], 239.0);
                // out(0, 1) = 1 + (3*2 + 4*20) + (5*4 + 6*40)
                assert_eq!(got[at(0, 1)], 347.0);
            }
        }
    }
}
