//! Graph primitives for the Cohere FastConformer encoder.
//!
//! A projection weight is stored `[in, out]`, so `ggml_mul_mat(weight, x)`
//! contracts its inner dimension against `x` and yields `[out, ...]`.
//! Activations run `[d_model, frames, batch]`; a single head inside attention is
//! `[head_dim, heads, frames, batch]`, which is the layout `ggml_rope_ext`
//! rotates over and `ggml_soft_max_ext` normalises over.
//!
//! Nothing here allocates or looks anything up: the caller owns the graph
//! context and hands the tensors in. Optional biases are null when the model
//! stores none.

use crate::sys;

pub(crate) type Tensor = *mut sys::ggml_tensor;
pub(crate) type Context = *mut sys::ggml_context;

/// Resolves a GGUF tensor name to the graph tensor that holds it.
pub(crate) type Lookup<'a> = &'a dyn Fn(&str) -> Option<Tensor>;

fn null() -> Tensor {
    std::ptr::null_mut()
}

/// `ggml_rms_norm` over the innermost dimension, then the learned scale.
pub(crate) unsafe fn rms_norm(ctx: Context, x: Tensor, weight: Tensor, eps: f32) -> Tensor {
    let normed = sys::ggml_rms_norm(ctx, x, eps);
    sys::ggml_mul(ctx, normed, weight)
}

/// `ggml_mul_mat` against a `[in, out]` weight, plus `bias` (`[out]` or null).
pub(crate) unsafe fn linear(ctx: Context, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor {
    let y = sys::ggml_mul_mat(ctx, weight, x);
    if bias.is_null() {
        y
    } else {
        sys::ggml_add(ctx, y, bias)
    }
}

pub(crate) unsafe fn silu(ctx: Context, x: Tensor) -> Tensor {
    sys::ggml_silu(ctx, x)
}

/// The three projections of one SwiGLU feed-forward module. Every bias may be
/// null: `mlp_bias` is true for this family, but the graph should not care.
pub(crate) struct SwiGlu {
    pub gate: Tensor,
    pub gate_bias: Tensor,
    pub up: Tensor,
    pub up_bias: Tensor,
    pub down: Tensor,
    pub down_bias: Tensor,
}

/// `down(silu(gate(x)) * up(x))`.
pub(crate) unsafe fn swiglu(ctx: Context, x: Tensor, w: &SwiGlu) -> Tensor {
    let gate = sys::ggml_silu(ctx, linear(ctx, x, w.gate, w.gate_bias));
    let up = linear(ctx, x, w.up, w.up_bias);
    let hidden = sys::ggml_mul(ctx, gate, up);
    linear(ctx, hidden, w.down, w.down_bias)
}

/// Pre-norm residual around a SwiGLU module: `x + scale * swiglu(norm(x))`.
/// A Conformer block uses a scale of 0.5 for both of its feed-forward modules.
pub(crate) unsafe fn macaron(ctx: Context, x: Tensor, norm_weight: Tensor, eps: f32, w: &SwiGlu, scale: f32) -> Tensor {
    let normed = rms_norm(ctx, x, norm_weight, eps);
    let y = sys::ggml_scale(ctx, swiglu(ctx, normed, w), scale);
    sys::ggml_add(ctx, x, y)
}

/// NeoX rotary embedding over the innermost `head_dim` of every head.
///
/// Frame `t` is rotated by `t`, which is what the reference feeds in as
/// `position_ids`: no YaRN, no frequency scaling.
pub(crate) unsafe fn rope_neox(ctx: Context, x: Tensor, head_dim: i64, theta: f32) -> Tensor {
    let frames = (*x).ne[2];
    let positions = sys::ggml_arange(ctx, 0.0, frames as f32, 1.0);
    let positions = sys::ggml_cast(ctx, positions, sys::ggml_type_GGML_TYPE_I32);
    sys::ggml_rope_ext(
        ctx,
        x,
        positions,
        null(),
        head_dim as i32,
        sys::GGML_ROPE_TYPE_NEOX as i32,
        0,
        theta,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
    )
}

/// The four attention projections plus the per-head query/key norms.
pub(crate) struct Attention {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub out: Tensor,
    /// `linear_out.bias`; the query/key/value projections carry no bias here.
    pub out_bias: Tensor,
    /// `q_norm.weight` / `k_norm.weight` (`head_dim`), null without qk_norm.
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

pub(crate) struct AttentionParams {
    pub heads: i64,
    pub head_dim: i64,
    pub rope_theta: f32,
    pub eps: f32,
}

/// Bidirectional self-attention with per-head qk_norm before RoPE, plus the
/// residual around it: `x + out(attention(norm(x)))`.
pub(crate) unsafe fn attention_block(ctx: Context, x: Tensor, norm_weight: Tensor, p: &AttentionParams, w: &Attention) -> Tensor {
    let frames = (*x).ne[1];
    let batch = (*x).ne[2];
    let d_model = p.heads * p.head_dim;
    let normed = rms_norm(ctx, x, norm_weight, p.eps);
    let heads = |weight: Tensor| {
        let projected = sys::ggml_mul_mat(ctx, weight, normed);
        sys::ggml_reshape_4d(ctx, projected, p.head_dim, p.heads, frames, batch)
    };

    // The reference normalises a head before rotating it.
    let mut q = heads(w.q);
    let mut k = heads(w.k);
    if !w.q_norm.is_null() {
        q = rms_norm(ctx, q, w.q_norm, p.eps);
    }
    if !w.k_norm.is_null() {
        k = rms_norm(ctx, k, w.k_norm, p.eps);
    }
    let q = rope_neox(ctx, q, p.head_dim, p.rope_theta);
    let k = rope_neox(ctx, k, p.head_dim, p.rope_theta);
    let v = heads(w.v);

    // `ggml_mul_mat` multiplies over ne[0] and takes the sequence from ne[1], so
    // the rope layout [head_dim, heads, frames, batch] has to swap heads and
    // frames first; V also puts the frame on ne[0] to act as the value matrix.
    let q = sys::ggml_cont(ctx, sys::ggml_permute(ctx, q, 0, 2, 1, 3));
    let k = sys::ggml_cont(ctx, sys::ggml_permute(ctx, k, 0, 2, 1, 3));
    let v = sys::ggml_cont(ctx, sys::ggml_permute(ctx, v, 1, 2, 0, 3));

    let logits = sys::ggml_mul_mat(ctx, k, q);
    let scale = 1.0 / (p.head_dim as f32).sqrt();
    let weights = sys::ggml_soft_max_ext(ctx, logits, null(), scale, 0.0);
    let attended = sys::ggml_mul_mat(ctx, v, weights);
    let merged = sys::ggml_cont(ctx, sys::ggml_permute(ctx, attended, 0, 2, 1, 3));
    let merged = sys::ggml_reshape_3d(ctx, merged, d_model, frames, batch);
    let projected = linear(ctx, merged, w.out, w.out_bias);
    sys::ggml_add(ctx, x, projected)
}

/// Inference-time BatchNorm over the innermost dimension:
/// `(x - running_mean) / sqrt(running_var + eps) * weight + bias`.
pub(crate) unsafe fn batch_norm(
    ctx: Context,
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    running_mean: Tensor,
    running_var: Tensor,
    eps: f32,
) -> Tensor {
    let eps = sys::ggml_fill(ctx, sys::ggml_dup_tensor(ctx, running_var), eps);
    let deviation = sys::ggml_sqrt(ctx, sys::ggml_add(ctx, running_var, eps));
    let scale = sys::ggml_div(ctx, weight, deviation);
    let centered = sys::ggml_sub(ctx, x, running_mean);
    sys::ggml_add(ctx, sys::ggml_mul(ctx, centered, scale), bias)
}

/// Depthwise 1D convolution with 'same' padding over
/// `[channels, frames, batch]`; `weight` is `[kernel, 1, channels, 1]` as stored.
pub(crate) unsafe fn conv1d_depthwise(ctx: Context, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor {
    // A correlation over the frame axis, one tap at a time. `ggml_conv_2d_dw`
    // would say it shorter, but its direct path hands ggml a matrix product it
    // refuses for this layout, and the two-dimensional dance around a one
    // dimensional kernel earns nothing here.
    let (channels, frames, batch) = ((*x).ne[0], (*x).ne[1], (*x).ne[2]);
    let kernel = (*weight).ne[0];
    let pad = (kernel - 1) / 2;
    // `ggml_pad` only appends zeros, and a correlation needs them on both sides
    // of the signal or every tap sits `pad` frames off.
    let mut padded = x;
    if pad > 0 {
        let edge = sys::ggml_new_tensor_3d(ctx, sys::ggml_type_GGML_TYPE_F32, channels, pad, batch);
        let edge = sys::ggml_fill(ctx, edge, 0.0);
        padded = sys::ggml_concat(ctx, edge, x, 1);
        padded = sys::ggml_concat(ctx, padded, edge, 1);
    }
    // `[kernel, 1, channels]` becomes `[channels, kernel]`, so one tap is a
    // strided column: the kernel is read once per region, not once per frame.
    let taps = sys::ggml_reshape_3d(ctx, weight, kernel, 1, channels);
    let taps = sys::ggml_cont(ctx, sys::ggml_permute(ctx, taps, 1, 2, 0, 3));
    let mut y: Tensor = null();
    for tap in 0..kernel {
        let window = sys::ggml_view_3d(
            ctx,
            padded,
            channels,
            frames,
            batch,
            (*padded).nb[1],
            (*padded).nb[2],
            tap as usize * (*padded).nb[1],
        );
        // `[channels, kernel]` is contiguous, so one tap is a run of `channels`
        // starting at `tap * channels`; a strided 2-D view would read the axes
        // the other way round.
        let column = sys::ggml_view_1d(ctx, taps, channels, tap as usize * (*taps).nb[1]);
        let term = sys::ggml_mul(ctx, window, column);
        y = if y.is_null() { term } else { sys::ggml_add(ctx, y, term) };
    }
    if bias.is_null() {
        return y;
    }
    let bias = sys::ggml_reshape_3d(ctx, bias, channels, 1, 1);
    sys::ggml_add(ctx, y, bias)
}

/// The Conformer convolution module's weights.
pub(crate) struct ConvModule {
    pub pointwise1: Tensor,
    pub pointwise1_bias: Tensor,
    pub depthwise: Tensor,
    pub depthwise_bias: Tensor,
    pub norm_weight: Tensor,
    pub norm_bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub pointwise2: Tensor,
    pub pointwise2_bias: Tensor,
}

/// Residualled convolution module:
/// `x + pointwise2(silu(bn(dw(glu(pointwise1(norm(x)))))))`.
pub(crate) unsafe fn conv_block(ctx: Context, x: Tensor, norm_weight: Tensor, eps: f32, w: &ConvModule, bn_eps: f32) -> Tensor {
    let channels = (*x).ne[0];
    let frames = (*x).ne[1];
    let batch = (*x).ne[2];
    let normed = rms_norm(ctx, x, norm_weight, eps);

    let gated = linear(ctx, normed, w.pointwise1, w.pointwise1_bias);
    let gate = sys::ggml_view_3d(ctx, gated, channels, frames, batch, (*gated).nb[1], (*gated).nb[2], 0);
    let value = sys::ggml_view_3d(
        ctx,
        gated,
        channels,
        frames,
        batch,
        (*gated).nb[1],
        (*gated).nb[2],
        channels as usize * sys::ggml_element_size(gated),
    );
    // Some GPU backends reject a standalone SIGMOID node, so the gate is built
    // from exp and div, which every backend has.
    let value = sys::ggml_cont(ctx, value);
    let exponent = sys::ggml_exp(ctx, sys::ggml_scale(ctx, value, -1.0));
    let ones = sys::ggml_fill(ctx, sys::ggml_dup_tensor(ctx, exponent), 1.0);
    let sigmoid = sys::ggml_div(ctx, ones, sys::ggml_add(ctx, ones, exponent));
    let gated = sys::ggml_mul(ctx, gate, sigmoid);

    let convolved = conv1d_depthwise(ctx, gated, w.depthwise, w.depthwise_bias);
    let normalized = batch_norm(
        ctx,
        convolved,
        w.norm_weight,
        w.norm_bias,
        w.running_mean,
        w.running_var,
        bn_eps,
    );
    let projected = linear(ctx, sys::ggml_silu(ctx, normalized), w.pointwise2, w.pointwise2_bias);
    sys::ggml_add(ctx, x, projected)
}

/// Adds a `[channels]` bias to a `[width, height, channels, batch]` tensor.
unsafe fn add_channel_bias(ctx: Context, y: Tensor, bias: Tensor) -> Tensor {
    if bias.is_null() {
        return y;
    }
    let bias = sys::ggml_reshape_4d(ctx, bias, 1, 1, (*bias).ne[0], 1);
    sys::ggml_add(ctx, y, bias)
}

/// 2D convolution over `[width, height, channels, batch]` data, `weight` as
/// stored (`[kernel, kernel, in, out]`), 'same' padding given by `pad`.
pub(crate) unsafe fn conv2d(ctx: Context, data: Tensor, weight: Tensor, bias: Tensor, stride: i32, pad: i32) -> Tensor {
    let y = sys::ggml_conv_2d(ctx, weight, data, stride, stride, pad, pad, 1, 1);
    add_channel_bias(ctx, y, bias)
}

/// Depthwise 2D convolution over `[width, height, channels, batch]` data, the
/// weight as stored (`[kx, ky, 1, channels]`, taps fastest), 'same' padding
/// given by `pad`. Runs in F32: `ggml_conv_2d_dw` builds its im2col as F16 and
/// aborts on a F32 kernel, so — as in `conv1d_depthwise` — each tap is a
/// shifted window view multiplied by that tap's per-channel weight vector and
/// the taps are summed.
pub(crate) unsafe fn conv2d_depthwise(ctx: Context, data: Tensor, weight: Tensor, bias: Tensor, stride: i32, pad: i32) -> Tensor {
    let (width, height, channels, batch) = ((*data).ne[0], (*data).ne[1], (*data).ne[2], (*data).ne[3]);
    let (kx, ky) = ((*weight).ne[0], (*weight).ne[1]);
    let (s, p) = (stride as i64, pad as i64);
    let (out_w, out_h) = ((width + 2 * p - kx) / s + 1, (height + 2 * p - ky) / s + 1);
    // Zero borders on both sides of each spatial axis; a correlation needs them
    // on both sides or every tap sits `pad` pixels off.
    let mut padded = data;
    if p > 0 {
        let edge = sys::ggml_fill(
            ctx,
            sys::ggml_new_tensor_4d(ctx, sys::ggml_type_GGML_TYPE_F32, p, height, channels, batch),
            0.0,
        );
        padded = sys::ggml_concat(ctx, edge, padded, 0);
        padded = sys::ggml_concat(ctx, padded, edge, 0);
        let edge = sys::ggml_fill(
            ctx,
            sys::ggml_new_tensor_4d(ctx, sys::ggml_type_GGML_TYPE_F32, width + 2 * p, p, channels, batch),
            0.0,
        );
        padded = sys::ggml_concat(ctx, edge, padded, 1);
        padded = sys::ggml_concat(ctx, padded, edge, 1);
    }
    // A view keeps axis 0 dense, so the two strided spatial axes move to axes 1
    // and 2 while the channels each tap multiplies stay dense on axis 0:
    // `[w, h, channels, batch]` becomes `[channels, w, h, batch]`.
    let padded = sys::ggml_cont(ctx, sys::ggml_permute(ctx, padded, 1, 2, 0, 3));
    // `[kx, ky, 1, channels]` becomes `[channels, kx, ky]`, so one tap is a
    // dense run of `channels` weights, read once per region, not once per pixel.
    let taps = sys::ggml_cont(ctx, sys::ggml_permute(ctx, weight, 1, 2, 3, 0));
    let mut y: Tensor = null();
    for iy in 0..ky {
        for ix in 0..kx {
            // Output (ox, oy) reads the padded input at (ox * stride + ix, oy * stride + iy).
            let window = sys::ggml_view_4d(
                ctx,
                padded,
                channels,
                out_w,
                out_h,
                batch,
                (s as usize) * (*padded).nb[1],
                (s as usize) * (*padded).nb[2],
                (*padded).nb[3],
                (ix as usize) * (*padded).nb[1] + (iy as usize) * (*padded).nb[2],
            );
            // One tap's per-channel weight vector as a `[channels, 1, 1, 1]`
            // view, broadcast over the window's spatial axes.
            let column = sys::ggml_view_4d(
                ctx,
                taps,
                channels,
                1,
                1,
                1,
                (*taps).nb[1],
                (*taps).nb[1],
                (*taps).nb[1],
                (ix as usize) * (*taps).nb[1] + (iy as usize) * (*taps).nb[2],
            );
            let term = sys::ggml_mul(ctx, window, column);
            y = if y.is_null() { term } else { sys::ggml_add(ctx, y, term) };
        }
    }
    // Back to `[width, height, channels, batch]` for the caller and the bias.
    let y = sys::ggml_cont(ctx, sys::ggml_permute(ctx, y, 2, 0, 1, 3));
    add_channel_bias(ctx, y, bias)
}

#[cfg(test)]
pub(crate) mod tests;
