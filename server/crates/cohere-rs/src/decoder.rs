//! The Cohere decoder: `enc_dec_proj`, GQA self-attention over a KV cache,
//! cross-attention onto the encoder output, SwiGLU, the tied output head and
//! the greedy loop that turns a prompt into token ids.
//!
//! A pure function of weights and inputs, with no loading policy: the weights
//! are read-only tensors of the caller's context, and caches and graphs live on
//! the `ggml_backend_t` handed to [`Decoder::new`]. The graph primitives below
//! are private copies of `ops.rs`: the duplication keeps the ports in separate
//! files.

use std::cmp::Ordering;
use std::ptr;

use crate::model::DecoderConfig;
use crate::runtime::{Scratch, DECODER_GRAPH_NODES};
use crate::{sys, Error, Result};

type Tensor = *mut sys::ggml_tensor;
type Context = *mut sys::ggml_context;
const F32: sys::ggml_type = sys::ggml_type_GGML_TYPE_F32;
const I32: sys::ggml_type = sys::ggml_type_GGML_TYPE_I32;

/// The numbers the graphs need, in the units GGML uses.
#[derive(Clone, Copy)]
struct Shape {
    d_model: i64,
    head_dim: i64,
    heads: i64,
    kv_heads: i64,
    eps: f32,
    theta: f32,
    n_ctx: i32,
}

unsafe fn linear(ctx: Context, weight: Tensor, x: Tensor) -> Tensor {
    sys::ggml_mul_mat(ctx, weight, x)
}

unsafe fn rms_norm(ctx: Context, x: Tensor, weight: Tensor, eps: f32) -> Tensor {
    sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, x, eps), weight)
}

/// Per-head RMSNorm of a `[d_model, tokens]` projection. A null weight leaves
/// the projection alone, which is what `decoder.qk_norm == false` means.
unsafe fn head_norm(ctx: Context, x: Tensor, weight: Tensor, head_dim: i64, heads: i64, tokens: i64, eps: f32) -> Tensor {
    let y = sys::ggml_reshape_3d(ctx, x, head_dim, heads, tokens);
    if weight.is_null() {
        y
    } else {
        rms_norm(ctx, y, weight, eps)
    }
}

/// GPT-NeoX pairing: dimension `i` rotates against `i + head_dim/2`.
unsafe fn rope(ctx: Context, x: Tensor, positions: Tensor, shape: &Shape) -> Tensor {
    let (head_dim, n_ctx, theta) = (shape.head_dim as i32, shape.n_ctx, shape.theta);
    sys::ggml_rope_ext(
        ctx,
        x,
        positions,
        ptr::null_mut(),
        head_dim,
        sys::GGML_ROPE_TYPE_NEOX as i32,
        n_ctx,
        theta,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
    )
}

/// `softmax(q·kᵀ/√head_dim)·v` for one query token. `keys` is
/// `[head_dim, positions, kv_heads]` and `values` `[positions, head_dim,
/// kv_heads]`; GGML broadcasts query head `h` onto cache head `h / n_rep`.
unsafe fn attend(ctx: Context, q: Tensor, keys: Tensor, values: Tensor, head_dim: i64) -> Tensor {
    // `ggml_mul_mat` broadcasts a cache head over the query heads it is divided
    // into, so the query arrives as `[head_dim, heads, tokens]` and has to be
    // reshaped to `[head_dim, heads/cache_heads, cache_heads, tokens]`: GQA
    // stores the group in ne[2], and cross attention has one head per group.
    let cache_heads = (*keys).ne[2];
    let (heads, tokens) = ((*q).ne[1], (*q).ne[2]);
    let q = sys::ggml_reshape_4d(ctx, q, head_dim, heads / cache_heads, cache_heads, tokens);
    let scores = sys::ggml_mul_mat(ctx, keys, q);
    let probs = sys::ggml_soft_max_ext(ctx, scores, ptr::null_mut(), 1.0 / (head_dim as f32).sqrt(), 0.0);
    sys::ggml_mul_mat(ctx, values, probs)
}

/// `[head_dim, heads, tokens]` back to `[d_model, tokens]`. The heads keep the
/// order `attend` grouped them in — query head `h` is cache head `h / n_rep` at
/// offset `h % n_rep` — so flattening is enough and a permutation would reorder
/// the heads the decoder reads.
unsafe fn merge_heads(ctx: Context, x: Tensor, d_model: i64, tokens: i64) -> Tensor {
    sys::ggml_cont_2d(ctx, x, d_model, tokens)
}

unsafe fn swiglu(ctx: Context, x: Tensor, gate: Tensor, up: Tensor, down: Tensor) -> Tensor {
    let gated = sys::ggml_silu(ctx, linear(ctx, gate, x));
    linear(ctx, down, sys::ggml_mul(ctx, gated, linear(ctx, up, x)))
}

/// Writes `src` into the cache view `dst`. The copy is a sink of the graph, so
/// the expand has to happen here: nothing downstream consumes it.
unsafe fn store(ctx: Context, graph: *mut sys::ggml_cgraph, src: Tensor, dst: Tensor) {
    sys::ggml_build_forward_expand(graph, sys::ggml_cpy(ctx, src, dst));
}

/// The 18 tensors of one decoder block, in the order the contract lists them.
struct Block {
    norm_self: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    norm_cross: Tensor,
    cross_q: Tensor,
    cross_k: Tensor,
    cross_v: Tensor,
    cross_out: Tensor,
    cross_q_norm: Tensor,
    cross_k_norm: Tensor,
    norm_ff: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

struct Weights {
    projection: Tensor,
    embed: Tensor,
    final_norm: Tensor,
    blocks: Vec<Block>,
}

/// Fetches `name` and pins the leading axes; a 1-D norm asks for `[d_model]`.
fn expect<F: Fn(&str) -> Option<Tensor>>(lookup: &F, name: &str, dims: &[i64]) -> Result<Tensor> {
    let tensor = lookup(name).ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
    let actual = unsafe { (*tensor).ne };
    if dims.iter().enumerate().any(|(axis, &want)| actual[axis] != want) {
        return Err(Error::UnsupportedTensor {
            name: name.to_owned(),
            message: format!("shape {actual:?}"),
        });
    }
    Ok(tensor)
}

impl Weights {
    fn load<F: Fn(&str) -> Option<Tensor>>(cfg: &DecoderConfig, lookup: &F) -> Result<Self> {
        let d = cfg.d_model as i64;
        let head_dim = cfg.head_dim as i64;
        let q_width = head_dim * cfg.n_heads as i64;
        let kv_width = head_dim * cfg.n_kv_heads as i64;
        let ffn = cfg.d_ff as i64;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let name = |suffix: &str| format!("dec.blocks.{layer}.{suffix}");
            let norm = |suffix: &str, width: i64| expect(lookup, &name(suffix), &[width]);
            let matrix = |suffix: &str, rows: i64, cols: i64| expect(lookup, &name(suffix), &[rows, cols]);
            let qk = |suffix: &str| {
                if cfg.qk_norm {
                    norm(suffix, head_dim)
                } else {
                    Ok(ptr::null_mut())
                }
            };
            blocks.push(Block {
                norm_self: norm("norm_self.weight", d)?,
                q: matrix("self_attn.q.weight", d, q_width)?,
                k: matrix("self_attn.k.weight", d, kv_width)?,
                v: matrix("self_attn.v.weight", d, kv_width)?,
                out: matrix("self_attn.out.weight", q_width, d)?,
                q_norm: qk("self_attn.q_norm.weight")?,
                k_norm: qk("self_attn.k_norm.weight")?,
                norm_cross: norm("norm_cross.weight", d)?,
                cross_q: matrix("cross_attn.q.weight", d, q_width)?,
                cross_k: matrix("cross_attn.k.weight", d, q_width)?,
                cross_v: matrix("cross_attn.v.weight", d, q_width)?,
                cross_out: matrix("cross_attn.out.weight", q_width, d)?,
                cross_q_norm: qk("cross_attn.q_norm.weight")?,
                cross_k_norm: qk("cross_attn.k_norm.weight")?,
                norm_ff: norm("norm_ff.weight", d)?,
                gate: matrix("ffn.gate_proj.weight", d, ffn)?,
                up: matrix("ffn.up_proj.weight", d, ffn)?,
                down: matrix("ffn.down_proj.weight", ffn, d)?,
            });
        }
        Ok(Self {
            projection: expect(lookup, "enc_dec_proj.weight", &[cfg.encoder_d_model as i64, d])?,
            embed: expect(lookup, "dec.embed.token.weight", &[d, cfg.vocab_size as i64])?,
            final_norm: expect(lookup, "dec.final_norm.weight", &[d])?,
            blocks,
        })
    }
}

/// One flat slice per layer for self K, self V, cross K and cross V. The self
/// rows are `head_dim · kv_heads` wide and read back as `[head_dim, positions,
/// kv_heads]` (self V with the same strides transposed); the cross rows are
/// `head_dim · heads` wide, read as `[head_dim, frames, heads]` (cross V as
/// `[frames, head_dim, heads]`). The cross slices hold the longest region's
/// frames — the chunk limit — not the current region's, so every region
/// reuses the same allocation (review finding 5).
#[derive(Default)]
struct Caches {
    ctx: Context,
    buffer: sys::ggml_backend_buffer_t,
    self_cap: usize,
    cross_cap: usize,
    k: Tensor,
    v: Tensor,
    cross_k: Tensor,
    cross_v: Tensor,
}

impl Caches {
    /// Allocates the four cache tensors on `backend` unless the current ones
    /// already have room for `self_cap` tokens and `cross_cap` frames. The
    /// cross cache is sized once for the longest region, so a region of a
    /// different length reuses it; only a larger need reallocates.
    fn ensure(
        &mut self,
        backend: sys::ggml_backend_t,
        kv_width: i64,
        q_width: i64,
        layers: usize,
        self_cap: usize,
        cross_cap: usize,
    ) -> Result<()> {
        if !self.ctx.is_null() && self.self_cap >= self_cap && self.cross_cap >= cross_cap {
            return Ok(());
        }
        self.release();
        let (self_len, cross_len) = (
            layers as i64 * kv_width * self_cap as i64,
            layers as i64 * q_width * cross_cap as i64,
        );
        let overhead = unsafe { sys::ggml_tensor_overhead() };
        let params = sys::ggml_init_params {
            mem_size: 8 * overhead,
            mem_buffer: ptr::null_mut(),
            no_alloc: true,
        };
        unsafe {
            self.ctx = sys::ggml_init(params);
            if self.ctx.is_null() {
                return Err(Error::Ggml("decoder cache context"));
            }
            let ctx = self.ctx;
            self.k = sys::ggml_new_tensor_1d(ctx, F32, self_len);
            self.v = sys::ggml_new_tensor_1d(ctx, F32, self_len);
            self.cross_k = sys::ggml_new_tensor_1d(ctx, F32, cross_len);
            self.cross_v = sys::ggml_new_tensor_1d(ctx, F32, cross_len);

            self.buffer = sys::ggml_backend_alloc_ctx_tensors(ctx, backend);
            if self.buffer.is_null() {
                self.release();
                return Err(Error::Backend("decoder kv cache"));
            }
            self.self_cap = self_cap;
            self.cross_cap = cross_cap;
        }
        Ok(())
    }

    fn release(&mut self) {
        // Field by field: assigning `*self = Self::default()` would drop the old
        // value in place, which runs `Drop` and calls straight back into here.
        unsafe {
            if !self.buffer.is_null() {
                sys::ggml_backend_buffer_free(self.buffer);
                self.buffer = ptr::null_mut();
            }
            if !self.ctx.is_null() {
                sys::ggml_free(self.ctx);
                self.ctx = ptr::null_mut();
            }
            self.k = ptr::null_mut();
            self.v = ptr::null_mut();
            self.cross_k = ptr::null_mut();
            self.cross_v = ptr::null_mut();
        }
        self.self_cap = 0;
        self.cross_cap = 0;
    }
}

impl Drop for Caches {
    fn drop(&mut self) {
        self.release();
    }
}

/// The decoder of one model instance: weights, KV caches and one scheduler.
pub(crate) struct Decoder {
    cfg: DecoderConfig,
    shape: Shape,
    weights: Weights,
    caches: Caches,
    backend: sys::ggml_backend_t,
    sched: sys::ggml_backend_sched_t,
    /// The step-graph scratch, reused across steps (review finding 13).
    scratch: Scratch,
    /// Encoder frames the cross cache holds: the longest region's.
    max_cross_frames: usize,
    /// Encoder frames of the region being decoded.
    cross_frames: usize,
    /// Prompt tokens plus generated tokens already in the self cache.
    filled: usize,
}

unsafe impl Send for Decoder {}

impl Drop for Decoder {
    fn drop(&mut self) {
        if !self.sched.is_null() {
            unsafe { sys::ggml_backend_sched_free(self.sched) };
        }
    }
}

impl Decoder {
    /// Resolves every weight and allocates the scheduler. `backend` must host
    /// the weights: the caches and every graph of this module live on it.
    /// `max_cross_frames` is the encoder-frame count of the longest region
    /// (the chunk limit); the cross cache is allocated once for it.
    pub(crate) fn new(
        cfg: &DecoderConfig,
        lookup: impl Fn(&str) -> Option<Tensor>,
        backend: sys::ggml_backend_t,
        max_cross_frames: usize,
    ) -> Result<Self> {
        if backend.is_null() {
            return Err(Error::Ggml("decoder backend"));
        }
        if !cfg.tied_head {
            return Err(Error::InvalidMetadata {
                key: "decoder.tied_head",
                message: "only a tied head is implemented".into(),
            });
        }
        let weights = Weights::load(cfg, &lookup)?;
        let scratch = Scratch::open()?;
        let mut backends = [backend];
        let sched =
            unsafe { sys::ggml_backend_sched_new(backends.as_mut_ptr(), ptr::null_mut(), 1, DECODER_GRAPH_NODES, false, true) };
        if sched.is_null() {
            return Err(Error::Backend("decoder scheduler"));
        }
        let shape = Shape {
            d_model: cfg.d_model as i64,
            head_dim: cfg.head_dim as i64,
            heads: cfg.n_heads as i64,
            kv_heads: cfg.n_kv_heads as i64,
            eps: cfg.rms_norm_eps,
            theta: cfg.rope_theta,
            n_ctx: cfg.max_position_embeddings as i32,
        };
        Ok(Self {
            cfg: cfg.clone(),
            shape,
            weights,
            caches: Caches::default(),
            backend,
            sched,
            scratch,
            max_cross_frames,
            cross_frames: 0,
            filled: 0,
        })
    }

    /// Encoder output `[encoder_d_model, frames]` and an assembled prompt in,
    /// generated token ids out. The prompt is not part of the result, and
    /// neither is the EOS token that ended it.
    pub(crate) fn generate(&mut self, encoder_hidden: &[f32], prompt_ids: &[u32]) -> Result<Vec<u32>> {
        let width = self.cfg.encoder_d_model;
        if width == 0 || encoder_hidden.is_empty() || encoder_hidden.len() % width != 0 {
            return Err(Error::InvalidMetadata {
                key: "encoder.d_model",
                message: format!("{} values do not divide into frames of {width}", encoder_hidden.len()),
            });
        }
        if prompt_ids.is_empty() {
            return Err(Error::InvalidMetadata {
                key: "prompt.prefix_token_ids",
                message: "empty prompt".into(),
            });
        }
        let frames = encoder_hidden.len() / width;
        let max_length = self.cfg.max_length;
        self.begin(encoder_hidden, frames, prompt_ids.len())?;
        let logits = self.prefill(prompt_ids)?;
        greedy_decode(logits, max_length, self.cfg.eos_token_id, |token| self.feed(token))
    }

    /// Sizes the caches and rewrites the cross keys and values for this chunk.
    fn begin(&mut self, encoder_hidden: &[f32], frames: usize, prompt_len: usize) -> Result<()> {
        if frames > self.max_cross_frames {
            return Err(Error::InvalidMetadata {
                key: "stt.cohere_v2.chunk.max_audio_clip_s",
                message: format!("{frames} encoder frames exceed the cross cache of {}", self.max_cross_frames),
            });
        }
        let needed = prompt_len + self.cfg.max_length;
        let (q, kv) = (
            self.shape.head_dim * self.shape.heads,
            self.shape.head_dim * self.shape.kv_heads,
        );
        // The cross cache is allocated once for the longest region, not for
        // this region's length, so different lengths share it (finding 5).
        self.caches
            .ensure(self.backend, kv, q, self.weights.blocks.len(), needed, self.max_cross_frames)?;
        self.filled = 0;
        self.cross_frames = frames;
        self.cross(encoder_hidden, frames)
    }

    /// Projects the encoder output into the per-layer cross keys and values.
    fn cross(&mut self, encoder_hidden: &[f32], frames: usize) -> Result<()> {
        let shape = self.shape;
        let cols = frames as i64;
        self.scratch.clear()?;
        let encoder = unsafe {
            let ctx = self.scratch.ctx;
            let graph = self.scratch.graph;
            let encoder = sys::ggml_new_tensor_2d(ctx, F32, self.cfg.encoder_d_model as i64, cols);
            sys::ggml_set_input(encoder);
            let x = linear(ctx, self.weights.projection, encoder);
            let (q_width, es) = (shape.head_dim * shape.heads, std::mem::size_of::<f32>() as i64);
            // A layer's slot is `cross_cap` frames wide whatever this region's
            // length: the fixed capacity is the layer stride, and only the
            // region's own `cols` frames are written and read.
            let cap = self.caches.cross_cap as i64;
            for (layer, block) in self.weights.blocks.iter().enumerate() {
                let base = (layer as i64 * q_width * cap * es) as usize;
                let keys = head_norm(
                    ctx,
                    linear(ctx, block.cross_k, x),
                    block.cross_k_norm,
                    shape.head_dim,
                    shape.heads,
                    cols,
                    shape.eps,
                );
                store(
                    ctx,
                    graph,
                    keys,
                    sys::ggml_view_1d(ctx, self.caches.cross_k, q_width * cols, base),
                );
                let joined = sys::ggml_reshape_3d(ctx, linear(ctx, block.cross_v, x), shape.head_dim, shape.heads, cols);
                let values = sys::ggml_cont(ctx, sys::ggml_permute(ctx, joined, 1, 2, 0, 3));
                store(
                    ctx,
                    graph,
                    values,
                    sys::ggml_view_1d(ctx, self.caches.cross_v, q_width * cols, base),
                );
            }
            encoder
        };
        self.scratch.built();
        self.run(&self.scratch, &[(encoder, bytes_of(encoder_hidden))])
    }

    /// Feeds the prompt token by token; the last step predicts the first token.
    fn prefill(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        for &token in prompt_ids {
            logits = self.feed(token)?;
        }
        Ok(logits)
    }

    /// Appends `token` to the cache and returns the logits after it.
    fn feed(&mut self, token: u32) -> Result<Vec<f32>> {
        let pos = self.filled;
        if pos + 1 > self.caches.self_cap {
            return Err(Error::InvalidMetadata {
                key: "decoder.max_length",
                message: format!("{} tokens exceed the cache of {}", pos + 1, self.caches.self_cap),
            });
        }
        let shape = self.shape;
        self.scratch.clear()?;
        let (ids, positions, logits) = unsafe {
            let ctx = self.scratch.ctx;
            let graph = self.scratch.graph;
            let ids = sys::ggml_new_tensor_1d(ctx, I32, 1);
            sys::ggml_set_input(ids);
            let positions = sys::ggml_new_tensor_1d(ctx, I32, 1);
            sys::ggml_set_input(positions);
            let mut x = sys::ggml_get_rows(ctx, self.weights.embed, ids);
            for (layer, block) in self.weights.blocks.iter().enumerate() {
                x = decoder_layer(
                    ctx,
                    graph,
                    &shape,
                    &self.caches,
                    block,
                    layer,
                    pos,
                    self.cross_frames,
                    x,
                    positions,
                );
            }
            let normed = rms_norm(ctx, x, self.weights.final_norm, shape.eps);
            let logits = linear(ctx, self.weights.embed, normed);
            sys::ggml_build_forward_expand(graph, logits);
            (ids, positions, logits)
        };
        self.scratch.built();
        let (id, position) = (token as i32, pos as i32);
        self.run(&self.scratch, &[(ids, bytes_of(&[id])), (positions, bytes_of(&[position]))])?;
        let mut values = vec![0.0f32; self.cfg.vocab_size];
        unsafe { sys::ggml_backend_tensor_get(logits, values.as_mut_ptr().cast(), 0, values.len() * 4) };
        self.filled += 1;
        Ok(values)
    }

    /// Allocates the graph, writes the inputs and computes it.
    fn run(&self, scratch: &Scratch, inputs: &[(Tensor, &[u8])]) -> Result<()> {
        unsafe {
            if !sys::ggml_backend_sched_alloc_graph(self.sched, scratch.graph) {
                return Err(Error::Backend("decoder graph"));
            }
            for &(tensor, bytes) in inputs {
                sys::ggml_backend_tensor_set(tensor, bytes.as_ptr().cast(), 0, bytes.len());
            }
            let status = sys::ggml_backend_sched_graph_compute(self.sched, scratch.graph);
            sys::ggml_backend_sched_reset(self.sched);
            if status == sys::ggml_status_GGML_STATUS_SUCCESS {
                Ok(())
            } else {
                Err(Error::Backend("decoder graph compute"))
            }
        }
    }
}

fn bytes_of<T>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// One pre-norm block; `pos` is the slot the current token occupies and
/// `frames` the encoder frames of the region being decoded.
#[allow(clippy::too_many_arguments)]
unsafe fn decoder_layer(
    ctx: Context,
    graph: *mut sys::ggml_cgraph,
    shape: &Shape,
    caches: &Caches,
    block: &Block,
    layer: usize,
    pos: usize,
    frames: usize,
    x: Tensor,
    positions: Tensor,
) -> Tensor {
    let (d, head_dim, heads, kv_heads) = (shape.d_model, shape.head_dim, shape.heads, shape.kv_heads);
    let (es, kv_width, q_width) = (std::mem::size_of::<f32>() as i64, head_dim * kv_heads, head_dim * heads);
    let (cap, cross_cap) = (caches.self_cap as i64, caches.cross_cap as i64);
    let frames = frames as i64;
    let self_base = (layer as i64 * kv_width * cap * es) as usize;
    // The layer stride is the fixed cross capacity; the views below read only
    // this region's `frames` of it.
    let cross_base = (layer as i64 * q_width * cross_cap * es) as usize;
    let slot = (layer as i64 * kv_width * cap + pos as i64 * kv_width) * es;

    let normed = rms_norm(ctx, x, block.norm_self, shape.eps);
    let q = head_norm(ctx, linear(ctx, block.q, normed), block.q_norm, head_dim, heads, 1, shape.eps);
    let k = head_norm(
        ctx,
        linear(ctx, block.k, normed),
        block.k_norm,
        head_dim,
        kv_heads,
        1,
        shape.eps,
    );
    let v = sys::ggml_reshape_3d(ctx, linear(ctx, block.v, normed), head_dim, kv_heads, 1);
    let q = rope(ctx, q, positions, shape);
    store(
        ctx,
        graph,
        rope(ctx, k, positions, shape),
        sys::ggml_view_1d(ctx, caches.k, kv_width, slot as usize),
    );
    store(ctx, graph, v, sys::ggml_view_1d(ctx, caches.v, kv_width, slot as usize));
    // K is read as `[head_dim, len, kv_heads]`: head_dim is the fastest axis in
    // the cache, so those strides are the natural ones. V has to become the
    // value matrix with the frame on ne[0], and its cache keeps head_dim
    // fastest, so the view is permuted and copied once per step.
    let (len, keys_nb, heads_nb) = (pos as i64 + 1, (kv_width * es) as usize, (head_dim * es) as usize);
    let keys = sys::ggml_view_3d(ctx, caches.k, head_dim, len, kv_heads, keys_nb, heads_nb, self_base);
    let values = sys::ggml_view_3d(
        ctx,
        caches.v,
        head_dim,
        kv_heads,
        len,
        (head_dim * es) as usize,
        keys_nb,
        self_base,
    );
    let values = sys::ggml_cont(ctx, sys::ggml_permute(ctx, values, 1, 2, 0, 3));
    let x = sys::ggml_add(
        ctx,
        x,
        linear(ctx, block.out, merge_heads(ctx, attend(ctx, q, keys, values, head_dim), d, 1)),
    );

    let normed = rms_norm(ctx, x, block.norm_cross, shape.eps);
    let q = head_norm(
        ctx,
        linear(ctx, block.cross_q, normed),
        block.cross_q_norm,
        head_dim,
        heads,
        1,
        shape.eps,
    );
    let keys = sys::ggml_view_3d(
        ctx,
        caches.cross_k,
        head_dim,
        frames,
        heads,
        (q_width * es) as usize,
        heads_nb,
        cross_base,
    );
    let values = sys::ggml_view_3d(
        ctx,
        caches.cross_v,
        frames,
        head_dim,
        heads,
        (frames * es) as usize,
        (frames * head_dim * es) as usize,
        cross_base,
    );
    let x = sys::ggml_add(
        ctx,
        x,
        linear(
            ctx,
            block.cross_out,
            merge_heads(ctx, attend(ctx, q, keys, values, head_dim), d, 1),
        ),
    );

    let normed = rms_norm(ctx, x, block.norm_ff, shape.eps);
    sys::ggml_add(ctx, x, swiglu(ctx, normed, block.gate, block.up, block.down))
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if value.total_cmp(&logits[best]) == Ordering::Greater {
            best = index
        }
    }
    best as u32
}

/// Greedy until `eos_token_id` or `max_length`; `step` never runs for the token after EOS.
fn greedy_decode<F>(logits: Vec<f32>, max_length: usize, eos_token_id: u32, mut step: F) -> Result<Vec<u32>>
where
    F: FnMut(u32) -> Result<Vec<f32>>,
{
    let mut out = Vec::new();
    let mut logits = logits;
    loop {
        let next = argmax(&logits);
        if next == eos_token_id || out.len() >= max_length {
            return Ok(out);
        }
        out.push(next);
        logits = step(next)?;
    }
}

#[cfg(test)]
mod tests;
