use super::*;

// The fixture keeps the model's invariant d_model == head_dim * n_heads.
const D: usize = 8;
const HEAD_DIM: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const FFN: usize = 6;
const VOCAB: usize = 10;
const LAYERS: usize = 2;
const ENC: usize = 6;
const FRAMES: usize = 3;
/// Encoder frames the fixture decoder's cross cache is sized for: well above
/// any region the tests begin with.
const MAX_CROSS_FRAMES: usize = 64;
const EPS: f32 = 1.0e-5;
const THETA: f32 = 10_000.0;

/// Deterministic noise in `[-0.5, 0.5)`: no crates, reproducible failures.
fn noise(seed: u64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as u64).wrapping_mul(2654435761) ^ (seed + 1).wrapping_mul(40503)) >> 8) % 1024)
        .map(|v| v as f32 / 1024.0 - 0.5)
        .collect()
}

fn backend() -> sys::ggml_backend_t {
    static LOAD: std::sync::Once = std::sync::Once::new();
    LOAD.call_once(|| unsafe { sys::ggml_backend_load_all() });
    unsafe { sys::ggml_backend_init_by_type(sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_CPU, ptr::null()) }
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= 1.0e-3 * (1.0 + e.abs()), "logit {index}: {a} != {e}");
    }
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Every weight of a miniature decoder, as GGML tensors for the graph and
/// as plain slices for the reference.
struct Fixture {
    ctx: Context,
    entries: Vec<(String, Vec<i64>, Vec<f32>, Tensor)>,
}

impl Fixture {
    fn new() -> Self {
        let (d, head) = (D as i64, HEAD_DIM as i64);
        let (q, kv) = ((HEAD_DIM * HEADS) as i64, (HEAD_DIM * KV_HEADS) as i64);
        let mut spec = vec![
            ("enc_dec_proj.weight".to_owned(), vec![ENC as i64, d]),
            ("dec.embed.token.weight".to_owned(), vec![d, VOCAB as i64]),
            ("dec.final_norm.weight".to_owned(), vec![d]),
        ];
        let block: [(&str, Vec<i64>); 18] = [
            ("norm_self.weight", vec![d]),
            ("self_attn.q.weight", vec![d, q]),
            ("self_attn.k.weight", vec![d, kv]),
            ("self_attn.v.weight", vec![d, kv]),
            ("self_attn.out.weight", vec![q, d]),
            ("self_attn.q_norm.weight", vec![head]),
            ("self_attn.k_norm.weight", vec![head]),
            ("norm_cross.weight", vec![d]),
            ("cross_attn.q.weight", vec![d, q]),
            ("cross_attn.k.weight", vec![d, q]),
            ("cross_attn.v.weight", vec![d, q]),
            ("cross_attn.out.weight", vec![q, d]),
            ("cross_attn.q_norm.weight", vec![head]),
            ("cross_attn.k_norm.weight", vec![head]),
            ("norm_ff.weight", vec![d]),
            ("ffn.gate_proj.weight", vec![d, FFN as i64]),
            ("ffn.up_proj.weight", vec![d, FFN as i64]),
            ("ffn.down_proj.weight", vec![FFN as i64, d]),
        ];
        for layer in 0..LAYERS {
            spec.extend(
                block
                    .iter()
                    .map(|(suffix, dims)| (format!("dec.blocks.{layer}.{suffix}"), dims.clone())),
            );
        }
        let params = sys::ggml_init_params {
            mem_size: 1 << 22,
            mem_buffer: ptr::null_mut(),
            no_alloc: false,
        };
        let ctx = unsafe { sys::ggml_init(params) };
        assert!(!ctx.is_null(), "fixture context");
        let mut entries = Vec::new();
        for (seed, (name, dims)) in spec.into_iter().enumerate() {
            let len = dims.iter().product::<i64>() as usize;
            let values = noise(seed as u64, len);
            let tensor = unsafe { sys::ggml_new_tensor(ctx, F32, dims.len() as i32, dims.as_ptr()) };
            assert!(!tensor.is_null(), "{name}");
            let data = unsafe { std::slice::from_raw_parts_mut((*tensor).data.cast::<f32>(), len) };
            data.copy_from_slice(&values);
            entries.push((name, dims, values, tensor));
        }
        Self { ctx, entries }
    }

    fn entry(&self, name: &str) -> &(String, Vec<i64>, Vec<f32>, Tensor) {
        self.entries
            .iter()
            .find(|entry| entry.0 == name)
            .unwrap_or_else(|| panic!("no tensor {name}"))
    }

    /// Rows, columns and values of a weight, dim 0 fastest.
    fn shape(&self, name: &str) -> (usize, usize, &[f32]) {
        let (_, dims, values, _) = self.entry(name);
        (dims[0] as usize, dims.get(1).map_or(1, |&d| d as usize), values)
    }

    fn lookup(&self, name: &str) -> Option<Tensor> {
        self.entries.iter().find(|entry| entry.0 == name).map(|entry| entry.3)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe { sys::ggml_free(self.ctx) }
    }
}

/// The same decoder on the host: every position in one pass, causal mask and
/// GQA by `head / n_rep`. Structurally independent of the cached graph path,
/// which is what makes it an oracle for the cache.
struct Reference<'a> {
    fixture: &'a Fixture,
}

impl Reference<'_> {
    /// `W · x` for `x` stored `[rows, cols]` → `[out, cols]`, both dim 0 first.
    fn matrix(&self, name: &str, x: &[f32], cols: usize) -> Vec<f32> {
        let (rows, out, w) = self.fixture.shape(name);
        let at = |i: usize, r: usize| w[r + rows * (i % out)] * x[r + rows * (i / out)];
        (0..out * cols).map(|i| (0..rows).map(|r| at(i, r)).sum()).collect()
    }

    /// RMSNorm over the leading axis, once per block of `block` rows.
    fn norm(&self, name: &str, x: &[f32], block: usize, cols: usize) -> Vec<f32> {
        let (_, _, weight) = self.fixture.shape(name);
        let rows = x.len() / cols;
        let mut y = x.to_vec();
        for c in 0..cols {
            for base in (0..rows).step_by(block) {
                let at = base + c * rows;
                let mean = x[at..at + block].iter().map(|v| v * v).sum::<f32>() / block as f32;
                let scale = 1.0 / (mean + EPS).sqrt();
                for i in 0..block {
                    y[at + i] = x[at + i] * scale * weight[i];
                }
            }
        }
        y
    }

    /// NeoX RoPE over a whole sequence, one position per column.
    fn rotate(&self, x: &mut [f32], block: usize, cols: usize) {
        let (half, rows) = (block / 2, x.len() / cols);
        for c in 0..cols {
            for base in (0..rows).step_by(block) {
                let at = base + c * rows;
                for i in 0..half {
                    let (sin, cos) = (THETA.powf(-2.0 * i as f32 / block as f32) * c as f32).sin_cos();
                    let (a, b) = (x[at + i], x[at + i + half]);
                    x[at + i] = a * cos - b * sin;
                    x[at + i + half] = a * sin + b * cos;
                }
            }
        }
    }

    /// One attention call over every position: queries from `x`, keys and
    /// values from `x` itself (causal, GQA) or from the projected encoder.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        prefix: &str,
        norm: &str,
        x: &[f32],
        source: &[f32],
        source_cols: usize,
        tokens: usize,
        causal: bool,
        rotate: bool,
    ) -> Vec<f32> {
        let (heads, cols) = if causal { (KV_HEADS, tokens) } else { (HEADS, source_cols) };
        let (scale, ratio) = ((HEAD_DIM as f32).sqrt(), HEADS / KV_HEADS);
        let hidden = self.norm(norm, x, D, tokens);
        let from = if causal { hidden.as_slice() } else { source };
        let q = self.matrix(&format!("{prefix}.q.weight"), &hidden, tokens);
        let mut q = self.norm(&format!("{prefix}.q_norm.weight"), &q, HEAD_DIM, tokens);
        let k = self.matrix(&format!("{prefix}.k.weight"), from, cols);
        let mut k = self.norm(&format!("{prefix}.k_norm.weight"), &k, HEAD_DIM, cols);
        let v = self.matrix(&format!("{prefix}.v.weight"), from, cols);
        if rotate {
            self.rotate(&mut q, HEAD_DIM, tokens);
            self.rotate(&mut k, HEAD_DIM, cols);
        }
        let mut out = vec![0.0f32; HEAD_DIM * HEADS * tokens];
        for head in 0..HEADS {
            for c in 0..tokens {
                let cache = if causal { head / ratio } else { head };
                let limit = if causal { c + 1 } else { cols };
                let scores: Vec<f32> = (0..limit)
                    .map(|p| {
                        (0..HEAD_DIM)
                            .map(|i| q[i + HEAD_DIM * (head + HEADS * c)] * k[i + HEAD_DIM * (cache + heads * p)])
                            .sum::<f32>()
                            / scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let total: f32 = scores.iter().map(|score| (score - max).exp()).sum();
                for (p, score) in scores.iter().enumerate() {
                    for i in 0..HEAD_DIM {
                        out[i + HEAD_DIM * (head + HEADS * c)] +=
                            (score - max).exp() / total * v[i + HEAD_DIM * (cache + heads * p)];
                    }
                }
            }
        }
        self.matrix(&format!("{prefix}.out.weight"), &out, tokens)
    }

    /// Logits of the last position, for the whole sequence at once.
    fn logits(&self, encoder: &[f32], frames: usize, tokens: &[u32], rotate: bool) -> Vec<f32> {
        let n = tokens.len();
        let (_, _, embed) = self.fixture.shape("dec.embed.token.weight");
        let mut x = vec![0.0f32; D * n];
        for (c, &token) in tokens.iter().enumerate() {
            for i in 0..D {
                x[i + D * c] = embed[i + D * token as usize];
            }
        }
        let encoder = self.matrix("enc_dec_proj.weight", encoder, frames);
        for layer in 0..LAYERS {
            let at = |kind: &str| format!("dec.blocks.{layer}.{kind}");
            let attended = self.attend(&at("self_attn"), &at("norm_self.weight"), &x, &x, n, n, true, rotate);
            // Binding to the outer `x`, not a shadowing `let`: a shadow would
            // hand the next layer the embedding instead of this layer's output.
            x = add(&x, &attended);
            let attended = self.attend(
                &at("cross_attn"),
                &at("norm_cross.weight"),
                &x,
                &encoder,
                frames,
                n,
                false,
                false,
            );
            x = add(&x, &attended);
            let hidden = self.norm(&at("norm_ff.weight"), &x, D, n);
            let gated = self.matrix(&at("ffn.gate_proj.weight"), &hidden, n);
            let up = self.matrix(&at("ffn.up_proj.weight"), &hidden, n);
            let mixed: Vec<f32> = gated.iter().zip(&up).map(|(g, u)| u * g / (1.0 + (-g).exp())).collect();
            x = add(&x, &self.matrix(&at("ffn.down_proj.weight"), &mixed, n));
        }
        let normed = self.norm("dec.final_norm.weight", &x, D, n);
        self.matrix("dec.embed.token.weight", &normed, n)[VOCAB * (n - 1)..].to_vec()
    }
}

fn decoder(fixture: &Fixture) -> Decoder {
    let config = DecoderConfig {
        d_model: D,
        n_layers: LAYERS,
        n_heads: HEADS,
        n_kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        d_ff: FFN,
        vocab_size: VOCAB,
        encoder_d_model: ENC,
        tied_head: true,
        qk_norm: true,
        rms_norm_eps: EPS,
        rope_theta: THETA,
        max_position_embeddings: 64,
        eos_token_id: 3,
        max_length: 8,
    };
    Decoder::new(&config, |name| fixture.lookup(name), backend(), MAX_CROSS_FRAMES).unwrap()
}

/// Four query heads over two cache heads, one step at a time, against one
/// pass over all positions: a wrong head pairing or a broken cache shows.
#[test]
fn gqa_broadcast_and_kv_cache_match_a_full_pass() {
    let fixture = Fixture::new();
    let encoder = noise(99, ENC * FRAMES);
    let tokens = [4u32, 9, 2, 6];
    let mut decoder = decoder(&fixture);
    decoder.begin(&encoder, FRAMES, tokens.len()).unwrap();
    for (seen, &token) in tokens.iter().enumerate() {
        let logits = decoder.feed(token).unwrap();
        assert_close(
            &logits,
            &Reference { fixture: &fixture }.logits(&encoder, FRAMES, &tokens[..=seen], true),
        );
    }
}

/// Two begins with different frame counts share one cross-cache allocation:
/// the cache is sized once for the longest region, and the reuse still
/// computes the right logits (review finding 5).
#[test]
fn different_region_lengths_reuse_the_cross_cache() {
    let fixture = Fixture::new();
    let mut decoder = decoder(&fixture);
    let first = noise(99, ENC * FRAMES);
    decoder.begin(&first, FRAMES, 2).unwrap();
    let buffer = decoder.caches.buffer;
    assert_eq!(decoder.caches.cross_cap, MAX_CROSS_FRAMES);
    // A longer region must not reallocate the cross cache.
    let second = noise(98, ENC * (FRAMES + 2));
    decoder.begin(&second, FRAMES + 2, 2).unwrap();
    assert_eq!(decoder.caches.buffer, buffer, "the cross cache was reallocated");
    assert_eq!(decoder.caches.cross_cap, MAX_CROSS_FRAMES);
    // And the reused cache still attends over exactly the new region's frames.
    let tokens = [4u32, 9];
    for (seen, &token) in tokens.iter().enumerate() {
        let logits = decoder.feed(token).unwrap();
        assert_close(
            &logits,
            &Reference { fixture: &fixture }.logits(&second, FRAMES + 2, &tokens[..=seen], true),
        );
    }
}

#[test]
fn rope_is_the_identity_at_position_zero() {
    let fixture = Fixture::new();
    let encoder = noise(7, ENC * FRAMES);
    let tokens = [5u32];
    let expected = Reference { fixture: &fixture }.logits(&encoder, FRAMES, &tokens, false);
    let mut decoder = decoder(&fixture);
    decoder.begin(&encoder, FRAMES, tokens.len()).unwrap();
    assert_close(&decoder.feed(tokens[0]).unwrap(), &expected);
}

/// At the first position the cache holds one key, so its softmax is a delta
/// and the attention output must be the projected value of that position,
/// repeated over the query heads that share its cache head. Pinned without
/// the sequence oracle: this is the shape a head layout or a cache stride
/// mistake breaks, and the oracle would only repeat it.
#[test]
fn a_single_position_returns_the_projected_value() {
    let fixture = Fixture::new();
    let encoder = noise(7, ENC * FRAMES);
    let token = 5u32;
    let mut decoder = decoder(&fixture);
    decoder.begin(&encoder, FRAMES, 1).unwrap();
    let block = &decoder.weights.blocks[0];
    let shape = decoder.shape;
    let (d, head_dim, heads, kv_heads) = (D as i64, HEAD_DIM as i64, HEADS as i64, KV_HEADS as i64);
    let (es, kv_width) = (std::mem::size_of::<f32>() as i64, head_dim * kv_heads);

    let merged = unsafe {
        let scratch = Scratch::open().unwrap();
        let ctx = scratch.ctx;
        let ids = sys::ggml_new_tensor_1d(ctx, I32, 1);
        sys::ggml_set_input(ids);
        let positions = sys::ggml_new_tensor_1d(ctx, I32, 1);
        sys::ggml_set_input(positions);

        let normed = rms_norm(
            ctx,
            sys::ggml_get_rows(ctx, decoder.weights.embed, ids),
            block.norm_self,
            shape.eps,
        );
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
        let q = rope(ctx, q, positions, &shape);
        let k = rope(ctx, k, positions, &shape);
        store(ctx, scratch.graph, k, sys::ggml_view_1d(ctx, decoder.caches.k, kv_width, 0));
        store(ctx, scratch.graph, v, sys::ggml_view_1d(ctx, decoder.caches.v, kv_width, 0));

        let keys = sys::ggml_view_3d(
            ctx,
            decoder.caches.k,
            head_dim,
            1,
            kv_heads,
            (kv_width * es) as usize,
            (head_dim * es) as usize,
            0,
        );
        let values = sys::ggml_view_3d(
            ctx,
            decoder.caches.v,
            head_dim,
            kv_heads,
            1,
            (head_dim * es) as usize,
            (kv_width * es) as usize,
            0,
        );
        let values = sys::ggml_cont(ctx, sys::ggml_permute(ctx, values, 1, 2, 0, 3));
        let merged = merge_heads(ctx, attend(ctx, q, keys, values, head_dim), d, 1);
        sys::ggml_set_output(merged);
        sys::ggml_build_forward_expand(scratch.graph, merged);

        let id = token as i32;
        let position = 0i32;
        decoder
            .run(&scratch, &[(ids, bytes_of(&[id])), (positions, bytes_of(&[position]))])
            .unwrap();
        let mut values = vec![0.0f32; d as usize];
        sys::ggml_backend_tensor_get(merged, values.as_mut_ptr().cast(), 0, values.len() * 4);
        values
    };

    let r = Reference { fixture: &fixture };
    let (_, _, embed) = fixture.shape("dec.embed.token.weight");
    let x: Vec<f32> = (0..D).map(|i| embed[i + D * token as usize]).collect();
    let hidden = r.norm("dec.blocks.0.norm_self.weight", &x, D, 1);
    let v = r.matrix("dec.blocks.0.self_attn.v.weight", &hidden, 1);
    let ratio = HEADS / KV_HEADS;
    for head in 0..HEADS {
        for i in 0..HEAD_DIM {
            let got = merged[i + HEAD_DIM * head];
            let want = v[i + HEAD_DIM * (head / ratio)];
            assert!((got - want).abs() < 1e-5, "head {head} dim {i}: {got} != {want}");
        }
    }
}

#[test]
fn greedy_stops_at_eos_and_at_max_length() {
    // The EOS id is a parameter, not a constant: 3 ends the loop when it is
    // the configured id and is an ordinary token when it is not.
    let mut eos = vec![0.0f32; VOCAB];
    eos[3] = 1.0;
    let stopped = greedy_decode(eos, 8, 3, |_| Err(Error::Ggml("the loop must not step past EOS"))).unwrap();
    assert!(stopped.is_empty());
    let mut steady = vec![0.0f32; VOCAB];
    steady[5] = 1.0;
    assert_eq!(
        greedy_decode(steady.clone(), 4, 3, |_| Ok(steady.clone())).unwrap(),
        [5, 5, 5, 5]
    );
    // With EOS configured as 7, token 3 is emitted and 7 ends the generation.
    let mut first = vec![0.0f32; VOCAB];
    first[3] = 1.0;
    let mut last = vec![0.0f32; VOCAB];
    last[7] = 1.0;
    assert_eq!(greedy_decode(first, 8, 7, |_| Ok(last.clone())).unwrap(), [3]);
}
