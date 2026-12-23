use std::collections::HashMap;
use std::ffi::CString;

use super::*;
use crate::{Error, Result};

/// A CPU backend for one test. Loading the backend modules is process-wide,
/// so it happens once.
pub(crate) struct Device {
    pub backend: sys::ggml_backend_t,
}

impl Device {
    pub(crate) fn new() -> Self {
        unsafe {
            static LOAD: std::sync::Once = std::sync::Once::new();
            LOAD.call_once(|| sys::ggml_backend_load_all());
            let backend =
                sys::ggml_backend_init_by_type(sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_CPU, std::ptr::null());
            assert!(!backend.is_null(), "cpu backend");
            Self { backend }
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe { sys::ggml_backend_free(self.backend) };
    }
}

/// How a test weight is filled: noise in `[-1, 1)`, noise in `[0.5, 1.5)`
/// for variances, or ones for norm weights.
#[derive(Clone, Copy)]
pub(crate) enum Init {
    Noise,
    Positive,
    One,
}

/// The weight context of a test: tensors are created without data, one
/// buffer is allocated for all of them in `seal`. Dimensions are in graph
/// order (`ne[0]` first), like the GGUF.
pub(crate) struct Weights<'a> {
    device: &'a Device,
    ctx: Context,
    buffer: sys::ggml_backend_buffer_t,
    tensors: HashMap<String, Tensor>,
    data: HashMap<String, Vec<f32>>,
    seed: u32,
}

impl<'a> Weights<'a> {
    pub(crate) fn new(device: &'a Device) -> Self {
        let ctx = unsafe {
            sys::ggml_init(sys::ggml_init_params {
                mem_size: 64 * 1024 * 1024,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        assert!(!ctx.is_null(), "weight context");
        Self {
            device,
            ctx,
            buffer: std::ptr::null_mut(),
            tensors: HashMap::new(),
            data: HashMap::new(),
            seed: 0x5eed_1234,
        }
    }

    fn noise(&mut self, count: usize) -> Vec<f32> {
        self.seed = self.seed.wrapping_add(0x9e37_79b9);
        noise(count, self.seed)
    }

    /// Registers a weight; the data is uploaded by `seal`.
    pub(crate) fn add(&mut self, name: &str, dims: &[i64], init: Init) {
        let count = dims.iter().product::<i64>() as usize;
        let mut data = self.noise(count);
        match init {
            Init::Noise => {}
            Init::Positive => data.iter_mut().for_each(|value| *value = value.abs() + 0.5),
            Init::One => data.iter_mut().for_each(|value| *value = 1.0),
        }
        unsafe {
            let tensor = sys::ggml_new_tensor(self.ctx, sys::ggml_type_GGML_TYPE_F32, dims.len() as i32, dims.as_ptr());
            let label = CString::new(name).expect("tensor name without NUL");
            sys::ggml_set_name(tensor, label.as_ptr());
            self.tensors.insert(name.to_owned(), tensor);
            self.data.insert(name.to_owned(), data);
        }
    }

    /// Allocates the one buffer that backs every registered weight.
    pub(crate) fn seal(&mut self) {
        unsafe {
            self.buffer = sys::ggml_backend_alloc_ctx_tensors(self.ctx, self.device.backend);
            assert!(!self.buffer.is_null(), "weight buffer");
            for (name, values) in &self.data {
                sys::ggml_backend_tensor_set(
                    self.tensors[name],
                    values.as_ptr().cast(),
                    0,
                    std::mem::size_of_val(values.as_slice()),
                );
            }
        }
    }

    pub(crate) fn get(&self, name: &str) -> Tensor {
        *self.tensors.get(name).unwrap_or_else(|| panic!("no test weight {name}"))
    }

    pub(crate) fn values(&self, name: &str) -> &[f32] {
        self.data.get(name).unwrap_or_else(|| panic!("no test weight {name}"))
    }

    pub(crate) fn lookup(&self) -> impl Fn(&str) -> Option<Tensor> + '_ {
        |name| self.tensors.get(name).copied()
    }
}

impl Drop for Weights<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.buffer.is_null() {
                sys::ggml_backend_buffer_free(self.buffer);
            }
            sys::ggml_free(self.ctx);
        }
    }
}

/// A graph context with the allocation and compute the runtime does in production.
pub(crate) struct Graph<'a> {
    device: &'a Device,
    pub ctx: Context,
    graph: *mut sys::ggml_cgraph,
    allocator: sys::ggml_gallocr_t,
    inputs: Vec<(Tensor, Vec<f32>)>,
    outputs: Vec<Tensor>,
}

impl<'a> Graph<'a> {
    pub(crate) fn new(device: &'a Device) -> Self {
        unsafe {
            let ctx = sys::ggml_init(sys::ggml_init_params {
                mem_size: 128 * 1024 * 1024,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            });
            assert!(!ctx.is_null(), "graph context");
            let graph = sys::ggml_new_graph_custom(ctx, 8192, false);
            assert!(!graph.is_null(), "graph");
            Self {
                device,
                ctx,
                graph,
                allocator: std::ptr::null_mut(),
                inputs: Vec::new(),
                outputs: Vec::new(),
            }
        }
    }

    /// Creates a graph input filled at compute time; `dims` as in `ne`.
    pub(crate) fn input(&mut self, dims: &[i64], data: Vec<f32>) -> Tensor {
        unsafe {
            let tensor = sys::ggml_new_tensor(self.ctx, sys::ggml_type_GGML_TYPE_F32, dims.len() as i32, dims.as_ptr());
            self.inputs.push((tensor, data));
            tensor
        }
    }

    pub(crate) fn output(&mut self, tensor: Tensor) {
        self.outputs.push(tensor);
    }

    pub(crate) fn compute(&mut self) -> Result<()> {
        unsafe {
            for output in &self.outputs {
                sys::ggml_set_output(*output);
                sys::ggml_build_forward_expand(self.graph, *output);
            }
            if self.allocator.is_null() {
                let buffer_type = sys::ggml_backend_get_default_buffer_type(self.device.backend);
                self.allocator = sys::ggml_gallocr_new(buffer_type);
                if self.allocator.is_null() || !sys::ggml_gallocr_alloc_graph(self.allocator, self.graph) {
                    return Err(Error::Backend("ggml_gallocr_alloc_graph"));
                }
            }
            for (tensor, data) in &self.inputs {
                sys::ggml_backend_tensor_set(*tensor, data.as_ptr().cast(), 0, std::mem::size_of_val(data.as_slice()));
            }
            if sys::ggml_backend_graph_compute(self.device.backend, self.graph) != sys::ggml_status_GGML_STATUS_SUCCESS {
                return Err(Error::Backend("ggml_backend_graph_compute"));
            }
            Ok(())
        }
    }

    pub(crate) fn read(&self, tensor: Tensor) -> Vec<f32> {
        unsafe {
            let count = sys::ggml_nelements(tensor) as usize;
            let mut values = vec![0.0f32; count];
            sys::ggml_backend_tensor_get(tensor, values.as_mut_ptr().cast(), 0, count * 4);
            values
        }
    }
}

impl Drop for Graph<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.allocator.is_null() {
                sys::ggml_gallocr_free(self.allocator);
            }
            sys::ggml_free(self.ctx);
        }
    }
}

/// Flat offset of `indices` in a `dims` tensor, `ne[0]` fastest.
pub(crate) fn offset(dims: &[i64], indices: &[usize]) -> usize {
    let mut stride = 1;
    let mut flat = 0;
    for (dim, index) in dims.iter().zip(indices) {
        flat += stride * index;
        stride *= *dim as usize;
    }
    flat
}

/// The shape of a tensor as `ne`.
pub(crate) fn shape(tensor: Tensor) -> Vec<i64> {
    let ne = unsafe { (*tensor).ne };
    vec![ne[0], ne[1], ne[2], ne[3]]
}

pub(crate) fn finite(values: &[f32]) {
    assert!(
        values.iter().all(|value| value.is_finite()),
        "graph produced a non-finite value"
    );
}

pub(crate) fn noise(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
}

#[test]
fn batch_norm_matches_the_hand_computation() {
    let device = Device::new();
    let mut weights = Weights::new(&device);
    weights.add("scale", &[4], Init::Noise);
    weights.add("shift", &[4], Init::Noise);
    weights.add("mean", &[4], Init::Noise);
    weights.add("variance", &[4], Init::Positive);
    weights.seal();
    let channel = [0.5f32, -1.5, 2.0, 0.0];
    let dims = [4i64, 3, 1];
    let values = vec![channel[0], channel[1], channel[2], channel[3]].repeat(3);

    let mut graph = Graph::new(&device);
    let x = graph.input(&dims, values);
    let y = unsafe {
        batch_norm(
            graph.ctx,
            x,
            weights.get("scale"),
            weights.get("shift"),
            weights.get("mean"),
            weights.get("variance"),
            1e-5,
        )
    };
    graph.output(y);
    graph.compute().unwrap();
    let actual = graph.read(y);

    let (scale, shift, mean, variance) = (
        weights.values("scale"),
        weights.values("shift"),
        weights.values("mean"),
        weights.values("variance"),
    );
    for frame in 0..3 {
        for c in 0..4 {
            let want = (channel[c] - mean[c]) / (variance[c] + 1e-5).sqrt() * scale[c] + shift[c];
            let got = actual[offset(&dims, &[c, frame, 0])];
            assert!((got - want).abs() < 1e-5, "channel {c} frame {frame}: {got} != {want}");
        }
    }
}

#[test]
fn depthwise_convolution_matches_the_hand_computation() {
    let device = Device::new();
    let mut weights = Weights::new(&device);
    weights.add("kernel", &[3, 1, 2], Init::Noise);
    weights.add("shift", &[2], Init::Noise);
    weights.seal();
    // [channels, frames, batch]
    let dims = [2i64, 4, 1];
    let values: Vec<f32> = vec![1.0, 2.0, -1.0, 0.5, 3.0, 4.0, 2.0, -2.0];

    let mut graph = Graph::new(&device);
    let x = graph.input(&dims, values.clone());
    let y = unsafe { conv1d_depthwise(graph.ctx, x, weights.get("kernel"), weights.get("shift")) };
    graph.output(y);
    graph.compute().unwrap();
    let actual = graph.read(y);

    let taps = weights.values("kernel");
    let shift = weights.values("shift");
    for c in 0..2 {
        for frame in 0..4 {
            let mut want = shift[c];
            for tap in 0..3 {
                let source = frame as isize + tap as isize - 1;
                if source < 0 || source >= 4 {
                    continue;
                }
                want += taps[offset(&[3, 1, 2], &[tap, 0, c])] * values[offset(&dims, &[c, source as usize, 0])];
            }
            let got = actual[offset(&dims, &[c, frame, 0])];
            assert!((got - want).abs() < 1e-5, "channel {c} frame {frame}: {got} != {want}");
        }
    }
}

#[test]
fn depthwise_convolution_2d_matches_the_hand_computation() {
    let device = Device::new();
    let mut weights = Weights::new(&device);
    weights.add("kernel", &[3, 3, 1, 2], Init::Noise);
    weights.add("shift", &[2], Init::Noise);
    weights.seal();
    // [width, height, channels, batch]
    let dims = [5i64, 5, 2, 1];
    let values: Vec<f32> = (0..50).map(|i| i as f32 * 0.25 - 6.0).collect();

    let mut graph = Graph::new(&device);
    let x = graph.input(&dims, values.clone());
    let y = unsafe { conv2d_depthwise(graph.ctx, x, weights.get("kernel"), weights.get("shift"), 2, 1) };
    graph.output(y);
    graph.compute().unwrap();
    let actual = graph.read(y);

    // Stride 2, pad 1, 3x3 kernel: (5 + 2 - 3) / 2 + 1 = 3 per spatial axis.
    let out_dims = [3i64, 3, 2, 1];
    assert_eq!(shape(y), vec![3, 3, 2, 1]);
    let taps = weights.values("kernel");
    let shift = weights.values("shift");
    for oy in 0..3usize {
        for ox in 0..3usize {
            for c in 0..2usize {
                let mut want = shift[c];
                for iy in 0..3usize {
                    for ix in 0..3usize {
                        // Padded coordinate; the one-pixel border reads as zero.
                        let (w, h) = (ox * 2 + ix, oy * 2 + iy);
                        if w == 0 || w > 5 || h == 0 || h > 5 {
                            continue;
                        }
                        want += taps[offset(&[3, 3, 1, 2], &[ix, iy, 0, c])] * values[offset(&dims, &[w - 1, h - 1, c, 0])];
                    }
                }
                let got = actual[offset(&out_dims, &[ox, oy, c, 0])];
                assert!(
                    (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                    "ox {ox} oy {oy} channel {c}: {got} != {want}"
                );
            }
        }
    }
}

#[test]
fn rope_rotates_by_the_inverse_frequencies() {
    let device = Device::new();
    let (head_dim, heads, frames) = (8usize, 2usize, 3usize);
    let theta = 10_000.0f32;
    let dims = [head_dim as i64, heads as i64, frames as i64, 1];
    let values = noise(heads * frames * head_dim, 7);

    let mut graph = Graph::new(&device);
    let x = graph.input(&dims, values.clone());
    let y = unsafe { rope_neox(graph.ctx, x, head_dim as i64, theta) };
    graph.output(y);
    graph.compute().unwrap();
    let actual = graph.read(y);

    let half = head_dim / 2;
    for head in 0..heads {
        for frame in 0..frames {
            for pair in 0..half {
                let inv_freq = theta.powf(-2.0 * pair as f32 / head_dim as f32);
                let (sin, cos) = (frame as f32 * inv_freq).sin_cos();
                let a = values[offset(&dims, &[pair, head, frame, 0])];
                let b = values[offset(&dims, &[pair + half, head, frame, 0])];
                let want = [a * cos - b * sin, a * sin + b * cos];
                let got = [
                    actual[offset(&dims, &[pair, head, frame, 0])],
                    actual[offset(&dims, &[pair + half, head, frame, 0])],
                ];
                for i in 0..2 {
                    assert!(
                        (got[i] - want[i]).abs() < 1e-4,
                        "head {head} frame {frame} pair {pair}: {got:?} != {want:?}"
                    );
                }
            }
            // A rotation keeps the length of every head.
            let before: f32 = (0..head_dim)
                .map(|d| values[offset(&dims, &[d, head, frame, 0])].powi(2))
                .sum();
            let after: f32 = (0..head_dim)
                .map(|d| actual[offset(&dims, &[d, head, frame, 0])].powi(2))
                .sum();
            assert!((before - after).abs() < 1e-4, "{before} != {after}");
        }
    }
}

#[test]
fn attention_keeps_the_residual_and_stays_finite() {
    let device = Device::new();
    let (d_model, heads, head_dim, frames) = (16i64, 2i64, 8i64, 5i64);
    let mut weights = Weights::new(&device);
    for name in ["q", "k", "v", "out"] {
        weights.add(&format!("{name}.weight"), &[d_model, heads * head_dim], Init::Noise);
    }
    weights.add("out.shift", &[d_model], Init::Noise);
    weights.add("q.norm", &[head_dim], Init::One);
    weights.add("k.norm", &[head_dim], Init::One);
    weights.add("norm", &[d_model], Init::One);
    weights.seal();

    let mut graph = Graph::new(&device);
    let x = graph.input(&[d_model, frames, 1], noise((d_model * frames) as usize, 11));
    let params = AttentionParams {
        heads,
        head_dim,
        rope_theta: 10_000.0,
        eps: 1e-6,
    };
    let attention = Attention {
        q: weights.get("q.weight"),
        k: weights.get("k.weight"),
        v: weights.get("v.weight"),
        out: weights.get("out.weight"),
        out_bias: weights.get("out.shift"),
        q_norm: weights.get("q.norm"),
        k_norm: weights.get("k.norm"),
    };
    let y = unsafe { attention_block(graph.ctx, x, weights.get("norm"), &params, &attention) };
    graph.output(y);
    graph.compute().unwrap();

    assert_eq!(shape(y), vec![d_model, frames, 1, 1]);
    let actual = graph.read(y);
    finite(&actual);
    // The residual is in there, so the output cannot be a zero tensor.
    assert!(actual.iter().any(|value| value.abs() > 1e-6));
}
