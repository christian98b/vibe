//! Backend registry, graph scratch context and compute for the Cohere graphs.
//!
//! The weights stay where the loader put them, so a runtime only decides where
//! the intermediate tensors live: either the CPU backend, or a GPU backend with
//! the CPU as fallback for the ops the device does not implement. Every call to
//! [`Runtime::execute`] takes the graph and the values of its input tensors.

use std::ptr;
use std::time::Instant;

use crate::{sys, Error, Result};

/// Nodes a graph may hold. The 48-layer encoder of the 2B variant needs about
/// 2.5 k nodes, a decode step a few hundred; the margin keeps a longer clip or a
/// wider variant from overrunning the buffer.
const GRAPH_NODES: usize = 16_384;

/// Scratch memory for the tensor metadata of one graph, outside the data buffer.
///
/// Measured on the nano model (review finding 13): one region's encoder + heads
/// graph holds 3293 nodes — independent of the region's length, since every op
/// batches over the frame axis — and with `ggml_tensor_overhead()` of 368 bytes
/// plus `ggml_graph_overhead_custom(GRAPH_NODES)` of 659,632 bytes the arena
/// needs at most ~1.9 MB (the node count includes foreign weight tensors, so
/// this overestimates). 8 MB keeps a 4x margin and covers a 48-layer variant
/// at roughly twice the nodes. The context is still built per region: ggml has
/// no arena reset, every build consumes arena permanently, and exhaustion
/// aborts the process (measured: SIGABRT), so reusing one context across
/// regions is not safe; the saving is the 8x smaller allocation.
const GRAPH_CONTEXT_BYTES: usize = 8 * 1024 * 1024;

/// Nodes a decoder step graph may hold; eight layers need about 40 each. The
/// decoder's scheduler and its scratch context below are sized by this.
pub(crate) const DECODER_GRAPH_NODES: usize = 2048;

/// One graph context and the graph built in it, freed together. The decoder
/// reuses one scratch across its steps instead of opening one per token: the
/// graph is cleared between builds, and the context is reopened when its arena
/// — one tensor struct per node, DECODER_GRAPH_NODES of them — could run out
/// (review finding 13).
pub(crate) struct Scratch {
    pub(crate) ctx: *mut sys::ggml_context,
    pub(crate) graph: *mut sys::ggml_cgraph,
    /// Nodes the builds since the context was opened put in the arena.
    nodes: usize,
    /// Nodes of the last build: the estimate of what the next one will take.
    last: usize,
}

impl Scratch {
    pub(crate) fn open() -> Result<Self> {
        unsafe {
            let mem_size =
                DECODER_GRAPH_NODES * sys::ggml_tensor_overhead() + sys::ggml_graph_overhead_custom(DECODER_GRAPH_NODES, false);
            let params = sys::ggml_init_params {
                mem_size,
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            };
            let ctx = sys::ggml_init(params);
            if ctx.is_null() {
                return Err(Error::Ggml("decoder graph context"));
            }
            let graph = sys::ggml_new_graph_custom(ctx, DECODER_GRAPH_NODES, false);
            if !graph.is_null() {
                return Ok(Self {
                    ctx,
                    graph,
                    nodes: 0,
                    last: 0,
                });
            }
            sys::ggml_free(ctx);
            Err(Error::Ggml("decoder graph"))
        }
    }

    /// Clears the graph for the next build, reopening the context first when
    /// the builds so far plus the last build's size could fill the arena.
    pub(crate) fn clear(&mut self) -> Result<()> {
        if self.nodes + self.last.max(1) > DECODER_GRAPH_NODES * 3 / 4 {
            *self = Self::open()?;
        } else {
            unsafe { sys::ggml_graph_clear(self.graph) };
        }
        Ok(())
    }

    /// Records the size of the build that just ran, as the next build's estimate.
    pub(crate) fn built(&mut self) {
        self.last = unsafe { sys::ggml_graph_n_nodes(self.graph) as usize };
        self.nodes += self.last;
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        unsafe { sys::ggml_free(self.ctx) }
    }
}

pub(crate) struct Runtime {
    /// The device the graph runs on.
    primary: sys::ggml_backend_t,
    /// CPU backend the scheduler falls back to; null on the CPU-only path.
    fallback: sys::ggml_backend_t,
    /// Null on the CPU-only path, which allocates through a gallocr instead.
    scheduler: sys::ggml_backend_sched_t,
    /// `primary` was created here, so dropping frees it.
    owned: bool,
}

/// Threads the CPU backend runs with: `COHERE_THREADS` when set, else most of
/// the machine, leaving one core for the rest of the app.
fn thread_count() -> i32 {
    std::env::var("COHERE_THREADS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .filter(|threads| *threads > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|count| count.get())
                .map(|threads| (threads * 3 / 4).max(1).min(i32::MAX as usize) as i32)
                .unwrap_or(4)
        })
}

/// A CPU backend the caller frees: the decoder allocates its KV caches on it
/// when no weights were uploaded.
pub(crate) fn cpu_backend() -> Result<sys::ggml_backend_t> {
    let backend = unsafe { init_cpu_backend(thread_count()) };
    if backend.is_null() {
        Err(Error::Ggml("cpu backend init"))
    } else {
        Ok(backend)
    }
}

impl Runtime {
    /// Runs on the CPU backend alone.
    pub(crate) fn new() -> Result<Self> {
        let backend = unsafe { init_cpu_backend(thread_count()) };
        if backend.is_null() {
            return Err(Error::Ggml("cpu backend init"));
        }
        Ok(Self {
            primary: backend,
            fallback: ptr::null_mut(),
            scheduler: ptr::null_mut(),
            owned: true,
        })
    }

    /// Runs on `backend` when one is given, and schedules unsupported nodes to a
    /// CPU backend beside it. Without a backend this is [`Runtime::new`].
    pub(crate) fn accelerated(backend: Option<sys::ggml_backend_t>) -> Result<Self> {
        let Some(primary) = backend else {
            return Self::new();
        };
        let fallback = unsafe { init_cpu_backend(1) };
        if fallback.is_null() {
            return Ok(Self {
                primary,
                fallback: ptr::null_mut(),
                scheduler: ptr::null_mut(),
                owned: false,
            });
        }
        let mut backends = [primary, fallback];
        let scheduler = unsafe {
            sys::ggml_backend_sched_new(
                backends.as_mut_ptr(),
                ptr::null_mut(),
                backends.len() as i32,
                GRAPH_NODES,
                false,
                false,
            )
        };
        if scheduler.is_null() {
            unsafe { sys::ggml_backend_free(fallback) };
            return Err(Error::Backend("ggml_backend_sched_new"));
        }
        Ok(Self {
            primary,
            fallback,
            scheduler,
            owned: false,
        })
    }

    /// Uploads the input values and computes the graph once.
    ///
    /// # Safety
    /// Every tensor in `inputs` must belong to `graph` and stay alive, and each
    /// value slice must hold exactly as many elements as its tensor.
    pub(crate) unsafe fn execute(&self, graph: &mut Graph, inputs: &[(*mut sys::ggml_tensor, &[f32])]) -> Result<()> {
        let started = Instant::now();
        let nodes = sys::ggml_graph_n_nodes(graph.graph);
        for &(tensor, values) in inputs {
            debug_assert_eq!(
                sys::ggml_nelements(tensor) as usize,
                values.len(),
                "input tensor does not match its value count"
            );
            sys::ggml_set_input(tensor);
        }
        if self.scheduler.is_null() {
            if graph.allocator.is_null() {
                graph.allocator = sys::ggml_gallocr_new(sys::ggml_backend_get_default_buffer_type(self.primary));
                if graph.allocator.is_null() || !sys::ggml_gallocr_alloc_graph(graph.allocator, graph.graph) {
                    return Err(Error::Backend("ggml_gallocr_alloc_graph"));
                }
            }
        } else if !graph.scheduled {
            // Left to the scheduler: a node the GPU cannot run goes to the CPU
            // backend together with the copies its inputs and outputs need.
            sys::ggml_backend_sched_reset(self.scheduler);
            if !sys::ggml_backend_sched_alloc_graph(self.scheduler, graph.graph) {
                return Err(Error::Backend("ggml_backend_sched_alloc_graph"));
            }
            graph.scheduled = true;
        }
        for &(tensor, values) in inputs {
            sys::ggml_backend_tensor_set(tensor, values.as_ptr().cast(), 0, std::mem::size_of_val(values));
        }
        let status = if self.scheduler.is_null() {
            sys::ggml_backend_graph_compute(self.primary, graph.graph)
        } else {
            sys::ggml_backend_sched_graph_compute(self.scheduler, graph.graph)
        };
        if status != sys::ggml_status_GGML_STATUS_SUCCESS {
            return Err(Error::Backend("ggml graph compute"));
        }
        tracing::trace!(
            "backend={} nodes={} inputs={} elapsed_ms={}",
            if self.owned { "cpu" } else { "gpu" },
            nodes,
            inputs.len(),
            started.elapsed().as_millis()
        );
        Ok(())
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            if !self.scheduler.is_null() {
                sys::ggml_backend_sched_free(self.scheduler);
            }
            if !self.fallback.is_null() {
                sys::ggml_backend_free(self.fallback);
            }
            if self.owned && !self.primary.is_null() {
                sys::ggml_backend_free(self.primary);
            }
        }
    }
}

pub(crate) fn accelerated_runtime(backend: Option<sys::ggml_backend_t>) -> Result<Runtime> {
    Runtime::accelerated(backend)
}

/// One graph under construction plus the metadata arena it lives in.
pub(crate) struct Graph {
    pub ctx: *mut sys::ggml_context,
    pub graph: *mut sys::ggml_cgraph,
    allocator: sys::ggml_gallocr_t,
    scheduled: bool,
}

impl Graph {
    pub(crate) fn new() -> Result<Self> {
        let ctx = unsafe {
            sys::ggml_init(sys::ggml_init_params {
                mem_size: GRAPH_CONTEXT_BYTES,
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ctx.is_null() {
            return Err(Error::Ggml("ggml_init"));
        }
        let graph = unsafe { sys::ggml_new_graph_custom(ctx, GRAPH_NODES, false) };
        if graph.is_null() {
            unsafe { sys::ggml_free(ctx) };
            return Err(Error::Ggml("ggml_new_graph_custom"));
        }
        Ok(Self {
            ctx,
            graph,
            allocator: ptr::null_mut(),
            scheduled: false,
        })
    }

    /// Marks `tensor` as an output the caller reads back and extends the graph to it.
    ///
    /// # Safety
    /// `tensor` must belong to this graph's context.
    pub(crate) unsafe fn output(&mut self, tensor: *mut sys::ggml_tensor) {
        sys::ggml_set_output(tensor);
        sys::ggml_build_forward_expand(self.graph, tensor);
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            if !self.allocator.is_null() {
                sys::ggml_gallocr_free(self.allocator);
            }
            sys::ggml_free(self.ctx);
        }
    }
}

/// Loads dynamically-built backends once per process: on the DL builds the CPU
/// backend and the GPU backends are modules, not linked symbols.
fn load_backends_once() {
    static LOAD: std::sync::Once = std::sync::Once::new();
    LOAD.call_once(|| unsafe { sys::ggml_backend_load_all() });
}

/// Sets the thread count through the backend registry, because
/// `ggml_backend_cpu_set_n_threads` is not a linked symbol on DL builds.
unsafe fn set_backend_n_threads(backend: sys::ggml_backend_t, threads: i32) {
    let device = sys::ggml_backend_get_device(backend);
    if device.is_null() {
        return;
    }
    let registry = sys::ggml_backend_dev_backend_reg(device);
    if registry.is_null() {
        return;
    }
    let address = sys::ggml_backend_reg_get_proc_address(registry, c"ggml_backend_set_n_threads".as_ptr());
    if address.is_null() {
        return;
    }
    let set_threads: sys::ggml_backend_set_n_threads_t = std::mem::transmute(address);
    if let Some(set_threads) = set_threads {
        set_threads(backend, threads);
    }
}

unsafe fn init_cpu_backend(threads: i32) -> sys::ggml_backend_t {
    load_backends_once();
    let backend = sys::ggml_backend_init_by_type(sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_CPU, ptr::null());
    if !backend.is_null() {
        set_backend_n_threads(backend, threads);
    }
    backend
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_a_graph_on_the_cpu_backend() {
        unsafe {
            let runtime = Runtime::new().unwrap();
            let mut graph = Graph::new().unwrap();
            let a = sys::ggml_new_tensor_1d(graph.ctx, sys::ggml_type_GGML_TYPE_F32, 4);
            let b = sys::ggml_new_tensor_1d(graph.ctx, sys::ggml_type_GGML_TYPE_F32, 4);
            let out = sys::ggml_add(graph.ctx, a, b);
            graph.output(out);
            runtime
                .execute(&mut graph, &[(a, &[1., 2., 3., 4.]), (b, &[4., 3., 2., 1.])])
                .unwrap();
            let mut values = [0.0f32; 4];
            sys::ggml_backend_tensor_get(out, values.as_mut_ptr().cast(), 0, 16);
            assert_eq!(values, [5.0f32; 4]);
        }
    }
}
