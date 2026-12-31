//! GGUF tensor iteration shared by the engine loaders.

use std::ffi::CStr;

use crate::{ggml_context, ggml_get_first_tensor, ggml_get_name, ggml_get_next_tensor, ggml_tensor};

const GGUF_DATA_BLOB: &CStr = c"GGUF tensor data binary blob";

/// Returns the real model tensors, excluding the container GGUF creates for their data.
/// That blob owns the complete tensor payload and every model tensor points into it.
/// Duplicating it would upload the whole model again as one backend allocation.
///
/// # Safety
/// `source` must be a live GGML context. The returned pointers borrow that context.
pub unsafe fn ggml_model_tensors(source: *mut ggml_context) -> Vec<*mut ggml_tensor> {
    let mut tensors = Vec::new();
    let mut tensor = ggml_get_first_tensor(source);
    while !tensor.is_null() {
        if CStr::from_ptr(ggml_get_name(tensor)) != GGUF_DATA_BLOB {
            tensors.push(tensor);
        }
        tensor = ggml_get_next_tensor(source, tensor);
    }
    tensors
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use super::*;
    use crate::{
        ggml_free, ggml_init, ggml_init_params, ggml_new_tensor_1d, ggml_set_name, ggml_tensor_overhead, ggml_type_GGML_TYPE_F32,
        ggml_type_GGML_TYPE_I8,
    };

    #[test]
    fn ggml_model_tensors_exclude_the_oversized_gguf_container_blob() {
        unsafe {
            let ctx = ggml_init(ggml_init_params {
                mem_size: ggml_tensor_overhead() * 35,
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            });
            assert!(!ctx.is_null());
            let blob = ggml_new_tensor_1d(ctx, ggml_type_GGML_TYPE_I8, 3_i64 << 30);
            ggml_set_name(blob, GGUF_DATA_BLOB.as_ptr());
            let weight = ggml_new_tensor_1d(ctx, ggml_type_GGML_TYPE_F32, 4);
            ggml_set_name(weight, c"enc.final_norm.weight".as_ptr());
            let bias = ggml_new_tensor_1d(ctx, ggml_type_GGML_TYPE_F32, 4);
            ggml_set_name(bias, c"enc.final_norm.bias".as_ptr());

            let tensors = ggml_model_tensors(ctx);
            assert_eq!(tensors, [weight, bias]);
            ggml_free(ctx);
        }
    }
}
