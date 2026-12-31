//! Shared CPU/GPU policy for engines and diarization.

/// `gpu_allowed` records whether this caller may use a GPU on Windows/aarch64.
/// Everywhere else, and for allowed callers, the request is preserved.
pub(crate) fn no_gpu(requested: bool, gpu_allowed: bool) -> bool {
    no_gpu_for(requested, gpu_allowed, cfg!(all(windows, target_arch = "aarch64")))
}

fn no_gpu_for(requested: bool, gpu_allowed: bool, windows_aarch64: bool) -> bool {
    requested || (windows_aarch64 && !gpu_allowed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_aarch64_forces_only_disallowed_gpu_users_to_cpu() {
        assert!(no_gpu_for(false, false, true));
        assert!(no_gpu_for(true, false, true));
        assert!(!no_gpu_for(false, true, true));
        assert!(no_gpu_for(true, true, true));
    }

    #[test]
    fn other_platforms_preserve_the_request() {
        for requested in [false, true] {
            for gpu_allowed in [false, true] {
                assert_eq!(no_gpu_for(requested, gpu_allowed, false), requested);
            }
        }
    }
}
