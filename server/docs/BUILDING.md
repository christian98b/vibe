# Building vibe-server

## Architecture

The C library (ggml) and the vibe-server binary are built separately:

1. **`libs/`** holds everything that determines the libraries: `libs/ggml-version` (the ggml release tag), `libs/patches/` (fixes ggml has not taken yet), and `libs/libs.chore` (the build recipe). Every task reads the tag from there.
2. **`chore build-libs`** clones ggml at that tag, applies the patches, builds the static libraries for the current platform, and packages them; **`chore upload-libs`** does that and uploads the archive to the GitHub release tagged `libraries-ggml-{tag}-r{revision}`, with the revision from `libs/revision` (`chore libs-tag` prints the whole name). Bump the revision in the same commit as any change under `libs/`, and reset it to 1 when the ggml tag moves, so a changed bundle never replaces the one older server tags still link against. The release notes record the git tree hash of `libs/` (`chore libs-id`); `upload-libs` fails when the tag already exists for another tree, which is what a forgotten bump looks like, and refuses uncommitted changes under `libs/`.
3. **`chore fetch-libs`** downloads the prebuilt static libraries for the current platform from the release named by the current `libs/` into `libs/lib/` (ignored by git).
4. **`chore fetch-headers`** fetches the C headers into `libs/include/`, checked into git: they come from the same ggml tag as the libraries, so a header change changes the `libs/` tree like any other input.
5. The binary links against `libs/include/` and `libs/lib/`.

This separation means contributors never need to build ggml locally; they just fetch the libraries.

Tasks live in the `chorefile` at the repository root. `chore list` shows them all.

## Prerequisites

- [Rust](https://www.rust-lang.org/tools/install)
- [chore](https://github.com/getchore/chore)

## Quick start

```bash
chore fetch-headers
chore fetch-libs
cargo build -p vibe-server --release
```

On Windows, the vibe-server binary uses Rust's default MSVC target. The Vulkan loader is opened at runtime, so building and running vibe-server needs no Vulkan SDK; only `chore build-libs` does, for the headers and `glslc`:

```bash
cargo build -p vibe-server --release
```

The library workflow also builds a `windows-amd64-gnu` ggml bundle for compatibility (`VIBE_SERVER_WINDOWS_LIB_FLAVOR=gnu`), but release binaries use `windows-amd64-msvc`.

### Three CPU backends on x86_64

AVX2 is compiled into every ggml CPU kernel, so one build cannot serve a CPU without it. On x86_64 the bundle carries the CPU backend three times, `ggml-cpu-hsw` (AVX2, FMA, BMI2), `ggml-cpu-x64` (AVX baseline) and `ggml-cpu-sse` (SSE4.2, for CPUs with no AVX such as Atom-class Pentiums and Celerons), with every symbol suffixed so all three link into the one binary. `ggml-rs-sys` defines `ggml_backend_cpu_reg` in Rust and forwards to the build the CPU can run. The suffixing needs `nm` and `objcopy` (`llvm-nm` and `llvm-objcopy` for MSVC), which `chore build-libs` runs (`stage-cpu-variant` in `libs/libs.chore`); `chore fetch-libs` users need nothing extra.

### Patches

`libs/patches/` holds fixes ggml has not taken yet; `chore build-libs` applies every `*.patch` there after the checkout. Each patch starts with a note saying what it is for and where upstream stands. When a bumped tag already carries a fix, `git apply` fails the build: delete the patch.

## Windows on ARM64 (aarch64-pc-windows-msvc)

Verified end to end on a Snapdragon dev device; research notes and the port
contract live in `plans/windows-arm-support/app_spec.txt`.

- **Prerequisites**: Rust with the `aarch64-pc-windows-msvc` target, chore, and
  LLVM (`winget install -e --id LLVM.LLVM`) for `clang-cl`. ggml refuses MSVC on
  ARM ("MSVC is not supported for ARM, use clang") and `ring` needs clang too, so
  cargo builds set `CC_aarch64_pc_windows_msvc=clang-cl` and
  `CXX_aarch64_pc_windows_msvc=clang-cl`. No Vulkan SDK is needed (see below).
- **`chore build-libs`** runs on WoA and produces
  `ggml-libs-windows-aarch64-msvc.tar.gz`. It configures ggml with clang-cl +
  Ninja (`GGML_NATIVE=OFF`, `GGML_VULKAN=OFF`, `GGML_HEXAGON=OFF`,
  `GGML_OPENMP=OFF`, `GGML_OPENCL=ON`, embedded Adreno kernels) through Kitware's
  native ARM64 cmake, which the task downloads itself (pinned by sha256, cached
  under `target/`). The pip/uv cmake is x64-emulated on WoA and reports
  `CMAKE_SYSTEM_PROCESSOR=AMD64`, which makes ggml compile x86 sources into the
  ARM64 build. The recipe downloads the pinned Khronos OpenCL headers, uses Python
  for kernel embedding, passes `--target=aarch64-pc-windows-msvc` to clang-cl
  explicitly because the CI runner's LLVM may be x64-emulated, and checks every
  packaged library's COFF machine with `llvm-readobj` before upload. The archive
  carries one generic `ggml-cpu.lib` (NEON is the AArch64 baseline, with no
  AVX-style variants) plus `ggml-opencl.lib`, and no `ggml-vulkan.lib`. Patches
  0007/0008 provide optional runtime loading and the X1E Q8 integer-dot path;
  no OpenCL import library is linked.
- **`chore fetch-libs`** prints platform `windows-aarch64-msvc` and downloads the
  bundle from the release printed by `chore libs-tag`. If that asset is missing,
  publish it with `chore upload-libs` first; for a local build, run
  `chore build-libs` and extract the archive's `lib/` into `libs/lib/` instead.
- **Known gaps, all handled in the recipe**: MSVC refuses ARM (clang-cl instead);
  OpenMP stays off (the OpenMP libs leave `__kmpc_`/`omp_` symbols nothing
  provides at vibe-server link time, and the sidecar must not depend on a libomp
  runtime DLL); `ggml-rs-sys/build.rs` links `advapi32` on Windows because
  ggml-cpu reads the CPU brand string from the registry; the configure passes
  `-DCMAKE_RC_COMPILER=llvm-rc` because cmake looks next to clang-cl for
  lld-link/llvm-mt but not for the resource compiler. Vulkan and Hexagon stay off.
  OpenCL needs no SDK or import library at cargo link time: patch 0007 resolves
  the loader and its exports at runtime, so a missing OpenCL.dll or unusable ICD
  leaves startup and CPU transcription intact. A Qualcomm driver is a runtime
  prerequisite only for Adreno inference; it is not bundled or installed by the
  build. The Cohere-only hybrid and its validation/release gate are documented in
  `plans/snapdragon-cohere-gpu/plan.json`.

## Bumping ggml

1. Update the tag in `libs/ggml-version`
2. Run `chore fetch-headers` and commit the updated headers
3. Set `libs/revision` to 1, commit, then trigger the `Build Server Libs` workflow (or run `chore upload-libs` locally). The same applies to any change under `libs/`, with the revision bumped instead: the bundle for the new tag must exist before a server release can fetch it

## Packaging a release archive

`chore package-release <binary> <darwin|windows> <amd64|arm64> <out.tar.gz|out.zip>` bundles a built `vibe-server` binary with ffmpeg the way the release workflow does.

## Releasing binaries

`Release Server` builds and uploads Rust `vibe-server` binaries for Windows `amd64`
and `arm64`, including the FFmpeg bundles. This fork intentionally has no macOS or
Linux release legs. The Ubuntu app-verification job still needs
`vibe-server-linux-amd64`; mirror that one binary from the previous server release
into each new server release before requesting an app build.

It also injects the CLI version at build time via environment variables:

```bash
VIBE_SERVER_VERSION=<tag> VIBE_SERVER_COMMIT=<sha> cargo build -p vibe-server --release
```

You can run releases in two ways:

1. Push a tag like `server-v0.7.0` (workflow trigger: `push tags: server-v*`)
2. Manual dispatch with input `version` (example: `server-v0.7.0`)
